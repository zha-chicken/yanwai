#!/usr/bin/env python3
"""SmoothQuant + Auto-Top-K FP32 FFN INT8 ONNX Exporter & Parity Benchmark for Yanwai v14 EarlyFusionToneNet."""

from __future__ import annotations

import argparse
import inspect
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn as nn

from scripts.colab_v12.eval_v12_suite import ONNX_BENCH_INPUTS
from scripts.export_onnx_int8 import (
    _FALLBACK_CAL_UTTERANCES,
    _SmoothLinear,
    _q_per_channel_uint8_weight,
    _q_per_tensor_uint8,
    _set_submodule,
    _simulate_dynamic_int8_diff,
)


def _match_onnx_nodes_for_modules(fp32_path: Path, module_names: list[str]) -> list[str]:
    import onnx
    m = onnx.load(str(fp32_path), load_external_data=False)
    auto_patterns = ["/" + re.sub(r"\.(?!\d+(?:\.|$))", "/", name) + "/" for name in module_names]
    out: list[str] = []
    for node in m.graph.node:
        if node.op_type not in ("MatMul", "Gemm"):
            continue
        if any(pat in node.name for pat in auto_patterns):
            out.append(node.name)
    return out
from scripts.v13_frontier.early_fusion_model import EarlyFusionPredictor, collate_v14_packed, pack_v14_inputs


class _V14OnnxWrapper(nn.Module):
    def __init__(self, net: nn.Module):
        super().__init__()
        self.net = net

    def forward(self, input_ids, token_type_ids, attention_mask, reply_mask, ctx_mask, has_ctx):
        el, sl, hl, fl = self.net(input_ids, token_type_ids, attention_mask, reply_mask, ctx_mask, has_ctx, return_aux=False)
        return el, sl, hl, fl


def _build_v14_cal_batches(pred: EarlyFusionPredictor, n_cal: int = 96, batch_size: int = 32):
    pad_id = int(pred.tok.pad_token_id if pred.tok.pad_token_id is not None else 0)
    try:
        from zhtone.revision_train import weibo

        rows = weibo()["dev"][:n_cal]
        reps = [r.reply for r in rows]
        ctxs = ["" if (i % 2 == 0) else rows[(i + 1) % len(rows)].reply for i in range(len(rows))]
        doms = ["standalone" if not c else "social" for c in ctxs]
    except Exception:
        reps = [x[2] for x in _FALLBACK_CAL_UTTERANCES]
        ctxs = [x[1] for x in _FALLBACK_CAL_UTTERANCES]
        doms = [x[0] for x in _FALLBACK_CAL_UTTERANCES]
    pk = pack_v14_inputs(pred.tok, reps, ctxs, [()] * len(reps), domains=doms, max_len=min(160, pred.max_length), cldr_emoji=pred.cldr_emoji)
    return [collate_v14_packed(pk[i : i + batch_size], pad_id, torch.device("cpu")) for i in range(0, len(pk), batch_size)]


def _apply_v14_smoothquant(net: nn.Module, cal_batches, alpha_grid=(0.0, 0.50, 0.65, 0.72, 0.80, 0.88), outlier_ratio_min=5.0, max_scale=64.0):
    net.eval()
    act_ch_max: dict[str, torch.Tensor] = {}
    hooks = []
    for name, mod in net.named_modules():
        if isinstance(mod, nn.Linear) and name.startswith("backbone."):
            def _mk(n):
                def _h(m, inp, out):
                    x = inp[0].detach().float()
                    cm = x.abs().amax(dim=tuple(range(x.ndim - 1)))
                    act_ch_max[n] = torch.maximum(act_ch_max[n], cm) if n in act_ch_max else cm.clone()
                return _h
            hooks.append(mod.register_forward_hook(_mk(name)))
    with torch.inference_mode():
        for bt in cal_batches:
            net(*bt, return_aux=False)
    for h in hooks:
        h.remove()

    best_scales: dict[str, torch.Tensor] = {}
    s_hooks = []
    for name, mod in net.named_modules():
        if name not in act_ch_max or not isinstance(mod, nn.Linear):
            continue
        x_s = act_ch_max[name]
        med = x_s.median().clamp(min=1e-4)
        if float((x_s.max() / med).item()) < outlier_ratio_min:
            continue

        def _mks(n, xs, md):
            def _hs(m, inp, out):
                x = inp[0].detach().float()
                w = m.weight.detach().float()
                b = m.bias.detach().float() if m.bias is not None else None
                y_ref = out.detach().float()
                rel_x = (xs / md).clamp(min=1.0)
                w_s = w.abs().amax(dim=0)
                w_med = w_s.median().clamp(min=1e-4)
                rel_w = (w_s / w_med).clamp(min=0.25)
                best_a, best_err, best_sv = 0.0, float("inf"), None
                for a in alpha_grid:
                    if a <= 0.0:
                        xq, wq, sv = _q_per_tensor_uint8(x), _q_per_channel_uint8_weight(w), None
                    else:
                        sv = (rel_x.pow(a) / rel_w.pow(1.0 - a)).clamp(min=1.0, max=max_scale)
                        xq = _q_per_tensor_uint8(x / sv)
                        wq = _q_per_channel_uint8_weight(w * sv.unsqueeze(0))
                    yq = torch.nn.functional.linear(xq, wq, b)
                    err = float(torch.linalg.vector_norm(y_ref - yq).item())
                    if err < best_err:
                        best_err, best_a, best_sv = err, a, sv
                if best_a > 0.0 and best_sv is not None:
                    best_scales[n] = best_sv.cpu()
            return _hs
        s_hooks.append(mod.register_forward_hook(_mks(name, x_s, med)))
    with torch.inference_mode():
        net(*cal_batches[0], return_aux=False)
    for h in s_hooks:
        h.remove()

    named = dict(net.named_modules())
    for name, sv in best_scales.items():
        orig = named.get(name)
        if isinstance(orig, nn.Linear):
            _set_submodule(net, name, _SmoothLinear(orig, sv.to(orig.weight.device)))
    return len(best_scales)


def _find_v14_top_ffn_linears(net: nn.Module, probe_batches, top_k: int):
    if top_k <= 0:
        return []
    all_linears = [n for n, m in net.named_modules() if isinstance(m, nn.Linear)]
    cands = []
    for n in all_linears:
        base_n = n[:-7] if n.endswith(".linear") else n
        if base_n.startswith("backbone.encoder.") and ".attention." not in base_n and base_n.endswith((".output.dense", ".intermediate.dense")):
            cands.append((n, base_n))
    scored = []
    for full_n, base_n in cands:
        excl = [x for x in all_linears if x != full_n]
        d = _simulate_dynamic_int8_diff(net, probe_batches, exclude_names=excl, quant_emb=False)
        scored.append((base_n, round(max(d.values()), 4)))
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:top_k]


def export_and_bench_v14(
    model_dir: str | Path,
    out_dir: str | Path,
    *,
    per_channel: bool = True,
    smoothquant: bool = True,
    auto_fp32_topk: int = 3,
    drop_fp32: bool = True,
    max_mb: float = 0.0,
):
    import onnx
    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic

    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    pred = EarlyFusionPredictor(model_dir, device="cpu")
    net = pred.net
    if hasattr(net.backbone, "config"):
        net.backbone.config._attn_implementation = "eager"
    net.eval()
    pad_id = int(pred.tok.pad_token_id if pred.tok.pad_token_id is not None else 0)

    bench_tensors, pt_refs = [], []
    for name, dom, ctx, rep in ONNX_BENCH_INPUTS:
        pk = pack_v14_inputs(pred.tok, [rep], [ctx], [()], domains=[dom], max_len=pred.max_length, cldr_emoji=pred.cldr_emoji)
        bt = collate_v14_packed(pk, pad_id, torch.device("cpu"))
        with torch.no_grad():
            ref = [x.numpy() for x in net(*bt, return_aux=False)]
        bench_tensors.append((name, bt))
        pt_refs.append(ref)

    n_sq = 0
    if smoothquant:
        cal_batches = _build_v14_cal_batches(pred)
        n_sq = _apply_v14_smoothquant(net, cal_batches)
        print(f"[v14 ONNX] Applied SmoothQuant to {n_sq} backbone Linear layers", flush=True)

    sens_mods = []
    if auto_fp32_topk > 0:
        probe_b = [bench_tensors[0], bench_tensors[1]]
        sens_mods = _find_v14_top_ffn_linears(net, probe_b, top_k=auto_fp32_topk)
        print(f"[v14 ONNX] Top-{auto_fp32_topk} sensitive FFN modules kept FP32: {sens_mods}", flush=True)

    wrapper = _V14OnnxWrapper(net).eval()
    fp32_path = out_p / "model.fp32.onnx"
    int8_path = out_p / "model.int8.onnx"
    dummy = bench_tensors[1][1]
    in_names = ["input_ids", "token_type_ids", "attention_mask", "reply_mask", "ctx_mask", "has_ctx"]
    out_names = ["emo_logits", "sarc_logits", "host_logits", "surf_logit"]
    dyn_axes = {
        "input_ids": {0: "batch", 1: "seq"},
        "token_type_ids": {0: "batch", 1: "seq"},
        "attention_mask": {0: "batch", 1: "seq"},
        "reply_mask": {0: "batch", 1: "seq"},
        "ctx_mask": {0: "batch", 1: "seq"},
        "has_ctx": {0: "batch"},
        "emo_logits": {0: "batch"},
        "sarc_logits": {0: "batch"},
        "host_logits": {0: "batch"},
        "surf_logit": {0: "batch"},
    }
    print(f"[v14 ONNX] Exporting FP32 -> {fp32_path} ...", flush=True)
    export_kw = dict(
        input_names=in_names,
        output_names=out_names,
        dynamic_axes=dyn_axes,
        opset_version=17,
        do_constant_folding=True,
    )
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kw["dynamo"] = False
    torch.onnx.export(wrapper, dummy, str(fp32_path), **export_kw)
    onnx.checker.check_model(str(fp32_path))
    fp32_mb = fp32_path.stat().st_size / (1024 ** 2)

    nodes_to_exclude = []
    if sens_mods:
        # Match ONNX MatMul/Gemm nodes for the selected sensitive backbone modules
        nodes_to_exclude = _match_onnx_nodes_for_modules(fp32_path, [m[0] for m in sens_mods])
        print(f"[v14 ONNX] Matched {len(nodes_to_exclude)} ONNX nodes excluded from INT8: {nodes_to_exclude}", flush=True)

    print(f"[v14 ONNX] Quantizing dynamic INT8 (per_channel={per_channel}, sq={n_sq}, excl={len(nodes_to_exclude)}) -> {int8_path} ...", flush=True)
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        per_channel=per_channel,
        weight_type=QuantType.QUInt8,
        op_types_to_quantize=["MatMul", "Gemm"],
        nodes_to_exclude=nodes_to_exclude or None,
    )
    int8_mb = int8_path.stat().st_size / (1024 ** 2)

    def _bench(onnx_file: Path, threads: int):
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        sess = ort.InferenceSession(str(onnx_file), sess_options=so, providers=["CPUExecutionProvider"])
        res = {}
        for (bname, bt), ref in zip(bench_tensors, pt_refs):
            feed = {k: t.numpy() for k, t in zip(in_names, bt)}
            outs = sess.run(out_names, feed)
            diff = max(float(np.max(np.abs(a - b))) for a, b in zip(outs, ref))
            for _ in range(3):
                sess.run(out_names, feed)
            ts = []
            for _ in range(15):
                t0 = time.perf_counter()
                sess.run(out_names, feed)
                ts.append((time.perf_counter() - t0) * 1000.0)
            res[bname] = {"p50_ms": round(float(np.median(ts)), 2), "max_logit_diff": round(diff, 4)}
        return res

    b1 = _bench(int8_path, 1)
    b4 = _bench(int8_path, 4)
    max_diff = max(v["max_logit_diff"] for v in b4.values())
    report = {
        "model": str(model_dir),
        "fp32_mb": round(fp32_mb, 2),
        "int8_mb": round(int8_mb, 2),
        "compression_x": round(fp32_mb / max(1e-6, int8_mb), 2),
        "smoothquant_layers": n_sq,
        "excluded_nodes": nodes_to_exclude,
        "max_logit_diff": round(max_diff, 4),
        "int8_1t": b1,
        "int8_4t": b4,
    }
    (out_p / "onnx_benchmark.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[v14 ONNX] FP32={fp32_mb:.2f} MB -> INT8={int8_mb:.2f} MB ({report['compression_x']}x) | max_diff={max_diff:.4f}", flush=True)
    print(f"  [int8 4T] {b4}", flush=True)
    if drop_fp32 and fp32_path.exists():
        fp32_path.unlink()
    if max_mb > 0.0 and int8_mb > max_mb:
        raise SystemExit(f"SIZE GUARD FAILED: {int8_mb:.2f} MB > {max_mb:.2f} MB!")
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-per-channel", action="store_true")
    ap.add_argument("--no-smoothquant", action="store_true")
    ap.add_argument("--auto-fp32-topk", type=int, default=3)
    ap.add_argument("--keep-fp32", action="store_true")
    ap.add_argument("--max-mb", type=float, default=0.0)
    args = ap.parse_args()
    export_and_bench_v14(
        args.model,
        args.out,
        per_channel=(not args.no_per_channel),
        smoothquant=(not args.no_smoothquant),
        auto_fp32_topk=args.auto_fp32_topk,
        drop_fp32=(not args.keep_fp32),
        max_mb=args.max_mb,
    )


if __name__ == "__main__":
    main()
