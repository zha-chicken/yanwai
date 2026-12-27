"""Export any Yanwai (fv=5..13) checkpoint to FP32 & INT8 ONNX and benchmark edge CPU latency.

Supports per-layer optimal one-sided SmoothQuant (`--smoothquant`) + end-to-end logit-sensitivity
auto-top-K FP32 fallback (`--auto-fp32-topk K`) to eliminate BERT FFN activation-outlier drift
with minimal INT8 size overhead.
"""

import argparse
import copy
import json
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from zhtone.gemini_model import GeminiPredictor, collate_packed, pack_batch_inputs


_FALLBACK_CAL_UTTERANCES = [
    ("standalone", "", "今天天气不错，出门散散步挺舒服的。"),
    ("standalone", "", "这家餐厅的味道一般般，性价比不高，下次不来了。"),
    ("standalone", "", "你说话能不能客气一点，动不动就骂人有意思吗？"),
    ("standalone", "", "哇塞太厉害了吧，这个项目做得真漂亮！"),
    ("standalone", "", "别再烦我了，滚一边去。"),
    ("dialogue", "明天早上八点开会，大家记得提前准备好材料。", "好的收到，我今晚整理完发群里。"),
    ("dialogue", "你觉得我新买的这件外套怎么样？", "还行吧，挺适合你的，就是颜色稍微有点亮。"),
    ("dialogue", "这次考试我又没及格，太难过了。", "别灰心，下次认真复习肯定能考好。"),
    ("event", "你在小组讨论中提出了一个新方案，同事听完皱着眉头说", "你这想法倒是挺大胆的，就是不知道能不能做出来。"),
    ("event", "朋友连续迟到了一个小时，进门笑着说", "真不好意思路上堵车，我请大家喝奶茶赔罪。"),
    ("standalone", "", "笑死我了，这视频也太搞笑了吧哈哈哈"),
    ("standalone", "", "真服了，这种低级错误都能犯，脑子呢？"),
]


def _q_per_tensor_uint8(x: torch.Tensor) -> torch.Tensor:
    xmin = torch.minimum(x.amin(), torch.tensor(0.0, device=x.device, dtype=x.dtype))
    xmax = torch.maximum(x.amax(), torch.tensor(0.0, device=x.device, dtype=x.dtype))
    scale = (xmax - xmin).clamp(min=1e-8) / 255.0
    zp = torch.round(-xmin / scale).clamp(0.0, 255.0)
    q = torch.round(x / scale + zp).clamp(0.0, 255.0)
    return (q - zp) * scale


def _q_per_channel_uint8_weight(w: torch.Tensor) -> torch.Tensor:
    zeros = torch.zeros((w.size(0), 1), device=w.device, dtype=w.dtype)
    wmin = torch.minimum(w.amin(dim=1, keepdim=True), zeros)
    wmax = torch.maximum(w.amax(dim=1, keepdim=True), zeros)
    scale = (wmax - wmin).clamp(min=1e-8) / 255.0
    zp = torch.round(-wmin / scale).clamp(0.0, 255.0)
    q = torch.round(w / scale + zp).clamp(0.0, 255.0)
    return (q - zp) * scale


class _SmoothLinear(nn.Module):
    """ONNX opset 17 / WASM / MPS-safe SmoothQuant wrapper: (x * inv_s) @ (W * s)^T + b == x @ W^T + b."""

    def __init__(self, orig_linear: nn.Linear, scale_vec: torch.Tensor):
        super().__init__()
        s = scale_vec.detach().float().view(-1)
        self.register_buffer("inv_scale", (1.0 / s).to(orig_linear.weight.dtype))
        self.linear = nn.Linear(
            orig_linear.in_features,
            orig_linear.out_features,
            bias=(orig_linear.bias is not None),
        )
        with torch.no_grad():
            self.linear.weight.copy_(
                (orig_linear.weight.detach().float() * s.unsqueeze(0)).to(orig_linear.weight.dtype)
            )
            if orig_linear.bias is not None:
                self.linear.bias.copy_(orig_linear.bias.detach())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x * self.inv_scale)


def _set_submodule(root: nn.Module, dotted_name: str, new_mod: nn.Module):
    parts = dotted_name.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_mod)


def _build_clean_cal_batches(pred: GeminiPredictor, n_cal: int = 96, batch_size: int = 32):
    """Build strictly commercial-clean calibration batches from NLPCC dev (zero test leakage)."""
    try:
        from zhtone.revision_train import weibo

        rows = weibo()["dev"][:n_cal]
        reps = [r.reply for r in rows]
        ctxs = ["" if (i % 2 == 0) else rows[(i + 1) % len(rows)].reply for i in range(len(rows))]
        is_ev = [False] * len(rows)
    except Exception:
        reps = [x[2] for x in _FALLBACK_CAL_UTTERANCES]
        ctxs = [x[1] for x in _FALLBACK_CAL_UTTERANCES]
        is_ev = [x[0] == "event" for x in _FALLBACK_CAL_UTTERANCES]
    pk = pack_batch_inputs(
        pred.tok, reps, ctxs, [()] * len(reps),
        max_len=min(160, int(pred.meta.get("max_length", 224))),
        is_event=is_ev,
        cldr_emoji=pred.cldr_emoji,
    )
    return [collate_packed(pk[i : i + batch_size], torch.device("cpu")) for i in range(0, len(pk), batch_size)]


def _calibrate_and_apply_smoothquant(
    net: nn.Module,
    cal_batches: Sequence[tuple],
    alpha_grid: Sequence[float] = (0.0, 0.50, 0.65, 0.72, 0.80, 0.88),
    outlier_ratio_min: float = 5.0,
    max_scale: float = 64.0,
) -> Tuple[int, float]:
    """Apply per-layer optimal one-sided SmoothQuant (s_j >= 1.0) in-place to BERT Linear layers."""
    net.eval()
    act_ch_max: Dict[str, torch.Tensor] = {}
    hooks = []
    for name, mod in net.named_modules():
        if isinstance(mod, nn.Linear) and name.startswith("bert."):
            def _mk(n):
                def _h(m, inp, out):
                    x = inp[0].detach().float()
                    cm = x.abs().amax(dim=tuple(range(x.ndim - 1)))
                    act_ch_max[n] = torch.maximum(act_ch_max[n], cm) if n in act_ch_max else cm.clone()
                return _h
            hooks.append(mod.register_forward_hook(_mk(name)))

    with torch.inference_mode():
        for bt in cal_batches:
            net(*bt)
    for h in hooks:
        h.remove()

    best_scales: Dict[str, torch.Tensor] = {}
    cand_meta: Dict[str, Tuple[nn.Linear, torch.Tensor, torch.Tensor]] = {}
    call_xs: Dict[str, List[torch.Tensor]] = {}
    s_hooks = []
    for name, mod in net.named_modules():
        if name not in act_ch_max or not isinstance(mod, nn.Linear):
            continue
        x_s = act_ch_max[name]
        med = x_s.median().clamp(min=1e-4)
        if float((x_s.max() / med).item()) < outlier_ratio_min:
            continue
        cand_meta[name] = (mod, x_s, med)
        call_xs[name] = []

        def _mk_collect(n):
            def _hc(m, inp, out):
                call_xs[n].append(inp[0].detach().float())
            return _hc
        s_hooks.append(mod.register_forward_hook(_mk_collect(name)))

    with torch.inference_mode():
        net(*cal_batches[0])
    for h in s_hooks:
        h.remove()

    # Compute ONE joint SmoothQuant scale per shared Linear across all loop calls (r=1, r=2, ...)
    with torch.inference_mode():
        for name, (mod, xs, md) in cand_meta.items():
            xs_list = call_xs.get(name)
            if not xs_list:
                continue
            x = torch.cat([t.reshape(-1, t.shape[-1]) for t in xs_list], dim=0)
            w = mod.weight.detach().float()
            b = mod.bias.detach().float() if mod.bias is not None else None
            y_ref = torch.nn.functional.linear(x, w, b)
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
                best_scales[name] = best_sv.cpu()

    overhead_kb = 0.0
    named = dict(net.named_modules())
    for name, sv in best_scales.items():
        orig = named.get(name)
        if isinstance(orig, nn.Linear):
            _set_submodule(net, name, _SmoothLinear(orig, sv.to(orig.weight.device)))
            overhead_kb += (sv.numel() * 4.0) / 1024.0
    return len(best_scales), round(overhead_kb, 1)


def _simulate_dynamic_int8_diff(
    net: nn.Module,
    eval_batches: Sequence[Tuple[str, tuple]],
    exclude_names: Optional[Sequence[str]] = None,
    quant_emb: bool = True,
) -> Dict[str, float]:
    net.eval()
    excl = set(exclude_names or ())
    refs = []
    with torch.inference_mode():
        for _, bt in eval_batches:
            refs.append([o.detach().float().clone() for o in net(*bt)])
    hooks = []
    if quant_emb:
        for _, mod in net.named_modules():
            if isinstance(mod, nn.Embedding):
                def _mhe():
                    def _he(m, inp, out):
                        w = m.weight.detach().float()
                        wmin, wmax = min(0.0, float(w.min())), max(0.0, float(w.max()))
                        sc = max(wmax - wmin, 1e-8) / 255.0
                        zp = round(-wmin / sc)
                        q = torch.round(out.float() / sc + zp).clamp(0.0, 255.0)
                        return ((q - zp) * sc).to(out.dtype)
                    return _he
                hooks.append(mod.register_forward_hook(_mhe()))
    for name, mod in net.named_modules():
        if isinstance(mod, nn.Linear):
            if name in excl or (name.endswith(".linear") and name[:-7] in excl):
                continue
            def _mhl():
                def _hl(m, inp, out):
                    x = inp[0].detach().float()
                    w = m.weight.detach().float()
                    b = m.bias.detach().float() if m.bias is not None else None
                    return torch.nn.functional.linear(
                        _q_per_tensor_uint8(x), _q_per_channel_uint8_weight(w), b
                    ).to(out.dtype)
                return _hl
            hooks.append(mod.register_forward_hook(_mhl()))
    diffs = {}
    with torch.inference_mode():
        for (cname, bt), ref in zip(eval_batches, refs):
            cur = [o.detach().float() for o in net(*bt)]
            diffs[cname] = round(float(max((a - b).abs().max().item() for a, b in zip(ref, cur))), 4)
    for h in hooks:
        h.remove()
    return diffs


def _find_top_sensitive_ffn_linears(
    net: nn.Module,
    probe_batches: Sequence[Tuple[str, tuple]],
    top_k: int,
) -> List[Tuple[str, float]]:
    if top_k <= 0:
        return []
    all_linears = [n for n, m in net.named_modules() if isinstance(m, nn.Linear)]
    cands = []
    for n in all_linears:
        base_n = n[:-7] if n.endswith(".linear") else n
        if base_n.startswith("bert.encoder.") and ".attention." not in base_n and base_n.endswith((".output.dense", ".intermediate.dense")):
            cands.append((n, base_n))
    scored = []
    for full_n, base_n in cands:
        excl = [x for x in all_linears if x != full_n]
        d = _simulate_dynamic_int8_diff(net, probe_batches, exclude_names=excl, quant_emb=False)
        scored.append((base_n, round(max(d.values()), 4)))
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:top_k]


def _build_short_probe_batch(pred: GeminiPredictor) -> tuple:
    """Generic commercial-clean 4-char standalone probe batch to catch short-sequence outlier layers."""
    short_texts = ["今天天气", "太好笑了", "真无语啊", "滚一边去"]
    pk = pack_batch_inputs(
        pred.tok,
        short_texts,
        [""] * len(short_texts),
        [()] * len(short_texts),
        max_len=min(64, int(pred.meta.get("max_length", 224))),
        is_event=[False] * len(short_texts),
        cldr_emoji=pred.cldr_emoji,
    )
    return collate_packed(pk, torch.device("cpu"))


class _OnnxWrapper(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, input_ids, token_type_ids, attention_mask, has_ctx):
        return self.net(input_ids, token_type_ids, attention_mask, has_ctx, return_aux=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--bench-iters", type=int, default=50)
    ap.add_argument("--per-channel", action="store_true", default=True, help="Per-channel QUInt8 quantization (default: True)")
    ap.add_argument("--fp32-heads", action="store_true", help="Keep non-BERT task/cross-attention/FiLM heads in FP32")
    ap.add_argument("--fp32-layers", nargs="*", type=int, default=None, help="Keep specific BERT layer indices in FP32 (e.g. 3 for 4L RBT4)")
    ap.add_argument("--fp32-ffn-out", action="store_true", help="Keep BERT FFN output dense projections in FP32 for ultra-low outlier drift")
    ap.add_argument("--smoothquant", action="store_true", help="Apply per-layer optimal one-sided SmoothQuant (s_j >= 1.0) before ONNX export")
    ap.add_argument("--smoothquant-cal-n", type=int, default=96, help="Clean NLPCC dev calibration rows for SmoothQuant / auto-FP32 (default: 96)")
    ap.add_argument("--auto-fp32-topk", type=int, default=0, help="Auto-select top-K most logit-sensitive BERT FFN Linear layers to keep FP32")
    ap.add_argument("--drop-fp32", action="store_true", help="Delete intermediate model.fp32.onnx after INT8 export & parity benchmark")
    ap.add_argument("--dry-run-sim", action="store_true", help="Run exact PyTorch ORT-QUInt8 parity simulation without requiring onnx/onnxruntime")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    pred = GeminiPredictor(args.model, device="cpu")
    pred.net.bert.config._attn_implementation = "eager"
    pred.net.eval()

    export_net = pred.net
    auto_fp32_names: List[str] = []
    sq_meta = {"enabled": bool(args.smoothquant), "smoothed_layers": 0, "overhead_kb": 0.0, "auto_fp32_layers": []}
    if args.smoothquant or args.auto_fp32_topk > 0:
        cal_batches = _build_clean_cal_batches(pred, n_cal=args.smoothquant_cal_n, batch_size=32)
        if args.smoothquant:
            export_net = copy.deepcopy(pred.net).eval()
            n_sm, kb_sm = _calibrate_and_apply_smoothquant(export_net, cal_batches)
            sq_meta["smoothed_layers"] = n_sm
            sq_meta["overhead_kb"] = kb_sm
            print(f"Applied one-sided SmoothQuant to {n_sm} BERT layers (+{kb_sm} KB FP32 scale buffers).", flush=True)
        if args.auto_fp32_topk > 0:
            probe_batches = [("med", cal_batches[0]), ("short", _build_short_probe_batch(pred))]
            top_sens = _find_top_sensitive_ffn_linears(export_net, probe_batches, top_k=args.auto_fp32_topk)
            auto_fp32_names = [x[0] for x in top_sens]
            sq_meta["auto_fp32_layers"] = top_sens
            print(f"Auto-selected top-{len(auto_fp32_names)} FP32 FFN layers (med+short probe): {top_sens}", flush=True)

    wrapper = _OnnxWrapper(export_net).eval()

    bench_inputs = [
        ("short_4ch", "standalone", "", "我操你妈"),
        ("medium_18ch", "dialogue", "大家下午去操场踢足球能算我一个吗？", "哟，就你平时跑半圈就喘成那样还是别去了哈。"),
        ("event_40ch", "event", "你第一次独立主持项目复盘，刚讲完，资深同事当着全组说", "你可真是个人才，这种方案也就你想得出来。"),
    ]
    if args.dry_run_sim:
        ev_batches = []
        for cname, dom, ctx, rep in bench_inputs:
            pk = pack_batch_inputs(
                pred.tok, [rep], [ctx], [()],
                max_len=int(pred.meta.get("max_length", 224)),
                is_event=[dom == "event"],
                cldr_emoji=pred.cldr_emoji,
            )
            ev_batches.append((cname, collate_packed(pk, torch.device("cpu"))))
        fp32_id_err = 0.0
        with torch.inference_mode():
            for _, bt in ev_batches:
                fp32_id_err = max(fp32_id_err, max((a - b).abs().max().item() for a, b in zip(pred.net(*bt), export_net(*bt))))
        excl = list(auto_fp32_names)
        if args.fp32_heads:
            excl.extend(n for n, m in export_net.named_modules() if isinstance(m, nn.Linear) and not n.startswith("bert."))
        if args.fp32_layers:
            excl.extend(n for n, m in export_net.named_modules() if isinstance(m, nn.Linear) and any(f".layer.{li}." in n for li in args.fp32_layers))
        if args.fp32_ffn_out:
            excl.extend(n for n, m in export_net.named_modules() if isinstance(m, nn.Linear) and ".output.dense" in n and ".attention." not in n)
        sim_diffs = _simulate_dynamic_int8_diff(export_net, ev_batches, exclude_names=excl)
        sim_report = {
            "model": args.model,
            "mode": "dry_run_sim",
            "smoothquant": sq_meta,
            "fp32_identity_max_err": round(fp32_id_err, 6),
            "sim_int8_max_logit_diff": sim_diffs,
        }
        print("DRY-RUN SIM REPORT:", json.dumps(sim_report, ensure_ascii=False, indent=2), flush=True)
        (out_dir / "onnx_sim_benchmark.json").write_text(json.dumps(sim_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return

    sample_packed = pack_batch_inputs(
        pred.tok,
        ["你可真是个人才，这种方案也就你想得出来。"],
        ["你第一次独立主持项目复盘，资深同事当着全组说"],
        [()],
        max_len=int(pred.meta.get("max_length", 224)),
        is_event=[True],
        cldr_emoji=pred.cldr_emoji,
    )
    ids, types, mask, hc = collate_packed(sample_packed, torch.device("cpu"))

    fp32_path = out_dir / "model.fp32.onnx"
    int8_path = out_dir / "model.int8.onnx"
    print(f"Exporting FP32 ONNX -> {fp32_path} ...", flush=True)
    export_kwargs = dict(
        input_names=["input_ids", "token_type_ids", "attention_mask", "has_ctx"],
        output_names=["emotion_logits", "sarcasm_logits", "hostility_logits", "surface_hostile_logits"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "seq"},
            "token_type_ids": {0: "batch", 1: "seq"},
            "attention_mask": {0: "batch", 1: "seq"},
            "has_ctx": {0: "batch"},
            "emotion_logits": {0: "batch"},
            "sarcasm_logits": {0: "batch"},
            "hostility_logits": {0: "batch"},
            "surface_hostile_logits": {0: "batch"},
        },
        opset_version=args.opset,
        do_constant_folding=True,
    )
    import inspect
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False
    torch.onnx.export(wrapper, (ids, types, mask, hc), str(fp32_path), **export_kwargs)
    # Fold Identity weight-wrappers & deduplicate constant float initializers so looped/shared weights quantize cleanly
    try:
        import hashlib
        import onnx
        from onnx import TensorProto, numpy_helper

        _m_fp = onnx.load(str(fp32_path))
        _g_outs = {o.name for o in _m_fp.graph.output}
        _id_map: Dict[str, str] = {}
        _kept_n = []
        for _n in _m_fp.graph.node:
            if _n.op_type == "Identity" and len(_n.input) == 1 and len(_n.output) == 1 and _n.output[0] not in _g_outs:
                _s = _n.input[0]
                while _s in _id_map:
                    _s = _id_map[_s]
                _id_map[_n.output[0]] = _s
            else:
                _kept_n.append(_n)
        if _id_map:
            for _n in _kept_n:
                for _idx, _inp in enumerate(_n.input):
                    if _inp in _id_map:
                        _n.input[_idx] = _id_map[_inp]
            del _m_fp.graph.node[:]
            _m_fp.graph.node.extend(_kept_n)
        _seen: Dict[tuple, str] = {}
        _remap: Dict[str, str] = {}
        _kept_i = []
        for _init in _m_fp.graph.initializer:
            if _init.data_type in (TensorProto.FLOAT, TensorProto.FLOAT16):
                _arr = numpy_helper.to_array(_init)
                if _arr.size >= 64:
                    _key = (_init.data_type, tuple(_init.dims), hashlib.sha256(_arr.tobytes()).hexdigest())
                    if _key in _seen:
                        _remap[_init.name] = _seen[_key]
                        continue
                    _seen[_key] = _init.name
            _kept_i.append(_init)
        if _remap:
            for _n in _m_fp.graph.node:
                for _idx, _inp in enumerate(_n.input):
                    if _inp in _remap:
                        _n.input[_idx] = _remap[_inp]
            del _m_fp.graph.initializer[:]
            _m_fp.graph.initializer.extend(_kept_i)
        if _id_map or _remap:
            onnx.save(_m_fp, str(fp32_path))
            print(f"  Deduped FP32 ONNX: folded {len(_id_map)} Identity nodes, merged {len(_remap)} constant initializers.", flush=True)
    except Exception:
        pass
    fp32_mb = fp32_path.stat().st_size / (1024 * 1024)
    print(f"  FP32 ONNX size: {fp32_mb:.2f} MB", flush=True)

    try:
        import onnxruntime as ort
        from onnxruntime.quantization import QuantType, quantize_dynamic
    except ImportError:
        print("onnxruntime not installed; skipping INT8 quantization & runtime benchmark.")
        return

    print(
        f"Quantizing dynamic INT8 -> {int8_path} (per_channel={args.per_channel}, "
        f"smoothquant={args.smoothquant}, auto_fp32_topk={args.auto_fp32_topk}, "
        f"fp32_heads={args.fp32_heads}, fp32_layers={args.fp32_layers}, fp32_ffn_out={args.fp32_ffn_out}) ...",
        flush=True,
    )
    nodes_to_exclude = []
    if args.fp32_heads or args.fp32_layers or args.fp32_ffn_out or auto_fp32_names:
        import onnx
        _m = onnx.load(str(fp32_path), load_external_data=False)
        layer_tags = [f"/layer.{li}/" for li in (args.fp32_layers or [])]
        auto_patterns = ["/" + re.sub(r"\.(?!\d+(?:\.|$))", "/", n) + "/" for n in auto_fp32_names]
        for n in _m.graph.node:
            if n.op_type not in ("MatMul", "Gemm"):
                continue
            if args.fp32_heads and "/bert/" not in n.name:
                nodes_to_exclude.append(n.name)
            elif layer_tags and any(tag in n.name for tag in layer_tags):
                nodes_to_exclude.append(n.name)
            elif args.fp32_ffn_out and "/output/dense/" in n.name and "/attention/" not in n.name:
                nodes_to_exclude.append(n.name)
            elif auto_patterns and any(pat in n.name for pat in auto_patterns):
                nodes_to_exclude.append(n.name)
        print(
            f"  Excluded {len(nodes_to_exclude)} MatMul/Gemm node(s) from INT8 quantization"
            + (f": {nodes_to_exclude[:6]}" if nodes_to_exclude else " [WARN: 0 matched!]"),
            flush=True,
        )
        sq_meta["excluded_nodes"] = list(nodes_to_exclude)
    # Exclude Conv (tiny phonetic CNN) to avoid ConvInteger issues on ARM/edge EPs while quantizing MatMul/Gemm/Gather
    try:
        quantize_dynamic(
            model_input=str(fp32_path),
            model_output=str(int8_path),
            weight_type=QuantType.QUInt8,
            per_channel=bool(args.per_channel),
            op_types_to_quantize=["MatMul", "Gemm", "Gather"],
            nodes_to_exclude=nodes_to_exclude or None,
        )
        _test_so = ort.SessionOptions()
        _test_so.intra_op_num_threads = 1
        ort.InferenceSession(str(int8_path), sess_options=_test_so, providers=["CPUExecutionProvider"])
    except Exception as exc:
        print(f"  [fallback] Gather+MatMul quantization failed ({exc}); retrying MatMul+Gemm only...", flush=True)
        quantize_dynamic(
            model_input=str(fp32_path),
            model_output=str(int8_path),
            weight_type=QuantType.QUInt8,
            per_channel=bool(args.per_channel),
            op_types_to_quantize=["MatMul", "Gemm"],
            nodes_to_exclude=nodes_to_exclude or None,
        )
    int8_mb = int8_path.stat().st_size / (1024 * 1024)
    print(f"  INT8 ONNX size: {int8_mb:.2f} MB ({fp32_mb / max(int8_mb, 1e-6):.2f}x smaller)", flush=True)

    report = {
        "model": args.model,
        "fp32_mb": round(fp32_mb, 2),
        "int8_mb": round(int8_mb, 2),
        "smoothquant": sq_meta,
        "benchmarks": {},
    }

    for tag, onnx_file in [("fp32", fp32_path), ("int8", int8_path)]:
        for n_threads in (1, 4):
            so = ort.SessionOptions()
            so.intra_op_num_threads = n_threads
            so.inter_op_num_threads = 1
            sess = ort.InferenceSession(str(onnx_file), sess_options=so, providers=["CPUExecutionProvider"])
            b_res = {}
            for cname, dom, ctx, rep in bench_inputs:
                pk = pack_batch_inputs(
                    pred.tok, [rep], [ctx], [()],
                    max_len=int(pred.meta.get("max_length", 224)),
                    is_event=[dom == "event"],
                    cldr_emoji=pred.cldr_emoji,
                )
                ti, tt, tm, thc = collate_packed(pk, torch.device("cpu"))
                with torch.inference_mode():
                    pt_out = [x.numpy() for x in pred.net(ti, tt, tm, thc, return_aux=False)]
                feed = {
                    "input_ids": ti.numpy(),
                    "token_type_ids": tt.numpy(),
                    "attention_mask": tm.numpy(),
                    "has_ctx": thc.numpy(),
                }
                # Warmup
                for _ in range(5):
                    ort_out = sess.run(None, feed)
                times_ms = []
                for _ in range(args.bench_iters):
                    t0 = time.perf_counter()
                    ort_out = sess.run(None, feed)
                    times_ms.append((time.perf_counter() - t0) * 1000.0)
                max_logit_diff = float(max(np.abs(a - b).max() for a, b in zip(pt_out, ort_out)))
                b_res[cname] = {
                    "tokens": int(ti.shape[1]),
                    "p50_ms": round(float(np.median(times_ms)), 2),
                    "p95_ms": round(float(np.percentile(times_ms, 95)), 2),
                    "max_logit_diff": round(max_logit_diff, 4),
                }
            report["benchmarks"][f"{tag}_{n_threads}t"] = b_res
            print(
                f"  [{tag} {n_threads}T] "
                + " | ".join(f"{k}({v['tokens']}tok): p50={v['p50_ms']}ms diff={v['max_logit_diff']}" for k, v in b_res.items()),
                flush=True,
            )

    (out_dir / "onnx_benchmark.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved report to {out_dir / 'onnx_benchmark.json'}")
    if args.drop_fp32 and fp32_path.exists():
        fp32_path.unlink(missing_ok=True)
        print(f"Removed intermediate FP32 ONNX (--drop-fp32): {fp32_path}", flush=True)


if __name__ == "__main__":
    main()
