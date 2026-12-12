"""Export any Yanwai (fv=5..11) checkpoint to FP32 & INT8 ONNX and benchmark edge CPU latency.

Useful for Xiaotiancai smartwatch / mobile / ultra-low-cost CPU deployment benchmarks.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from zhtone.gemini_model import GeminiPredictor, collate_packed, pack_batch_inputs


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
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    pred = GeminiPredictor(args.model, device="cpu")
    pred.net.bert.config._attn_implementation = "eager"
    pred.net.eval()
    wrapper = _OnnxWrapper(pred.net).eval()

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
        f"fp32_heads={args.fp32_heads}, fp32_layers={args.fp32_layers}, fp32_ffn_out={args.fp32_ffn_out}) ...",
        flush=True,
    )
    nodes_to_exclude = []
    if args.fp32_heads or args.fp32_layers or args.fp32_ffn_out:
        import onnx
        _m = onnx.load(str(fp32_path), load_external_data=False)
        layer_tags = [f"/layer.{li}/" for li in (args.fp32_layers or [])]
        for n in _m.graph.node:
            if n.op_type not in ("MatMul", "Gemm"):
                continue
            if args.fp32_heads and "/bert/" not in n.name:
                nodes_to_exclude.append(n.name)
            elif layer_tags and any(tag in n.name for tag in layer_tags):
                nodes_to_exclude.append(n.name)
            elif args.fp32_ffn_out and "/output/dense/" in n.name and "/attention/" not in n.name:
                nodes_to_exclude.append(n.name)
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

    # Accuracy & latency benchmark on short/medium/long Chinese inputs
    bench_inputs = [
        ("short_4ch", "standalone", "", "我操你妈"),
        ("medium_18ch", "dialogue", "大家下午去操场踢足球能算我一个吗？", "哟，就你平时跑半圈就喘成那样还是别去了哈。"),
        ("event_40ch", "event", "你第一次独立主持项目复盘，刚讲完，资深同事当着全组说", "你可真是个人才，这种方案也就你想得出来。"),
    ]
    report = {"model": args.model, "fp32_mb": round(fp32_mb, 2), "int8_mb": round(int8_mb, 2), "benchmarks": {}}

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
                    pt_out = [x.numpy() for x in wrapper(ti, tt, tm, thc)]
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


if __name__ == "__main__":
    main()
