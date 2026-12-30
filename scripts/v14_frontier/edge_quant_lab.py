#!/usr/bin/env python3
"""Yanwai v14 / Santa Edge Quantization Frontier Lab (CPU-only, <= 3 GB RAM).

Exports Yanwai checkpoints (fv=12..14) to FP32 ONNX and systematically benchmarks:
  - SmoothQuant per-channel Dynamic INT8 (current production baseline)
  - Mixed INT4-Linear (MatMulNBits RTN / HQQ, block=32/64, sym/asym) + INT8-Emb
  - Full INT4 (MatMulNBits + GatherBlockQuantized on word_embeddings, block=32/64, sym/asym)
  - Hybrid INT4-Encoder + INT8-Heads + INT4-Emb
  - Accuracy-level comparison: A32W4 (accuracy_level=1) vs A8W4 (accuracy_level=4)
  - SmoothQuant pre-scaling + INT4 A8W4

For every variant, measures:
  - Raw ONNX size (bytes & MiB) and gzip-9 compressed size (MiB)
  - Initializer dtype / op-type breakdown
  - Native ONNX Runtime CPU 1T & 4T p50/p95 latency (ms) and exact max_logit_diff vs PyTorch FP32
  - Live browser-exact `onnxruntime-web 1.20.1` WASM compatibility, parity, and latency (via Node.js
    loading the exact `bilibili_toy/assets/ort/{ort.local.js, ort-wasm.p0.txt}` binary!)
"""

from __future__ import annotations

import argparse
import copy
import gc
import gzip
import hashlib
import inspect
import json
import logging
import os
import resource
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.quantization.matmul_nbits_quantizer import (
    DefaultWeightOnlyQuantConfig,
    HQQWeightOnlyQuantConfig,
    MatMulNBitsQuantizer,
    QuantFormat,
)
import torch
from torch import nn

logging.getLogger().setLevel(logging.WARNING)
logging.getLogger("onnxruntime.quantization").setLevel(logging.ERROR)
logging.getLogger("onnxruntime.quantization.matmul_nbits_quantizer").setLevel(logging.ERROR)

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.export_onnx_int8 import (
    _OnnxWrapper,
    _build_clean_cal_batches,
    _calibrate_and_apply_smoothquant,
)
from zhtone.chat_window import V16_CHAT_TOKENS, format_chat_window
from zhtone.gemini_model import GeminiPredictor, collate_packed, pack_batch_inputs

DTYPE_NAMES = {v: k for k, v in TensorProto.DataType.items()}
_V16_CHAT_TOKEN_SET = frozenset(V16_CHAT_TOKENS)

BENCH_INPUTS: Tuple[Tuple[str, str, str, str], ...] = (
    ("short_4ch", "standalone", "", "我操你妈"),
    ("medium_18ch", "dialogue", "大家下午去操场踢足球能算我一个吗？", "哟，就你平时跑半圈就喘成那样还是别去了哈。"),
    ("event_40ch", "event", "你第一次独立主持项目复盘，刚讲完，资深同事当着全组说", "你可真是个人才，这种方案也就你想得出来。"),
)

BENCH_CHAT_TURNS: Tuple[Tuple[str, str], ...] = (
    ("小明", "今天体育课选拔谁跟我一组呀？"),
    ("小红", "别带@小明 玩了，他上次跑接力差点把全班拖成倒数第一哈哈"),
    ("小刚", "我也觉得，咱们四个快的直接报满吧，反正他自己也能玩"),
    ("小明", "我其实最近每天晚上都有练跑步的"),
    ("小红", "哇@小明 好努力呀，那你加油哦，我们先去填表啦🙂"),
)

NODE_WASM_RUNNER = r"""
const fs = require('fs');
const zlib = require('zlib');
const path = require('path');

const [ortDir, modelPath, feedJsonPath] = process.argv.slice(2);
const ortCode = fs.readFileSync(path.join(ortDir, 'ort.local.js'), 'utf8');
const wasmB64 = fs.readFileSync(path.join(ortDir, 'ort-wasm.p0.txt'), 'utf8').trim();
const wasmBytes = zlib.gunzipSync(Buffer.from(wasmB64, 'base64'));
const feedSpec = JSON.parse(fs.readFileSync(feedJsonPath, 'utf8'));

globalThis.self = globalThis;
globalThis.location = { href: 'file://' + path.join(ortDir, 'ort.local.js') };
const ort = new Function(ortCode + '; return ort;')();

(async () => {
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.proxy = false;
  ort.env.wasm.wasmBinary = wasmBytes;
  ort.env.wasm.wasmPaths = { mjs: 'file://' + path.join(ortDir, 'ort.local.js') };

  const buf = new Uint8Array(fs.readFileSync(modelPath));
  const tLoad0 = performance.now();
  const sess = await ort.InferenceSession.create(buf, {
    executionProviders: ['wasm'],
    graphOptimizationLevel: 'all',
  });
  const loadMs = performance.now() - tLoad0;

  const mkI64 = (arr) => new ort.Tensor('int64', BigInt64Array.from(arr.map(x => BigInt(x))), [1, arr.length]);
  const feeds = {
    input_ids: mkI64(feedSpec.input_ids),
    token_type_ids: mkI64(feedSpec.token_type_ids),
    attention_mask: mkI64(feedSpec.attention_mask),
    has_ctx: new ort.Tensor('float32', Float32Array.from([feedSpec.has_ctx]), [1, 1]),
  };

  // Warmup 2 runs
  let lastOut = null;
  for (let i = 0; i < 2; i++) {
    lastOut = await sess.run(feeds);
  }
  const nIters = feedSpec.iters || 8;
  const times = [];
  for (let i = 0; i < nIters; i++) {
    const t0 = performance.now();
    lastOut = await sess.run(feeds);
    times.push(performance.now() - t0);
  }
  times.sort((a, b) => a - b);
  const p50 = times[Math.floor(times.length / 2)];
  const outs = ['emotion_logits', 'sarcasm_logits', 'hostility_logits', 'surface_hostile_logits'].map(
    k => Array.from(lastOut[k].data)
  );
  const finite = outs.every(a => a.length > 0 && a.every(Number.isFinite));
  process.stdout.write(JSON.stringify({
    ok: true,
    load_ms: Number(loadMs.toFixed(2)),
    p50_ms: Number(p50.toFixed(2)),
    finite,
    outputs: outs,
  }));
})().catch(err => {
  process.stdout.write(JSON.stringify({ ok: false, error: String(err && err.message || err) }));
  process.exit(0);
});
"""


def _rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)


def _gzip_size_bytes(path: Path) -> int:
    data = path.read_bytes()
    return len(gzip.compress(data, compresslevel=6))


def deduplicate_constant_initializers(model: onnx.ModelProto, min_elems: int = 64) -> Tuple[onnx.ModelProto, int, int]:
    """Fold Identity weight-wrappers (emitted by torch.onnx.export for shared/looped layers!) and
    merge byte-identical float/fp16 initializers (>= min_elems) by (dtype, dims, sha256) so both
    INT8 dynamic quantization and INT4 MatMulNBitsQuantizer quantize and share weights cleanly."""
    m = copy.deepcopy(model)
    graph_outputs = {o.name for o in m.graph.output}

    # 1. Eliminate Identity nodes (resolving transitive chains) so shared weights point directly to initializers!
    id_map: Dict[str, str] = {}
    kept_nodes = []
    for n in m.graph.node:
        if n.op_type == "Identity" and len(n.input) == 1 and len(n.output) == 1 and n.output[0] not in graph_outputs:
            src = n.input[0]
            while src in id_map:
                src = id_map[src]
            id_map[n.output[0]] = src
        else:
            kept_nodes.append(n)
    if id_map:
        for n in kept_nodes:
            for i, inp in enumerate(n.input):
                if inp in id_map:
                    n.input[i] = id_map[inp]
        del m.graph.node[:]
        m.graph.node.extend(kept_nodes)

    # 2. Merge byte-identical FLOAT / FLOAT16 initializers >= min_elems
    seen: Dict[Tuple[int, Tuple[int, ...], str], str] = {}
    remap: Dict[str, str] = {}
    kept_inits = []
    for init in m.graph.initializer:
        if init.data_type in (TensorProto.FLOAT, TensorProto.FLOAT16):
            arr = numpy_helper.to_array(init)
            if arr.size >= min_elems:
                key = (int(init.data_type), tuple(int(d) for d in init.dims), hashlib.sha256(arr.tobytes()).hexdigest())
                if key in seen:
                    remap[init.name] = seen[key]
                    continue
                seen[key] = init.name
        kept_inits.append(init)

    if remap:
        for n in m.graph.node:
            for i, inp in enumerate(n.input):
                if inp in remap:
                    n.input[i] = remap[inp]
        del m.graph.initializer[:]
        m.graph.initializer.extend(kept_inits)

    return m, len(id_map), len(remap)


def convert_gemm_to_matmul_add(model: onnx.ModelProto) -> Tuple[onnx.ModelProto, int]:
    """Convert standard Linear `Gemm(alpha=1, beta=1, transA=0, transB=1)` with constant weight B
    into `MatMul(A, B^T) + Add(..., C)` so MatMulNBitsQuantizer can quantize 2D task-head projections.
    Caches `(b_name, trans_b) -> bt_name` so shared 2D Gemm weights stay shared."""
    m = copy.deepcopy(model)
    inits = {init.name: init for init in m.graph.initializer}
    converted_cache: Dict[Tuple[str, int], str] = {}
    new_nodes = []
    converted = 0

    for node in m.graph.node:
        if node.op_type != "Gemm":
            new_nodes.append(node)
            continue
        attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        alpha = float(attrs.get("alpha", 1.0))
        beta = float(attrs.get("beta", 1.0))
        trans_a = int(attrs.get("transA", 0))
        trans_b = int(attrs.get("transB", 0))
        if abs(alpha - 1.0) > 1e-6 or abs(beta - 1.0) > 1e-6 or trans_a != 0 or len(node.input) < 2:
            new_nodes.append(node)
            continue
        b_name = node.input[1]
        if b_name not in inits:
            new_nodes.append(node)
            continue

        cache_key = (b_name, trans_b)
        if cache_key in converted_cache:
            bt_name = converted_cache[cache_key]
        else:
            b_arr = numpy_helper.to_array(inits[b_name])
            if b_arr.ndim != 2:
                new_nodes.append(node)
                continue
            b_t = np.ascontiguousarray(b_arr.T if trans_b == 1 else b_arr)
            bt_name = f"{b_name}_as_matmul_T_{converted}"
            m.graph.initializer.append(numpy_helper.from_array(b_t, name=bt_name))
            converted_cache[cache_key] = bt_name

        mm_out = f"{node.output[0]}_mm_{converted}" if len(node.input) >= 3 and node.input[2] else node.output[0]
        mm_node = helper.make_node(
            "MatMul",
            inputs=[node.input[0], bt_name],
            outputs=[mm_out],
            name=f"{node.name}_as_MatMul",
        )
        new_nodes.append(mm_node)
        if len(node.input) >= 3 and node.input[2]:
            add_node = helper.make_node(
                "Add",
                inputs=[mm_out, node.input[2]],
                outputs=[node.output[0]],
                name=f"{node.name}_as_Add",
            )
            new_nodes.append(add_node)
        converted += 1

    del m.graph.node[:]
    m.graph.node.extend(new_nodes)

    # Prune unreferenced original Gemm weight initializers so they don't bloat the file!
    used_inputs = set()
    for n in m.graph.node:
        used_inputs.update(n.input)
    kept_inits = [init for init in m.graph.initializer if init.name in used_inputs]
    del m.graph.initializer[:]
    m.graph.initializer.extend(kept_inits)
    return m, converted


_REDUCE_OPS_AXES_INPUT_18 = {
    "ReduceMax",
    "ReduceMin",
    "ReduceMean",
    "ReduceProd",
    "ReduceL1",
    "ReduceL2",
    "ReduceLogSum",
    "ReduceLogSumExp",
    "ReduceSumSquare",
}


def upgrade_reduce_ops_for_opset21(model: onnx.ModelProto) -> onnx.ModelProto:
    """Fix opset-17 Reduce* nodes whose `axes` attribute became a 2nd input tensor in opset >= 18,
    and set opset=21 + ir_version=10 cleanly so GatherBlockQuantized (INT4) produces valid ONNX."""
    m = copy.deepcopy(model)
    idx = 0
    for node in m.graph.node:
        if node.op_type not in _REDUCE_OPS_AXES_INPUT_18:
            continue
        axes_attr = None
        keep_attrs = []
        for a in node.attribute:
            if a.name == "axes":
                axes_attr = list(helper.get_attribute_value(a))
            else:
                keep_attrs.append(a)
        if axes_attr is not None:
            del node.attribute[:]
            node.attribute.extend(keep_attrs)
            axes_name = f"__opset21_reduce_axes_{idx}"
            idx += 1
            m.graph.initializer.append(
                numpy_helper.from_array(np.asarray(axes_attr, dtype=np.int64), name=axes_name)
            )
            if len(node.input) == 1:
                node.input.append(axes_name)
    for op in m.opset_import:
        if op.domain in ("", "ai.onnx") and op.version < 21:
            op.version = 21
    if m.ir_version < 10:
        m.ir_version = 10
    return m


def _find_gather_and_matmul_nodes(model: onnx.ModelProto, min_emb_numel: int = 100_000) -> Dict[str, List[str]]:
    """Categorize Gather and MatMul nodes in an ONNX graph for precise mixed-precision targeting."""
    inits = {init.name: init for init in model.graph.initializer}
    word_emb_gathers: List[str] = []
    other_gathers: List[str] = []
    bert_matmuls: List[str] = []
    head_matmuls: List[str] = []

    for n in model.graph.node:
        if n.op_type == "Gather":
            w_name = n.input[0] if n.input else ""
            if w_name in inits:
                init = inits[w_name]
                numel = int(np.prod(list(init.dims))) if init.dims else 0
                is_float = init.data_type in (TensorProto.FLOAT, TensorProto.FLOAT16)
                if is_float and ("word_embeddings" in w_name or numel >= min_emb_numel):
                    word_emb_gathers.append(n.name)
                else:
                    other_gathers.append(n.name)
            else:
                other_gathers.append(n.name)
        elif n.op_type == "MatMul":
            # Only constant-weight MatMuls (skip dynamic Q@K^T / A@V attention matmuls)
            if len(n.input) >= 2 and n.input[1] in inits:
                if "/bert/" in n.name:
                    bert_matmuls.append(n.name)
                else:
                    head_matmuls.append(n.name)
    return {
        "word_emb_gathers": word_emb_gathers,
        "other_gathers": other_gathers,
        "bert_matmuls": bert_matmuls,
        "head_matmuls": head_matmuls,
    }


def _inspect_onnx_stats(path: Path) -> Dict[str, Any]:
    m = onnx.load(str(path))
    op_counts = Counter(n.op_type for n in m.graph.node)
    dt_bytes: Dict[str, int] = defaultdict(int)
    for init in m.graph.initializer:
        b = len(init.raw_data) if init.raw_data else init.ByteSize()
        dt = DTYPE_NAMES.get(init.data_type, str(init.data_type))
        dt_bytes[dt] += b
    raw_b = path.stat().st_size
    gz_b = _gzip_size_bytes(path)
    mm_nbits = [n for n in m.graph.node if n.op_type == "MatMulNBits"]
    mm_int = [n for n in m.graph.node if n.op_type == "MatMulInteger"]
    extra_share: Dict[str, Any] = {}
    if mm_nbits:
        extra_share["unique_q4_weights"] = len({n.input[1] for n in mm_nbits if len(n.input) > 1})
        extra_share["total_matmul_nbits"] = len(mm_nbits)
    if mm_int:
        extra_share["unique_int8_weights"] = len({n.input[1] for n in mm_int if len(n.input) > 1})
        extra_share["total_matmul_integer"] = len(mm_int)
    return {
        "bytes": raw_b,
        "mib": round(raw_b / (1024 * 1024), 3),
        "gzip_mib": round(gz_b / (1024 * 1024), 3),
        "opsets": [(o.domain, int(o.version)) for o in m.opset_import],
        "quant_ops": {
            k: op_counts[k]
            for k in (
                "MatMulNBits",
                "GatherBlockQuantized",
                "MatMulInteger",
                "DynamicQuantizeLinear",
                "DequantizeLinear",
                "QLinearMatMul",
                "MatMul",
                "Gemm",
                "Gather",
            )
            if op_counts[k] > 0
        },
        **extra_share,
        "dtype_mib": {k: round(v / (1024 * 1024), 3) for k, v in sorted(dt_bytes.items(), key=lambda x: -x[1])},
    }


def _bench_native_ort(
    onnx_path: Path,
    bench_feeds: List[Tuple[str, Dict[str, np.ndarray], List[np.ndarray]]],
    iters: int = 30,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for n_threads in (1, 4):
        so = ort.SessionOptions()
        so.intra_op_num_threads = n_threads
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
        t_res: Dict[str, Any] = {}
        for cname, feed, pt_ref in bench_feeds:
            for _ in range(4):
                ort_out = sess.run(None, feed)
            times = []
            for _ in range(iters):
                t0 = time.perf_counter()
                ort_out = sess.run(None, feed)
                times.append((time.perf_counter() - t0) * 1000.0)
            max_diff = float(max(np.abs(a - b).max() for a, b in zip(pt_ref, ort_out)))
            t_res[cname] = {
                "tokens": int(feed["input_ids"].shape[1]),
                "p50_ms": round(float(np.median(times)), 2),
                "p95_ms": round(float(np.percentile(times, 95)), 2),
                "max_logit_diff": round(max_diff, 4),
            }
        out[f"cpu_{n_threads}t"] = t_res
    return out


def _bench_wasm_1201(
    onnx_path: Path,
    medium_feed: Dict[str, np.ndarray],
    pt_ref: List[np.ndarray],
    ort_dir: Path,
    iters: int = 6,
) -> Dict[str, Any]:
    """Run exact `bilibili_toy/assets/ort` (onnxruntime-web 1.20.1 WASM) in Node.js!"""
    if not (ort_dir / "ort.local.js").exists() or not (ort_dir / "ort-wasm.p0.txt").exists():
        return {"ok": False, "error": "ort_dir missing"}
    with tempfile.TemporaryDirectory() as td:
        feed_file = Path(td) / "feed.json"
        runner_file = Path(td) / "run_wasm.js"
        spec = {
            "input_ids": medium_feed["input_ids"][0].tolist(),
            "token_type_ids": medium_feed["token_type_ids"][0].tolist(),
            "attention_mask": medium_feed["attention_mask"][0].tolist(),
            "has_ctx": float(medium_feed["has_ctx"][0, 0]),
            "iters": iters,
        }
        feed_file.write_text(json.dumps(spec), encoding="utf-8")
        runner_file.write_text(NODE_WASM_RUNNER, encoding="utf-8")
        try:
            proc = subprocess.run(
                ["node", str(runner_file), str(ort_dir), str(onnx_path), str(feed_file)],
                capture_output=True,
                text=True,
                timeout=90,
            )
            raw = proc.stdout.strip()
            if not raw:
                return {"ok": False, "error": (proc.stderr or "empty stdout")[:240]}
            res = json.loads(raw)
            if not res.get("ok"):
                return res
            outs = [np.asarray(x, dtype=np.float32).reshape(r.shape) for x, r in zip(res["outputs"], pt_ref)]
            max_diff = float(max(np.abs(a - b).max() for a, b in zip(pt_ref, outs)))
            return {
                "ok": True,
                "ort_web_version": "1.20.1-wasm-st",
                "load_ms": res["load_ms"],
                "medium_p50_ms": res["p50_ms"],
                "finite": res["finite"],
                "max_logit_diff": round(max_diff, 4),
            }
        except Exception as exc:
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def _build_pruned_vocab_keep_ids(tok, orig_v: int, keep_k: int) -> Tuple[List[int], List[str], Dict[str, Any]]:
    """Deterministically prune Chinese BERT vocab (`21,139 -> keep_k`) with 0.000% Chinese OOV increase.

    Uses the full `orig_v` tokenizer vocabulary (including added special tokens 21128..21138!):
    - Keeps indices 0..105 in-place (`[PAD]=0, [UNK]=100, [CLS]=101, [SEP]=102, [MASK]=103`).
    - Keeps ALL 11 Yanwai special tokens (`[EMO_*]`, `[MODE_EVENT]`, originally 21128..21138) INSIDE
      the pruned `vocab.txt` so PureChineseWordPieceTokenizer resolves them to valid `< keep_k` IDs!
    - Keeps ALL 7,321 single-char CJK Hanzi (`0x4E00..0x9FFF`).
    - Drops ALL 7,321 mathematically unreachable `##<Hanzi>` tokens and `[unused*]`.
    - Fills remaining slots with single ASCII/punct/digit tokens, `##<ascii>` subwords, and
      lowest-index WordPiece tokens up to `keep_k`.
    """
    tokens = [tok.convert_ids_to_tokens(i) or f"[unused_pad_{i}]" for i in range(orig_v)]
    if keep_k <= 0 or keep_k >= orig_v:
        return list(range(orig_v)), tokens, {"orig_v": orig_v, "kept_v": orig_v, "dropped_sub_cjk": 0}

    def _is_cjk_char(ch: str) -> bool:
        cp = ord(ch)
        return 0x4E00 <= cp <= 0x9FFF

    def _is_unreachable_sub_cjk(tok: str) -> bool:
        return tok.startswith("##") and len(tok) == 3 and _is_cjk_char(tok[2])

    # Tier 0: preserve 0..105 in exact original slots so PAD/UNK/CLS/SEP/MASK IDs never change
    keep: List[int] = list(range(min(106, orig_v)))
    seen = set(keep)

    def _add(i: int):
        if i not in seen and len(keep) < keep_k:
            seen.add(i)
            keep.append(i)

    # Tier 1: Yanwai special tokens ([EMO_*], [MODE_EVENT], and all 7 V16_CHAT_TOKENS!)
    for i, t in enumerate(tokens):
        if t.startswith("[EMO_") or t == "[MODE_EVENT]" or t in _V16_CHAT_TOKEN_SET:
            _add(i)

    # Tier 2: ALL single-char CJK Hanzi (7,321)
    for i, t in enumerate(tokens):
        if len(t) == 1 and _is_cjk_char(t):
            _add(i)

    # Tier 3: single-char ASCII, digits, punctuation, and ##<single_ascii> (needed for `nmsl` etc.)
    for i, t in enumerate(tokens):
        if len(t) == 1 and (t.isascii() or not t.startswith("[")):
            _add(i)
    for i, t in enumerate(tokens):
        if t.startswith("##") and len(t) == 3 and t[2].isascii():
            _add(i)

    # Tier 4: remaining non-unused, non-unreachable-##CJK tokens in BERT vocab frequency order
    for i, t in enumerate(tokens):
        if len(keep) >= keep_k:
            break
        if t.startswith("[unused") or _is_unreachable_sub_cjk(t):
            continue
        _add(i)

    # Tier 5: fallback if keep_k > non-sub-cjk count
    for i in range(orig_v):
        if len(keep) >= keep_k:
            break
        _add(i)

    n_sub_cjk_dropped = sum(1 for i, t in enumerate(tokens) if i not in seen and _is_unreachable_sub_cjk(t))
    pruned_tokens = [tokens[i] for i in keep]
    pinned_special_tokens: Dict[str, int] = {
        t: idx
        for idx, t in enumerate(pruned_tokens)
        if t.startswith("[EMO_") or t == "[MODE_EVENT]" or t in _V16_CHAT_TOKEN_SET
    }
    # Assert every Yanwai special token present in original vocab survived pruning inside < keep_k!
    for t in tokens:
        if t.startswith("[EMO_") or t == "[MODE_EVENT]" or t in _V16_CHAT_TOKEN_SET:
            assert t in pinned_special_tokens and 0 <= pinned_special_tokens[t] < len(pruned_tokens), (
                f"Special token {t!r} lost during vocab pruning ({orig_v} -> {len(pruned_tokens)})!"
            )
    return keep, pruned_tokens, {
        "orig_v": orig_v,
        "kept_v": len(keep),
        "dropped_sub_cjk": n_sub_cjk_dropped,
        "saved_pct": round(100.0 * (1.0 - len(keep) / max(1, orig_v)), 2),
        "pinned_special_tokens": pinned_special_tokens,
    }


def _apply_vocab_pruning_inplace(net: nn.Module, keep_ids: Sequence[int]) -> int:
    """Slice word_embeddings and all 1D vocab-aligned lookup buffers in-place."""
    idx_t = torch.as_tensor(list(keep_ids), dtype=torch.long)
    orig_v = int(net.bert.embeddings.word_embeddings.weight.shape[0])
    new_v = len(keep_ids)
    with torch.no_grad():
        old_emb = net.bert.embeddings.word_embeddings
        new_emb = nn.Embedding(new_v, old_emb.embedding_dim, padding_idx=old_emb.padding_idx)
        new_emb.weight.copy_(old_emb.weight.index_select(0, idx_t.to(old_emb.weight.device)))
        net.bert.embeddings.word_embeddings = new_emb
        net.bert.config.vocab_size = new_v

        n_bufs = 0
        for bname, buf in list(net.named_buffers()):
            if buf.ndim == 1 and int(buf.shape[0]) == orig_v:
                parts = bname.split(".")
                parent = net
                for p in parts[:-1]:
                    parent = getattr(parent, p)
                setattr(parent, parts[-1], buf.index_select(0, idx_t.to(buf.device)).contiguous())
                n_bufs += 1
    return n_bufs


def export_fp32_pair(
    model_dir: Path,
    work_dir: Path,
    *,
    prune_vocab: int = 0,
) -> Tuple[Path, Path, Path, Path, List[Tuple[str, Dict[str, np.ndarray], List[np.ndarray]]]]:
    """Export raw FP32, Gemm->MatMul FP32, and SmoothQuant Gemm->MatMul FP32 ONNX graphs."""
    work_dir.mkdir(parents=True, exist_ok=True)
    pred = GeminiPredictor(str(model_dir), device="cpu")
    pred.net.bert.config._attn_implementation = "eager"
    pred.net.eval()

    # Capture unpruned PyTorch FP32 reference logits BEFORE any vocab pruning for exact identity check!
    fv = int(pred.meta.get("feature_version", 1))
    bench_cases: List[Tuple[str, str, str, str]] = list(BENCH_INPUTS)
    if fv >= 16:
        cw = format_chat_window(BENCH_CHAT_TURNS, max_turns=6)
        bench_cases.append(("chat_5turn", "chat", cw["context"], cw["reply"]))

    bench_feeds_orig: List[Tuple[str, Dict[str, np.ndarray], List[np.ndarray]]] = []
    pack_sig = inspect.signature(pack_batch_inputs).parameters
    for cname, dom, ctx, rep in bench_cases:
        pk_kwargs: Dict[str, Any] = dict(
            max_len=int(pred.meta.get("max_length", 224)),
            is_event=[dom == "event"],
            cldr_emoji=pred.cldr_emoji,
        )
        if "is_chat" in pack_sig:
            pk_kwargs["is_chat"] = [dom == "chat"]
        pk = pack_batch_inputs(pred.tok, [rep], [ctx], [()], **pk_kwargs)
        ti, tt, tm, thc = collate_packed(pk, torch.device("cpu"))
        with torch.inference_mode():
            pt_out = [x.numpy() for x in pred.net(ti, tt, tm, thc, return_aux=False)]
        feed = {
            "input_ids": ti.numpy(),
            "token_type_ids": tt.numpy(),
            "attention_mask": tm.numpy(),
            "has_ctx": thc.numpy(),
        }
        bench_feeds_orig.append((cname, feed, pt_out))

    old_to_new: Optional[Dict[int, int]] = None
    if prune_vocab > 0:
        orig_v = int(pred.net.bert.embeddings.word_embeddings.weight.shape[0])
        keep_ids, pruned_tokens, p_stats = _build_pruned_vocab_keep_ids(pred.tok, orig_v, prune_vocab)
        old_to_new = {old_i: new_i for new_i, old_i in enumerate(keep_ids)}
        n_bufs = _apply_vocab_pruning_inplace(pred.net, keep_ids)
        pruned_vocab_path = work_dir / f"vocab.pruned_{p_stats['kept_v']}.txt"
        pruned_vocab_path.write_text("\n".join(pruned_tokens) + "\n", encoding="utf-8")
        (work_dir / "vocab.txt").write_text("\n".join(pruned_tokens) + "\n", encoding="utf-8")
        (work_dir / "vocab_prune_stats.json").write_text(
            json.dumps(
                {
                    **p_stats,
                    "buffers_remapped": n_bufs,
                    "vocab_file": pruned_vocab_path.name,
                    "old_to_new": {str(k): v for k, v in old_to_new.items()},
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        v16_pinned = {k: v for k, v in p_stats.get("pinned_special_tokens", {}).items() if k in _V16_CHAT_TOKEN_SET}
        print(
            f"[prune-vocab] {p_stats['orig_v']} -> {p_stats['kept_v']} (-{p_stats['saved_pct']}%, "
            f"dropped {p_stats['dropped_sub_cjk']} unreachable ##CJK, remapped {n_bufs} buffers, "
            f"pinned={len(p_stats.get('pinned_special_tokens', {}))}"
            f"{f', v16={v16_pinned}' if v16_pinned else ''}) -> {pruned_vocab_path}",
            flush=True,
        )

    def _remap_ids_tensor(t: torch.Tensor) -> torch.Tensor:
        if old_to_new is None:
            return t
        unk = int(old_to_new.get(100, 100))
        arr = t.numpy()
        mapped = np.vectorize(lambda x: old_to_new.get(int(x), unk), otypes=[np.int64])(arr)
        return torch.from_numpy(mapped)

    bench_feeds: List[Tuple[str, Dict[str, np.ndarray], List[np.ndarray]]] = []
    max_prune_err = 0.0
    for cname, feed_orig, pt_ref_orig in bench_feeds_orig:
        if old_to_new is None:
            bench_feeds.append((cname, feed_orig, pt_ref_orig))
        else:
            mapped_ids = _remap_ids_tensor(torch.from_numpy(feed_orig["input_ids"]))
            feed_new = dict(feed_orig)
            feed_new["input_ids"] = mapped_ids.numpy()
            with torch.inference_mode():
                pruned_out = [
                    x.numpy()
                    for x in pred.net(
                        mapped_ids,
                        torch.from_numpy(feed_new["token_type_ids"]),
                        torch.from_numpy(feed_new["attention_mask"]),
                        torch.from_numpy(feed_new["has_ctx"]),
                        return_aux=False,
                    )
                ]
            max_prune_err = max(max_prune_err, float(max(np.abs(a - b).max() for a, b in zip(pt_ref_orig, pruned_out))))
            bench_feeds.append((cname, feed_new, pt_ref_orig))
    if old_to_new is not None:
        print(f"[prune-vocab] Exact FP32 identity check vs unpruned model: max_logit_diff={max_prune_err:.6e}", flush=True)

    if fv >= 16 and len(bench_feeds) >= 4:
        # Trace with the multi-turn [MODE_CHAT]/[SELF]/[U1..U4] feed so all v16 speaker-contrast paths stay live!
        chat_fd = bench_feeds[-1][1]
        dummy = (
            torch.from_numpy(chat_fd["input_ids"]),
            torch.from_numpy(chat_fd["token_type_ids"]),
            torch.from_numpy(chat_fd["attention_mask"]),
            torch.from_numpy(chat_fd["has_ctx"]),
        )
    else:
        sample_pk = pack_batch_inputs(
            pred.tok,
            [BENCH_INPUTS[2][3]],
            [BENCH_INPUTS[2][2]],
            [()],
            max_len=int(pred.meta.get("max_length", 224)),
            is_event=[True],
            cldr_emoji=pred.cldr_emoji,
        )
        dummy_ids, dummy_types, dummy_mask, dummy_hc = collate_packed(sample_pk, torch.device("cpu"))
        dummy = (_remap_ids_tensor(dummy_ids), dummy_types, dummy_mask, dummy_hc)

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
        opset_version=17,
        do_constant_folding=True,
    )
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    tag_sfx = f".v{prune_vocab}" if prune_vocab > 0 else ""
    fp32_raw = work_dir / f"model{tag_sfx}.fp32.onnx"
    fp32_mm = work_dir / f"model{tag_sfx}.fp32_mm.onnx"
    fp32_sq_raw = work_dir / f"model{tag_sfx}.sq.fp32.onnx"
    fp32_sq_mm = work_dir / f"model{tag_sfx}.sq.fp32_mm.onnx"

    if not fp32_raw.exists():
        print(f"[export] Exporting raw FP32 -> {fp32_raw}", flush=True)
        torch.onnx.export(_OnnxWrapper(pred.net).eval(), dummy, str(fp32_raw), **export_kwargs)
        m_raw, n_id0, n_dup0 = deduplicate_constant_initializers(onnx.load(str(fp32_raw)))
        onnx.save(m_raw, str(fp32_raw))
        if n_id0 or n_dup0:
            print(f"[export] Deduped fp32_raw: folded {n_id0} Identity, merged {n_dup0} constant inits", flush=True)
    if not fp32_mm.exists():
        m_mm, n_conv = convert_gemm_to_matmul_add(onnx.load(str(fp32_raw)))
        m_mm, n_id1, n_dup1 = deduplicate_constant_initializers(m_mm)
        onnx.save(m_mm, str(fp32_mm))
        print(f"[export] Converted {n_conv} Gemm -> MatMul+Add (dedup id={n_id1}, inits={n_dup1}) -> {fp32_mm}", flush=True)

    if not fp32_sq_raw.exists() or not fp32_sq_mm.exists():
        cal_batches_raw = _build_clean_cal_batches(pred, n_cal=64, batch_size=32)
        cal_batches = [(_remap_ids_tensor(b[0]), b[1], b[2], b[3]) for b in cal_batches_raw]
        sq_net = copy.deepcopy(pred.net).eval()
        n_sm, kb_sm = _calibrate_and_apply_smoothquant(sq_net, cal_batches)
        print(f"[export] Applied SmoothQuant to {n_sm} BERT layers (+{kb_sm} KB) -> {fp32_sq_raw}", flush=True)
        torch.onnx.export(_OnnxWrapper(sq_net).eval(), dummy, str(fp32_sq_raw), **export_kwargs)
        m_sq_raw, n_id2, n_dup2 = deduplicate_constant_initializers(onnx.load(str(fp32_sq_raw)))
        onnx.save(m_sq_raw, str(fp32_sq_raw))
        if n_id2 or n_dup2:
            print(f"[export] Deduped fp32_sq_raw: folded {n_id2} Identity, merged {n_dup2} constant inits", flush=True)
        m_sq_mm, n_conv2 = convert_gemm_to_matmul_add(m_sq_raw)
        m_sq_mm, n_id3, n_dup3 = deduplicate_constant_initializers(m_sq_mm)
        onnx.save(m_sq_mm, str(fp32_sq_mm))
        print(f"[export] Converted {n_conv2} SmoothQuant Gemm -> MatMul+Add (dedup id={n_id3}, inits={n_dup3}) -> {fp32_sq_mm}", flush=True)
        del sq_net

    del pred
    gc.collect()
    return fp32_raw, fp32_mm, fp32_sq_raw, fp32_sq_mm, bench_feeds


def quantize_variant(
    variant: str,
    fp32_raw: Path,
    fp32_mm: Path,
    fp32_sq_raw: Path,
    fp32_sq_mm: Path,
    out_path: Path,
) -> None:
    """Produce a single quantization variant cleanly."""
    if variant == "fp32":
        if out_path != fp32_raw:
            out_path.write_bytes(fp32_raw.read_bytes())
        return

    def _verify_quantized_graph(path: Path, tag: str) -> None:
        m_q = onnx.load(str(path))
        init_names = [i.name for i in m_q.graph.initializer]
        assert len(init_names) == len(set(init_names)), (
            f"[{tag}] Duplicate ONNX initializer names in {path.name}: {len(init_names)} vs {len(set(init_names))}"
        )
        mm_nbits = [n for n in m_q.graph.node if n.op_type == "MatMulNBits"]
        if mm_nbits:
            uniq_q4 = len({n.input[1] for n in mm_nbits if len(n.input) > 1})
            print(
                f"  [quant-check] {tag}: unique_Q4={uniq_q4} / total_MatMulNBits={len(mm_nbits)} "
                f"(shared_calls={len(mm_nbits) - uniq_q4}, unique_inits={len(init_names)})",
                flush=True,
            )
        mm_int = [n for n in m_q.graph.node if n.op_type == "MatMulInteger"]
        if mm_int:
            uniq_b = len({n.input[1] for n in mm_int if len(n.input) > 1})
            print(
                f"  [quant-check] {tag}: unique_INT8={uniq_b} / total_MatMulInteger={len(mm_int)} "
                f"(shared_calls={len(mm_int) - uniq_b}, unique_inits={len(init_names)})",
                flush=True,
            )

    if variant == "int8_sq":
        quantize_dynamic(
            model_input=str(fp32_sq_raw),
            model_output=str(out_path),
            weight_type=QuantType.QUInt8,
            per_channel=True,
            op_types_to_quantize=["MatMul", "Gemm", "Gather"],
        )
        _verify_quantized_graph(out_path, variant)
        return

    src_mm = fp32_sq_mm if "_sq_" in variant else fp32_mm
    base_m = onnx.load(str(src_mm))
    cats = _find_gather_and_matmul_nodes(base_m)
    other_gathers = cats["other_gathers"]
    head_matmuls = cats["head_matmuls"]

    def _quant_emb_int8_only(in_p: Path, tmp_p: Path):
        quantize_dynamic(
            model_input=str(in_p),
            model_output=str(tmp_p),
            weight_type=QuantType.QUInt8,
            per_channel=True,
            op_types_to_quantize=["Gather"],
            nodes_to_exclude=other_gathers or None,
        )

    def _run_nbits(
        in_p: Path,
        save_p: Path,
        *,
        block_size: int,
        is_symmetric: bool,
        include_gather: bool,
        accuracy_level: Optional[int] = None,
        use_hqq: bool = False,
        nodes_to_exclude: Optional[List[str]] = None,
    ):
        work_in = in_p
        tmp_op21 = None
        if include_gather:
            tmp_op21 = save_p.with_suffix(".op21_in.onnx")
            onnx.save(upgrade_reduce_ops_for_opset21(onnx.load(str(in_p))), str(tmp_op21))
            work_in = tmp_op21
        try:
            if use_hqq:
                # HQQ currently quantizes MatMul; if include_gather is requested, apply GatherBlockQuantized separately!
                cfg = HQQWeightOnlyQuantConfig(
                    block_size=block_size,
                    bits=4,
                    axis=1,
                    quant_format=QuantFormat.QOperator,
                    op_types_to_quantize=("MatMul",),
                )
                q = MatMulNBitsQuantizer(str(work_in), algo_config=cfg, nodes_to_exclude=nodes_to_exclude or None)
                q.process()
                if include_gather:
                    tmp_hqq = save_p.with_suffix(".hqq_tmp.onnx")
                    q.model.save_model_to_file(str(tmp_hqq))
                    g_cfg = DefaultWeightOnlyQuantConfig(
                        block_size=block_size,
                        is_symmetric=is_symmetric,
                        bits=4,
                        quant_format=QuantFormat.QOperator,
                        op_types_to_quantize=("Gather",),
                        quant_axes=(("Gather", 1),),
                    )
                    qg = MatMulNBitsQuantizer(str(tmp_hqq), algo_config=g_cfg, nodes_to_exclude=other_gathers or None)
                    qg.process()
                    qg.model.save_model_to_file(str(save_p))
                    tmp_hqq.unlink(missing_ok=True)
                else:
                    q.model.save_model_to_file(str(save_p))
                return

            ops = ("MatMul", "Gather") if include_gather else ("MatMul",)
            axes = (("MatMul", 0), ("Gather", 1)) if include_gather else (("MatMul", 0),)
            excl = list(nodes_to_exclude or [])
            if include_gather:
                excl.extend(other_gathers)
            cfg = DefaultWeightOnlyQuantConfig(
                block_size=block_size,
                is_symmetric=is_symmetric,
                accuracy_level=accuracy_level,
                bits=4,
                quant_format=QuantFormat.QOperator,
                op_types_to_quantize=ops,
                quant_axes=axes,
            )
            q = MatMulNBitsQuantizer(str(work_in), algo_config=cfg, nodes_to_exclude=excl or None)
            q.process()
            q.model.save_model_to_file(str(save_p))
        finally:
            if tmp_op21 is not None:
                tmp_op21.unlink(missing_ok=True)

    if variant == "int4_rtn_b32_asym_emb8":
        tmp = out_path.with_suffix(".emb8.onnx")
        _quant_emb_int8_only(src_mm, tmp)
        _run_nbits(tmp, out_path, block_size=32, is_symmetric=False, include_gather=False, accuracy_level=1)
        tmp.unlink(missing_ok=True)
    elif variant == "int4_rtn_b32_asym_emb8_a8w4":
        tmp = out_path.with_suffix(".emb8.onnx")
        _quant_emb_int8_only(src_mm, tmp)
        _run_nbits(tmp, out_path, block_size=32, is_symmetric=False, include_gather=False, accuracy_level=4)
        tmp.unlink(missing_ok=True)
    elif variant == "int4_sq_b32_asym_emb8_a8w4":
        tmp = out_path.with_suffix(".emb8.onnx")
        _quant_emb_int8_only(src_mm, tmp)
        _run_nbits(tmp, out_path, block_size=32, is_symmetric=False, include_gather=False, accuracy_level=4)
        tmp.unlink(missing_ok=True)
    elif variant == "int4_rtn_b32_sym_emb8":
        tmp = out_path.with_suffix(".emb8.onnx")
        _quant_emb_int8_only(src_mm, tmp)
        _run_nbits(tmp, out_path, block_size=32, is_symmetric=True, include_gather=False, accuracy_level=1)
        tmp.unlink(missing_ok=True)
    elif variant == "int4_rtn_b64_sym_emb8":
        tmp = out_path.with_suffix(".emb8.onnx")
        _quant_emb_int8_only(src_mm, tmp)
        _run_nbits(tmp, out_path, block_size=64, is_symmetric=True, include_gather=False, accuracy_level=1)
        tmp.unlink(missing_ok=True)
    elif variant == "int4_hqq_b32_emb8":
        tmp = out_path.with_suffix(".emb8.onnx")
        _quant_emb_int8_only(src_mm, tmp)
        _run_nbits(tmp, out_path, block_size=32, is_symmetric=False, include_gather=False, use_hqq=True)
        tmp.unlink(missing_ok=True)
    elif variant == "int4_full_rtn_b32_asym":
        _run_nbits(src_mm, out_path, block_size=32, is_symmetric=False, include_gather=True, accuracy_level=1)
    elif variant == "int4_full_rtn_b32_sym":
        _run_nbits(src_mm, out_path, block_size=32, is_symmetric=True, include_gather=True, accuracy_level=1)
    elif variant == "int4_full_rtn_b64_asym":
        _run_nbits(src_mm, out_path, block_size=64, is_symmetric=False, include_gather=True, accuracy_level=1)
    elif variant == "int4_full_rtn_b64_sym":
        _run_nbits(src_mm, out_path, block_size=64, is_symmetric=True, include_gather=True, accuracy_level=1)
    elif variant == "int4_full_hqq_b32":
        _run_nbits(src_mm, out_path, block_size=32, is_symmetric=False, include_gather=True, use_hqq=True)
    elif variant == "int4_full_sq_b32_a8w4":
        _run_nbits(src_mm, out_path, block_size=32, is_symmetric=False, include_gather=True, accuracy_level=4)
    elif variant == "int4_full_b32_a8w4":
        _run_nbits(src_mm, out_path, block_size=32, is_symmetric=False, include_gather=True, accuracy_level=4)
    elif variant == "int4_full_sq_b64_sym_a8w4":
        _run_nbits(src_mm, out_path, block_size=64, is_symmetric=True, include_gather=True, accuracy_level=4)
    elif variant == "int4_enc_int8_heads_emb4":
        tmp = out_path.with_suffix(".enc4.onnx")
        _run_nbits(
            src_mm,
            tmp,
            block_size=32,
            is_symmetric=False,
            include_gather=True,
            accuracy_level=1,
            nodes_to_exclude=head_matmuls,
        )
        quantize_dynamic(
            model_input=str(tmp),
            model_output=str(out_path),
            weight_type=QuantType.QUInt8,
            per_channel=True,
            op_types_to_quantize=["MatMul", "Gemm"],
        )
        tmp.unlink(missing_ok=True)
    else:
        raise ValueError(f"Unknown variant: {variant}")

    _verify_quantized_graph(out_path, variant)


DEFAULT_VARIANTS = [
    "fp32",
    "int8_sq",
    "int4_rtn_b32_asym_emb8",
    "int4_rtn_b32_asym_emb8_a8w4",
    "int4_sq_b32_asym_emb8_a8w4",
    "int4_rtn_b64_sym_emb8",
    "int4_hqq_b32_emb8",
    "int4_full_rtn_b32_asym",
    "int4_full_rtn_b32_sym",
    "int4_full_rtn_b64_asym",
    "int4_full_rtn_b64_sym",
    "int4_full_hqq_b32",
    "int4_full_b32_a8w4",
    "int4_full_sq_b32_a8w4",
    "int4_full_sq_b64_sym_a8w4",
    "int4_enc_int8_heads_emb4",
]


def main():
    ap = argparse.ArgumentParser(description="Yanwai v14 Edge Quantization Frontier Lab")
    ap.add_argument("--model", required=True, help="Checkpoint dir (e.g. checkpoints_v13_exp/yanwai-v13.3-tiny-h288)")
    ap.add_argument("--out", required=True, help="Output dir under onnx_v14_exp/edge_experiments/<name>")
    ap.add_argument("--variants", nargs="+", default=DEFAULT_VARIANTS)
    ap.add_argument("--bench-iters", type=int, default=25)
    ap.add_argument("--wasm-iters", type=int, default=5)
    ap.add_argument("--skip-wasm", action="store_true")
    ap.add_argument("--prune-vocab", type=int, default=0, help="Optional dead-##CJK vocab pruning target size (e.g. 10000 for edge2x-bge <= 18 MiB!)")
    ap.add_argument("--keep-fp32-aux", action="store_true", help="Keep intermediate fp32_mm / sq.fp32 onnx files")
    args = ap.parse_args()

    model_dir = Path(args.model)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    ort_dir = ROOT / "bilibili_toy/assets/ort"

    t_all = time.perf_counter()
    fp32_raw, fp32_mm, fp32_sq_raw, fp32_sq_mm, bench_feeds = export_fp32_pair(
        model_dir, out_dir, prune_vocab=args.prune_vocab
    )

    results: Dict[str, Any] = {
        "model": str(model_dir),
        "ort_version": ort.__version__,
        "onnx_version": onnx.__version__,
        "prune_vocab": int(args.prune_vocab),
        "variants": {},
    }
    prune_stats_file = out_dir / "vocab_prune_stats.json"
    if prune_stats_file.is_file():
        ps = json.loads(prune_stats_file.read_text(encoding="utf-8"))
        results["pruned_vocab"] = {
            "orig_v": ps.get("orig_v"),
            "kept_v": ps.get("kept_v"),
            "dropped_sub_cjk": ps.get("dropped_sub_cjk"),
            "buffers_remapped": ps.get("buffers_remapped"),
            "pinned_special_tokens": ps.get("pinned_special_tokens", {}),
        }

    for var in args.variants:
        t0 = time.perf_counter()
        v_path = fp32_raw if var == "fp32" else (out_dir / f"model.{var}.onnx")
        print(f"\n=== [{model_dir.name}] Building & benchmarking: {var} ===", flush=True)
        try:
            if var != "fp32":
                quantize_variant(var, fp32_raw, fp32_mm, fp32_sq_raw, fp32_sq_mm, v_path)
            stats = _inspect_onnx_stats(v_path)
            native = _bench_native_ort(v_path, bench_feeds, iters=args.bench_iters)
            wasm = (
                {"ok": False, "skipped": True}
                if args.skip_wasm
                else _bench_wasm_1201(v_path, bench_feeds[1][1], bench_feeds[1][2], ort_dir, iters=args.wasm_iters)
            )
            elapsed = round(time.perf_counter() - t0, 2)
            rec = {
                "path": str(v_path),
                "elapsed_s": elapsed,
                "stats": stats,
                "native": native,
                "wasm_1_20_1": wasm,
            }
            results["variants"][var] = rec
            m4 = native["cpu_4t"]["medium_18ch"]
            m1 = native["cpu_1t"]["medium_18ch"]
            w_str = (
                f"WASM=PASS({wasm['medium_p50_ms']}ms diff={wasm['max_logit_diff']})"
                if wasm.get("ok")
                else f"WASM=FAIL({wasm.get('error', '')[:40]})"
            )
            print(
                f"  -> {stats['mib']:6.2f} MiB (gz={stats['gzip_mib']:5.2f}) | "
                f"4T={m4['p50_ms']:5.2f}ms 1T={m1['p50_ms']:5.2f}ms | "
                f"maxDiff={max(v['max_logit_diff'] for v in native['cpu_4t'].values()):.4f} | {w_str} | RSS={_rss_mb():.0f}MB",
                flush=True,
            )
        except Exception as exc:
            print(f"  -> FAILED {var}: {type(exc).__name__}: {exc}", flush=True)
            results["variants"][var] = {"error": f"{type(exc).__name__}: {exc}"}
        gc.collect()

    if not args.keep_fp32_aux:
        for p in (fp32_mm, fp32_sq_raw, fp32_sq_mm):
            p.unlink(missing_ok=True)

    results["total_elapsed_s"] = round(time.perf_counter() - t_all, 2)
    results["peak_rss_mb"] = round(_rss_mb(), 1)
    summary_path = out_dir / "quant_lab_summary.json"
    summary_path.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved quant lab summary -> {summary_path} (total {results['total_elapsed_s']}s, peak RSS {results['peak_rss_mb']} MB)", flush=True)


if __name__ == "__main__":
    main()
