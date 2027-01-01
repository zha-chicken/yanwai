#!/usr/bin/env python3
"""Reusable Google Colab GPU job runner for Yanwai v12 R&D.

Handles the complete remote lifecycle safely and reproducibly:
  1. Bundles repo code (`zhtone/`, `scripts/`, pristine `vocab.txt`) + required
     `data/` (excluding heavy local backbone weights, `checkpoints/`, `releases_v*/`,
     `artifacts/`, private v8/v9/v10 stress scripts, and `.git/`).
  2. Provisions a named Colab GPU VM with isolated `--config /tmp/colab_<session>.json`
     and strict allocation timeout + optional GPU fallback list.
  3. Uploads (chunked 16 MB transfers with SHA-256 verification) & extracts bundle
     into `/content/yanwai`, installs missing packages (`pypinyin`, `onnx`,
     `onnxruntime`) via `uv pip install --system`, and optionally prefetches
     HuggingFace backbones directly on Colab's high-speed network.
  4. Executes any training/ablation/eval command with live streaming logs.
  5. Repairs transformers 5.x missing `vocab.txt` (preserving pristine
     `checkpoints/yanwai-v10-tiny/vocab.txt`), packs and pulls back outputs
     into `checkpoints_v12_exp/` and `reports/v12_exp/` (plus any `--pull` targets)
     via chunked SHA-256 verified downloads.
  6. Guarantees `colab --config <cfg> stop -s <session>` in a `finally:` block
     (including on SIGINT/SIGTERM/exceptions) so ZERO compute units are wasted.

Examples:
  # Smoke test / quick eval
  python3 scripts/colab_v12/runner.py --gpu T4 --cmd "python3 -c 'import torch, zhtone; print(torch.cuda.get_device_name(0))'"

  # Train an ablation with fast VM-side MacBERT prefetch
  python3 scripts/colab_v12/runner.py --gpu A100 --fallback-gpu L4 T4 \\
    --session v12-ablation1 --hf-backbone macbert-base \\
    --log-file reports/v12_exp/ablation1.log \\
    -- python3 scripts/train_gemini_v1.py --base data/macbert-base --out checkpoints_v12_exp/ablation1 ...

  # Evaluate an existing local checkpoint on Colab GPU
  python3 scripts/colab_v12/runner.py --gpu T4 \\
    --upload-path checkpoints_v12_exp/ablation1 \\
    --cmd "python3 scripts/eval_external_benchmarks.py --model checkpoints_v12_exp/ablation1 --out reports/v12_exp/ext_ablation1.json"
"""

from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import fcntl
import hashlib
import json
import os
import random
import re
import shlex
import shutil
import signal
import string
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

# Allow importing ensure_vocab when executed directly from repo root or anywhere
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from ensure_vocab import (  # noqa: E402
    PRISTINE_VOCAB,
    _is_checkpoint_dir,
    ensure_vocab_in_dir,
    ensure_vocab_tree,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_COLAB_BIN = os.environ.get("COLAB_BIN", "/Users/benjamin/.local/bin/colab")
REMOTE_WORKDIR = "/content/yanwai"
DEFAULT_PIP_PACKAGES = ["pypinyin", "onnx", "onnxruntime"]
DEFAULT_PULL_SPECS = [
    ("checkpoints_v12_exp", "checkpoints_v12_exp"),
    ("reports/v12_exp", "reports/v12_exp"),
]
DEFAULT_PULL_SPECS_V13 = [
    ("checkpoints_v13_exp", "checkpoints_v13_exp"),
    ("onnx_v13_exp", "onnx_v13_exp"),
    ("reports/v13_exp", "reports/v13_exp"),
]
DEFAULT_PULL_SPECS_V14 = [
    ("checkpoints_v14_exp", "checkpoints_v14_exp"),
    ("onnx_v14_exp", "onnx_v14_exp"),
    ("reports/v14_exp", "reports/v14_exp"),
]
DEFAULT_PULL_SPECS_V15 = [
    ("checkpoints_v15_exp", "checkpoints_v15_exp"),
    ("onnx_v15_exp", "onnx_v15_exp"),
    ("reports/v15_nextgen", "reports/v15_nextgen"),
]
DEFAULT_PULL_SPECS_V16 = [
    ("checkpoints_v16_exp", "checkpoints_v16_exp"),
    ("onnx_v16_exp", "onnx_v16_exp"),
    ("reports/v16_chat", "reports/v16_chat"),
]
DEFAULT_PULL_SPECS_V17 = [
    ("checkpoints_v17_exp", "checkpoints_v17_exp"),
    ("onnx_v17_exp", "onnx_v17_exp"),
    ("reports/v17_frontier", "reports/v17_frontier"),
]
DEFAULT_PULL_SPECS_V18 = [
    ("checkpoints_v18_exp", "checkpoints_v18_exp"),
    ("onnx_v18_exp", "onnx_v18_exp"),
    ("reports/v18_frontier", "reports/v18_frontier"),
]

# Pretrained weight directories under data/ excluded by default (prefetch fast on VM via --hf-backbone)
EXCLUDED_DATA_WEIGHT_DIRS = frozenset({
    "macbert-base",
    "macbert-large",
    "roberta-large",
    "rbt4",
    "rbt6",
    "minirbt-h256",
    "minirbt-h288",
    "lert-base",
    "lert-large",
    "lert-small",
    "bge-small-zh",
    "bge-base-zh",
    "bge-large-zh",
    "mengzi-bert-base",
    "qwen3-0.6b",
    "qwen3-1.7b",
    "qwen3-4b",
    "qwen3-8b",
    "qwen3-14b",
    "qwen3-emb-0.6b",
    "qwen3-emb-4b",
    "qwen3-emb-8b",
    "qwen3-rerank-4b",
    "qwen2.5-1.5b",
    "qwen2.5-7b-inst",
    "erlangshen-deberta-320m",
    "gte-multilingual-base",
    "bge-m3",
    "bge-reranker-v2-m3",
    "mdeberta-v3-base",
    "base",
    "uer",
})
EXCLUDED_DATA_WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth", ".onnx", ".ckpt", ".h5")
# Blind external eval & raw Tier-A staging dirs under data/ NEVER allowed on any training VM
FORBIDDEN_DATA_UPLOAD_DIRS = frozenset({
    "external_eval_v16",
    "external_tierA_v17",
    "external_tierA_v18",
})

# Verified commercial-clean (Apache-2.0 / MIT ONLY) HF backbone presets -> (local_rel_dir, hf_repo_id)
# NOTE: hfl/chinese-pert-* (CC BY-NC-SA 4.0), Qwen2.5-3B/72B (Qwen Research), jina-embeddings-v3 (CC BY-NC),
# Llama, and Gemma are strictly excluded.
HF_BACKBONE_PRESETS: dict[str, tuple[str, str]] = {
    "macbert-base": ("data/macbert-base", "hfl/chinese-macbert-base"),
    "macbert-large": ("data/macbert-large", "hfl/chinese-macbert-large"),
    "roberta-large": ("data/roberta-large", "hfl/chinese-roberta-wwm-ext-large"),
    "rbt4": ("data/rbt4", "hfl/rbt4"),
    "rbt6": ("data/rbt6", "hfl/rbt6"),
    "minirbt-h256": ("data/minirbt-h256", "hfl/minirbt-h256"),
    "minirbt-h288": ("data/minirbt-h288", "hfl/minirbt-h288"),
    "lert-base": ("data/lert-base", "hfl/chinese-lert-base"),
    "lert-large": ("data/lert-large", "hfl/chinese-lert-large"),
    "lert-small": ("data/lert-small", "hfl/chinese-lert-small"),
    "bge-small-zh": ("data/bge-small-zh", "BAAI/bge-small-zh-v1.5"),
    "bge-base-zh": ("data/bge-base-zh", "BAAI/bge-base-zh-v1.5"),
    "bge-large-zh": ("data/bge-large-zh", "BAAI/bge-large-zh-v1.5"),
    "mengzi-bert-base": ("data/mengzi-bert-base", "Langboat/mengzi-bert-base"),
    # v13/v14 Frontier Apache-2.0 / MIT Backbones (verified #151, #299)
    "qwen3-0.6b": ("data/qwen3-0.6b", "Qwen/Qwen3-0.6B"),
    "qwen3-1.7b": ("data/qwen3-1.7b", "Qwen/Qwen3-1.7B"),
    "qwen3-4b": ("data/qwen3-4b", "Qwen/Qwen3-4B"),
    "qwen3-8b": ("data/qwen3-8b", "Qwen/Qwen3-8B"),
    "qwen3-14b": ("data/qwen3-14b", "Qwen/Qwen3-14B"),
    "qwen3-emb-0.6b": ("data/qwen3-emb-0.6b", "Qwen/Qwen3-Embedding-0.6B"),
    "qwen3-emb-4b": ("data/qwen3-emb-4b", "Qwen/Qwen3-Embedding-4B"),
    "qwen3-emb-8b": ("data/qwen3-emb-8b", "Qwen/Qwen3-Embedding-8B"),
    "qwen3-rerank-4b": ("data/qwen3-rerank-4b", "Qwen/Qwen3-Reranker-4B"),
    "qwen2.5-1.5b": ("data/qwen2.5-1.5b", "Qwen/Qwen2.5-1.5B"),
    "qwen2.5-7b-inst": ("data/qwen2.5-7b-inst", "Qwen/Qwen2.5-7B-Instruct"),
    "erlangshen-deberta-320m": ("data/erlangshen-deberta-320m", "IDEA-CCNL/Erlangshen-DeBERTa-v2-320M-Chinese"),
    "gte-multilingual-base": ("data/gte-multilingual-base", "Alibaba-NLP/gte-multilingual-base"),
    "bge-m3": ("data/bge-m3", "BAAI/bge-m3"),
    "bge-reranker-v2-m3": ("data/bge-reranker-v2-m3", "BAAI/bge-reranker-v2-m3"),
    "mdeberta-v3-base": ("data/mdeberta-v3-base", "microsoft/mdeberta-v3-base"),
}

DISQUALIFIED_HF_PATTERNS = (
    "chinese-pert",
    "qwen2.5-3b",
    "qwen2.5-72b",
    "jina-embeddings-v3",
    "llama",
    "gemma",
)

# Local path prefixes that pulled archives are NEVER allowed to overwrite
FORBIDDEN_PULL_PREFIXES = (
    ".git",
    "zhtone",
    "scripts",
    "data",
    "checkpoints",
    "releases",
    "releases_v9",
    "releases_v10",
    "releases_v11",
    "hf_bundles",
    "hf_bundles_santa",
    "hf_bundles_v17",
    "hf_bundles_v18",
    "dist",
    "dist_v17",
    "dist_v18",
    "bilibili_toy",
    "web/bilibili_toy_v2",
    "onnx_v8",
    "onnx_v9",
    "onnx_v10",
    "onnx_v11",
)
V12_PROTECTED_PULL_PREFIXES = (
    "checkpoints_v12_exp",
    "onnx_v12_exp",
    "reports/v12_exp",
)
V13_PROTECTED_PULL_PREFIXES = (
    "checkpoints_v13_exp",
    "onnx_v13_exp",
    "reports/v13_exp",
)
V14_PROTECTED_PULL_PREFIXES = (
    "checkpoints_v14_exp",
    "onnx_v14_exp",
    "reports/v14_exp",
)
V15_PROTECTED_PULL_PREFIXES = (
    "checkpoints_v15_exp",
    "onnx_v15_exp",
    "reports/v15_nextgen",
)
V16_PROTECTED_PULL_PREFIXES = (
    "checkpoints_v16_exp",
    "onnx_v16_exp",
    "reports/v16_chat",
)
V17_PROTECTED_PULL_PREFIXES = (
    "checkpoints_v17_exp",
    "onnx_v17_exp",
    "reports/v17_frontier",
)


def _ts() -> str:
    return time.strftime("%H:%M:%S")


def log(msg: str, log_fp=None) -> None:
    line = f"[runner {_ts()}] {msg}"
    print(line, flush=True)
    if log_fp is not None:
        log_fp.write(line + "\n")
        log_fp.flush()


def sanitize_session_name(raw: str) -> str:
    s = re.sub(r"[^a-z0-9-]+", "-", raw.lower()).strip("-")
    if not s or not s[0].isalnum():
        s = "v12-" + s
    return s[:40].rstrip("-")


def generate_session_name() -> str:
    stamp = time.strftime("%m%d%H%M%S")
    rand = "".join(random.choices(string.ascii_lowercase + string.digits, k=4))
    return f"v12-{stamp}-{rand}"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_hf_backbone_spec(spec: str) -> tuple[str, str]:
    if "=" in spec:
        local_rel, repo_id = spec.split("=", 1)
        local_rel = local_rel.strip().strip("/")
        repo_id = repo_id.strip()
        if not local_rel or not repo_id:
            raise ValueError(f"Invalid --hf-backbone spec: {spec!r}")
        for bad in DISQUALIFIED_HF_PATTERNS:
            if bad in repo_id.lower():
                raise ValueError(f"Disqualified non-commercial HF repo {repo_id!r} (CC BY-NC)")
        return local_rel, repo_id
    if spec in HF_BACKBONE_PRESETS:
        return HF_BACKBONE_PRESETS[spec]
    raise ValueError(
        f"Unknown --hf-backbone preset {spec!r}. Use local_dir=hf_repo_id or one of: "
        f"{', '.join(sorted(HF_BACKBONE_PRESETS))}"
    )


def parse_path_pair(spec: str) -> tuple[str, str]:
    if ":" in spec:
        src, dst = spec.split(":", 1)
        return src.strip(), dst.strip().strip("/")
    cleaned = spec.strip().strip("/")
    return cleaned, cleaned


def validate_safe_local_pull_rel(
    rel_path: str,
    *,
    protect_v12: bool = False,
    protect_v13: bool = False,
    protect_v14: bool = False,
    protect_v15: bool = False,
    protect_v16: bool = False,
    protect_v17: bool = False,
) -> Path:
    norm = Path(os.path.normpath(rel_path.strip("/")))
    if norm.is_absolute() or norm.parts[:1] == ("..",) or ".." in norm.parts or str(norm) in ("", "."):
        raise ValueError(f"Unsafe pull destination path: {rel_path!r}")
    norm_s = norm.as_posix()
    if norm.parts and norm.parts[0].startswith("hf_bundles"):
        raise ValueError(f"Refusing to pull into protected path: {rel_path!r}")
    forbidden = (
        FORBIDDEN_PULL_PREFIXES
        + (V12_PROTECTED_PULL_PREFIXES if protect_v12 else ())
        + (V13_PROTECTED_PULL_PREFIXES if protect_v13 else ())
        + (V14_PROTECTED_PULL_PREFIXES if protect_v14 else ())
        + (V15_PROTECTED_PULL_PREFIXES if protect_v15 else ())
        + (V16_PROTECTED_PULL_PREFIXES if protect_v16 else ())
        + (V17_PROTECTED_PULL_PREFIXES if protect_v17 else ())
    )
    for bad in forbidden:
        if norm_s == bad or norm_s.startswith(bad + "/"):
            raise ValueError(f"Refusing to pull into protected path: {rel_path!r}")
    return norm


def _should_skip_common(rel_parts: tuple[str, ...], name: str) -> bool:
    if name in (".DS_Store", "__pycache__", ".git", ".pytest_cache", ".mypy_cache"):
        return True
    if name.endswith((".pyc", ".pyo")):
        return True
    if ".git" in rel_parts or "__pycache__" in rel_parts:
        return True
    return False


def _estimate_path_bytes(path: Path, *, half_safetensors: bool = False) -> int:
    def _sz(p: Path) -> int:
        try:
            n = p.stat().st_size
            return (n // 2) if (half_safetensors and p.name.endswith(".safetensors")) else n
        except OSError:
            return 0

    if path.is_file():
        return _sz(path)
    total = 0
    if path.is_dir():
        for root, dirs, files in os.walk(path):
            dirs[:] = [d for d in dirs if d not in (".git", "__pycache__", ".pytest_cache", ".mypy_cache")]
            for fn in files:
                if fn == ".DS_Store" or fn.endswith((".pyc", ".pyo")):
                    continue
                total += _sz(Path(root) / fn)
    return total


def _stage_half_safetensors(src_path: Path, dst_path: Path, dtype_name: str) -> tuple[int, int, str]:
    """Write a staging-only half-precision copy of a .safetensors file (never mutates src_path).

    Keeps 1D norms/biases/scalars in FP32 and casts >=2D float32 tensors to fp16 (with automatic
    per-tensor fallback to bf16 if abs().max() > 60000) or bf16.
    """
    import torch
    from safetensors.torch import load_file, save_file

    src_bytes = src_path.stat().st_size
    sd = load_file(str(src_path))
    staged: dict[str, Any] = {}
    used_bf16_fallback = False
    for k, v in sd.items():
        if v.is_floating_point() and v.dtype == torch.float32 and v.ndim >= 2:
            if dtype_name == "fp16":
                max_abs = float(v.abs().max().item()) if v.numel() > 0 else 0.0
                if max_abs <= 60000.0:
                    staged[k] = v.to(torch.float16)
                else:
                    staged[k] = v.to(torch.bfloat16)
                    used_bf16_fallback = True
            else:
                staged[k] = v.to(torch.bfloat16)
        else:
            staged[k] = v
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(staged, str(dst_path))
    dst_bytes = dst_path.stat().st_size
    tag = "fp16+bf16guard" if used_bf16_fallback else dtype_name
    return src_bytes, dst_bytes, tag


AUTO_UNCOMPRESSED_UPLOAD_BYTES = 256 * 1024 * 1024


def build_bundle(
    repo_root: Path,
    bundle_path: Path,
    *,
    data_profile: str = "full",
    include_local_backbones: list[str] | None = None,
    upload_paths: list[tuple[str, str]] | None = None,
    extra_script: Path | None = None,
    bundle_mode: str = "auto",
    upload_safetensors_dtype: str = "none",
) -> dict[str, Any]:
    """Create a fast tarball (gzip-1 or uncompressed .tar for heavy uploads) with code, datasets, and uploads."""
    include_local_set = {
        Path(p).as_posix().strip("/") for p in (include_local_backbones or [])
    }
    if bundle_mode not in ("auto", "gz", "tar"):
        raise ValueError(f"Unknown bundle_mode: {bundle_mode!r}")
    if upload_safetensors_dtype not in ("none", "fp16", "bf16"):
        raise ValueError(f"Unknown upload_safetensors_dtype: {upload_safetensors_dtype!r}")

    half_st = upload_safetensors_dtype in ("fp16", "bf16")
    if bundle_mode == "auto":
        extra_bytes = 0
        for lb in include_local_set:
            extra_bytes += _estimate_path_bytes(repo_root / lb, half_safetensors=False)
        for src_spec, _ in (upload_paths or []):
            src_p = Path(src_spec)
            if not src_p.is_absolute():
                src_p = repo_root / src_p
            extra_bytes += _estimate_path_bytes(src_p, half_safetensors=half_st)
        use_gzip = extra_bytes <= AUTO_UNCOMPRESSED_UPLOAD_BYTES
    else:
        use_gzip = bundle_mode == "gz"

    tar_mode = "w:gz" if use_gzip else "w"
    tar_kwargs: dict[str, Any] = {"compresslevel": 1} if use_gzip else {}
    fmt_label = "tar.gz" if use_gzip else "tar"

    added_files = 0
    total_raw_bytes = 0
    added_arcnames: set[str] = set()
    stage_dir: Path | None = None
    half_count = 0
    half_src_bytes = 0
    half_dst_bytes = 0
    half_sec = 0.0

    def _add_file(
        tar: tarfile.TarFile,
        abs_path: Path,
        arcname: str,
        *,
        allow_half_st: bool = False,
    ) -> None:
        nonlocal added_files, total_raw_bytes, stage_dir, half_count, half_src_bytes, half_dst_bytes, half_sec
        arcname = arcname.strip("/")
        if arcname in added_arcnames:
            return
        if not abs_path.is_file():
            return
        src_to_add = abs_path
        if allow_half_st and half_st and abs_path.name.endswith(".safetensors"):
            if stage_dir is None:
                stage_dir = Path(tempfile.mkdtemp(prefix="yanwai_half_stage_"))
            t_st = time.perf_counter()
            staged_p = stage_dir / f"st_{half_count:04d}.safetensors"
            s_b, d_b, _ = _stage_half_safetensors(abs_path, staged_p, upload_safetensors_dtype)
            half_sec += time.perf_counter() - t_st
            half_count += 1
            half_src_bytes += s_b
            half_dst_bytes += d_b
            src_to_add = staged_p
        tar.add(str(src_to_add), arcname=arcname, recursive=False)
        added_arcnames.add(arcname)
        added_files += 1
        total_raw_bytes += src_to_add.stat().st_size
        if src_to_add is not abs_path:
            try:
                src_to_add.unlink()
            except OSError:
                pass

    def _add_dir(
        tar: tarfile.TarFile,
        src_dir: Path,
        dst_rel: str,
        *,
        filter_data: bool = False,
        allow_half_st: bool = False,
    ) -> None:
        if not src_dir.is_dir():
            return
        for root, dirs, files in os.walk(src_dir):
            root_p = Path(root)
            rel_dir = root_p.relative_to(src_dir)
            # Prune skipped subdirectories in-place
            kept_dirs = []
            for d in sorted(dirs):
                if d in (".git", "__pycache__", ".pytest_cache", ".mypy_cache"):
                    continue
                if filter_data and rel_dir == Path("."):
                    if d in FORBIDDEN_DATA_UPLOAD_DIRS:
                        continue
                    data_rel = f"data/{d}"
                    if d in EXCLUDED_DATA_WEIGHT_DIRS and data_rel not in include_local_set:
                        continue
                kept_dirs.append(d)
            dirs[:] = kept_dirs

            for fname in sorted(files):
                rel_file = rel_dir / fname if rel_dir != Path(".") else Path(fname)
                if _should_skip_common(rel_file.parts, fname):
                    continue
                if filter_data:
                    top_sub = rel_file.parts[0] if rel_file.parts else ""
                    data_rel = f"data/{top_sub}"
                    if (
                        fname.endswith(EXCLUDED_DATA_WEIGHT_SUFFIXES)
                        and data_rel not in include_local_set
                    ):
                        continue
                abs_file = root_p / fname
                arc = f"{dst_rel.strip('/')}/{rel_file.as_posix()}"
                _add_file(tar, abs_file, arc, allow_half_st=allow_half_st)

    t0 = time.perf_counter()
    try:
        with tarfile.open(str(bundle_path), mode=tar_mode, **tar_kwargs) as tar:
            # 1. Core code
            _add_dir(tar, repo_root / "zhtone", "zhtone")
            _add_dir(tar, repo_root / "scripts", "scripts")
            _add_dir(tar, repo_root / "hf", "hf")
            for top_file in ("requirements.txt", "LICENSE"):
                p = repo_root / top_file
                if p.is_file():
                    _add_file(tar, p, top_file)

            # 2. Pristine vocab.txt (always bundled for transformers 5.x repair)
            if PRISTINE_VOCAB.is_file():
                _add_file(tar, PRISTINE_VOCAB, "checkpoints/yanwai-v10-tiny/vocab.txt")

            # 3. Data profile
            data_root = repo_root / "data"
            if data_profile == "full":
                _add_dir(tar, data_root, "data", filter_data=True)
            elif data_profile == "minimal":
                for fname in ("ids.txt", "pinyin.txt", "cldr_zh.xml"):
                    p = data_root / fname
                    if p.is_file():
                        _add_file(tar, p, f"data/{fname}")
            elif data_profile == "none":
                pass
            else:
                raise ValueError(f"Unknown data_profile: {data_profile!r}")

            # 4. Explicit local backbones requested even in minimal/none profile
            for lb in include_local_set:
                lb_parts = Path(lb).parts
                if len(lb_parts) >= 2 and lb_parts[0] == "data" and lb_parts[1] in FORBIDDEN_DATA_UPLOAD_DIRS:
                    raise ValueError(f"Refusing to upload blind eval/forbidden data dir to training VM: {lb!r}")
                src_lb = repo_root / lb
                if src_lb.is_dir():
                    _add_dir(tar, src_lb, lb, filter_data=False)
                elif src_lb.is_file():
                    _add_file(tar, src_lb, lb)

            # 5. Extra --upload-path files/directories (e.g. teacher checkpoints or custom data)
            for src_spec, dst_rel in (upload_paths or []):
                src_p = Path(src_spec)
                if not src_p.is_absolute():
                    src_p = repo_root / src_p
                try:
                    rel_to_repo = src_p.resolve().relative_to(repo_root.resolve())
                    if (
                        len(rel_to_repo.parts) >= 2
                        and rel_to_repo.parts[0] == "data"
                        and rel_to_repo.parts[1] in FORBIDDEN_DATA_UPLOAD_DIRS
                    ):
                        raise ValueError(f"Refusing to upload blind eval/forbidden data dir to training VM: {src_spec!r}")
                except ValueError as ve:
                    if "Refusing to upload" in str(ve):
                        raise
                if not src_p.exists():
                    raise FileNotFoundError(f"--upload-path not found: {src_spec}")
                if src_p.is_dir():
                    _add_dir(tar, src_p, dst_rel, filter_data=False, allow_half_st=True)
                else:
                    _add_file(tar, src_p, dst_rel, allow_half_st=True)

            # 6. Local --script outside repo or scripts/
            if extra_script is not None and extra_script.is_file():
                _add_file(tar, extra_script, f"_colab_job_script{extra_script.suffix or '.sh'}")
    finally:
        if stage_dir is not None:
            shutil.rmtree(stage_dir, ignore_errors=True)

    archive_bytes = bundle_path.stat().st_size
    archive_mb = round(archive_bytes / (1024**2), 2)
    return {
        "files": added_files,
        "raw_mb": round(total_raw_bytes / (1024**2), 2),
        "gz_mb": archive_mb,
        "archive_mb": archive_mb,
        "format": fmt_label,
        "sha256": sha256_file(bundle_path),
        "pack_sec": round(time.perf_counter() - t0, 2),
        "half_staged": {
            "count": half_count,
            "dtype": upload_safetensors_dtype,
            "src_mb": round(half_src_bytes / (1024**2), 2),
            "dst_mb": round(half_dst_bytes / (1024**2), 2),
            "sec": round(half_sec, 2),
        } if half_count > 0 else None,
    }


def _kill_proc_group(proc: subprocess.Popen | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        proc.wait(timeout=5)
    except Exception:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            pass


_SESSION_LINE_RE = re.compile(
    r"^\[(?P<label>[^\]]+)\]\s+(?P<endpoint>\S+)\s*\|\s*"
    r"Hardware:\s*(?P<hw>[^|]+?)\s*\|\s*"
    r"Shape:\s*(?P<shape>[^|]+?)\s*\|\s*"
    r"Variant:\s*(?P<variant>\S+)"
)
_GPU_PREF_ORDER = {"H100": 0, "A100": 1, "G4": 2, "L4": 3, "T4": 4, "CPU": 5}


def parse_sessions_output(text: str) -> list[dict[str, str]]:
    """Parse `colab sessions` stdout lines into structured assignment dicts."""
    found: list[dict[str, str]] = []
    for raw_line in text.splitlines():
        m = _SESSION_LINE_RE.match(raw_line.strip())
        if not m:
            continue
        hw = m.group("hw").strip().upper()
        shape_disp = m.group("shape").strip().lower()
        found.append({
            "label": m.group("label").strip(),
            "endpoint": m.group("endpoint").strip(),
            "hardware": hw,
            "accelerator": "NONE" if hw == "CPU" else hw,
            "machine_shape": "HIGH_RAM" if "high" in shape_disp else "STANDARD",
            "variant": m.group("variant").strip().upper(),
        })
    return found


class _FileLock:
    """Non-blocking exclusive POSIX flock (kernel-released on exit/crash; never unlinked)."""

    def __init__(self, path: Path, metadata: dict[str, Any] | None = None):
        self.path = path
        self.metadata = metadata or {}
        self._fd: int | None = None

    def acquire(self) -> tuple[bool, dict[str, Any]]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(self.path), os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            holder: dict[str, Any] = {}
            try:
                os.lseek(fd, 0, os.SEEK_SET)
                raw = os.read(fd, 4096).decode("utf-8", errors="ignore").strip()
                if raw:
                    holder = json.loads(raw)
            except Exception:
                holder = {}
            os.close(fd)
            return False, holder
        except Exception:
            os.close(fd)
            raise

        payload = dict(self.metadata)
        payload.setdefault("pid", os.getpid())
        payload.setdefault("started_at", time.strftime("%Y-%m-%d %H:%M:%S"))
        try:
            os.ftruncate(fd, 0)
            os.lseek(fd, 0, os.SEEK_SET)
            os.write(fd, (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8"))
            os.fsync(fd)
        except OSError:
            pass
        self._fd = fd
        return True, payload

    def release(self) -> None:
        if self._fd is None:
            return
        fd = self._fd
        self._fd = None
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            pass
        try:
            os.close(fd)
        except OSError:
            pass


def _endpoint_lock_path(endpoint: str) -> Path:
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", endpoint.strip())
    return Path(f"/tmp/colab_v12_ep_lock_{safe}.lock")


def _config_lock_path(config_path: str) -> Path:
    # NEVER use f"{config_path}.lock": google-colab-cli / filelock uses `<config_path>.lock` as a SQLite ReadWriteLock!
    h = hashlib.sha256(os.path.abspath(config_path).encode("utf-8")).hexdigest()[:16]
    return Path(f"/tmp/colab_v12_cfg_lock_{h}.lock")


def _probe_lock_holder(lock_path: Path) -> dict[str, Any] | None:
    """Return holder metadata if lock_path is currently held by another live process, else None."""
    if not lock_path.exists():
        return None
    fd = os.open(str(lock_path), os.O_RDWR, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            try:
                os.lseek(fd, 0, os.SEEK_SET)
                raw = os.read(fd, 4096).decode("utf-8", errors="ignore").strip()
                return json.loads(raw) if raw else {"pid": "unknown"}
            except Exception:
                return {"pid": "unknown"}
        fcntl.flock(fd, fcntl.LOCK_UN)
        return None
    finally:
        os.close(fd)


def select_attached_assignment(
    assignments: list[dict[str, str]],
    *,
    attach_endpoint: str | None = None,
    attach_gpu: str | None = None,
    preferred_label: str | None = None,
    locked_endpoints: set[str] | None = None,
) -> dict[str, str]:
    """Select the target live Colab assignment for --attach-endpoint or --attach-gpu."""
    if not assignments:
        raise RuntimeError(
            "No active Colab sessions found on server. "
            "Open https://colab.research.google.com/ and connect your target GPU first."
        )
    if attach_endpoint:
        for a in assignments:
            if a["endpoint"] == attach_endpoint:
                return a
        avail = ", ".join(f"{a['endpoint']}({a['hardware']})" for a in assignments)
        raise RuntimeError(
            f"Endpoint {attach_endpoint!r} not found in active Colab sessions: [{avail}]"
        )
    if attach_gpu:
        want = attach_gpu.strip().upper()
        if want == "ANY":
            cands = list(assignments)
        else:
            cands = [a for a in assignments if a["hardware"] == want]
        if not cands:
            avail = ", ".join(f"{a['endpoint']}({a['hardware']})" for a in assignments)
            raise RuntimeError(
                f"No active Colab session with Hardware={want} found (active: [{avail}]). "
                f"Connect {want} in https://colab.research.google.com/ first."
            )
        if locked_endpoints:
            unlocked = [a for a in cands if a["endpoint"] not in locked_endpoints]
            if not unlocked:
                busy = ", ".join(f"{a['endpoint']}({a['hardware']})" for a in cands)
                raise RuntimeError(
                    f"All active {want} Colab endpoints are currently locked by other running local runners: [{busy}]. "
                    f"Wait for one to finish, connect another {want}, or pass --attach-endpoint <ep> --allow-shared-endpoint."
                )
            cands = unlocked
        # Prefer matching label, then browser-allocated [?], then highest-tier GPU
        cands.sort(
            key=lambda a: (
                0 if (preferred_label and a["label"] == preferred_label) else 1,
                0 if a["label"] == "?" else 1,
                _GPU_PREF_ORDER.get(a["hardware"], 99),
            )
        )
        return cands[0]
    raise ValueError("Either attach_endpoint or attach_gpu must be specified")


def _parse_usage_text(text: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    m_bal = re.search(r"Current balance:\s*([0-9.]+)", text)
    m_rate = re.search(r"Usage rate:\s*([0-9.]+)/hr", text)
    m_act = re.search(r"Active assignments:\s*(\d+)", text)
    if m_bal:
        out["balance"] = float(m_bal.group(1))
    if m_rate:
        out["rate_per_hr"] = float(m_rate.group(1))
    if m_act:
        out["active_assignments"] = int(m_act.group(1))
    return out


class ColabRunner:
    def __init__(
        self,
        *,
        colab_bin: str,
        config_path: str,
        session: str,
        chunk_mb: int = 16,
        log_fp=None,
    ):
        self.colab_bin = colab_bin
        self.config_path = config_path
        self.session = session
        self.chunk_bytes = max(1, chunk_mb) * 1024 * 1024
        self.log_fp = log_fp
        self.active_proc: subprocess.Popen | None = None
        self._proc_lock = threading.Lock()
        self._active_procs: set[subprocess.Popen] = set()
        self.provisioned = False
        self.assigned_gpu: str | None = None
        self._cfg_lock: _FileLock | None = None
        self._ep_lock: _FileLock | None = None

    def _register_proc(self, proc: subprocess.Popen) -> None:
        with self._proc_lock:
            self._active_procs.add(proc)
            self.active_proc = proc

    def _unregister_proc(self, proc: subprocess.Popen) -> None:
        with self._proc_lock:
            self._active_procs.discard(proc)
            if self.active_proc is proc:
                self.active_proc = next(iter(self._active_procs), None)

    def kill_active_procs(self) -> None:
        with self._proc_lock:
            procs = list(self._active_procs)
        for p in procs:
            _kill_proc_group(p)

    def acquire_config_lock(self) -> None:
        lock = _FileLock(
            _config_lock_path(self.config_path),
            metadata={"session": self.session, "config": self.config_path},
        )
        ok, holder = lock.acquire()
        if not ok:
            raise RuntimeError(
                f"Config {self.config_path!r} is currently locked by active runner "
                f"pid={holder.get('pid')} session={holder.get('session')!r}. "
                f"Use a unique -s <session> / --config /tmp/colab_<session>.json per concurrent A100!"
            )
        self._cfg_lock = lock

    def release_locks(self) -> None:
        if self._ep_lock is not None:
            self._ep_lock.release()
            self._ep_lock = None
        if self._cfg_lock is not None:
            self._cfg_lock.release()
            self._cfg_lock = None

    def _base_cmd(self, config_override: str | None = None) -> list[str]:
        return [self.colab_bin, "--config", config_override or self.config_path]

    def _run_cmd_capture(
        self,
        args: list[str],
        *,
        timeout: float = 120.0,
        env_extra: dict[str, str] | None = None,
        config_override: str | None = None,
    ) -> tuple[int, str, str]:
        env = os.environ.copy()
        if env_extra:
            env.update(env_extra)
        proc = subprocess.Popen(
            self._base_cmd(config_override) + args,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
            start_new_session=True,
        )
        self._register_proc(proc)
        try:
            out, err = proc.communicate(timeout=timeout)
            return proc.returncode, out or "", err or ""
        except subprocess.TimeoutExpired:
            _kill_proc_group(proc)
            return 124, "", f"Command timed out after {timeout:.0f}s"
        finally:
            self._unregister_proc(proc)

    def _run_exec_file(
        self,
        py_code: str,
        *,
        idle_timeout: float = 0.0,
        wall_timeout: float = 14400.0,
        stream: bool = True,
    ) -> tuple[int, str]:
        with tempfile.NamedTemporaryFile("w", suffix=".py", prefix="colab_exec_", delete=False) as tf:
            tf.write(py_code)
            tmp_script = tf.name

        cmd = self._base_cmd() + [
            "exec",
            "-s", self.session,
            "--timeout", str(idle_timeout),
            "-f", tmp_script,
        ]
        captured: list[str] = []
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            start_new_session=True,
        )
        self._register_proc(proc)

        def _reader() -> None:
            assert proc.stdout is not None
            for line in proc.stdout:
                captured.append(line)
                if stream:
                    sys.stdout.write(line)
                    sys.stdout.flush()
                    if self.log_fp is not None:
                        self.log_fp.write(line)
                        self.log_fp.flush()

        t_read = threading.Thread(target=_reader, daemon=True)
        t_read.start()
        try:
            rc = proc.wait(timeout=wall_timeout)
        except subprocess.TimeoutExpired:
            log(f"ERROR: Remote execution exceeded wall timeout ({wall_timeout:.0f}s); terminating.", self.log_fp)
            _kill_proc_group(proc)
            rc = 124
        finally:
            self._unregister_proc(proc)
            t_read.join(timeout=5.0)
            try:
                os.unlink(tmp_script)
            except OSError:
                pass
        return rc, "".join(captured)

    def usage(self) -> dict[str, Any]:
        _, out, err = self._run_cmd_capture(["usage"], timeout=25.0)
        return _parse_usage_text(out + "\n" + err)

    def provision(
        self,
        gpu_candidates: list[str],
        *,
        high_mem: bool = False,
        alloc_timeout: float = 45.0,
        assign_retries: int = 0,
    ) -> str:
        last_err = ""
        for idx, gpu in enumerate(gpu_candidates):
            g_upper = gpu.upper()
            args = ["new", "-s", self.session]
            if g_upper != "CPU":
                args.extend(["--gpu", g_upper])
            if high_mem:
                args.append("--high-mem")

            log(
                f"Provisioning session '{self.session}' on {g_upper}"
                f"{' (--high-mem)' if high_mem else ''} (timeout={alloc_timeout:.0f}s)...",
                self.log_fp,
            )
            # Mark provisioned BEFORE calling `new` so Ctrl-C/timeout during allocation still cleans up
            self.provisioned = True
            t0 = time.perf_counter()
            rc, out, err = self._run_cmd_capture(
                args,
                timeout=alloc_timeout,
                env_extra={
                    "COLAB_CLI_ASSIGN_RETRIES": str(assign_retries),
                    "COLAB_CLI_RETRY_BACKOFF": "5",
                },
            )
            dt = time.perf_counter() - t0
            if rc == 0:
                self.assigned_gpu = g_upper
                log(f"Allocated {g_upper} in {dt:.1f}s ({(out or err).strip().splitlines()[-1] if (out or err).strip() else 'ready'})", self.log_fp)
                return g_upper

            last_err = (err or out or f"rc={rc}").strip()
            log(f"Allocation failed on {g_upper} ({dt:.1f}s, rc={rc}): {last_err[:240]}", self.log_fp)
            # Ensure no half-allocated session remains before trying fallback
            self.stop(quiet=True)
            self.provisioned = False
            if idx + 1 < len(gpu_candidates):
                log(f"Trying fallback GPU: {gpu_candidates[idx + 1]}...", self.log_fp)

        raise RuntimeError(f"Failed to provision any GPU from {gpu_candidates}: {last_err}")

    def attach_existing(
        self,
        *,
        attach_endpoint: str | None = None,
        attach_gpu: str | None = None,
        allow_shared_endpoint: bool = False,
    ) -> dict[str, str]:
        """Attach to an existing browser-allocated or --keep Colab VM via `colab sessions` + `status`."""
        rc, out, err = 1, "", ""
        for attempt in range(3):
            rc, out, err = self._run_cmd_capture(["sessions"], timeout=30.0)
            if rc == 0:
                break
            if attempt < 2:
                time.sleep(1.5 * (attempt + 1) + random.uniform(0.0, 0.8))
        if rc != 0:
            raise RuntimeError(f"colab sessions failed (rc={rc}): {(err or out).strip()[:240]}")
        assignments = parse_sessions_output(out + "\n" + err)

        locked_eps: set[str] = set()
        if not allow_shared_endpoint and attach_gpu and not attach_endpoint:
            for a in assignments:
                if _probe_lock_holder(_endpoint_lock_path(a["endpoint"])) is not None:
                    locked_eps.add(a["endpoint"])

        chosen = select_attached_assignment(
            assignments,
            attach_endpoint=attach_endpoint,
            attach_gpu=attach_gpu,
            preferred_label=self.session,
            locked_endpoints=locked_eps or None,
        )

        # Acquire exclusive local lock on this Colab endpoint BEFORE writing config or touching VM
        if not allow_shared_endpoint:
            ep_lock = _FileLock(
                _endpoint_lock_path(chosen["endpoint"]),
                metadata={
                    "session": self.session,
                    "endpoint": chosen["endpoint"],
                    "config": self.config_path,
                },
            )
            ok, holder = ep_lock.acquire()
            if not ok:
                raise RuntimeError(
                    f"Endpoint {chosen['endpoint']!r} is currently locked by active local runner "
                    f"pid={holder.get('pid')} session={holder.get('session')!r} "
                    f"(started {holder.get('started_at')}). "
                    f"Pass a different --attach-endpoint (or --allow-shared-endpoint if intentional)."
                )
            self._ep_lock = ep_lock
            log(f"Acquired endpoint lock: {ep_lock.path}", self.log_fp)

        # Write minimal SessionState stub atomically with token_expires_at=None into isolated --config
        # so colab-cli's own sync_sessions() / get_session() hydrates live proxy url & token.
        cfg_p = Path(self.config_path)
        cfg_p.parent.mkdir(parents=True, exist_ok=True)
        existing_data: dict[str, Any] = {}
        if cfg_p.is_file():
            try:
                raw_txt = cfg_p.read_text(encoding="utf-8")
                if raw_txt.strip():
                    existing_data = json.loads(raw_txt)
            except Exception:
                existing_data = {}

        existing_data[self.session] = {
            "name": self.session,
            "token": "",
            "url": "",
            "endpoint": chosen["endpoint"],
            "token_expires_at": None,
            "variant": chosen["variant"],
            "accelerator": chosen["accelerator"],
            "machine_shape": chosen["machine_shape"],
            "kernel_id": None,
            "session_id": None,
            "last_execution": None,
            "running": None,
        }
        tmp_cfg = cfg_p.parent / f".{cfg_p.name}.tmp.{os.getpid()}"
        fd = os.open(str(tmp_cfg), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(existing_data, f, indent=2)
            os.replace(tmp_cfg, cfg_p)
        finally:
            try:
                if tmp_cfg.exists():
                    tmp_cfg.unlink()
            except OSError:
                pass

        # Hydrate live proxy url + token via `colab status -s <session>` (with transient retries)
        rc_st, out_st, err_st = 1, "", ""
        for attempt in range(3):
            rc_st, out_st, err_st = self._run_cmd_capture(["status", "-s", self.session], timeout=30.0)
            if rc_st == 0:
                break
            if attempt < 2:
                time.sleep(1.5 * (attempt + 1) + random.uniform(0.0, 0.8))
        if rc_st != 0:
            if self._ep_lock is not None:
                self._ep_lock.release()
                self._ep_lock = None
            raise RuntimeError(
                f"Failed to hydrate attached session '{self.session}' ({chosen['endpoint']}): "
                f"{(err_st or out_st).strip()[:240]}"
            )
        hydrated = json.loads(cfg_p.read_text(encoding="utf-8")).get(self.session, {})
        if not hydrated.get("url") or not hydrated.get("token"):
            if self._ep_lock is not None:
                self._ep_lock.release()
                self._ep_lock = None
            raise RuntimeError(
                f"Attached session '{self.session}' ({chosen['endpoint']}) did not receive proxy url/token from backend."
            )

        self.provisioned = True
        self.assigned_gpu = chosen["hardware"]
        log(
            f"Attached session '{self.session}' -> {chosen['endpoint']} "
            f"(Hardware={chosen['hardware']}, Shape={chosen['machine_shape']}, Variant={chosen['variant']})",
            self.log_fp,
        )
        # Immediate kernel execution ping: transitions fresh browser runtimes out of Colab's
        # aggressive ~15-20m "never-executed" idle reaper before any multi-GB upload starts.
        if self.ping_kernel("attach"):
            log("Kernel keepalive ping OK (execution liveness active).", self.log_fp)
        return chosen

    def ping_kernel(self, label: str = "keepalive") -> bool:
        """Run a tiny ~0.5s `colab exec` ping to keep Colab's execution-based liveness timer alive."""
        ping_py = f'print("COLAB_KERNEL_PING_OK {label}", flush=True)\n'
        try:
            rc, out = self._run_exec_file(ping_py, idle_timeout=30.0, wall_timeout=45.0, stream=False)
            return rc == 0 and "COLAB_KERNEL_PING_OK" in out
        except Exception:
            return False

    def check_remote_bundle_fresh(self, expected_sha256: str) -> bool:
        """Return True iff /content/yanwai already contains the exact matching bundle sha256."""
        check_py = f"""
from pathlib import Path
p = Path({REMOTE_WORKDIR!r}) / ".colab_bundle_sha256"
if p.is_file() and p.read_text(encoding="utf-8").strip() == {expected_sha256!r}:
    print("BUNDLE_FRESH_MATCH", flush=True)
else:
    print("BUNDLE_STALE_OR_MISSING", flush=True)
"""
        for attempt in range(2):
            rc, out = self._run_exec_file(check_py, idle_timeout=45.0, wall_timeout=60.0, stream=False)
            if rc == 0:
                return "BUNDLE_FRESH_MATCH" in out
            if attempt == 0:
                time.sleep(2.0)
        return False

    def snapshot_remote_pull_paths(self, pull_specs: list[tuple[str, str]]) -> dict[str, tuple[int, int]]:
        """Capture {rel_path: (size, mtime_ns)} before running so reused VMs pull only new/modified files."""
        remote_roots = [r.strip("/") for r, _ in pull_specs]
        snap_py = f"""
import json, os
from pathlib import Path

workdir = Path({REMOTE_WORKDIR!r})
roots = {remote_roots!r}
snap = {{}}
for rel in roots:
    src = workdir / rel
    if not src.exists():
        continue
    if src.is_file():
        st = src.stat()
        snap[rel] = [st.st_size, int(st.st_mtime_ns)]
    elif src.is_dir():
        for r_dir, dirs, files in os.walk(src):
            dirs[:] = [d for d in sorted(dirs) if d not in ("__pycache__", ".git")]
            for fn in sorted(files):
                if fn == ".DS_Store" or fn.endswith(".pyc") or ".colab_pull_" in fn:
                    continue
                fp = Path(r_dir) / fn
                st = fp.stat()
                snap[fp.relative_to(workdir).as_posix()] = [st.st_size, int(st.st_mtime_ns)]
print("PRE_SNAPSHOT_JSON:" + json.dumps(snap), flush=True)
"""
        for attempt in range(3):
            rc, out = self._run_exec_file(snap_py, idle_timeout=60.0, wall_timeout=90.0, stream=False)
            if rc == 0:
                for line in out.splitlines():
                    if line.startswith("PRE_SNAPSHOT_JSON:"):
                        raw = json.loads(line[len("PRE_SNAPSHOT_JSON:"):])
                        return {k: (int(v[0]), int(v[1])) for k, v in raw.items()}
            if attempt < 2:
                time.sleep(2.0 * (attempt + 1))
        log("WARNING: pre_snapshot failed after 3 attempts; pull will include all files in pull_specs.", self.log_fp)
        return {}

    def stop(self, *, quiet: bool = False) -> None:
        if not self.provisioned:
            return
        for attempt in range(2):
            rc, out, err = self._run_cmd_capture(["stop", "-s", self.session], timeout=30.0)
            if rc == 0:
                if not quiet:
                    log(f"Stopped session '{self.session}'.", self.log_fp)
                self.provisioned = False
                return
            msg = (out + " " + err).strip()
            if "not found" in msg.lower() or "no active" in msg.lower():
                self.provisioned = False
                return
            if attempt == 0:
                time.sleep(2.0)
        if not quiet:
            log(f"WARNING: stop -s {self.session} returned rc={rc}: {(err or out).strip()[:200]}", self.log_fp)

    def _copy_worker_config(self, worker_cfg: Path) -> None:
        """Atomically snapshot main --config JSON to an isolated per-worker config (0o600)."""
        src = Path(self.config_path)
        if not src.is_file():
            return
        data = src.read_bytes()
        tmp = worker_cfg.parent / f".{worker_cfg.name}.tmp.{threading.get_ident()}"
        fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(data)
            os.replace(tmp, worker_cfg)
        finally:
            try:
                if tmp.exists():
                    tmp.unlink()
            except OSError:
                pass

    def upload_file_chunked(
        self,
        local_path: Path,
        remote_final_path: str,
        *,
        workers: int = 1,
        keepalive_every: int | None = None,
    ) -> None:
        """Upload local_path using chunked transfers, periodic kernel keepalive, and SHA-256 verification."""
        total_size = local_path.stat().st_size
        expected_sha = sha256_file(local_path)
        t0 = time.perf_counter()
        eff_chunk_mb = max(1, self.chunk_bytes // (1024 * 1024))
        up_timeout = max(120.0, 15.0 * eff_chunk_mb)

        if total_size <= self.chunk_bytes:
            self._upload_one_with_retry(local_path, remote_final_path, timeout=up_timeout)
            log(
                f"Uploaded {local_path.name} ({total_size / (1024**2):.2f} MB, 1 chunk) "
                f"in {time.perf_counter() - t0:.1f}s",
                self.log_fp,
            )
            return

        total_chunks = (total_size + self.chunk_bytes - 1) // self.chunk_bytes
        total_mb = total_size / (1024**2)
        n_workers = max(1, min(int(workers), total_chunks))
        part_remote_paths = [f"{remote_final_path}.part{i:04d}" for i in range(total_chunks)]
        tmp_dir = Path(tempfile.mkdtemp(prefix="colab_up_"))
        try:
            # Each worker thread gets its own isolated copy of --config JSON so parallel
            # `colab upload` processes NEVER contend on colab-cli's SQLite `<config>.lock`!
            worker_cfgs: list[Path] = []
            for w in range(n_workers):
                wcfg = tmp_dir / f"worker_cfg_{w}.json"
                if n_workers > 1 and Path(self.config_path).is_file():
                    self._copy_worker_config(wcfg)
                worker_cfgs.append(wcfg)

            def _upload_chunk(part_idx: int, part_local: Path, part_remote: str, sz: int) -> int:
                wcfg = worker_cfgs[part_idx % n_workers]
                cfg_override = str(wcfg) if (n_workers > 1 and wcfg.is_file()) else None
                try:
                    self._upload_one_with_retry(
                        part_local,
                        part_remote,
                        timeout=up_timeout,
                        config_override=cfg_override,
                        refresh_cfg_path=wcfg if cfg_override else None,
                    )
                    return sz
                finally:
                    part_local.unlink(missing_ok=True)

            completed = 0
            up_bytes = 0
            last_ping_t = t0
            max_in_flight = 1 if n_workers == 1 else max(2, n_workers * 2)
            log_every = 10 if total_chunks >= 40 else 5
            eff_keepalive = keepalive_every if keepalive_every is not None else max(10, int(160 // eff_chunk_mb))

            with open(local_path, "rb") as f, ThreadPoolExecutor(max_workers=n_workers) as pool:
                in_flight: set = set()
                next_idx = 0
                eof = False

                def _drain_done(done_futs: set) -> None:
                    nonlocal completed, up_bytes, last_ping_t
                    for fut in done_futs:
                        up_bytes += fut.result()
                        completed += 1
                        if (completed % log_every == 0) or (completed == total_chunks):
                            dt = max(0.01, time.perf_counter() - t0)
                            up_mb = up_bytes / (1024**2)
                            log(
                                f"Uploaded chunk {completed}/{total_chunks} "
                                f"({up_mb:.1f}/{total_mb:.1f} MB, {dt:.1f}s, {up_mb / dt:.1f} MB/s, {n_workers}w)",
                                self.log_fp,
                            )
                        need_ping = (
                            completed < total_chunks
                            and eff_keepalive > 0
                            and (
                                (completed % eff_keepalive == 0)
                                or (time.perf_counter() - last_ping_t >= 180.0)
                            )
                        )
                        if need_ping:
                            if self.ping_kernel(f"up_{completed}"):
                                last_ping_t = time.perf_counter()
                                if n_workers > 1 and Path(self.config_path).is_file():
                                    for wcfg in worker_cfgs:
                                        self._copy_worker_config(wcfg)

                try:
                    while not eof or in_flight:
                        while not eof and len(in_flight) < max_in_flight:
                            buf = f.read(self.chunk_bytes)
                            if not buf:
                                eof = True
                                break
                            idx = next_idx
                            next_idx += 1
                            part_local = tmp_dir / f"part_{idx:04d}.bin"
                            part_local.write_bytes(buf)
                            in_flight.add(
                                pool.submit(_upload_chunk, idx, part_local, part_remote_paths[idx], len(buf))
                            )
                        if in_flight:
                            done, in_flight = wait(in_flight, return_when=FIRST_COMPLETED)
                            _drain_done(done)
                except Exception:
                    for fut in in_flight:
                        fut.cancel()
                    raise

            # Reassemble & SHA-256 verify on VM (idempotent: only deletes .part* AFTER SHA-256 passes)
            reassemble_code = f"""
import hashlib, os, sys
parts = {part_remote_paths!r}
out_path = {remote_final_path!r}
expected = {expected_sha!r}
h = hashlib.sha256()
with open(out_path, "wb") as out_f:
    for p in parts:
        with open(p, "rb") as in_f:
            while True:
                b = in_f.read(4 * 1024 * 1024)
                if not b:
                    break
                h.update(b)
                out_f.write(b)
actual = h.hexdigest()
if actual != expected:
    try:
        os.remove(out_path)
    except OSError:
        pass
    print(f"SHA256 MISMATCH: {{actual}} != {{expected}}", file=sys.stderr)
    sys.exit(2)
for p in parts:
    try:
        os.remove(p)
    except OSError:
        pass
print(f"UPLOAD_REASSEMBLED_OK {{len(parts)}} parts sha256={{actual[:12]}}", flush=True)
"""
            rc, out = 1, ""
            for attempt in range(3):
                rc, out = self._run_exec_file(reassemble_code, idle_timeout=180.0, wall_timeout=360.0, stream=False)
                if rc == 0 and "UPLOAD_REASSEMBLED_OK" in out:
                    break
                if attempt < 2:
                    time.sleep(2.0 * (attempt + 1))
            if rc != 0 or "UPLOAD_REASSEMBLED_OK" not in out:
                raise RuntimeError(f"Remote bundle reassembly failed (rc={rc}): {out}")
            total_dt = max(0.01, time.perf_counter() - t0)
            log(
                f"Uploaded {local_path.name} ({total_mb:.2f} MB, "
                f"{len(part_remote_paths)} chunks, {n_workers}w, {total_mb / total_dt:.1f} MB/s, "
                f"sha256={expected_sha[:12]}) in {total_dt:.1f}s",
                self.log_fp,
            )
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def _upload_one_with_retry(
        self,
        local_path: Path,
        remote_path: str,
        retries: int = 6,
        timeout: float = 150.0,
        config_override: str | None = None,
        refresh_cfg_path: Path | None = None,
    ) -> None:
        last_err = ""
        for attempt in range(retries):
            rc, out, err = self._run_cmd_capture(
                ["upload", "-s", self.session, str(local_path), remote_path],
                timeout=timeout,
                config_override=config_override,
            )
            if rc == 0:
                return
            last_err = (err or out or f"rc={rc}").strip()
            if attempt + 1 < retries:
                log(
                    f"Upload chunk retry ({attempt + 1}/{retries}) for {Path(remote_path).name}: {last_err[:120]}",
                    self.log_fp,
                )
                if refresh_cfg_path is not None:
                    try:
                        self._copy_worker_config(refresh_cfg_path)
                    except Exception:
                        pass
                time.sleep(2.0 * (attempt + 1) + random.uniform(0.0, 1.5))
        raise RuntimeError(f"colab upload failed for {remote_path}: {last_err}")

    def _download_one_with_retry(
        self,
        remote_path: str,
        local_path: Path,
        retries: int = 6,
        timeout: float = 150.0,
        config_override: str | None = None,
        refresh_cfg_path: Path | None = None,
    ) -> None:
        last_err = ""
        for attempt in range(retries):
            if local_path.exists():
                try:
                    local_path.unlink()
                except OSError:
                    pass
            rc, out, err = self._run_cmd_capture(
                ["download", "-s", self.session, remote_path, str(local_path)],
                timeout=timeout,
                config_override=config_override,
            )
            if rc == 0 and local_path.exists():
                return
            last_err = (err or out or f"rc={rc}").strip()
            if attempt + 1 < retries:
                log(
                    f"Download chunk retry ({attempt + 1}/{retries}) for {Path(remote_path).name}: {last_err[:120]}",
                    self.log_fp,
                )
                if refresh_cfg_path is not None:
                    try:
                        self._copy_worker_config(refresh_cfg_path)
                    except Exception:
                        pass
                time.sleep(2.0 * (attempt + 1) + random.uniform(0.0, 1.5))
        raise RuntimeError(f"colab download failed for {remote_path}: {last_err}")

    def setup_remote_env(
        self,
        *,
        remote_bundle_path: str | None,
        bundle_sha256: str | None,
        pip_packages: list[str],
        hf_backbones: list[tuple[str, str]],
        clean_workdir: bool = True,
    ) -> None:
        """Extract bundle, install missing packages, and prefetch HF backbones via detached VM process.

        Running setup detached with stateless polling makes both transient WSS blips and multi-GB
        LLM HF downloads (e.g. 8–16 GB Qwen3-4B/8B) 100% immune to Colab's ~7-minute WebSocket drop.
        """
        setup_prefix = f"/content/_colab_setup_{self.session}"
        setup_script = f"{setup_prefix}.py"
        setup_log = f"{setup_prefix}.log"
        setup_rc = f"{setup_prefix}.rc"
        setup_pid = f"{setup_prefix}.pid"

        setup_body = f"""#!/usr/bin/env python3
import importlib.util, json, os, shutil, subprocess, sys, tarfile, time
from pathlib import Path

workdir = Path({REMOTE_WORKDIR!r})
remote_bundle = {remote_bundle_path!r}
bundle_sha = {bundle_sha256!r}
clean_workdir = {clean_workdir!r}
rc_path = Path({setup_rc!r})

def _write_rc(code: int) -> None:
    tmp = Path(str(rc_path) + ".tmp")
    tmp.write_text(f"{{code}}\\n", encoding="utf-8")
    tmp.replace(rc_path)

def _has_complete_weights(dst: Path) -> bool:
    if not (dst.is_dir() and (dst / "config.json").is_file()):
        return False
    idx_f = dst / "model.safetensors.index.json"
    if idx_f.is_file():
        try:
            idx = json.loads(idx_f.read_text(encoding="utf-8"))
            needed = set((idx.get("weight_map") or {{}}).values())
            return bool(needed) and all((dst / f).is_file() for f in needed)
        except Exception:
            return False
    return any(dst.glob("*.safetensors")) or (dst / "pytorch_model.bin").is_file()

def _is_standard_zh_bert(dst: Path) -> bool:
    for m in ("vocab.json", "merges.txt", "spm.model", "sentencepiece.bpe.model", "tokenizer.model"):
        if (dst / m).exists():
            return False
    cfg_p = dst / "config.json"
    if cfg_p.is_file():
        try:
            c = json.loads(cfg_p.read_text(encoding="utf-8"))
            if str(c.get("model_type", "")).lower() not in ("bert", "electra", "albert"):
                return False
            if int(c.get("vocab_size", 0)) != 21128:
                return False
            return True
        except Exception:
            return False
    return False

try:
    if remote_bundle:
        if clean_workdir and workdir.exists():
            shutil.rmtree(workdir)
        workdir.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        with tarfile.open(remote_bundle, "r:*") as tf:
            if sys.version_info >= (3, 12):
                tf.extractall(str(workdir), filter="data")
            else:
                tf.extractall(str(workdir))
        os.remove(remote_bundle)
        if bundle_sha:
            (workdir / ".colab_bundle_sha256").write_text(bundle_sha + "\\n", encoding="utf-8")
        mode_tag = "clean" if clean_workdir else "overlay"
        print(f"[vm] Extracted bundle ({{mode_tag}}) -> {{workdir}} in {{time.perf_counter() - t0:.1f}}s", flush=True)
    else:
        workdir.mkdir(parents=True, exist_ok=True)
        print(f"[vm] Reusing fresh bundle already extracted at {{workdir}}", flush=True)

    # Ensure standard v12..v18 output directories exist
    for rel_dir in (
        "checkpoints_v12_exp",
        "reports/v12_exp",
        "checkpoints_v13_exp",
        "onnx_v13_exp",
        "reports/v13_exp",
        "checkpoints_v14_exp",
        "onnx_v14_exp",
        "reports/v14_exp",
        "checkpoints_v15_exp",
        "onnx_v15_exp",
        "reports/v15_nextgen",
        "checkpoints_v16_exp",
        "onnx_v16_exp",
        "reports/v16_chat",
        "checkpoints_v17_exp",
        "onnx_v17_exp",
        "reports/v17_frontier",
        "checkpoints_v18_exp",
        "onnx_v18_exp",
        "reports/v18_frontier",
    ):
        (workdir / rel_dir).mkdir(parents=True, exist_ok=True)

    # Install only missing Python packages fast via uv (fallback pip)
    pkgs = {pip_packages!r}
    if pkgs:
        missing_pkgs = [
            p for p in pkgs
            if any(ch in p for ch in ("=", "<", ">", "[", "/"))
            or importlib.util.find_spec(p.replace("-", "_")) is None
        ]
        if missing_pkgs:
            t1 = time.perf_counter()
            uv = shutil.which("uv")
            cmd = [uv, "pip", "install", "--system", "--quiet"] + missing_pkgs if uv else [sys.executable, "-m", "pip", "install", "-q"] + missing_pkgs
            print(f"[vm] Installing packages: {{', '.join(missing_pkgs)}} ...", flush=True)
            subprocess.run(cmd, check=True)
            print(f"[vm] Installed packages in {{time.perf_counter() - t1:.1f}}s", flush=True)
        else:
            print(f"[vm] All requested packages already installed: {{', '.join(pkgs)}}", flush=True)

    # Prefetch HF backbones directly over Colab's high-speed network (skip if already complete on reused VM)
    backbones = {hf_backbones!r}
    if backbones:
        from huggingface_hub import snapshot_download
        for local_rel, repo_id in backbones:
            dst = workdir / local_rel
            if _has_complete_weights(dst):
                print(f"[vm] Reusing cached HF backbone {{local_rel}} ({{repo_id}})", flush=True)
                continue
            t2 = time.perf_counter()
            print(f"[vm] Prefetching HF backbone {{repo_id}} -> {{local_rel}} ...", flush=True)
            snapshot_download(
                repo_id=repo_id,
                local_dir=str(dst),
                ignore_patterns=["*.h5", "*.ot", "*.msgpack", "flax_model*", "tf_model*", "rust_model*"],
            )
            vocab_p = dst / "vocab.txt"
            pristine = workdir / "checkpoints" / "yanwai-v10-tiny" / "vocab.txt"
            if not vocab_p.exists() and pristine.exists() and _is_standard_zh_bert(dst):
                shutil.copy2(pristine, vocab_p)
            print(f"[vm] Ready {{local_rel}} in {{time.perf_counter() - t2:.1f}}s", flush=True)

    _write_rc(0)
except Exception:
    import traceback
    traceback.print_exc()
    _write_rc(1)
    sys.exit(1)
"""

        launch_setup_py = f"""
import os, subprocess, sys
from pathlib import Path

for p in ({setup_log!r}, {setup_rc!r}, {setup_rc!r} + ".tmp", {setup_pid!r}):
    try:
        os.remove(p)
    except OSError:
        pass

Path({setup_script!r}).write_text({setup_body!r}, encoding="utf-8")
log_f = open({setup_log!r}, "wb")
proc = subprocess.Popen(
    [sys.executable, {setup_script!r}],
    cwd="/content",
    stdin=subprocess.DEVNULL,
    stdout=log_f,
    stderr=subprocess.STDOUT,
    start_new_session=True,
    close_fds=True,
)
log_f.close()
Path({setup_pid!r}).write_text(str(proc.pid), encoding="utf-8")
print(f"DETACHED_SETUP_STARTED pid={{proc.pid}}", flush=True)
"""
        rc_launch, out_launch = 1, ""
        for attempt in range(3):
            rc_launch, out_launch = self._run_exec_file(
                launch_setup_py, idle_timeout=60.0, wall_timeout=120.0, stream=False
            )
            if rc_launch == 0 and "DETACHED_SETUP_STARTED" in out_launch:
                break
            log(f"Transient setup launch error ({attempt + 1}/3, rc={rc_launch}); retrying...", self.log_fp)
            if attempt < 2:
                time.sleep(2.0 * (attempt + 1))
        if rc_launch != 0 or "DETACHED_SETUP_STARTED" not in out_launch:
            raise RuntimeError(f"Failed to launch detached remote setup (rc={rc_launch}): {out_launch[:240]}")

        import base64

        t_start = time.perf_counter()
        offset = 0
        errs = 0
        poll_idx = 0
        missing_pid = 0
        while True:
            if time.perf_counter() - t_start > 2400.0:
                raise RuntimeError("Detached remote setup exceeded 2400s wall timeout")
            sleep_s = (1.0, 2.0, 3.0)[poll_idx] if poll_idx < 3 else 5.0
            time.sleep(sleep_s)
            poll_idx += 1

            poll_setup_py = f"""
import base64, json, os
from pathlib import Path

log_p = Path({setup_log!r})
rc_p = Path({setup_rc!r})
pid_p = Path({setup_pid!r})
offset = {offset!r}

chunk_b = b""
file_size = 0
if log_p.exists():
    file_size = log_p.stat().st_size
    if file_size > offset:
        with open(log_p, "rb") as f:
            f.seek(offset)
            chunk_b = f.read(256 * 1024)
new_offset = offset + len(chunk_b)
has_more = file_size > new_offset

done = False
rc = None
if rc_p.exists():
    txt = rc_p.read_text(encoding="utf-8", errors="ignore").strip()
    if txt:
        done = True
        try:
            rc = int(txt.splitlines()[0].strip())
        except ValueError:
            rc = 1

alive = False
if not done and pid_p.exists():
    try:
        pid = int(pid_p.read_text(encoding="utf-8").strip())
        os.kill(pid, 0)
        stat_p = Path(f"/proc/{{pid}}/stat")
        if stat_p.exists():
            st = stat_p.read_text(encoding="utf-8", errors="ignore")
            rp = st.rfind(")")
            alive = (st[rp + 2 : rp + 3] if rp != -1 else "") != "Z"
        else:
            alive = True
    except Exception:
        alive = False

print("SETUP_POLL_JSON:" + json.dumps({{
    "offset": new_offset,
    "has_more": has_more,
    "done": done,
    "rc": rc,
    "alive": alive,
    "chunk_b64": base64.b64encode(chunk_b).decode("ascii") if chunk_b else "",
}}), flush=True)
"""
            prc, pout = self._run_exec_file(poll_setup_py, idle_timeout=45.0, wall_timeout=75.0, stream=False)
            parsed = None
            for line in pout.splitlines():
                if line.startswith("SETUP_POLL_JSON:"):
                    try:
                        parsed = json.loads(line[len("SETUP_POLL_JSON:"):])
                    except json.JSONDecodeError:
                        parsed = None
                    break
            if prc != 0 or parsed is None:
                errs += 1
                err_snip = pout.strip().splitlines()[-1] if pout.strip() else f"rc={prc}"
                log(f"Transient setup poll error ({errs}/12): {err_snip[:160]}", self.log_fp)
                if errs >= 12:
                    raise RuntimeError("Lost contact with Colab VM during setup after 12 consecutive poll errors")
                time.sleep(3.0)
                continue
            errs = 0
            if parsed.get("chunk_b64"):
                txt = base64.b64decode(parsed["chunk_b64"]).decode("utf-8", errors="replace")
                sys.stdout.write(txt)
                sys.stdout.flush()
                if self.log_fp is not None:
                    self.log_fp.write(txt)
                    self.log_fp.flush()
            offset = int(parsed.get("offset", offset))
            if parsed.get("has_more"):
                poll_idx = 0
                continue
            if parsed.get("done"):
                final_rc = int(parsed.get("rc") if parsed.get("rc") is not None else 1)
                if final_rc != 0:
                    raise RuntimeError(f"Remote environment setup failed (rc={final_rc})")
                return
            if not parsed.get("alive"):
                missing_pid += 1
                if missing_pid >= 2:
                    raise RuntimeError("Remote setup process disappeared without writing .rc")
            else:
                missing_pid = 0

    def run_remote_command(
        self,
        shell_cmd: str,
        *,
        env_vars: dict[str, str],
        idle_timeout: float,
        wall_timeout: float,
        t4_fp16_shim: bool = True,
        poll_interval: float = 15.0,
    ) -> int:
        """Launch command as a detached daemon on the VM and poll incrementally via short execs.

        Google Colab's reverse proxy drops long-lived Jupyter WebSockets after ~7 minutes.
        Running the job detached (`start_new_session=True`, writing stdout/stderr to a log file
        and exit code to an `.rc` file) and polling with ~1s stateless `colab exec` calls makes
        multi-hour training runs 100% immune to WebSocket drops, refreshes expiring proxy tokens
        automatically, and keeps Colab's activity-based liveness timer active.
        """
        job_prefix = f"/content/_colab_job_{self.session}"
        log_path = f"{job_prefix}.log"
        rc_path = f"{job_prefix}.rc"
        pid_path = f"{job_prefix}.pid"
        tok_path = f"{job_prefix}.tok"
        sh_path = f"{job_prefix}.sh"
        job_token = f"{os.getpid()}_{time.time_ns()}"

        wrapper_script = (
            "#!/usr/bin/env bash\n"
            "set -o pipefail\n"
            f"cd {shlex.quote(REMOTE_WORKDIR)}\n"
            "(\n"
            f"{shell_cmd}\n"
            ")\n"
            "__RC=$?\n"
            f"echo \"$__RC\" > {shlex.quote(rc_path + '.tmp')}\n"
            f"mv {shlex.quote(rc_path + '.tmp')} {shlex.quote(rc_path)}\n"
        )

        launch_py = f"""
import os, subprocess, sys
from pathlib import Path

tok_p = Path({tok_path!r})
pid_p = Path({pid_path!r})
if (
    tok_p.exists()
    and tok_p.read_text(encoding="utf-8", errors="ignore").strip() == {job_token!r}
    and pid_p.exists()
):
    prev_pid = pid_p.read_text(encoding="utf-8", errors="ignore").strip()
    print(f"DETACHED_JOB_STARTED pid={{prev_pid}} (already_started)", flush=True)
    sys.exit(0)

workdir = Path({REMOTE_WORKDIR!r})
os.chdir(str(workdir))
env = os.environ.copy()
env["PYTHONUNBUFFERED"] = "1"
py_paths = [str(workdir)]

if {t4_fp16_shim!r}:
    try:
        import torch
        if torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] < 8:
            shim_dir = Path("/tmp/colab_v12_t4_shim")
            shim_dir.mkdir(parents=True, exist_ok=True)
            (shim_dir / "sitecustomize.py").write_text(
                "import os\\n"
                "if os.environ.get('YANWAI_T4_FP16_SHIM') == '1':\\n"
                "    try:\\n"
                "        import torch\\n"
                "        if torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] < 8:\\n"
                "            _orig_bf16 = torch.cuda.is_bf16_supported\\n"
                "            torch.cuda.is_bf16_supported = lambda including_emulation=False: _orig_bf16(including_emulation=False)\\n"
                "    except Exception:\\n"
                "        pass\\n",
                encoding="utf-8",
            )
            py_paths.insert(0, str(shim_dir))
            env["YANWAI_T4_FP16_SHIM"] = "1"
            print("[vm] Enabled T4 native-FP16 shim (SM < 8.0: avoids 6x slower emulated BF16)", flush=True)
    except Exception:
        pass

if env.get("PYTHONPATH"):
    py_paths.append(env["PYTHONPATH"])
env["PYTHONPATH"] = ":".join(py_paths)
if {self.assigned_gpu!r}:
    env["COLAB_ASSIGNED_GPU"] = {self.assigned_gpu!r}
env.update({env_vars!r})

for p in ({log_path!r}, {rc_path!r}, {rc_path!r} + ".tmp", {pid_path!r}, {tok_path!r}):
    try:
        os.remove(p)
    except OSError:
        pass

Path({sh_path!r}).write_text({wrapper_script!r}, encoding="utf-8")
os.chmod({sh_path!r}, 0o755)

log_f = open({log_path!r}, "wb")
proc = subprocess.Popen(
    ["bash", {sh_path!r}],
    cwd=str(workdir),
    env=env,
    stdin=subprocess.DEVNULL,
    stdout=log_f,
    stderr=subprocess.STDOUT,
    start_new_session=True,
    close_fds=True,
)
log_f.close()
Path({pid_path!r}).write_text(str(proc.pid), encoding="utf-8")
Path({tok_path!r}).write_text({job_token!r}, encoding="utf-8")
print(f"DETACHED_JOB_STARTED pid={{proc.pid}}", flush=True)
"""
        log(f"Launching detached remote job in {REMOTE_WORKDIR}: {shell_cmd}", self.log_fp)
        rc_launch, out_launch = 1, ""
        for attempt in range(4):
            rc_launch, out_launch = self._run_exec_file(
                launch_py,
                idle_timeout=60.0,
                wall_timeout=120.0,
                stream=True,
            )
            if rc_launch == 0 and "DETACHED_JOB_STARTED" in out_launch:
                break
            log(f"Transient job launch error ({attempt + 1}/4, rc={rc_launch}); retrying...", self.log_fp)
            if attempt < 3:
                time.sleep(2.0 * (attempt + 1))
        if rc_launch != 0 or "DETACHED_JOB_STARTED" not in out_launch:
            raise RuntimeError(f"Failed to launch detached remote job (rc={rc_launch})")

        import base64

        t_start = time.perf_counter()
        offset = 0
        consecutive_errors = 0
        max_consecutive_errors = 15
        poll_idx = 0
        last_output_t = t_start
        missing_pid_grace = 0

        while True:
            elapsed = time.perf_counter() - t_start
            if elapsed > wall_timeout:
                log(
                    f"ERROR: Detached remote job exceeded wall timeout ({wall_timeout:.0f}s).",
                    self.log_fp,
                )
                return 124

            if idle_timeout > 0 and (time.perf_counter() - last_output_t) > idle_timeout:
                log(
                    f"ERROR: Detached remote job exceeded idle timeout ({idle_timeout:.0f}s with no output).",
                    self.log_fp,
                )
                return 124

            # Fast initial ticks (2s, 4s, 8s) so short scripts return quickly, then poll_interval
            if poll_idx == 0:
                sleep_s = min(2.0, poll_interval)
            elif poll_idx == 1:
                sleep_s = min(4.0, poll_interval)
            elif poll_idx == 2:
                sleep_s = min(8.0, poll_interval)
            else:
                jitter = random.uniform(-1.5, 1.5) if poll_interval >= 5.0 else 0.0
                sleep_s = max(1.0, poll_interval + jitter)
            time.sleep(sleep_s)
            poll_idx += 1

            poll_py = f"""
import base64, json, os
from pathlib import Path

log_p = Path({log_path!r})
rc_p = Path({rc_path!r})
pid_p = Path({pid_path!r})
offset = {offset!r}
max_read = 512 * 1024

chunk_b = b""
file_size = 0
if log_p.exists():
    file_size = log_p.stat().st_size
    if file_size > offset:
        with open(log_p, "rb") as f:
            f.seek(offset)
            chunk_b = f.read(max_read)
new_offset = offset + len(chunk_b)
has_more = file_size > new_offset

done = False
rc = None
if rc_p.exists():
    txt = rc_p.read_text(encoding="utf-8", errors="ignore").strip()
    if txt:
        done = True
        try:
            rc = int(txt.splitlines()[0].strip())
        except ValueError:
            rc = 1

alive = False
if not done and pid_p.exists():
    try:
        pid = int(pid_p.read_text(encoding="utf-8").strip())
        os.kill(pid, 0)
        stat_p = Path(f"/proc/{{pid}}/stat")
        if stat_p.exists():
            st = stat_p.read_text(encoding="utf-8", errors="ignore")
            rp = st.rfind(")")
            state_ch = st[rp + 2 : rp + 3] if rp != -1 else ""
            alive = state_ch != "Z"
        else:
            alive = True
    except Exception:
        alive = False

payload = {{
    "offset": new_offset,
    "has_more": has_more,
    "done": done,
    "rc": rc,
    "alive": alive,
    "chunk_b64": base64.b64encode(chunk_b).decode("ascii") if chunk_b else "",
}}
print("POLL_JSON:" + json.dumps(payload), flush=True)
"""
            p_rc, p_out = self._run_exec_file(
                poll_py,
                idle_timeout=45.0,
                wall_timeout=75.0,
                stream=False,
            )
            parsed = None
            for line in p_out.splitlines():
                if line.startswith("POLL_JSON:"):
                    try:
                        parsed = json.loads(line[len("POLL_JSON:"):])
                    except json.JSONDecodeError:
                        parsed = None
                    break

            if p_rc != 0 or parsed is None:
                consecutive_errors += 1
                err_snip = p_out.strip().splitlines()[-1] if p_out.strip() else f"rc={p_rc}"
                log(
                    f"Transient poll error ({consecutive_errors}/{max_consecutive_errors}): {err_snip[:160]}",
                    self.log_fp,
                )
                if consecutive_errors >= max_consecutive_errors:
                    raise RuntimeError(
                        f"Lost contact with Colab VM after {max_consecutive_errors} consecutive poll failures"
                    )
                time.sleep(5.0)
                continue

            consecutive_errors = 0
            b64_data = parsed.get("chunk_b64") or ""
            if b64_data:
                text = base64.b64decode(b64_data).decode("utf-8", errors="replace")
                sys.stdout.write(text)
                sys.stdout.flush()
                if self.log_fp is not None:
                    self.log_fp.write(text)
                    self.log_fp.flush()
                last_output_t = time.perf_counter()
            offset = int(parsed.get("offset", offset))

            # If >512KB of output accumulated, drain immediately on next tick
            if parsed.get("has_more"):
                poll_idx = 0
                continue

            if parsed.get("done"):
                final_rc = int(parsed.get("rc") if parsed.get("rc") is not None else 1)
                log(
                    f"Detached remote job finished with rc={final_rc} in {time.perf_counter() - t_start:.1f}s",
                    self.log_fp,
                )
                return final_rc

            if not parsed.get("alive"):
                missing_pid_grace += 1
                if missing_pid_grace >= 2:
                    log(
                        f"WARNING: Detached remote job PID disappeared without writing .rc (likely OOM/SIGKILL) after {time.perf_counter() - t_start:.1f}s",
                        self.log_fp,
                    )
                    return 137
            else:
                missing_pid_grace = 0

    def pull_outputs(
        self,
        pull_specs: list[tuple[str, str]],
        *,
        repo_root: Path,
        fix_vocab: bool = True,
        pre_snapshot: dict[str, tuple[int, int]] | None = None,
        exclude_fp32_onnx: bool = True,
        protect_v12: bool = False,
        protect_v13: bool = False,
        protect_v14: bool = False,
        protect_v15: bool = False,
        protect_v16: bool = False,
        protect_v17: bool = False,
        download_workers: int = 1,
        pull_chunk_mb: int | None = None,
    ) -> list[str]:
        """Repair vocab.txt on VM, pack uncompressed .tar detached (WebSocket-safe), download chunked, verify & extract."""
        if not pull_specs:
            return []

        eff_pull_mb = max(1, int(pull_chunk_mb)) if pull_chunk_mb is not None else max(1, self.chunk_bytes // (1024 * 1024))
        pull_chunk_bytes = eff_pull_mb * 1024 * 1024
        dl_timeout = max(120.0, 15.0 * eff_pull_mb)

        # Validate all local destination paths BEFORE touching anything
        validated_specs: list[tuple[str, str]] = []
        for remote_rel, local_rel in pull_specs:
            r_clean = remote_rel.strip("/")
            l_clean = validate_safe_local_pull_rel(
                local_rel,
                protect_v12=protect_v12,
                protect_v13=protect_v13,
                protect_v14=protect_v14,
                protect_v15=protect_v15,
                protect_v16=protect_v16,
                protect_v17=protect_v17,
            ).as_posix()
            validated_specs.append((r_clean, l_clean))

        pre_snap_jsonable = {k: [v[0], v[1]] for k, v in (pre_snapshot or {}).items()}
        stage_prefix = f"/content/_colab_pull_{self.session}"
        pack_script_path = f"{stage_prefix}_pack.py"
        pack_log_path = f"{stage_prefix}_pack.log"
        pack_rc_path = f"{stage_prefix}_pack.rc"
        pack_pid_path = f"{stage_prefix}_pack.pid"
        manifest_path = f"{stage_prefix}_manifest.json"

        pack_script_body = f"""#!/usr/bin/env python3
import glob, hashlib, json, os, sys, tarfile, time
from pathlib import Path

workdir = Path({REMOTE_WORKDIR!r})
sys.path.insert(0, str(workdir / "scripts" / "colab_v12"))
specs = {validated_specs!r}
fix_vocab = {fix_vocab!r}
chunk_bytes = {pull_chunk_bytes!r}
stage_prefix = {stage_prefix!r}
pre_snap = {pre_snap_jsonable!r}
exclude_fp32_onnx = {exclude_fp32_onnx!r}
manifest_path = Path({manifest_path!r})
rc_path = Path({pack_rc_path!r})

def _write_rc(code: int) -> None:
    tmp = Path(str(rc_path) + ".tmp")
    tmp.write_text(f"{{code}}\\n", encoding="utf-8")
    tmp.replace(rc_path)

try:
    t0 = time.perf_counter()
    # Clean any stale staging artifacts from an earlier run on a reused VM
    for stale in glob.glob(stage_prefix + ".part*") + [stage_prefix + ".tar", stage_prefix + ".tar.gz"]:
        try:
            os.remove(stale)
        except OSError:
            pass

    if fix_vocab:
        try:
            from ensure_vocab import ensure_vocab_tree
            roots = [workdir / r for r, _ in specs if (workdir / r).exists()]
            actions = ensure_vocab_tree(roots, pristine_vocab=workdir / "checkpoints" / "yanwai-v10-tiny" / "vocab.txt")
            for a in actions:
                print(f"[vm] [ensure_vocab] {{a}}", flush=True)
        except Exception as exc:
            print(f"[vm] WARNING: ensure_vocab failed: {{exc}}", flush=True)

    def _skip_file(fn: str) -> bool:
        if fn in (".DS_Store",) or fn.endswith(".pyc") or ".colab_pull_" in fn:
            return True
        if exclude_fp32_onnx and (fn.endswith(".fp32.onnx") or fn.endswith(".fp32.onnx.data")):
            return True
        return False

    def _changed(fp: Path) -> bool:
        if not pre_snap:
            return True
        rel_k = fp.relative_to(workdir).as_posix()
        prev = pre_snap.get(rel_k)
        if prev is None:
            return True
        st = fp.stat()
        return (st.st_size != prev[0]) or (int(st.st_mtime_ns) != prev[1])

    tar_path = Path(stage_prefix + ".tar")
    file_count = 0
    raw_bytes = 0
    skipped_fp32 = 0
    pulled_roots = []

    # Uncompressed .tar (mode="w"): ~50x faster than gzip for binary .safetensors/.onnx
    with tarfile.open(str(tar_path), mode="w") as tar:
        for remote_rel, local_rel in specs:
            src = workdir / remote_rel
            if not src.exists():
                continue
            if src.is_file():
                if _skip_file(src.name):
                    if exclude_fp32_onnx and src.name.endswith((".fp32.onnx", ".fp32.onnx.data")):
                        skipped_fp32 += 1
                    continue
                if _changed(src):
                    tar.add(str(src), arcname=local_rel, recursive=False)
                    file_count += 1
                    raw_bytes += src.stat().st_size
                    pulled_roots.append(local_rel)
            elif src.is_dir():
                dir_files = 0
                for root, dirs, files in os.walk(src):
                    dirs[:] = [d for d in sorted(dirs) if d not in ("__pycache__", ".git")]
                    for fn in sorted(files):
                        if _skip_file(fn):
                            if exclude_fp32_onnx and fn.endswith((".fp32.onnx", ".fp32.onnx.data")):
                                skipped_fp32 += 1
                            continue
                        fp = Path(root) / fn
                        if not _changed(fp):
                            continue
                        rel_sub = fp.relative_to(src).as_posix()
                        tar.add(str(fp), arcname=f"{{local_rel}}/{{rel_sub}}", recursive=False)
                        file_count += 1
                        dir_files += 1
                        raw_bytes += fp.stat().st_size
                if dir_files > 0:
                    pulled_roots.append(f"{{local_rel}} ({{dir_files}} files)")

    if skipped_fp32 > 0:
        print(f"[vm] Excluded {{skipped_fp32}} *.fp32.onnx file(s) from pull (pass --include-fp32-onnx to override)", flush=True)

    if file_count == 0:
        tar_path.unlink(missing_ok=True)
        manifest_path.write_text(json.dumps({{"empty": True, "files": 0}}), encoding="utf-8")
        _write_rc(0)
        sys.exit(0)

    # Compute SHA-256 and split into chunk_bytes parts in a single streaming pass over tar_path
    tar_size = tar_path.stat().st_size
    h = hashlib.sha256()
    parts = []
    if tar_size <= chunk_bytes:
        with open(tar_path, "rb") as f:
            for b in iter(lambda: f.read(4 * 1024 * 1024), b""):
                h.update(b)
        parts = [str(tar_path)]
    else:
        with open(tar_path, "rb") as f:
            idx = 0
            while True:
                remaining = chunk_bytes
                pp = f"{{stage_prefix}}.part{{idx:04d}}"
                wrote = 0
                with open(pp, "wb") as pf:
                    while remaining > 0:
                        b = f.read(min(4 * 1024 * 1024, remaining))
                        if not b:
                            break
                        h.update(b)
                        pf.write(b)
                        wrote += len(b)
                        remaining -= len(b)
                if wrote == 0:
                    try:
                        os.remove(pp)
                    except OSError:
                        pass
                    break
                parts.append(pp)
                idx += 1
        tar_path.unlink(missing_ok=True)

    sha = h.hexdigest()
    manifest = {{
        "empty": False,
        "format": "tar",
        "files": file_count,
        "raw_mb": round(raw_bytes / (1024**2), 2),
        "tar_mb": round(tar_size / (1024**2), 2),
        "sha256": sha,
        "parts": parts,
        "roots": pulled_roots,
        "pack_sec": round(time.perf_counter() - t0, 2),
    }}
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    print(
        f"[vm] Packed {{file_count}} files ({{manifest['tar_mb']}} MB uncompressed .tar, "
        f"{{len(parts)}} chunk(s)) in {{manifest['pack_sec']}}s",
        flush=True,
    )
    _write_rc(0)
except Exception as exc:
    import traceback
    traceback.print_exc()
    _write_rc(1)
    sys.exit(1)
"""

        launch_pack_py = f"""
import os, subprocess, sys
from pathlib import Path

for p in ({pack_log_path!r}, {pack_rc_path!r}, {pack_rc_path!r} + ".tmp", {pack_pid_path!r}, {manifest_path!r}):
    try:
        os.remove(p)
    except OSError:
        pass

Path({pack_script_path!r}).write_text({pack_script_body!r}, encoding="utf-8")
log_f = open({pack_log_path!r}, "wb")
proc = subprocess.Popen(
    [sys.executable, {pack_script_path!r}],
    cwd={REMOTE_WORKDIR!r},
    stdin=subprocess.DEVNULL,
    stdout=log_f,
    stderr=subprocess.STDOUT,
    start_new_session=True,
    close_fds=True,
)
log_f.close()
Path({pack_pid_path!r}).write_text(str(proc.pid), encoding="utf-8")
print(f"DETACHED_PACK_STARTED pid={{proc.pid}}", flush=True)
"""
        rc_launch, out_launch = 1, ""
        for _attempt in range(3):
            rc_launch, out_launch = self._run_exec_file(
                launch_pack_py, idle_timeout=60.0, wall_timeout=120.0, stream=False
            )
            if rc_launch == 0 and "DETACHED_PACK_STARTED" in out_launch:
                break
            time.sleep(2.0 * (_attempt + 1))
        if rc_launch != 0 or "DETACHED_PACK_STARTED" not in out_launch:
            raise RuntimeError(f"Failed to launch detached remote pull packaging (rc={rc_launch}): {out_launch[:240]}")

        # Poll detached packaging every 1s -> 2s -> 3s -> 5s (immune to Colab 7-min WebSocket drops)
        import base64

        pack_t0 = time.perf_counter()
        pack_offset = 0
        pack_errs = 0
        pack_poll_idx = 0
        manifest: dict[str, Any] | None = None
        missing_pid = 0

        while True:
            if time.perf_counter() - pack_t0 > 1800.0:
                raise RuntimeError("Remote pull packaging exceeded 1800s wall timeout")
            sleep_s = (1.0, 2.0, 3.0)[pack_poll_idx] if pack_poll_idx < 3 else 5.0
            time.sleep(sleep_s)
            pack_poll_idx += 1

            poll_pack_py = f"""
import base64, json, os
from pathlib import Path

log_p = Path({pack_log_path!r})
rc_p = Path({pack_rc_path!r})
pid_p = Path({pack_pid_path!r})
man_p = Path({manifest_path!r})
offset = {pack_offset!r}

chunk_b = b""
if log_p.exists() and log_p.stat().st_size > offset:
    with open(log_p, "rb") as f:
        f.seek(offset)
        chunk_b = f.read(256 * 1024)
new_offset = offset + len(chunk_b)

done = False
rc = None
if rc_p.exists():
    txt = rc_p.read_text(encoding="utf-8", errors="ignore").strip()
    if txt:
        done = True
        try:
            rc = int(txt.splitlines()[0].strip())
        except ValueError:
            rc = 1

alive = False
if not done and pid_p.exists():
    try:
        pid = int(pid_p.read_text(encoding="utf-8").strip())
        os.kill(pid, 0)
        stat_p = Path(f"/proc/{{pid}}/stat")
        if stat_p.exists():
            st = stat_p.read_text(encoding="utf-8", errors="ignore")
            rp = st.rfind(")")
            alive = (st[rp + 2 : rp + 3] if rp != -1 else "") != "Z"
        else:
            alive = True
    except Exception:
        alive = False

man = None
if done and rc == 0 and man_p.exists():
    try:
        man = json.loads(man_p.read_text(encoding="utf-8"))
    except Exception:
        man = None

print("PACK_POLL_JSON:" + json.dumps({{
    "offset": new_offset,
    "done": done,
    "rc": rc,
    "alive": alive,
    "manifest": man,
    "chunk_b64": base64.b64encode(chunk_b).decode("ascii") if chunk_b else "",
}}), flush=True)
"""
            prc, pout = self._run_exec_file(poll_pack_py, idle_timeout=45.0, wall_timeout=75.0, stream=False)
            parsed = None
            for line in pout.splitlines():
                if line.startswith("PACK_POLL_JSON:"):
                    try:
                        parsed = json.loads(line[len("PACK_POLL_JSON:"):])
                    except json.JSONDecodeError:
                        parsed = None
                    break
            if prc != 0 or parsed is None:
                pack_errs += 1
                if pack_errs >= 10:
                    raise RuntimeError("Lost contact with Colab VM during pull packaging after 10 poll errors")
                time.sleep(3.0)
                continue
            pack_errs = 0
            if parsed.get("chunk_b64"):
                txt = base64.b64decode(parsed["chunk_b64"]).decode("utf-8", errors="replace")
                sys.stdout.write(txt)
                sys.stdout.flush()
                if self.log_fp is not None:
                    self.log_fp.write(txt)
                    self.log_fp.flush()
            pack_offset = int(parsed.get("offset", pack_offset))

            if parsed.get("done"):
                final_rc = int(parsed.get("rc") if parsed.get("rc") is not None else 1)
                if final_rc != 0:
                    raise RuntimeError(f"Remote pull packaging failed (rc={final_rc})")
                manifest = parsed.get("manifest")
                break
            if not parsed.get("alive"):
                missing_pid += 1
                if missing_pid >= 2:
                    raise RuntimeError("Remote pull packaging process disappeared without writing .rc")
            else:
                missing_pid = 0

        if manifest is None:
            raise RuntimeError("Missing manifest from remote pull packaging step")
        if manifest.get("empty"):
            log("No output files found in pull paths; nothing to download.", self.log_fp)
            return []

        parts: list[str] = manifest["parts"]
        expected_sha: str = manifest["sha256"]
        total_mb = float(manifest.get("tar_mb", manifest.get("gz_mb", manifest.get("raw_mb", 0.0))))
        tmp_dir = Path(tempfile.mkdtemp(prefix="colab_pull_"))
        local_tar = tmp_dir / "pull.tar"
        t0 = time.perf_counter()
        try:
            if len(parts) == 1:
                self._download_one_with_retry(parts[0], local_tar, timeout=dl_timeout)
            else:
                n_dl_workers = max(1, min(int(download_workers), len(parts)))
                worker_cfgs: list[Path] = []
                for w in range(n_dl_workers):
                    wcfg = tmp_dir / f"dl_worker_cfg_{w}.json"
                    if n_dl_workers > 1 and Path(self.config_path).is_file():
                        self._copy_worker_config(wcfg)
                    worker_cfgs.append(wcfg)

                def _dl_chunk(idx: int, remote_part: str) -> tuple[int, Path, int]:
                    wcfg = worker_cfgs[idx % n_dl_workers]
                    cfg_override = str(wcfg) if (n_dl_workers > 1 and wcfg.is_file()) else None
                    local_part = tmp_dir / f"part_{idx:04d}.bin"
                    self._download_one_with_retry(
                        remote_part,
                        local_part,
                        timeout=dl_timeout,
                        config_override=cfg_override,
                        refresh_cfg_path=wcfg if cfg_override else None,
                    )
                    return idx, local_part, local_part.stat().st_size

                dl_bytes = 0
                completed = 0
                next_submit = 0
                next_write = 0
                ready: dict[int, Path] = {}
                last_ping_t = t0
                max_in_flight = 1 if n_dl_workers == 1 else max(2, n_dl_workers * 2)
                log_every = 10 if len(parts) >= 40 else 5
                ping_every = max(10, int(160 // max(1, eff_pull_mb)))

                with open(local_tar, "wb") as out_f, ThreadPoolExecutor(max_workers=n_dl_workers) as pool:
                    in_flight: set = set()
                    try:
                        while next_submit < len(parts) or in_flight:
                            while next_submit < len(parts) and len(in_flight) < max_in_flight:
                                idx = next_submit
                                next_submit += 1
                                in_flight.add(pool.submit(_dl_chunk, idx, parts[idx]))
                            if in_flight:
                                done, in_flight = wait(in_flight, return_when=FIRST_COMPLETED)
                                for fut in done:
                                    idx, local_part, sz = fut.result()
                                    ready[idx] = local_part
                                    dl_bytes += sz
                                    completed += 1
                                    while next_write in ready:
                                        p_ready = ready.pop(next_write)
                                        with open(p_ready, "rb") as pf:
                                            shutil.copyfileobj(pf, out_f, length=4 * 1024 * 1024)
                                        p_ready.unlink(missing_ok=True)
                                        next_write += 1
                                    if (completed % log_every == 0) or (completed == len(parts)):
                                        dt = max(0.01, time.perf_counter() - t0)
                                        dl_mb = dl_bytes / (1024**2)
                                        log(
                                            f"Downloaded pull chunk {completed}/{len(parts)} "
                                            f"({dl_mb:.1f}/{total_mb:.1f} MB, {dt:.1f}s, {dl_mb / dt:.1f} MB/s, {n_dl_workers}w)",
                                            self.log_fp,
                                        )
                                    if (
                                        completed < len(parts)
                                        and ((completed % ping_every == 0) or (time.perf_counter() - last_ping_t >= 180.0))
                                    ):
                                        if self.ping_kernel(f"dl_{completed}"):
                                            last_ping_t = time.perf_counter()
                                            if n_dl_workers > 1 and Path(self.config_path).is_file():
                                                for wcfg in worker_cfgs:
                                                    self._copy_worker_config(wcfg)
                    except Exception:
                        for fut in in_flight:
                            fut.cancel()
                        raise

            actual_sha = sha256_file(local_tar)
            if actual_sha != expected_sha:
                raise RuntimeError(
                    f"Pulled archive SHA-256 mismatch: {actual_sha} != {expected_sha}"
                )

            # Safe, atomic extraction with strict path validation (supports plain .tar and .tar.gz)
            # Atomic per-file os.replace() prevents partial reads or sibling interference under multi-A100 pulls.
            extracted_files: list[str] = []
            pid = os.getpid()
            with tarfile.open(str(local_tar), "r:*") as tf:
                for member_idx, member in enumerate(tf.getmembers()):
                    if not member.isfile():
                        continue
                    safe_rel = validate_safe_local_pull_rel(member.name, protect_v12=protect_v12)
                    dst = (repo_root / safe_rel).resolve()
                    if repo_root.resolve() not in dst.parents:
                        raise ValueError(f"Refusing path traversal outside repo root: {member.name}")
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    src_f = tf.extractfile(member)
                    if src_f is not None:
                        tmp_dst = dst.parent / f".{dst.name}.colab_pull_{pid}_{member_idx}.tmp"
                        try:
                            with open(tmp_dst, "wb") as out_f:
                                shutil.copyfileobj(src_f, out_f, length=4 * 1024 * 1024)
                            os.replace(tmp_dst, dst)
                        finally:
                            try:
                                if tmp_dst.exists():
                                    tmp_dst.unlink()
                            except OSError:
                                pass
                        extracted_files.append(safe_rel.as_posix())

            # Best-effort cleanup of remote staging chunks so reused --keep VMs stay clean
            cleanup_py = f"""
import glob, os
for p in glob.glob({stage_prefix + '.part*'!r}) + [{stage_prefix + '.tar'!r}, {pack_script_path!r}, {pack_log_path!r}, {pack_rc_path!r}, {pack_pid_path!r}, {manifest_path!r}]:
    try:
        os.remove(p)
    except OSError:
        pass
"""
            try:
                self._run_exec_file(cleanup_py, idle_timeout=30.0, wall_timeout=45.0, stream=False)
            except Exception:
                pass

            # Local belt-and-suspenders vocab.txt verification scoped STRICTLY to directories
            # extracted by THIS run (never scans sibling dirs written concurrently by other A100s!).
            if fix_vocab and extracted_files:
                touched_dirs = sorted({(repo_root / rel).parent.resolve() for rel in extracted_files})
                for d in touched_dirs:
                    if _is_checkpoint_dir(d):
                        act = ensure_vocab_in_dir(d, pristine_vocab=PRISTINE_VOCAB)
                        if act:
                            log(f"[local ensure_vocab] {act}", self.log_fp)

            log(
                f"Pulled {len(extracted_files)} files ({manifest['raw_mb']} MB raw / {total_mb} MB tar, "
                f"{len(parts)} chunk(s), sha256={actual_sha[:12]}) in {time.perf_counter() - t0:.1f}s -> "
                f"{', '.join(manifest['roots'])}",
                self.log_fp,
            )
            return extracted_files
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Reusable Colab GPU job runner for Yanwai v12 R&D.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--gpu", default="A100", choices=["A100", "H100", "L4", "T4", "G4", "CPU"],
                    help="Primary Colab accelerator (default: A100)")
    ap.add_argument("--fallback-gpu", nargs="*", default=[], choices=["A100", "H100", "L4", "T4", "G4", "CPU"],
                    help="Optional fallback GPU(s) if primary fails to allocate")
    ap.add_argument("--attach-gpu", default=None, choices=["A100", "H100", "L4", "T4", "G4", "CPU", "ANY"],
                    help="Attach to an existing browser-allocated or --keep Colab VM matching this GPU (skips endpoints locked by other local runners)")
    ap.add_argument("--attach-endpoint", default=None,
                    help="Attach to a specific live Colab assignment endpoint from `colab sessions`")
    ap.add_argument("--allow-shared-endpoint", action="store_true",
                    help="Bypass local per-endpoint flock guard (only for intentional concurrent access to the same VM)")
    ap.add_argument("--bundle-mode", default="auto", choices=["auto", "gz", "tar"],
                    help="Upload bundle format: auto (gz <=256MB extra uploads, uncompressed tar for heavy teacher weights), gz, or tar")
    ap.add_argument("--skip-bundle-if-fresh", action="store_true",
                    help="On attached/reused VMs, skip uploading/extracting bundle when remote /content/yanwai sha256 matches")
    ap.add_argument("--pull-all", action="store_true",
                    help="On attached/reused VMs, pull all files in pull paths instead of only files created/modified during this run")
    ap.add_argument("--high-mem", action="store_true", help="Request --high-mem VM shape")
    ap.add_argument("-s", "--session", default=None, help="Unique Colab session name (auto-generated if omitted)")
    ap.add_argument("--config", default=None, help="Isolated Colab CLI config JSON (default: /tmp/colab_<session>.json)")
    ap.add_argument("--colab-bin", default=DEFAULT_COLAB_BIN, help="Path to colab CLI binary")
    ap.add_argument("--alloc-timeout", type=float, default=45.0, help="Max seconds to wait for VM allocation (default: 45)")
    ap.add_argument("--assign-retries", type=int, default=0, help="COLAB_CLI_ASSIGN_RETRIES on 503 (default: 0 = fail fast)")
    ap.add_argument("--idle-timeout", type=float, default=0.0, help="Idle timeout in seconds with no output (0 = unlimited, default: 0)")
    ap.add_argument("--wall-timeout", type=float, default=14400.0, help="Max total wall time for remote command (default: 14400s = 4h)")
    ap.add_argument("--poll-interval", type=float, default=15.0, help="Seconds between detached log/status polls (default: 15)")

    ap.add_argument("--data-profile", default="full", choices=["full", "minimal", "none"],
                    help="Which repo data/ files to bundle (default: full, excludes local weight dirs)")
    ap.add_argument("--include-local-backbone", action="append", default=[],
                    help="Include a local data/<backbone> dir in upload bundle (repeatable)")
    ap.add_argument("--upload-path", action="append", default=[],
                    help="Extra local file/dir to upload as LOCAL[:REMOTE_REL] (repeatable)")
    ap.add_argument("--hf-backbone", action="append", default=[],
                    help="Prefetch HF backbone on VM: preset (e.g. macbert-base, roberta-large, rbt4, minirbt-h256, lert-base) or local_rel=repo_id")

    ap.add_argument("--pip", nargs="*", default=[], help="Extra pip packages to install on VM")
    ap.add_argument("--skip-pip", action="store_true", help="Skip installing default pypinyin/onnx/onnxruntime")
    ap.add_argument("--env", action="append", default=[], help="Extra remote env var KEY=VALUE (repeatable)")

    ap.add_argument("--cmd", default=None, help="Shell command string to run in /content/yanwai")
    ap.add_argument("--script", default=None, help="Local .sh or .py script to run in /content/yanwai")
    ap.add_argument("command", nargs="*", help="Alternative positional command after --")

    ap.add_argument("--pull", action="append", default=[],
                    help="Extra remote output path to pull as REMOTE_REL[:LOCAL_REL] (repeatable)")
    ap.add_argument("--v13", action="store_true",
                    help="v13 Frontier mode: default pulls checkpoints_v13_exp/, onnx_v13_exp/, reports/v13_exp/ and strictly forbids overwriting v12 artifacts")
    ap.add_argument("--v14", action="store_true",
                    help="v14 Frontier mode: default pulls checkpoints_v14_exp/, onnx_v14_exp/, reports/v14_exp/ and strictly forbids overwriting v12 and v13 artifacts")
    ap.add_argument("--v15", action="store_true",
                    help="v15 NextGen mode: default pulls checkpoints_v15_exp/, onnx_v15_exp/, reports/v15_nextgen/ and strictly forbids overwriting v12, v13, and v14 artifacts")
    ap.add_argument("--v16", action="store_true",
                    help="v16 Chat mode: default pulls checkpoints_v16_exp/, onnx_v16_exp/, reports/v16_chat/ and strictly forbids overwriting v12, v13, v14, and v15 artifacts")
    ap.add_argument("--v17", action="store_true",
                    help="v17 Frontier mode: default pulls checkpoints_v17_exp/, onnx_v17_exp/, reports/v17_frontier/, auto-stages existing v17 blindspot packs, strictly excludes data/external_eval_v16/, and forbids overwriting v11..v16 artifacts")
    ap.add_argument("--v18", action="store_true",
                    help="v18 Frontier mode: default pulls checkpoints_v18_exp/, onnx_v18_exp/, reports/v18_frontier/, auto-stages existing v17+v18 frontier packs, strictly excludes data/external_eval_v16/ & data/external_tierA_v17..18/, and forbids overwriting v11..v17 artifacts")
    ap.add_argument("--stage-v17-lite-teacher", action="store_true",
                    help="Stage local checkpoints_v17_exp/yanwai-v17-lite as a read-only teacher upload (never modifies local checkpoint)")
    ap.add_argument("--no-default-pull", action="store_true",
                    help="Do not automatically pull default checkpoints/reports dirs")
    ap.add_argument("--no-pull-on-error", action="store_true",
                    help="Skip pulling outputs if remote command exits non-zero")
    ap.add_argument("--include-fp32-onnx", action="store_true",
                    help="Include *.fp32.onnx files during pull (excluded by default to save ~470MB/model)")
    ap.add_argument("--no-vocab-fix", action="store_true",
                    help="Disable automatic transformers 5.x vocab.txt restoration")
    ap.add_argument("--no-t4-fp16-shim", action="store_true",
                    help="Disable SM < 8.0 native-FP16 shim (default: enabled on T4 to avoid slow emulated BF16)")
    ap.add_argument("--chunk-mb", type=int, default=4,
                    help="Chunk size in MB for uploads (default: 4 — prevents Tornado/proxy burst timeouts on euw4)")
    ap.add_argument("--pull-chunk-mb", type=int, default=4,
                    help="Chunk size in MB for pull downloads (default: 4 — avoids euw4 proxy burst timeouts while scaling timeout to max(120s, 15s/MB))")
    ap.add_argument("--upload-workers", type=int, default=1,
                    help="Parallel chunk upload workers (default: 1 — avoids Jupyter Tornado write contention; pass 4 on fast ass1 proxies)")
    ap.add_argument("--download-workers", type=int, default=1,
                    help="Parallel chunk download workers (default: 1 — avoids single-threaded Jupyter Tornado Contents API contention on Colab proxy)")
    ap.add_argument("--stop-on-attach-error", action="store_true",
                    help="Also terminate an --attach-endpoint browser VM if upload/setup fails BEFORE remote job starts (default: preserve attached browser VM on pre-job errors)")
    ap.add_argument("--upload-safetensors-dtype", default="none", choices=["none", "fp16", "bf16"],
                    help="Optional staging-only half-precision downcast for --upload-path *.safetensors (never modifies local files)")
    ap.add_argument("--bf16-upload-safetensors", action="store_true",
                    help="Stage --upload-path *.safetensors in half precision (fp16 2D+ with 1D-FP32 & bf16 overflow guard: 2x smaller, <0.0011 max logit diff)")
    ap.add_argument("--log-file", default=None, help="Optional local path to tee live logs")
    ap.add_argument("--keep", action="store_true", help="Keep Colab VM alive after run (NOT recommended)")
    ap.add_argument("--dry-run-bundle", action="store_true", help="Build bundle locally, report stats, and exit without allocating a VM")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    # Resolve remote command
    extra_script: Path | None = None
    if args.cmd:
        shell_cmd = args.cmd
    elif args.script:
        sp = Path(args.script)
        if not sp.is_absolute():
            sp = REPO_ROOT / sp
        if not sp.is_file():
            print(f"ERROR: --script not found: {sp}", file=sys.stderr)
            return 2
        try:
            rel_sp = sp.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
            in_bundle = rel_sp.startswith("scripts/") or rel_sp.startswith("zhtone/")
        except ValueError:
            in_bundle = False
            rel_sp = ""
        if in_bundle:
            remote_sp = rel_sp
        else:
            extra_script = sp
            remote_sp = f"_colab_job_script{sp.suffix or '.sh'}"
        if sp.suffix == ".py":
            shell_cmd = f"python3 {shlex.quote(remote_sp)}"
        else:
            shell_cmd = f"bash {shlex.quote(remote_sp)}"
        if args.command:
            shell_cmd += " " + " ".join(shlex.quote(a) for a in args.command)
    elif args.command:
        shell_cmd = " ".join(shlex.quote(a) for a in args.command)
    elif args.dry_run_bundle:
        shell_cmd = "true"
    else:
        print("ERROR: Provide --cmd, --script, or a positional command after --", file=sys.stderr)
        return 2

    # Parse specs early (fail before allocating any VM!)
    try:
        hf_backbones = [parse_hf_backbone_spec(s) for s in args.hf_backbone]
        upload_paths = [parse_path_pair(s) for s in args.upload_path]
        if args.v18:
            existing_dsts = {dst.strip("/") for _, dst in upload_paths}
            v18_auto_candidates: list[Path] = []
            v18_rep = REPO_ROOT / "reports" / "v18_frontier"
            if v18_rep.is_dir():
                for p in sorted(v18_rep.glob("v18_frontier_pack*.jsonl")):
                    v18_auto_candidates.append(p)
                soft18_p = v18_rep / "v18_pack_teacher_soft.jsonl"
                if soft18_p.is_file():
                    v18_auto_candidates.append(soft18_p)
            v17_rep = REPO_ROOT / "reports" / "v17_frontier"
            if v17_rep.is_dir():
                for rel_v17 in ("v17_blindspot_tierA_pack.jsonl", "v17_pack_teacher_soft.jsonl"):
                    vp = v17_rep / rel_v17
                    if vp.is_file():
                        v18_auto_candidates.append(vp)
            if args.data_profile != "none":
                for rel_pack in (
                    "reports/v16_chat/multiturn_chat_train_pack.jsonl",
                    "reports/v15_nextgen/youth_campus_train_pack.jsonl",
                    "reports/v14_exp/v14_pragmatics_pack_v2.jsonl",
                    "reports/v14_exp/v14_lccc_balanced_mix.jsonl.gz",
                ):
                    rp = REPO_ROOT / rel_pack
                    if rp.is_file():
                        v18_auto_candidates.append(rp)
            for cand in v18_auto_candidates:
                rel_s = cand.relative_to(REPO_ROOT).as_posix()
                if rel_s not in existing_dsts:
                    upload_paths.append((rel_s, rel_s))
                    existing_dsts.add(rel_s)
        elif args.v17:
            existing_dsts = {dst.strip("/") for _, dst in upload_paths}
            v17_auto_candidates: list[Path] = []
            v17_rep = REPO_ROOT / "reports" / "v17_frontier"
            if v17_rep.is_dir():
                for p in sorted(v17_rep.glob("v17_blindspot_tierA_pack*.jsonl")):
                    v17_auto_candidates.append(p)
                soft_p = v17_rep / "v17_pack_teacher_soft.jsonl"
                if soft_p.is_file():
                    v17_auto_candidates.append(soft_p)
            if args.data_profile != "none":
                for rel_pack in (
                    "reports/v16_chat/multiturn_chat_train_pack.jsonl",
                    "reports/v15_nextgen/youth_campus_train_pack.jsonl",
                    "reports/v14_exp/v14_pragmatics_pack_v2.jsonl",
                    "reports/v14_exp/v14_lccc_balanced_mix.jsonl.gz",
                ):
                    rp = REPO_ROOT / rel_pack
                    if rp.is_file():
                        v17_auto_candidates.append(rp)
            for cand in v17_auto_candidates:
                rel_s = cand.relative_to(REPO_ROOT).as_posix()
                if rel_s not in existing_dsts:
                    upload_paths.append((rel_s, rel_s))
                    existing_dsts.add(rel_s)
        if args.stage_v17_lite_teacher:
            existing_dsts = {dst.strip("/") for _, dst in upload_paths}
            t_rel = "checkpoints_v17_exp/yanwai-v17-lite"
            if not (REPO_ROOT / t_rel).is_dir():
                raise FileNotFoundError(f"--stage-v17-lite-teacher requested, but missing local dir: {t_rel}")
            if t_rel not in existing_dsts:
                upload_paths.append((t_rel, t_rel))
        pull_specs: list[tuple[str, str]] = []
        if not args.no_default_pull:
            if args.v18:
                pull_specs.extend(DEFAULT_PULL_SPECS_V18)
            elif args.v17:
                pull_specs.extend(DEFAULT_PULL_SPECS_V17)
            elif args.v16:
                pull_specs.extend(DEFAULT_PULL_SPECS_V16)
            elif args.v15:
                pull_specs.extend(DEFAULT_PULL_SPECS_V15)
            elif args.v14:
                pull_specs.extend(DEFAULT_PULL_SPECS_V14)
            elif args.v13:
                pull_specs.extend(DEFAULT_PULL_SPECS_V13)
            else:
                pull_specs.extend(DEFAULT_PULL_SPECS)
        for s in args.pull:
            pull_specs.append(parse_path_pair(s))
        for _, l_rel in pull_specs:
            validate_safe_local_pull_rel(
                l_rel,
                protect_v12=(args.v13 or args.v14 or args.v15 or args.v16 or args.v17 or args.v18),
                protect_v13=(args.v14 or args.v15 or args.v16 or args.v17 or args.v18),
                protect_v14=(args.v15 or args.v16 or args.v17 or args.v18),
                protect_v15=(args.v16 or args.v17 or args.v18),
                protect_v16=(args.v17 or args.v18),
                protect_v17=args.v18,
            )
        env_vars: dict[str, str] = {}
        for item in args.env:
            if "=" not in item:
                raise ValueError(f"Invalid --env entry (expected KEY=VALUE): {item!r}")
            k, v = item.split("=", 1)
            env_vars[k] = v
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    session = sanitize_session_name(args.session) if args.session else generate_session_name()
    config_path = args.config or f"/tmp/colab_{session}.json"
    pip_packages = [] if args.skip_pip else list(DEFAULT_PIP_PACKAGES)
    for p in args.pip:
        if p not in pip_packages:
            pip_packages.append(p)

    log_fp = None
    if args.log_file:
        lp = Path(args.log_file)
        if not lp.is_absolute():
            lp = REPO_ROOT / lp
        lp.parent.mkdir(parents=True, exist_ok=True)
        log_fp = open(lp, "w", encoding="utf-8")

    bundle_fd, bundle_tmp = tempfile.mkstemp(prefix=f"yanwai_bundle_{session}_", suffix=".bundle")
    os.close(bundle_fd)
    bundle_path = Path(bundle_tmp)

    runner = ColabRunner(
        colab_bin=args.colab_bin,
        config_path=config_path,
        session=session,
        chunk_mb=args.chunk_mb,
        log_fp=log_fp,
    )

    # Ensure SIGINT and SIGTERM trigger guaranteed finally: cleanup
    def _handle_signal(signum, _frame):
        log(f"Received signal {signum}; aborting and terminating Colab VM...", log_fp)
        runner.kill_active_procs()
        raise KeyboardInterrupt(f"Signal {signum}")

    prev_int = signal.signal(signal.SIGINT, _handle_signal)
    prev_term = signal.signal(signal.SIGTERM, _handle_signal)

    exit_code = 1
    attached_mode = bool(args.attach_gpu or args.attach_endpoint)
    attached_info: dict[str, str] | None = None
    remote_job_started = False
    try:
        if not args.dry_run_bundle:
            runner.acquire_config_lock()
            if args.attach_endpoint and not args.allow_shared_endpoint:
                holder = _probe_lock_holder(_endpoint_lock_path(args.attach_endpoint))
                if holder is not None:
                    raise RuntimeError(
                        f"Endpoint {args.attach_endpoint!r} is currently locked by active local runner "
                        f"pid={holder.get('pid')} session={holder.get('session')!r} "
                        f"(started {holder.get('started_at')}). "
                        f"Pass a different --attach-endpoint (or --allow-shared-endpoint if intentional)."
                    )

        upload_st_dtype = args.upload_safetensors_dtype
        if args.bf16_upload_safetensors and upload_st_dtype == "none":
            upload_st_dtype = "fp16"

        log(
            f"Building bundle (profile={args.data_profile}, mode={args.bundle_mode}"
            f"{', half_st=' + upload_st_dtype if upload_st_dtype != 'none' else ''}) from {REPO_ROOT} ...",
            log_fp,
        )
        b_info = build_bundle(
            REPO_ROOT,
            bundle_path,
            data_profile=args.data_profile,
            include_local_backbones=args.include_local_backbone,
            upload_paths=upload_paths,
            extra_script=extra_script,
            bundle_mode=args.bundle_mode,
            upload_safetensors_dtype=upload_st_dtype,
        )
        if b_info.get("half_staged"):
            hs = b_info["half_staged"]
            log(
                f"Staged {hs['count']} upload safetensors ({hs['dtype']}): "
                f"{hs['src_mb']} MB -> {hs['dst_mb']} MB in {hs['sec']}s (local files untouched)",
                log_fp,
            )
        log(
            f"Bundle ready: {b_info['files']} files | {b_info['raw_mb']} MB raw -> "
            f"{b_info['archive_mb']} MB {b_info['format']} (sha256={b_info['sha256'][:12]}, {b_info['pack_sec']}s)",
            log_fp,
        )

        if args.dry_run_bundle:
            log("Dry-run complete (no Colab VM allocated).", log_fp)
            return 0

        if not shutil.which(args.colab_bin) and not Path(args.colab_bin).exists():
            raise FileNotFoundError(f"colab binary not found at {args.colab_bin}")

        usage_start = runner.usage()
        log(
            f"Colab usage before run: balance={usage_start.get('balance')} CU, "
            f"active={usage_start.get('active_assignments')}",
            log_fp,
        )

        if attached_mode:
            attached_info = runner.attach_existing(
                attach_endpoint=args.attach_endpoint,
                attach_gpu=args.attach_gpu,
                allow_shared_endpoint=args.allow_shared_endpoint,
            )
        else:
            gpu_candidates = [args.gpu] + [g for g in args.fallback_gpu if g != args.gpu]
            runner.provision(
                gpu_candidates,
                high_mem=args.high_mem,
                alloc_timeout=args.alloc_timeout,
                assign_retries=args.assign_retries,
            )

        skip_upload = False
        if args.skip_bundle_if_fresh and attached_mode:
            if runner.check_remote_bundle_fresh(b_info["sha256"]):
                log(
                    f"Remote /content/yanwai matches bundle sha256={b_info['sha256'][:12]}; skipping upload.",
                    log_fp,
                )
                skip_upload = True

        remote_bundle: str | None = None
        if not skip_upload:
            ext = "tar" if b_info["format"] == "tar" else "tar.gz"
            remote_bundle = f"/content/_colab_bundle_{session}.{ext}"
            runner.upload_file_chunked(bundle_path, remote_bundle, workers=args.upload_workers)

        runner.setup_remote_env(
            remote_bundle_path=remote_bundle,
            bundle_sha256=b_info["sha256"],
            pip_packages=pip_packages,
            hf_backbones=hf_backbones,
            clean_workdir=(not attached_mode),
        )

        pre_snapshot: dict[str, tuple[int, int]] | None = None
        if attached_mode and pull_specs and (not args.pull_all):
            pre_snapshot = runner.snapshot_remote_pull_paths(pull_specs)
            if pre_snapshot:
                log(
                    f"Snapshotted {len(pre_snapshot)} pre-existing file(s) on reused VM (will pull only newly created/modified outputs).",
                    log_fp,
                )

        remote_job_started = True
        exit_code = runner.run_remote_command(
            shell_cmd,
            env_vars=env_vars,
            idle_timeout=args.idle_timeout,
            wall_timeout=args.wall_timeout,
            t4_fp16_shim=(not args.no_t4_fp16_shim),
            poll_interval=args.poll_interval,
        )

        should_pull = (exit_code == 0) or (not args.no_pull_on_error)
        if should_pull and pull_specs:
            log("Pulling outputs back to local workspace...", log_fp)
            runner.pull_outputs(
                pull_specs,
                repo_root=REPO_ROOT,
                fix_vocab=(not args.no_vocab_fix),
                pre_snapshot=pre_snapshot,
                exclude_fp32_onnx=(not args.include_fp32_onnx),
                protect_v12=(args.v13 or args.v14 or args.v15 or args.v16 or args.v17 or args.v18),
                protect_v13=(args.v14 or args.v15 or args.v16 or args.v17 or args.v18),
                protect_v14=(args.v15 or args.v16 or args.v17 or args.v18),
                protect_v15=(args.v16 or args.v17 or args.v18),
                protect_v16=(args.v17 or args.v18),
                protect_v17=args.v18,
                download_workers=args.download_workers,
                pull_chunk_mb=args.pull_chunk_mb,
            )

        return exit_code

    except KeyboardInterrupt:
        log("Interrupted by user/signal.", log_fp)
        return 130
    except Exception as exc:
        log(f"ERROR: {exc}", log_fp)
        return 1
    finally:
        signal.signal(signal.SIGINT, prev_int)
        signal.signal(signal.SIGTERM, prev_term)
        try:
            preserve_attached_on_prejob_err = (
                attached_mode
                and (not remote_job_started)
                and (not args.stop_on_attach_error)
                and runner.provisioned
            )
            if (args.keep and runner.provisioned) or preserve_attached_on_prejob_err:
                ep_hint = ""
                if attached_info and attached_info.get("endpoint"):
                    ep_hint = f"\n  Re-attach next stage: --attach-endpoint {attached_info['endpoint']} --skip-bundle-if-fresh"
                reason = "--keep requested!" if args.keep else "Preserving attached browser VM because failure occurred BEFORE remote job started!"
                log(
                    f"WARNING: {reason} Remember to stop manually if not retrying:\n"
                    f"  {args.colab_bin} --config {config_path} stop -s {session}{ep_hint}",
                    log_fp,
                )
            else:
                runner.stop()
                if not args.dry_run_bundle:
                    time.sleep(1.5)
                    usage_end = runner.usage()
                    log(
                        f"Colab usage after run: balance={usage_end.get('balance')} CU, "
                        f"rate={usage_end.get('rate_per_hr')}/hr, "
                        f"active={usage_end.get('active_assignments')}",
                        log_fp,
                    )
        finally:
            runner.release_locks()
            try:
                bundle_path.unlink(missing_ok=True)
            except OSError:
                pass
            if not args.keep and args.config is None:
                try:
                    Path(config_path).unlink(missing_ok=True)
                except OSError:
                    pass
            if log_fp is not None:
                log_fp.close()


if __name__ == "__main__":
    raise SystemExit(main())
