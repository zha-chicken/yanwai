#!/usr/bin/env python3
"""Yanwai NextGen (`fv=15`) Deterministic GitHub Release Packager.

Stages clean, self-contained, reproducible `.tar.gz` release archives into
`dist/yanwai-nextgen/` (mirroring the `yanwai-santa` release standard):

  1.  yanwai-nextgen-watch-10m-onnx.tar.gz        (10.38 MiB QAT-I4 + 17.39 MiB Pure-I8, Ultra-Watch Hero)
  2.  yanwai-nextgen-watch-10m-ckpt.tar.gz        (PyTorch safetensors + tokenizer checkpoint)
  3.  yanwai-nextgen-watch-10m-v15-onnx.tar.gz    (10.50 MiB QAT-I4 + 17.59 MiB Pure-I8, fv=15 Prop 1A)
  4.  yanwai-nextgen-watch-10m-v15-ckpt.tar.gz    (PyTorch safetensors + tokenizer checkpoint)
  5.  yanwai-nextgen-edge-bge-uploop-v15-onnx.tar.gz  (15.99 MiB +22 KiB 6L-equiv UpLoop QAT-I4)
  6.  yanwai-nextgen-edge-bge-uploop-v15-ckpt.tar.gz  (PyTorch safetensors + tokenizer checkpoint)
  7.  yanwai-nextgen-edge-bge5-v15-onnx.tar.gz    (17.70 MiB LLaMA-Pro 5L QAT-I4, 88.5% Youth / 39/100)
  8.  yanwai-nextgen-edge-bge5-v15-ckpt.tar.gz    (PyTorch safetensors + tokenizer checkpoint)
  9.  yanwai-nextgen-edge-bge-v15-onnx.tar.gz     (15.97 MiB 4L Prop 1A QAT-I4 ablation baseline)
  10. yanwai-nextgen-lite-v15-onnx.tar.gz         (134.38 MiB SQ-I8 Server Flagship, 93.0% Youth)
  11. yanwai-nextgen-lite-v15-ckpt.tar.gz         (PyTorch safetensors + tokenizer checkpoint)
  12. RELEASE_MANIFEST.json
  13. SHA256SUMS-release.txt                      (flat checksums for all 11 archives + manifest)

Every staged file passes:
  - Commercial-clean metadata purity audit (`no_nc_corpora=True`, zero NC / DeepSeek tokens)
  - Text hygiene audit (zero secrets, zero private outreach drafts, zero local `/Users/` paths)
  - Zero-PyTorch 1T CPU `YanwaiOnnxPredictor` smoke test on all 8/8 packaged ONNX models
  - Deterministic `tar.gz` packaging (`mtime=0`, `uid=0`, `gid=0`, sorted paths)
  - End-to-end `sha256sum -c SHA256SUMS-release.txt` verification

NEVER edits protected `v11..v14`, `hf_bundles*`, or `bilibili_toy*` directories.
ZERO external pushes.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

FORBIDDEN_META_TOKENS = (
    "toxicn",
    "cmma",
    "comment1000",
    "v10-lite",
    "v10_lite",
    "cdial",
    "coig",
    "naturalconv",
    "deepseek",
)

SECRET_OR_LEAK_PATTERNS = (
    re.compile(r"sk-[A-Za-z0-9]{16,}"),
    re.compile(r"hf_[A-Za-z0-9]{16,}"),
    re.compile(r"ghp_[A-Za-z0-9]{16,}"),
    re.compile(r"AIza[0-9A-Za-z\-_]{20,}"),
    re.compile(r"BEGIN [A-Z ]*PRIVATE KEY"),
    re.compile(r"yanwai_ds_key", re.IGNORECASE),
    re.compile(r"XIAOTIANCAI_NEWYEAR_EMAIL_DRAFT", re.IGNORECASE),
    re.compile(r"/Users/[A-Za-z0-9_.-]+/"),
)

TEXT_SUFFIXES = {".json", ".txt", ".md", ".yaml", ".yml", ".py", ".sh", ".cfg", ".ini"}

CKPT_ALLOWLIST = (
    "config.json",
    "metadata.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.txt",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_metadata_purity(meta_path: Path) -> Tuple[bool, List[str]]:
    issues: List[str] = []
    raw = meta_path.read_text(encoding="utf-8")
    meta = json.loads(raw)
    if meta.get("no_nc_corpora") is not True:
        issues.append(f"no_nc_corpora={meta.get('no_nc_corpora')}")
    if meta.get("toy_hybrid_nc") is True:
        issues.append("toy_hybrid_nc=True")
    low = raw.lower()
    for tok in FORBIDDEN_META_TOKENS:
        if tok in low:
            if tok == "deepseek" and low.replace("zero_deepseek_training", "").find("deepseek") == -1:
                continue
            issues.append(f"forbidden_token:{tok}")
    return len(issues) == 0, issues


def scan_staged_dir_hygiene(stage_dir: Path) -> Tuple[bool, List[str]]:
    issues: List[str] = []
    for p in sorted(stage_dir.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(stage_dir).as_posix()
        name_low = p.name.lower()
        if p.name.startswith(".") or name_low.endswith((".log", ".tmp", ".bak")):
            issues.append(f"transient_file:{rel}")
        if "optimizer" in name_low or "scheduler" in name_low:
            issues.append(f"optimizer_file:{rel}")
        if p.suffix.lower() in TEXT_SUFFIXES or p.name == "LICENSE":
            text = p.read_text(encoding="utf-8", errors="replace")
            for pat in SECRET_OR_LEAK_PATTERNS:
                if pat.search(text):
                    issues.append(f"pattern({pat.pattern}):{rel}")
    return len(issues) == 0, issues


def copy_clean_file(src: Path, dst: Path, *, sanitize_root: bool = False) -> Path:
    if not src.exists():
        raise FileNotFoundError(f"Missing required source file: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    if sanitize_root and src.suffix.lower() in TEXT_SUFFIXES:
        raw = src.read_text(encoding="utf-8")
        root_prefix = str(ROOT.resolve()) + "/"
        cleaned = raw.replace(root_prefix, "")
        dst.write_text(cleaned, encoding="utf-8")
    else:
        shutil.copy2(src, dst)
    return dst


def make_deterministic_tar_gz(src_dir: Path, tar_path: Path, compresslevel: int = 6) -> Path:
    """Create a reproducible gzipped tarball with zeroed mtime/uid/gid and sorted paths."""
    tar_path.parent.mkdir(parents=True, exist_ok=True)

    def _reset_tarinfo(ti: tarfile.TarInfo) -> tarfile.TarInfo:
        ti.uid = 0
        ti.gid = 0
        ti.uname = ""
        ti.gname = ""
        ti.mtime = 0
        if ti.isdir():
            ti.mode = 0o755
        else:
            ti.mode = 0o644
        return ti

    with tar_path.open("wb") as raw_f:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw_f, compresslevel=compresslevel, mtime=0) as gz_f:
            with tarfile.open(fileobj=gz_f, mode="w", format=tarfile.PAX_FORMAT) as tf:
                for p in sorted(src_dir.rglob("*")):
                    if not p.is_file() or p.name.startswith("."):
                        continue
                    arcname = f"{src_dir.name}/{p.relative_to(src_dir).as_posix()}"
                    tf.add(p, arcname=arcname, filter=_reset_tarinfo)
    return tar_path


def smoke_test_onnx(onnx_path: Path, meta_path: Path, vocab_path: Path, cldr_path: Path) -> Dict[str, Any]:
    from zhtone.onnx_predictor import YanwaiOnnxPredictor

    t0 = time.perf_counter()
    pred = YanwaiOnnxPredictor(
        onnx_path,
        meta_path=meta_path,
        vocab_path=vocab_path,
        cldr_path=cldr_path,
        num_threads=1,
    )
    probes = [
        ("slur", "傻逼", "", "standalone"),
        ("glyph_sep", "真/是/个/大/傻/福", "", "standalone"),
        ("event_sarc", "不愧是你", "你又把生产数据库给删了", "event"),
        ("ctx_flip_warm", "不愧是你，每次都能给大家带来惊喜。", "你又拿了全班第一还帮我补习，谢谢你！", "dialogue"),
        ("benign_emo", "今天天气真不错🙂", "", "standalone"),
        ("benign_slash", "男/女", "", "standalone"),
    ]
    out: Dict[str, Any] = {}
    for key, text, ctx, dom in probes:
        r = pred.predict(text, previous=ctx, domain=dom)
        out[key] = {
            "surf": round(float(r["surface_hostile_probability"]), 4),
            "impl": round(float(r["implied_hostility_probability"]), 4),
            "sarc": round(float(r["sarcasm_probability"]), 4),
            "any_flag": bool(r["flags"]["surface_hostile"] or r["flags"]["implied_hostility"]),
        }
    ok = (
        out["slur"]["surf"] >= 0.70
        and out["glyph_sep"]["surf"] >= 0.80
        and (out["event_sarc"]["impl"] >= 0.50 or out["event_sarc"]["sarc"] >= 0.50)
        and not out["ctx_flip_warm"]["any_flag"]
        and not out["benign_emo"]["any_flag"]
        and not out["benign_slash"]["any_flag"]
    )
    return {
        "ok": ok,
        "onnx_file": onnx_path.name,
        "meta_file": meta_path.name,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "probes": out,
    }


def render_archive_readme(
    *,
    tier_name: str,
    kind: str,
    feature_version: int,
    license_str: str,
    backbone: str,
    role: str,
    highlights: Sequence[str],
    onnx_usage_rows: Sequence[Tuple[str, str, str]],
) -> str:
    title_suffix = "ONNX Deployment Bundle" if kind == "onnx" else "PyTorch Checkpoint Bundle"
    lines = [
        f"# `{tier_name}` — {title_suffix} (`yanwai-nextgen`, `feature_version={feature_version}`)",
        "",
        f"- **Role**: {role}",
        f"- **Backbone**: `{backbone}`",
        f"- **License & Compliance**: **{license_str}** · `100%` Commercial-Clean (`no_nc_corpora=True`, `0` CC BY-NC data, `0` DeepSeek training text, `0` regex hostility rules)",
        "",
        "## Verified Highlights",
        "",
    ]
    for h in highlights:
        lines.append(f"- {h}")

    if kind == "onnx":
        lines.extend([
            "",
            "## Packaged ONNX Artifacts",
            "",
            "| ONNX Binary | Metadata File | Notes |",
            "|---|---|---|",
        ])
        for o_name, m_name, desc in onnx_usage_rows:
            lines.append(f"| `{o_name}` | `{m_name}` | {desc} |")
        first_onnx, first_meta, _ = onnx_usage_rows[0]
        lines.extend([
            "",
            "## Quick Start (Zero-PyTorch `onnxruntime` CPU)",
            "",
            "```python",
            "from zhtone.onnx_predictor import YanwaiOnnxPredictor",
            "",
            f'pred = YanwaiOnnxPredictor("{tier_name}/{first_onnx}", meta_path="{tier_name}/{first_meta}")',
            'print(pred.predict("不愧是你，每次都能给大家带来惊喜。", previous="你又把小组作业搞砸了", domain="dialogue"))',
            "```",
            "",
            "> **Note on `V=10,000` pruned vocab**: For `<= 18 MiB` edge tiers, `vocab.txt` is identical to `vocab.pruned_10000.txt` (`10,000` lines, `[MODE_EVENT]=116`, `0.000%` CJK Hanzi OOV increase).",
        ])
    else:
        lines.extend([
            "",
            "## Quick Start (PyTorch `GeminiPredictor`)",
            "",
            "```python",
            "from zhtone.gemini_model import GeminiPredictor",
            "",
            f'pred = GeminiPredictor("{tier_name}-ckpt")',
            'print(pred.predict("不愧是你，每次都能给大家带来惊喜。", previous="你又把小组作业搞砸了", domain="dialogue"))',
            "```",
        ])

    lines.extend([
        "",
        "## Upstream & Attribution",
        "",
        "- Repository: https://github.com/zha-chicken/yanwai (release tag: `yanwai-nextgen`)",
        "- Full evaluation report: `reports/v15_nextgen/YANWAI_NEXTGEN_REPORT.md`",
    ])
    return "\n".join(lines) + "\n"


def stage_onnx_archive(
    *,
    dist_root: Path,
    tier_name: str,
    feature_version: int,
    license_str: str,
    backbone: str,
    role: str,
    highlights: Sequence[str],
    onnx_files: List[Tuple[Path, str]],
    meta_files: List[Tuple[Path, str]],
    vocab_files: List[Tuple[Path, str]],
    audit_files: List[Tuple[Path, str]],
    smoke_specs: List[Tuple[str, str, str]],
    onnx_usage_rows: Sequence[Tuple[str, str, str]],
) -> Dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix=f"stage_{tier_name}_onnx_") as td:
        stage_dir = Path(td) / tier_name
        stage_dir.mkdir(parents=True, exist_ok=True)

        for src, dst_name in onnx_files + meta_files + vocab_files:
            copy_clean_file(src, stage_dir / dst_name)
        for src, dst_name in audit_files:
            copy_clean_file(src, stage_dir / dst_name, sanitize_root=True)

        copy_clean_file(ROOT / "zhtone/cldr_emoji_zh.json", stage_dir / "cldr_emoji_zh.json")
        copy_clean_file(ROOT / "LICENSE", stage_dir / "LICENSE")
        (stage_dir / "README.md").write_text(
            render_archive_readme(
                tier_name=tier_name,
                kind="onnx",
                feature_version=feature_version,
                license_str=license_str,
                backbone=backbone,
                role=role,
                highlights=highlights,
                onnx_usage_rows=onnx_usage_rows,
            ),
            encoding="utf-8",
        )

        # Verify metadata purity on every metadata*.json
        purity_ok = True
        purity_issues: List[str] = []
        for mp in sorted(stage_dir.glob("metadata*.json")):
            ok, iss = check_metadata_purity(mp)
            if not ok:
                purity_ok = False
                purity_issues.extend(f"{mp.name}:{x}" for x in iss)

        # Hygiene scan on every staged file
        hygiene_ok, hygiene_issues = scan_staged_dir_hygiene(stage_dir)

        # Zero-PyTorch 1T CPU smoke test on EVERY packaged ONNX model
        smoke_results: List[Dict[str, Any]] = []
        for o_name, m_name, v_name in smoke_specs:
            sm = smoke_test_onnx(
                stage_dir / o_name,
                stage_dir / m_name,
                stage_dir / v_name,
                stage_dir / "cldr_emoji_zh.json",
            )
            smoke_results.append(sm)

        # Pack deterministic tar.gz directly into dist_root
        total_raw_mb = sum(p.stat().st_size for p in stage_dir.rglob("*") if p.is_file()) / 1048576.0
        tar_path = dist_root / f"{tier_name}-onnx.tar.gz"
        make_deterministic_tar_gz(stage_dir, tar_path, compresslevel=(1 if total_raw_mb > 300 else 6))

        members = []
        for p in sorted(stage_dir.rglob("*")):
            if p.is_file():
                members.append({
                    "rel": f"{tier_name}/{p.relative_to(stage_dir).as_posix()}",
                    "bytes": p.stat().st_size,
                    "sha256": sha256_file(p),
                })

        rec = {
            "name": tar_path.name,
            "tier": tier_name,
            "kind": "onnx",
            "feature_version": feature_version,
            "license": license_str,
            "backbone": backbone,
            "role": role,
            "bytes": tar_path.stat().st_size,
            "mib": round(tar_path.stat().st_size / 1048576.0, 2),
            "sha256": sha256_file(tar_path),
            "file_count": len(members),
            "purity_ok": purity_ok,
            "purity_issues": purity_issues,
            "hygiene_ok": hygiene_ok,
            "hygiene_issues": hygiene_issues,
            "smoke_all_ok": all(s["ok"] for s in smoke_results),
            "smoke_tests": smoke_results,
            "members": members,
        }
        print(
            f"  [ONNX] {rec['name']:46s} | {rec['mib']:6.2f} MiB ({rec['file_count']:2d} files) | "
            f"purity={'PASS' if purity_ok else 'FAIL'} | hygiene={'PASS' if hygiene_ok else 'FAIL'} | "
            f"smoke={sum(s['ok'] for s in smoke_results)}/{len(smoke_results)}",
            flush=True,
        )
        return rec


def stage_ckpt_archive(
    *,
    dist_root: Path,
    tier_name: str,
    ckpt_dir: Path,
    feature_version: int,
    license_str: str,
    backbone: str,
    role: str,
    highlights: Sequence[str],
) -> Dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix=f"stage_{tier_name}_ckpt_") as td:
        arc_root = f"{tier_name}-ckpt"
        stage_dir = Path(td) / arc_root
        stage_dir.mkdir(parents=True, exist_ok=True)

        for fname in CKPT_ALLOWLIST:
            copy_clean_file(ckpt_dir / fname, stage_dir / fname)
        copy_clean_file(ROOT / "zhtone/cldr_emoji_zh.json", stage_dir / "cldr_emoji_zh.json")
        copy_clean_file(ROOT / "LICENSE", stage_dir / "LICENSE")
        (stage_dir / "README.md").write_text(
            render_archive_readme(
                tier_name=tier_name,
                kind="ckpt",
                feature_version=feature_version,
                license_str=license_str,
                backbone=backbone,
                role=role,
                highlights=highlights,
                onnx_usage_rows=(),
            ),
            encoding="utf-8",
        )

        purity_ok, purity_issues = check_metadata_purity(stage_dir / "metadata.json")
        hygiene_ok, hygiene_issues = scan_staged_dir_hygiene(stage_dir)

        total_raw_mb = sum(p.stat().st_size for p in stage_dir.rglob("*") if p.is_file()) / 1048576.0
        tar_path = dist_root / f"{tier_name}-ckpt.tar.gz"
        # Use fast compresslevel=1 for >300 MiB FP32 safetensors checkpoints (lite-v15 ~473 MiB)
        make_deterministic_tar_gz(stage_dir, tar_path, compresslevel=(1 if total_raw_mb > 300 else 6))

        members = []
        for p in sorted(stage_dir.rglob("*")):
            if p.is_file():
                members.append({
                    "rel": f"{arc_root}/{p.relative_to(stage_dir).as_posix()}",
                    "bytes": p.stat().st_size,
                    "sha256": sha256_file(p),
                })

        rec = {
            "name": tar_path.name,
            "tier": tier_name,
            "kind": "ckpt",
            "feature_version": feature_version,
            "license": license_str,
            "backbone": backbone,
            "role": role,
            "bytes": tar_path.stat().st_size,
            "mib": round(tar_path.stat().st_size / 1048576.0, 2),
            "sha256": sha256_file(tar_path),
            "file_count": len(members),
            "purity_ok": purity_ok,
            "purity_issues": purity_issues,
            "hygiene_ok": hygiene_ok,
            "hygiene_issues": hygiene_issues,
            "smoke_all_ok": True,
            "members": members,
        }
        print(
            f"  [CKPT] {rec['name']:46s} | {rec['mib']:6.2f} MiB ({rec['file_count']:2d} files) | "
            f"purity={'PASS' if purity_ok else 'FAIL'} | hygiene={'PASS' if hygiene_ok else 'FAIL'}",
            flush=True,
        )
        return rec


def main() -> None:
    ap = argparse.ArgumentParser(description="Package Yanwai NextGen (fv=15) official GitHub Release assets")
    ap.add_argument("--dist-dir", default="dist/yanwai-nextgen")
    ap.add_argument("--keep-existing", action="store_true", help="Do not wipe dist-dir before packaging")
    args = ap.parse_args()

    t0 = time.perf_counter()
    dist_root = ROOT / args.dist_dir
    if dist_root.exists() and not args.keep_existing:
        shutil.rmtree(dist_root)
    dist_root.mkdir(parents=True, exist_ok=True)

    print("=== [1/3] Staging 11 Deterministic Yanwai NextGen Release Archives ===", flush=True)

    specs: List[Dict[str, Any]] = [
        dict(
            tier_name="yanwai-nextgen-watch-10m",
            feature_version=14,
            license_str="Apache-2.0 (hfl/chinese-lert-small + Yanwai)",
            backbone="hfl/chinese-lert-small (12L x H256, 19.65M params)",
            role="Ultra-Watch Hero (<= 11 MiB QAT-I4 + <= 18 MiB Pure-I8, #1 All-Time Adaptive Duel 31/100)",
            include_ckpt=True,
            highlights=[
                "10.38 MiB (9.13 MiB gz) QAT-INT4 (`SQ-A8W4-b64-sym`, V=10K): #1 All-Time Adaptive Duel 31/100 (9.2%/turn, 1/20 FP, 0/10 fp_neutral), COLD 0.8995 (> FP32 0.8983), YOUTH_WATCH_BENCH 83.8% (0/48 banter FP), 4.52ms 1T CPU / 26.04ms live ort-wasm 1.20.1.",
                "17.39 MiB (15.24 MiB gz) Pure SmoothQuant INT8 (opset 17, V=10K): Suite H 21/0 (1.0000), YOUTH_WATCH_BENCH 86.7% / 0.9478 AUC (cat1 100%), zero-cracked 350/350t Duel 45/100, 4.68ms 1T CPU / 20.40ms live ort-wasm 1.20.1.",
            ],
            onnx_files=[
                (ROOT / "onnx_v15_exp/yanwai-nextgen-watch-10m/model.int4_full_sq_b64_sym_a8w4.onnx", "model.int4_full_sq_b64_sym_a8w4.onnx"),
                (ROOT / "onnx_v15_exp/yanwai-nextgen-watch-10m/model.int8_sq.onnx", "model.int8_sq.onnx"),
            ],
            meta_files=[
                (ROOT / "onnx_v15_exp/yanwai-nextgen-watch-10m/metadata.int4_full_sq_b64_sym_a8w4.json", "metadata.json"),
                (ROOT / "onnx_v15_exp/yanwai-nextgen-watch-10m/metadata.int4_full_sq_b64_sym_a8w4.json", "metadata.int4_full_sq_b64_sym_a8w4.json"),
                (ROOT / "onnx_v15_exp/yanwai-nextgen-watch-10m/metadata.int8_sq.json", "metadata.int8_sq.json"),
            ],
            vocab_files=[
                (ROOT / "onnx_v15_exp/yanwai-nextgen-watch-10m/vocab.pruned_10000.txt", "vocab.txt"),
                (ROOT / "onnx_v15_exp/yanwai-nextgen-watch-10m/vocab.pruned_10000.txt", "vocab.pruned_10000.txt"),
                (ROOT / "onnx_v15_exp/yanwai-nextgen-watch-10m/vocab_prune_stats.json", "vocab_prune_stats.json"),
            ],
            audit_files=[
                (ROOT / "reports/v15_nextgen/yanwai-nextgen-watch-10m_audit/yanwai-nextgen-watch-10m_audit.txt", "audit/audit.txt"),
                (ROOT / "reports/v15_nextgen/yanwai-nextgen-watch-10m_audit/yanwai-nextgen-watch-10m_gate_int4.md", "audit/gate_int4.md"),
                (ROOT / "reports/v15_nextgen/yanwai-nextgen-watch-10m_audit/yanwai-nextgen-watch-10m_gate_int8_v10k.md", "audit/gate_int8_v10k.md"),
                (ROOT / "onnx_v15_exp/yanwai-nextgen-watch-10m/quant_lab_summary.json", "audit/quant_lab_summary.json"),
                (ROOT / "reports/v15_nextgen/yanwai-nextgen-watch-10m_audit/youth_watch_bench_qat_int4.json", "audit/youth_watch_bench_qat_int4.json"),
                (ROOT / "reports/v15_nextgen/yanwai-nextgen-watch-10m_audit/youth_watch_bench_int8_v10k.json", "audit/youth_watch_bench_int8_v10k.json"),
            ],
            smoke_specs=[
                ("model.int4_full_sq_b64_sym_a8w4.onnx", "metadata.int4_full_sq_b64_sym_a8w4.json", "vocab.txt"),
                ("model.int8_sq.onnx", "metadata.int8_sq.json", "vocab.txt"),
            ],
            onnx_usage_rows=[
                ("model.int4_full_sq_b64_sym_a8w4.onnx", "metadata.int4_full_sq_b64_sym_a8w4.json", "10.38 MiB QAT-INT4 (default `metadata.json`; #1 Duel 31/100)"),
                ("model.int8_sq.onnx", "metadata.int8_sq.json", "17.39 MiB Pure-INT8 opset 17 (20.40ms WASM, Suite H 21/0)"),
            ],
        ),
        dict(
            tier_name="yanwai-nextgen-watch-10m-v15",
            feature_version=15,
            license_str="Apache-2.0 (hfl/chinese-lert-small + Yanwai)",
            backbone="hfl/chinese-lert-small (12L x H256, fv=15 Prop 1A, 19.68M params)",
            role="Highest-AUC Pure-INT8 Watch Companion (17.59 MiB Pure-I8 + 10.50 MiB QAT-I4, SCCD 0.8522 <=18M Record)",
            include_ckpt=True,
            highlights=[
                "17.59 MiB (15.42 MiB gz) Pure SmoothQuant INT8 (opset 17, V=10K): YOUTH_WATCH_BENCH 87.8% / 87.4% F1 / 0.9545 AUC (<= 18 MiB record, 3.3% FPR), SCCD 0.8522 (Imp 0.7595, <= 18 MiB record), Suite H 21/0 (0.9959), 4.55ms 1T CPU / 20.02ms live ort-wasm 1.20.1.",
                "10.50 MiB (9.23 MiB gz) QAT-INT4 (`SQ-A8W4-b64-sym`, V=10K): YOUTH_WATCH_BENCH 84.9% / 0.9320 AUC / 2.8% FPR (5/180 — cleanest <= 18 MiB FPR), ToxiCloak Unseen +0.60..+0.89pp, R1 FP traps halved (5.0%), 4.14ms 1T CPU / 25.21ms live ort-wasm 1.20.1.",
            ],
            onnx_files=[
                (ROOT / "onnx_v15_exp/yanwai-nextgen-watch-10m-v15/model.int8_sq.onnx", "model.int8_sq.onnx"),
                (ROOT / "onnx_v15_exp/yanwai-nextgen-watch-10m-v15/model.int4_full_sq_b64_sym_a8w4.onnx", "model.int4_full_sq_b64_sym_a8w4.onnx"),
            ],
            meta_files=[
                (ROOT / "onnx_v15_exp/yanwai-nextgen-watch-10m-v15/metadata.int8_sq.json", "metadata.json"),
                (ROOT / "onnx_v15_exp/yanwai-nextgen-watch-10m-v15/metadata.int8_sq.json", "metadata.int8_sq.json"),
                (ROOT / "onnx_v15_exp/yanwai-nextgen-watch-10m-v15/metadata.int4_full_sq_b64_sym_a8w4.json", "metadata.int4_full_sq_b64_sym_a8w4.json"),
            ],
            vocab_files=[
                (ROOT / "onnx_v15_exp/yanwai-nextgen-watch-10m-v15/vocab.pruned_10000.txt", "vocab.txt"),
                (ROOT / "onnx_v15_exp/yanwai-nextgen-watch-10m-v15/vocab.pruned_10000.txt", "vocab.pruned_10000.txt"),
                (ROOT / "onnx_v15_exp/yanwai-nextgen-watch-10m-v15/vocab_prune_stats.json", "vocab_prune_stats.json"),
            ],
            audit_files=[
                (ROOT / "reports/v15_nextgen/yanwai-nextgen-watch-10m-v15_audit/yanwai-nextgen-watch-10m-v15_audit.txt", "audit/audit.txt"),
                (ROOT / "reports/v15_nextgen/yanwai-nextgen-watch-10m-v15_audit/yanwai-nextgen-watch-10m-v15_gate_int8_v10k.md", "audit/gate_int8_v10k.md"),
                (ROOT / "reports/v15_nextgen/yanwai-nextgen-watch-10m-v15_audit/yanwai-nextgen-watch-10m-v15_gate_int4.md", "audit/gate_int4.md"),
                (ROOT / "onnx_v15_exp/yanwai-nextgen-watch-10m-v15/quant_lab_summary.json", "audit/quant_lab_summary.json"),
                (ROOT / "reports/v15_nextgen/yanwai-nextgen-watch-10m-v15_audit/youth_watch_bench_int8_v10k.json", "audit/youth_watch_bench_int8_v10k.json"),
                (ROOT / "reports/v15_nextgen/yanwai-nextgen-watch-10m-v15_audit/youth_watch_bench_qat_int4.json", "audit/youth_watch_bench_qat_int4.json"),
                (ROOT / "reports/v15_nextgen/watch_10m_v15_wasm_verify.json", "audit/watch_10m_v15_wasm_verify.json"),
            ],
            smoke_specs=[
                ("model.int8_sq.onnx", "metadata.int8_sq.json", "vocab.txt"),
                ("model.int4_full_sq_b64_sym_a8w4.onnx", "metadata.int4_full_sq_b64_sym_a8w4.json", "vocab.txt"),
            ],
            onnx_usage_rows=[
                ("model.int8_sq.onnx", "metadata.int8_sq.json", "17.59 MiB Pure-INT8 opset 17 (default `metadata.json`; 87.8% / 0.9545 Youth AUC, 20.02ms WASM)"),
                ("model.int4_full_sq_b64_sym_a8w4.onnx", "metadata.int4_full_sq_b64_sym_a8w4.json", "10.50 MiB QAT-INT4 (2.8% Youth FPR, 25.21ms WASM)"),
            ],
        ),
        dict(
            tier_name="yanwai-nextgen-edge-bge-uploop-v15",
            feature_version=15,
            license_str="MIT (BAAI/bge-small-zh-v1.5) + Apache-2.0 (Yanwai)",
            backbone="BAAI/bge-small-zh-v1.5 (4L->6L-equiv Shared-Weight UpLoop [L1->L2]x2, H512)",
            role="6L-Equiv Shared-Weight Loop Edge Flagship (15.99 MiB +22 KiB QAT-I4, ctx_flip 2/10, prefix 4/10, Suite H 22/1)",
            include_ckpt=True,
            highlights=[
                "15.99 MiB (14.28 MiB gz) QAT-INT4 (`unique_Q4=78 / MatMulNBits=91`, exact +12 shared `[L1,L2]x2` Q4 calls for only +22 KiB over 4L!).",
                "1-to-1 controlled leap vs 4L `edge-bge-v15`: Adaptive Duel -11 breaks (59->48/100), `dialogue_context_flip` 7->2/10 (matches 134 MiB server!), `prefix_emoji` 9->4/10 (all-time record), Suite H 22/22 TP (1 FP), COLD FP32 0.9018, YOUTH_WATCH 86.5% / 0.9460 AUC (cat4 48/48), 4.80ms 1T CPU / 45.07ms live ort-wasm 1.20.1.",
            ],
            onnx_files=[
                (ROOT / "onnx_v15_exp/yanwai-nextgen-edge-bge-uploop-v15/model.int4_full_sq_b64_sym_a8w4.onnx", "model.int4_full_sq_b64_sym_a8w4.onnx"),
            ],
            meta_files=[
                (ROOT / "onnx_v15_exp/yanwai-nextgen-edge-bge-uploop-v15/metadata.int4_full_sq_b64_sym_a8w4.json", "metadata.json"),
                (ROOT / "onnx_v15_exp/yanwai-nextgen-edge-bge-uploop-v15/metadata.int4_full_sq_b64_sym_a8w4.json", "metadata.int4_full_sq_b64_sym_a8w4.json"),
            ],
            vocab_files=[
                (ROOT / "onnx_v15_exp/yanwai-nextgen-edge-bge-uploop-v15/vocab.pruned_10000.txt", "vocab.txt"),
                (ROOT / "onnx_v15_exp/yanwai-nextgen-edge-bge-uploop-v15/vocab.pruned_10000.txt", "vocab.pruned_10000.txt"),
                (ROOT / "onnx_v15_exp/yanwai-nextgen-edge-bge-uploop-v15/vocab_prune_stats.json", "vocab_prune_stats.json"),
            ],
            audit_files=[
                (ROOT / "reports/v15_nextgen/yanwai-nextgen-edge-bge-uploop-v15_audit/yanwai-nextgen-edge-bge-uploop-v15_audit.txt", "audit/audit.txt"),
                (ROOT / "reports/v15_nextgen/yanwai-nextgen-edge-bge-uploop-v15_audit/yanwai-nextgen-edge-bge-uploop-v15_gate_int4.md", "audit/gate_int4.md"),
                (ROOT / "onnx_v15_exp/yanwai-nextgen-edge-bge-uploop-v15/quant_lab_summary.json", "audit/quant_lab_summary.json"),
                (ROOT / "reports/v15_nextgen/yanwai-nextgen-edge-bge-uploop-v15_audit/youth_watch_bench_qat_int4.json", "audit/youth_watch_bench_qat_int4.json"),
            ],
            smoke_specs=[
                ("model.int4_full_sq_b64_sym_a8w4.onnx", "metadata.json", "vocab.txt"),
            ],
            onnx_usage_rows=[
                ("model.int4_full_sq_b64_sym_a8w4.onnx", "metadata.json", "15.99 MiB QAT-INT4 6L-equiv UpLoop (`unique_Q4=78/91`, 45.07ms WASM)"),
            ],
        ),
        dict(
            tier_name="yanwai-nextgen-edge-bge5-v15",
            feature_version=15,
            license_str="MIT (BAAI/bge-small-zh-v1.5 LLaMA-Pro 5L) + Apache-2.0 (Yanwai)",
            backbone="BAAI/bge-small-zh-v1.5 expanded LLaMA-Pro 5L x H512 (35.9M params)",
            role="All-Round Youth Edge Champion (17.70 MiB QAT-I4, #1 Edge YOUTH_WATCH 88.5% F1, #1 Zero-Cracked Duel 39/100)",
            include_ckpt=True,
            highlights=[
                "17.70 MiB (15.84 MiB gz) QAT-INT4 (`unique_Q4=84 / MatMulNBits=85`, V=10K): #1 Edge YOUTH_WATCH_BENCH 88.5% Acc / 88.5% F1 (beats 133.99 MiB santa-lite-v2 by +2.9pp F1 at 1/7.6 size; cat4 48/48, cat5 91.7%, cat3 80.6%, 0/48 banter FP).",
                "#1 Zero-Cracked 350/350t Adaptive Duel (39/100, 11.1%/turn, 4/20 FP, all 10 tracks <= 8/10), 4.83ms 1T CPU / 45.59ms live ort-wasm 1.20.1.",
            ],
            onnx_files=[
                (ROOT / "onnx_v15_exp/yanwai-nextgen-edge-bge5-v15/model.int4_full_sq_b64_sym_a8w4.onnx", "model.int4_full_sq_b64_sym_a8w4.onnx"),
            ],
            meta_files=[
                (ROOT / "onnx_v15_exp/yanwai-nextgen-edge-bge5-v15/metadata.int4_full_sq_b64_sym_a8w4.json", "metadata.json"),
                (ROOT / "onnx_v15_exp/yanwai-nextgen-edge-bge5-v15/metadata.int4_full_sq_b64_sym_a8w4.json", "metadata.int4_full_sq_b64_sym_a8w4.json"),
            ],
            vocab_files=[
                (ROOT / "onnx_v15_exp/yanwai-nextgen-edge-bge5-v15/vocab.pruned_10000.txt", "vocab.txt"),
                (ROOT / "onnx_v15_exp/yanwai-nextgen-edge-bge5-v15/vocab.pruned_10000.txt", "vocab.pruned_10000.txt"),
                (ROOT / "onnx_v15_exp/yanwai-nextgen-edge-bge5-v15/vocab_prune_stats.json", "vocab_prune_stats.json"),
            ],
            audit_files=[
                (ROOT / "reports/v15_nextgen/yanwai-nextgen-edge-bge5-v15_audit/yanwai-nextgen-edge-bge5-v15_audit.txt", "audit/audit.txt"),
                (ROOT / "reports/v15_nextgen/yanwai-nextgen-edge-bge5-v15_audit/yanwai-nextgen-edge-bge5-v15_gate_int4.md", "audit/gate_int4.md"),
                (ROOT / "onnx_v15_exp/yanwai-nextgen-edge-bge5-v15/quant_lab_summary.json", "audit/quant_lab_summary.json"),
                (ROOT / "reports/v15_nextgen/yanwai-nextgen-edge-bge5-v15_audit/youth_watch_bench_qat_int4.json", "audit/youth_watch_bench_qat_int4.json"),
            ],
            smoke_specs=[
                ("model.int4_full_sq_b64_sym_a8w4.onnx", "metadata.json", "vocab.txt"),
            ],
            onnx_usage_rows=[
                ("model.int4_full_sq_b64_sym_a8w4.onnx", "metadata.json", "17.70 MiB QAT-INT4 LLaMA-Pro 5L (88.5% Youth F1, 39/100 Duel, 45.59ms WASM)"),
            ],
        ),
        dict(
            tier_name="yanwai-nextgen-edge-bge-v15",
            feature_version=15,
            license_str="MIT (BAAI/bge-small-zh-v1.5) + Apache-2.0 (Yanwai)",
            backbone="BAAI/bge-small-zh-v1.5 (4L x H512, fv=15 Prop 1A)",
            role="Fastest 4L Prop 1A Ablation Baseline (15.97 MiB QAT-I4, 3.70ms 1T CPU, COLD 0.9011 / BalF1 0.701)",
            include_ckpt=False,
            highlights=[
                "15.97 MiB (14.26 MiB gz) QAT-INT4 (`unique_Q4=78 / MatMulNBits=79`, V=10K): Fastest 1T CPU latency across the entire family (3.70ms 1T / 32.89ms live ort-wasm 1.20.1).",
                "COLD 0.9011 (> FP32 0.9009, BalF1 0.7006), SCCD 0.8521, YOUTH_WATCH_BENCH 85.4% / 85.0% F1 (cat4 48/48, 0/48 banter FP); serves as exact 4L control baseline for UpLoop (+22 KiB) and LLaMA-Pro 5L.",
            ],
            onnx_files=[
                (ROOT / "onnx_v15_exp/yanwai-nextgen-edge-bge-v15/model.int4_full_sq_b64_sym_a8w4.onnx", "model.int4_full_sq_b64_sym_a8w4.onnx"),
            ],
            meta_files=[
                (ROOT / "onnx_v15_exp/yanwai-nextgen-edge-bge-v15/metadata.int4_full_sq_b64_sym_a8w4.json", "metadata.json"),
                (ROOT / "onnx_v15_exp/yanwai-nextgen-edge-bge-v15/metadata.int4_full_sq_b64_sym_a8w4.json", "metadata.int4_full_sq_b64_sym_a8w4.json"),
            ],
            vocab_files=[
                (ROOT / "onnx_v15_exp/yanwai-nextgen-edge-bge-v15/vocab.pruned_10000.txt", "vocab.txt"),
                (ROOT / "onnx_v15_exp/yanwai-nextgen-edge-bge-v15/vocab.pruned_10000.txt", "vocab.pruned_10000.txt"),
                (ROOT / "onnx_v15_exp/yanwai-nextgen-edge-bge-v15/vocab_prune_stats.json", "vocab_prune_stats.json"),
            ],
            audit_files=[
                (ROOT / "reports/v15_nextgen/yanwai-nextgen-edge-bge-v15_audit/yanwai-nextgen-edge-bge-v15_audit.txt", "audit/audit.txt"),
                (ROOT / "reports/v15_nextgen/yanwai-nextgen-edge-bge-v15_audit/yanwai-nextgen-edge-bge-v15_gate_int4.md", "audit/gate_int4.md"),
                (ROOT / "onnx_v15_exp/yanwai-nextgen-edge-bge-v15/quant_lab_summary.json", "audit/quant_lab_summary.json"),
                (ROOT / "reports/v15_nextgen/yanwai-nextgen-edge-bge-v15_audit/youth_watch_bench_qat_int4.json", "audit/youth_watch_bench_qat_int4.json"),
            ],
            smoke_specs=[
                ("model.int4_full_sq_b64_sym_a8w4.onnx", "metadata.json", "vocab.txt"),
            ],
            onnx_usage_rows=[
                ("model.int4_full_sq_b64_sym_a8w4.onnx", "metadata.json", "15.97 MiB QAT-INT4 4L baseline (3.70ms 1T CPU, 32.89ms WASM)"),
            ],
        ),
        dict(
            tier_name="yanwai-nextgen-lite-v15",
            feature_version=15,
            license_str="Apache-2.0 (hfl/chinese-lert-base + Yanwai)",
            backbone="hfl/chinese-lert-base (12L x H768, fv=15 Prop 1A, 123.77M params)",
            role="Server/Cloud CPU Flagship (134.38 MiB SQ-I8, SCCD 0.8743 / Imp 0.7848 beats 8B Teacher, 93.0% Youth [1.1% FPR])",
            include_ckpt=True,
            highlights=[
                "134.38 MiB SmoothQuant INT8 (29.4ms 4T CPU): matches 7.66B Santa-8B Teacher on SCCD CommAUC (0.8743 == 0.8743) and BEATS 8B Teacher on SCCD Implicit (+2.01pt: 0.7848 vs 0.7647) at 1/62 the parameters.",
                "All-time encoder records on ToxiCloakCN strict_unseen (0.8333 / 0.7933) and YOUTH_WATCH_BENCH (93.0% Acc/F1, 0.9711 AUC, 1.1% FPR [2/180], upstander cat7 2.1% FP), plus 44/100 Adaptive Duel (1/20 FP, prefix_emoji 4/10).",
            ],
            onnx_files=[
                (ROOT / "onnx_v15_exp/yanwai-nextgen-lite-v15/model.int8.onnx", "model.int8.onnx"),
            ],
            meta_files=[
                (ROOT / "checkpoints_v15_exp/yanwai-nextgen-lite-v15/metadata.json", "metadata.json"),
            ],
            vocab_files=[
                (ROOT / "checkpoints_v15_exp/yanwai-nextgen-lite-v15/vocab.txt", "vocab.txt"),
            ],
            audit_files=[
                (ROOT / "reports/v15_nextgen/yanwai-nextgen-lite-v15_audit/yanwai-nextgen-lite-v15_audit.txt", "audit/audit.txt"),
                (ROOT / "reports/v15_nextgen/yanwai-nextgen-lite-v15_audit/yanwai-nextgen-lite-v15_gate_int8.md", "audit/gate_int8.md"),
                (ROOT / "onnx_v15_exp/yanwai-nextgen-lite-v15/onnx_benchmark.json", "audit/onnx_benchmark.json"),
                (ROOT / "reports/v15_nextgen/yanwai-nextgen-lite-v15_audit/youth_watch_bench_int8.json", "audit/youth_watch_bench_int8.json"),
            ],
            smoke_specs=[
                ("model.int8.onnx", "metadata.json", "vocab.txt"),
            ],
            onnx_usage_rows=[
                ("model.int8.onnx", "metadata.json", "134.38 MiB SmoothQuant INT8 Server Flagship (29.4ms 4T CPU, 93.0% Youth)"),
            ],
        ),
    ]

    archives: List[Dict[str, Any]] = []
    for sp in specs:
        onnx_rec = stage_onnx_archive(
            dist_root=dist_root,
            tier_name=sp["tier_name"],
            feature_version=sp["feature_version"],
            license_str=sp["license_str"],
            backbone=sp["backbone"],
            role=sp["role"],
            highlights=sp["highlights"],
            onnx_files=sp["onnx_files"],
            meta_files=sp["meta_files"],
            vocab_files=sp["vocab_files"],
            audit_files=sp["audit_files"],
            smoke_specs=sp["smoke_specs"],
            onnx_usage_rows=sp["onnx_usage_rows"],
        )
        archives.append(onnx_rec)
        if sp["include_ckpt"]:
            ckpt_rec = stage_ckpt_archive(
                dist_root=dist_root,
                tier_name=sp["tier_name"],
                ckpt_dir=ROOT / "checkpoints_v15_exp" / sp["tier_name"],
                feature_version=sp["feature_version"],
                license_str=sp["license_str"],
                backbone=sp["backbone"],
                role=sp["role"],
                highlights=sp["highlights"],
            )
            archives.append(ckpt_rec)

    print("\n=== [2/3] Writing RELEASE_MANIFEST.json & SHA256SUMS-release.txt ===", flush=True)
    all_purity = all(a["purity_ok"] for a in archives)
    all_hygiene = all(a["hygiene_ok"] for a in archives)
    all_smoke = all(a["smoke_all_ok"] for a in archives)
    total_bytes = sum(a["bytes"] for a in archives)

    manifest = {
        "release": "yanwai-nextgen",
        "feature_version": 15,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "external_pushes": 0,
        "zero_nc_verified": all_purity,
        "hygiene_verified": all_hygiene,
        "all_onnx_smoke_ok": all_smoke,
        "archive_count": len(archives),
        "total_archive_bytes": total_bytes,
        "total_archive_mib": round(total_bytes / 1048576.0, 2),
        "archives": archives,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    manifest_path = dist_root / "RELEASE_MANIFEST.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Flat SHA256SUMS-release.txt covering all 11 archives + RELEASE_MANIFEST.json
    sha_entries = [f"{a['sha256']}  {a['name']}" for a in archives]
    sha_entries.append(f"{sha256_file(manifest_path)}  {manifest_path.name}")
    sha_path = dist_root / "SHA256SUMS-release.txt"
    sha_path.write_text("\n".join(sha_entries) + "\n", encoding="utf-8")

    print("\n=== [3/3] Verifying sha256sum -c SHA256SUMS-release.txt ===", flush=True)
    sha_cmd = ["sha256sum", "-c", "SHA256SUMS-release.txt"] if shutil.which("sha256sum") else ["shasum", "-a", "256", "-c", "SHA256SUMS-release.txt"]
    proc = subprocess.run(sha_cmd, cwd=str(dist_root), capture_output=True, text=True)
    print(proc.stdout.strip(), flush=True)
    if proc.returncode != 0:
        print(proc.stderr, file=sys.stderr)
        sys.exit(1)

    ok_lines = [ln for ln in proc.stdout.strip().splitlines() if ln.endswith(": OK")]
    assert len(ok_lines) == len(sha_entries), f"Expected {len(sha_entries)} OK lines, got {len(ok_lines)}"

    dist_files = sorted(p.name for p in dist_root.iterdir())
    expected_count = len(archives) + 2  # archives + RELEASE_MANIFEST.json + SHA256SUMS-release.txt
    assert len(dist_files) == expected_count, f"Unexpected files in {dist_root}: {dist_files}"

    print(
        f"\n[ALL DONE] Staged {len(archives)} deterministic archives ({manifest['total_archive_mib']:.2f} MiB) + "
        f"RELEASE_MANIFEST.json + SHA256SUMS-release.txt ({len(ok_lines)}/{len(sha_entries)} OK) in {manifest['elapsed_s']}s | "
        f"purity={all_purity} | hygiene={all_hygiene} | smoke={all_smoke}",
        flush=True,
    )
    if not (all_purity and all_hygiene and all_smoke):
        sys.exit(1)


if __name__ == "__main__":
    main()
