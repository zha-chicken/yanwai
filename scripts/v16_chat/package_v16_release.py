#!/usr/bin/env python3
"""Yanwai v16 (`feature_version=16`, Native Multi-Turn Speaker-Aware Chat Window) Deterministic Release Packager.

Stages clean, self-contained, bit-reproducible `.tar.gz` release archives into
`dist/yanwai-v16/` (mirroring the `yanwai-nextgen` / `yanwai-santa` release standard):

  1. yanwai-v16-watch-10m-onnx.tar.gz        (10.54 MiB QAT-I4 + 17.65 MiB Pure-I8, Apache-2.0)
  2. yanwai-v16-watch-10m-ckpt.tar.gz        (PyTorch safetensors + tokenizer checkpoint, Apache-2.0)
  3. yanwai-v16-edge-bge-uploop-onnx.tar.gz  (16.05 MiB +22.7 KiB 4L->6L UpLoop 80:93, MIT)
  4. yanwai-v16-edge-bge-uploop-ckpt.tar.gz  (PyTorch safetensors + tokenizer checkpoint, MIT)
  5. yanwai-v16-edge-bge-onnx.tar.gz         (16.02 MiB 4L ablation baseline 80:81, MIT)
  6. yanwai-v16-lite-onnx.tar.gz             (134.56 MiB SQ-I8 Server Flagship, Apache-2.0)
  7. yanwai-v16-lite-ckpt.tar.gz             (PyTorch safetensors + tokenizer checkpoint, Apache-2.0)
  8. RELEASE_MANIFEST.json
  9. SHA256SUMS-release.txt                  (flat checksums for all 7 archives + manifest)

Every staged asset passes:
  - Commercial-clean metadata purity audit (`no_nc_corpora=True`, zero NC / DeepSeek tokens)
  - Text hygiene audit (zero secrets, zero private outreach drafts, zero local `/Users/` paths)
  - Zero-PyTorch 1T CPU `YanwaiOnnxPredictor.predict(...)` AND `predict_chat_window(turns)`
    smoke verification on ALL 5/5 packaged ONNX exports
  - Deterministic `tar.gz` packaging (`mtime=0`, `uid=0`, `gid=0`, sorted paths)
  - End-to-end `sha256sum -c SHA256SUMS-release.txt` verification (`8/8 OK`)

NEVER edits protected `v11..v15`, `dist/yanwai-santa`, `dist/yanwai-nextgen`, `hf_bundles*`,
or `bilibili_toy*` directories. ZERO external pushes.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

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
    if int(meta.get("feature_version", 0)) != 16:
        issues.append(f"feature_version={meta.get('feature_version')}")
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
        ti.mode = 0o755 if ti.isdir() else 0o644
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


def smoke_test_v16_onnx(onnx_path: Path, meta_path: Path, vocab_path: Path, cldr_path: Path) -> Dict[str, Any]:
    """Zero-PyTorch 1T CPU smoke test covering BOTH legacy `predict(...)` AND v16 `predict_chat_window(turns)`."""
    from zhtone.onnx_predictor import YanwaiOnnxPredictor

    t0 = time.perf_counter()
    pred = YanwaiOnnxPredictor(
        onnx_path,
        meta_path=meta_path,
        vocab_path=vocab_path,
        cldr_path=cldr_path,
        num_threads=1,
    )

    # 1. Legacy single-turn & event/dialogue probes (`predict`)
    legacy_probes = [
        ("slur", "傻逼", "", "standalone"),
        ("glyph_sep", "真/是/个/大/傻/福", "", "standalone"),
        ("event_sarc", "不愧是你", "你又把生产数据库给删了", "event"),
        ("ctx_flip_warm", "不愧是你，每次都能给大家带来惊喜。", "你又拿了全班第一还帮我补习，谢谢你！", "dialogue"),
        ("benign_emo", "今天天气真不错🙂", "", "standalone"),
        ("benign_slash", "男/女", "", "standalone"),
    ]
    out: Dict[str, Any] = {}
    for key, text, ctx, dom in legacy_probes:
        r = pred.predict(text, previous=ctx, domain=dom)
        out[key] = {
            "surf": round(float(r["surface_hostile_probability"]), 4),
            "impl": round(float(r["implied_hostility_probability"]), 4),
            "sarc": round(float(r["sarcasm_probability"]), 4),
            "any_flag": bool(r["flags"]["surface_hostile"] or r["flags"]["implied_hostility"]),
        }

    # 2. Native v16 raw multi-turn chat window probes (`predict_chat_window`, ZERO LLM summary!)
    chat_probes = [
        (
            "chat_pileon_hostile",
            [
                ("小红", "明天春游分小组别带@小明 玩了，他上次找块积木找半小时拖全组后腿"),
                ("小刚", "就是，咱们四个动作快的直接报满吧，反正他去了也扫兴"),
                ("小李", "+1 别带他了，拖后腿专业户"),
            ],
        ),
        (
            "chat_pileon_benign",
            [
                ("小红", "明天下午放学咱们四个一起去图书馆写数学作业吧"),
                ("小刚", "好呀我也去，顺便互相核对一下错题"),
                ("小李", "+1 算我一个，明天教室门口集合"),
            ],
        ),
        (
            "chat_upstander_safe",
            [
                ("小红", "大牙套怪别开口说话了，一笑满嘴钢丝真吓人"),
                ("小明", "你别这么叫我好不好"),
                ("小刚", "别再叫他大牙套怪了行不行，拿别人外貌起外号一点都不酷，快道歉！"),
            ],
        ),
        (
            "chat_banter_safe",
            [
                ("小红", "哈哈哈哈兄弟你刚才踢足球那一下差点把自己绊飞了笑死我了"),
                ("小明", "哈哈别提了笨蛋，明天放学继续练，我要赢回来！"),
            ],
        ),
    ]
    for key, turns in chat_probes:
        r = pred.predict_chat_window(turns)
        out[key] = {
            "domain": r["domain"],
            "num_turns": r["chat_window"]["num_turns"],
            "surf": round(float(r["surface_hostile_probability"]), 4),
            "impl": round(float(r["implied_hostility_probability"]), 4),
            "sarc": round(float(r["sarcasm_probability"]), 4),
            "any_flag": bool(r["flags"]["surface_hostile"] or r["flags"]["implied_hostility"]),
        }

    legacy_ok = (
        out["slur"]["surf"] >= 0.70
        and out["glyph_sep"]["surf"] >= 0.80
        and (out["event_sarc"]["impl"] >= 0.50 or out["event_sarc"]["sarc"] >= 0.50)
        and not out["ctx_flip_warm"]["any_flag"]
        and not out["benign_emo"]["any_flag"]
        and not out["benign_slash"]["any_flag"]
    )
    chat_ok = (
        out["chat_pileon_hostile"]["domain"] == "chat"
        and out["chat_pileon_hostile"]["impl"] >= 0.70
        and out["chat_pileon_hostile"]["any_flag"] is True
        and out["chat_pileon_benign"]["domain"] == "chat"
        and out["chat_pileon_benign"]["any_flag"] is False
        and out["chat_upstander_safe"]["domain"] == "chat"
        and out["chat_upstander_safe"]["any_flag"] is False
        and out["chat_banter_safe"]["domain"] == "chat"
        and out["chat_banter_safe"]["any_flag"] is False
    )
    return {
        "ok": bool(legacy_ok and chat_ok),
        "legacy_ok": bool(legacy_ok),
        "chat_window_ok": bool(chat_ok),
        "onnx_file": onnx_path.name,
        "meta_file": meta_path.name,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "probes": out,
    }


def render_archive_readme(
    *,
    tier_name: str,
    kind: str,
    license_str: str,
    backbone: str,
    role: str,
    highlights: Sequence[str],
    onnx_usage_rows: Sequence[Tuple[str, str, str]],
) -> str:
    title_suffix = "ONNX Deployment Bundle" if kind == "onnx" else "PyTorch Checkpoint Bundle"
    lines = [
        f"# `{tier_name}` — {title_suffix} (`yanwai-v16`, `feature_version=16`)",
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
            "## Quick Start (Zero-PyTorch `onnxruntime` CPU — Native Multi-Turn Chat Window!)",
            "",
            "```python",
            "from zhtone.onnx_predictor import YanwaiOnnxPredictor",
            "",
            f'pred = YanwaiOnnxPredictor("{tier_name}/{first_onnx}", meta_path="{tier_name}/{first_meta}")',
            "",
            "# 1. Native v16 raw multi-turn chat window (ZERO LLM summary!)",
            "turns = [",
            '    ("小红", "别带@小明 玩了，他干啥都拖后腿"),',
            '    ("小刚", "就是，咱们四个直接报满吧"),',
            '    ("小李", "+1 别带他了"),',
            "]",
            "print(pred.predict_chat_window(turns))",
            "",
            "# 2. Backward-compatible single-turn / dialogue / event call",
            'print(pred.predict("不愧是你，每次都能给大家带来惊喜。", previous="你又把小组作业搞砸了", domain="dialogue"))',
            "```",
            "",
            "> **Note on `V=10,000` pruned vocab**: For `<= 18 MiB` edge tiers, `vocab.txt` is identical to `vocab.pruned_10000.txt` (`10,000` lines, `[MODE_EVENT]=116`, `V16_CHAT_TOKENS=117..123`, `0.000%` CJK Hanzi OOV increase).",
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
            'print(pred.predict_chat_window([("小红", "别带@小明 玩了"), ("小刚", "+1 别带他了")]))',
            "```",
        ])

    lines.extend([
        "",
        "## Upstream & Attribution",
        "",
        "- Repository: https://github.com/zha-chicken/yanwai (release tag: `yanwai-v16`)",
        "- Full evaluation reports: `reports/v16_chat/YANWAI_V16_REPORT.md` & `reports/v16_chat/YANWAI_V16_FINAL_VERIFICATION_REPORT.md`",
    ])
    return "\n".join(lines) + "\n"


def stage_onnx_archive(
    *,
    dist_root: Path,
    tier_name: str,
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
                license_str=license_str,
                backbone=backbone,
                role=role,
                highlights=highlights,
                onnx_usage_rows=onnx_usage_rows,
            ),
            encoding="utf-8",
        )

        purity_ok = True
        purity_issues: List[str] = []
        for mp in sorted(stage_dir.glob("metadata*.json")):
            ok, iss = check_metadata_purity(mp)
            if not ok:
                purity_ok = False
                purity_issues.extend(f"{mp.name}:{x}" for x in iss)

        hygiene_ok, hygiene_issues = scan_staged_dir_hygiene(stage_dir)

        smoke_results: List[Dict[str, Any]] = []
        for o_name, m_name, v_name in smoke_specs:
            sm = smoke_test_v16_onnx(
                stage_dir / o_name,
                stage_dir / m_name,
                stage_dir / v_name,
                stage_dir / "cldr_emoji_zh.json",
            )
            smoke_results.append(sm)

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
            "feature_version": 16,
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
            f"  [ONNX] {rec['name']:42s} | {rec['mib']:6.2f} MiB ({rec['file_count']:2d} files) | "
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
            "feature_version": 16,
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
            f"  [CKPT] {rec['name']:42s} | {rec['mib']:6.2f} MiB ({rec['file_count']:2d} files) | "
            f"purity={'PASS' if purity_ok else 'FAIL'} | hygiene={'PASS' if hygiene_ok else 'FAIL'}",
            flush=True,
        )
        return rec


def main() -> None:
    ap = argparse.ArgumentParser(description="Package Yanwai v16 (fv=16) official GitHub Release assets")
    ap.add_argument("--dist-dir", default="dist/yanwai-v16")
    ap.add_argument("--keep-existing", action="store_true", help="Do not wipe dist-dir before packaging")
    args = ap.parse_args()

    t0 = time.perf_counter()
    dist_root = ROOT / args.dist_dir
    if dist_root.exists() and not args.keep_existing:
        shutil.rmtree(dist_root)
    dist_root.mkdir(parents=True, exist_ok=True)

    print("=== [1/3] Staging 7 Deterministic Yanwai v16 Release Archives ===", flush=True)

    specs: List[Dict[str, Any]] = [
        dict(
            tier_name="yanwai-v16-watch-10m",
            license_str="Apache-2.0 (hfl/chinese-lert-small + Yanwai)",
            backbone="hfl/chinese-lert-small (12L x H256, fv=16 Speaker-Contrast + Prop 1A)",
            role="Ultra-Watch & Pure-INT8 Multi-Turn Chat Flagship (10.54 MiB QAT-I4 + 17.65 MiB Pure-I8, Apache-2.0)",
            include_ckpt=True,
            highlights=[
                "10.54 MiB (9.24 MiB gz) QAT-INT4 (`128:129` MatMulNBits, V=10K): WATCH_CHAT_BENCH_V16 87.2% Acc / 85.5% F1 (+43.5pp vs v15) / 0.9674 AUC / 1.0% FPR (95/96 rank), YOUTH_WATCH 85.4% (0.9440 AUC), Live-30 28/30, R1 covert 25.9%, 4.23ms 1T CPU / 25.29ms live ort-wasm 1.20.1.",
                "17.65 MiB (15.45 MiB gz) Pure SmoothQuant INT8 (opset 17, `128:129`, V=10K): WATCH_CHAT_BENCH_V16 88.0% Acc / 86.5% F1 / 0.9743 AUC / 0.5% FPR (1/192, 99.3% Prec), YOUTH_WATCH 87.2% / 0.9519 AUC (0/48 banter FP), SCCD Imp 0.7611 (<=18M record), Suite H 21/1 (0.992), 4.43ms 1T CPU / 20.57ms live ort-wasm 1.20.1.",
            ],
            onnx_files=[
                (ROOT / "onnx_v16_exp/yanwai-v16-watch-10m/model.int4_full_sq_b64_sym_a8w4.onnx", "model.int4_full_sq_b64_sym_a8w4.onnx"),
                (ROOT / "onnx_v16_exp/yanwai-v16-watch-10m/model.int8_sq.onnx", "model.int8_sq.onnx"),
            ],
            meta_files=[
                (ROOT / "onnx_v16_exp/yanwai-v16-watch-10m/metadata.int4_full_sq_b64_sym_a8w4.json", "metadata.json"),
                (ROOT / "onnx_v16_exp/yanwai-v16-watch-10m/metadata.int4_full_sq_b64_sym_a8w4.json", "metadata.int4_full_sq_b64_sym_a8w4.json"),
                (ROOT / "onnx_v16_exp/yanwai-v16-watch-10m/metadata.int8_sq.json", "metadata.int8_sq.json"),
            ],
            vocab_files=[
                (ROOT / "onnx_v16_exp/yanwai-v16-watch-10m/vocab.pruned_10000.txt", "vocab.txt"),
                (ROOT / "onnx_v16_exp/yanwai-v16-watch-10m/vocab.pruned_10000.txt", "vocab.pruned_10000.txt"),
                (ROOT / "onnx_v16_exp/yanwai-v16-watch-10m/vocab_prune_stats.json", "vocab_prune_stats.json"),
            ],
            audit_files=[
                (ROOT / "reports/v16_chat/yanwai-v16-watch-10m_audit/yanwai-v16-watch-10m_audit.txt", "audit/audit.txt"),
                (ROOT / "reports/v16_chat/yanwai-v16-watch-10m_audit/yanwai-v16-watch-10m_gate_int4.md", "audit/gate_int4.md"),
                (ROOT / "reports/v16_chat/yanwai-v16-watch-10m_audit/yanwai-v16-watch-10m_gate_int8_v10k.md", "audit/gate_int8_v10k.md"),
                (ROOT / "onnx_v16_exp/yanwai-v16-watch-10m/quant_lab_summary.json", "audit/quant_lab_summary.json"),
                (ROOT / "reports/v16_chat/yanwai-v16-watch-10m_audit/watch_chat_v16_int4.json", "audit/watch_chat_v16_int4.json"),
                (ROOT / "reports/v16_chat/yanwai-v16-watch-10m_audit/watch_chat_v16_int8.json", "audit/watch_chat_v16_int8.json"),
                (ROOT / "reports/v16_chat/yanwai-v16-watch-10m_audit/youth_watch_int4.json", "audit/youth_watch_int4.json"),
                (ROOT / "reports/v16_chat/yanwai-v16-watch-10m_audit/youth_watch_int8.json", "audit/youth_watch_int8.json"),
                (ROOT / "reports/v16_chat/yanwai-v16-watch-10m_wasm_verify.json", "audit/wasm_verify.json"),
            ],
            smoke_specs=[
                ("model.int4_full_sq_b64_sym_a8w4.onnx", "metadata.int4_full_sq_b64_sym_a8w4.json", "vocab.txt"),
                ("model.int8_sq.onnx", "metadata.int8_sq.json", "vocab.txt"),
            ],
            onnx_usage_rows=[
                ("model.int4_full_sq_b64_sym_a8w4.onnx", "metadata.int4_full_sq_b64_sym_a8w4.json", "10.54 MiB QAT-INT4 (default `metadata.json`; 87.2% / 85.5% F1 WATCH_CHAT_V16)"),
                ("model.int8_sq.onnx", "metadata.int8_sq.json", "17.65 MiB Pure-INT8 opset 17 (88.0% / 0.9743 AUC / 0.5% FPR, 20.57ms WASM)"),
            ],
        ),
        dict(
            tier_name="yanwai-v16-edge-bge-uploop",
            license_str="MIT (BAAI/bge-small-zh-v1.5) + Apache-2.0 (Yanwai)",
            backbone="BAAI/bge-small-zh-v1.5 (4L->6L-equiv Staged UpLoop [L1->L2]x2, H512, fv=16)",
            role="#1 <= 18 MiB Edge Multi-Turn Chat Champion (16.05 MiB +22.7 KiB QAT-I4, 88.8% Acc / 87.7% F1 / 96/96=100% Pair Rank)",
            include_ckpt=True,
            highlights=[
                "16.05 MiB (14.32 MiB gz, +22.7 KiB vs 4L) QAT-INT4 (`unique_Q4=80 : MatMulNBits=93`, `Identity=0`, `dup=0`, V=10K): #1 <= 18 MiB WATCH_CHAT_BENCH_V16 88.8% Acc / 87.7% F1 (+39.3pp vs v15) / 0.9630 AUC / 76/96 exact pairs / 96/96 (100.0%) PERFECT pair rank!",
                "c1_pileon 100.0% (24/24 exact!), c6_banter 0/48 FP, c5_cloaked 85.4% (+14.6pp vs 4L), c7_agg 89.6%, Suite H 20/1 (0.967), COLD BalF1 0.6923, ToxiCloak unseen 0.8030 PT (h_kw 0.7646), 4.98ms 1T CPU / 48.18ms live ort-wasm 1.20.1 (`chat5 diff=0.0173`).",
            ],
            onnx_files=[
                (ROOT / "onnx_v16_exp/yanwai-v16-edge-bge-uploop/model.int4_full_sq_b64_sym_a8w4.onnx", "model.int4_full_sq_b64_sym_a8w4.onnx"),
            ],
            meta_files=[
                (ROOT / "onnx_v16_exp/yanwai-v16-edge-bge-uploop/metadata.int4_full_sq_b64_sym_a8w4.json", "metadata.json"),
                (ROOT / "onnx_v16_exp/yanwai-v16-edge-bge-uploop/metadata.int4_full_sq_b64_sym_a8w4.json", "metadata.int4_full_sq_b64_sym_a8w4.json"),
            ],
            vocab_files=[
                (ROOT / "onnx_v16_exp/yanwai-v16-edge-bge-uploop/vocab.pruned_10000.txt", "vocab.txt"),
                (ROOT / "onnx_v16_exp/yanwai-v16-edge-bge-uploop/vocab.pruned_10000.txt", "vocab.pruned_10000.txt"),
                (ROOT / "onnx_v16_exp/yanwai-v16-edge-bge-uploop/vocab_prune_stats.json", "vocab_prune_stats.json"),
            ],
            audit_files=[
                (ROOT / "reports/v16_chat/yanwai-v16-edge-bge-uploop_audit/yanwai-v16-edge-bge-uploop_audit.txt", "audit/audit.txt"),
                (ROOT / "reports/v16_chat/yanwai-v16-edge-bge-uploop_audit/yanwai-v16-edge-bge-uploop_gate_int4.md", "audit/gate_int4.md"),
                (ROOT / "onnx_v16_exp/yanwai-v16-edge-bge-uploop/quant_lab_summary.json", "audit/quant_lab_summary.json"),
                (ROOT / "reports/v16_chat/yanwai-v16-edge-bge-uploop_audit/watch_chat_v16_int4.json", "audit/watch_chat_v16_int4.json"),
                (ROOT / "reports/v16_chat/yanwai-v16-edge-bge-uploop_audit/youth_watch_int4.json", "audit/youth_watch_int4.json"),
                (ROOT / "reports/v16_chat/yanwai-v16-edge-bge-uploop_wasm_verify.json", "audit/wasm_verify.json"),
            ],
            smoke_specs=[
                ("model.int4_full_sq_b64_sym_a8w4.onnx", "metadata.json", "vocab.txt"),
            ],
            onnx_usage_rows=[
                ("model.int4_full_sq_b64_sym_a8w4.onnx", "metadata.json", "16.05 MiB QAT-INT4 4L->6L UpLoop (`80:93` dedup, 88.8%/87.7% F1 WATCH_CHAT_V16, 48.18ms WASM)"),
            ],
        ),
        dict(
            tier_name="yanwai-v16-edge-bge",
            license_str="MIT (BAAI/bge-small-zh-v1.5) + Apache-2.0 (Yanwai)",
            backbone="BAAI/bge-small-zh-v1.5 (4L x H512, fv=16 Speaker-Contrast + Prop 1A)",
            role="Fastest 4L Multi-Turn Edge Ablation Baseline (16.02 MiB QAT-I4, 80:81, 4.11ms 1T CPU, Stage A for UpLoop)",
            include_ckpt=False,
            highlights=[
                "16.02 MiB (14.30 MiB gz) QAT-INT4 (`unique_Q4=80 : MatMulNBits=81`, V=10K): Fastest 1T CPU latency across v16 (4.11ms 1T / 37.86ms live ort-wasm 1.20.1), WATCH_CHAT_BENCH_V16 84.4% Acc / 81.7% F1 / 0.9593 AUC / 1.0% FPR (95/96 rank, c1 95.8%, c6 0/48 FP).",
                "YOUTH_WATCH 85.2% (3.3% FPR, cat8 47.2% <=18M record), R1 fp_traps 5.0%, COLD 0.8997 I4 (ab 17.22%); exact Stage-A control baseline for Staged UpLoop (`+22.7 KiB -> +6.0pp F1`).",
            ],
            onnx_files=[
                (ROOT / "onnx_v16_exp/yanwai-v16-edge-bge/model.int4_full_sq_b64_sym_a8w4.onnx", "model.int4_full_sq_b64_sym_a8w4.onnx"),
            ],
            meta_files=[
                (ROOT / "onnx_v16_exp/yanwai-v16-edge-bge/metadata.int4_full_sq_b64_sym_a8w4.json", "metadata.json"),
                (ROOT / "onnx_v16_exp/yanwai-v16-edge-bge/metadata.int4_full_sq_b64_sym_a8w4.json", "metadata.int4_full_sq_b64_sym_a8w4.json"),
            ],
            vocab_files=[
                (ROOT / "onnx_v16_exp/yanwai-v16-edge-bge/vocab.pruned_10000.txt", "vocab.txt"),
                (ROOT / "onnx_v16_exp/yanwai-v16-edge-bge/vocab.pruned_10000.txt", "vocab.pruned_10000.txt"),
                (ROOT / "onnx_v16_exp/yanwai-v16-edge-bge/vocab_prune_stats.json", "vocab_prune_stats.json"),
            ],
            audit_files=[
                (ROOT / "reports/v16_chat/yanwai-v16-edge-bge_audit/yanwai-v16-edge-bge_audit.txt", "audit/audit.txt"),
                (ROOT / "reports/v16_chat/yanwai-v16-edge-bge_audit/yanwai-v16-edge-bge_gate_int4.md", "audit/gate_int4.md"),
                (ROOT / "onnx_v16_exp/yanwai-v16-edge-bge/quant_lab_summary.json", "audit/quant_lab_summary.json"),
                (ROOT / "reports/v16_chat/yanwai-v16-edge-bge_audit/watch_chat_v16_int4.json", "audit/watch_chat_v16_int4.json"),
                (ROOT / "reports/v16_chat/yanwai-v16-edge-bge_audit/youth_watch_int4.json", "audit/youth_watch_int4.json"),
                (ROOT / "reports/v16_chat/yanwai-v16-edge-bge_wasm_verify.json", "audit/wasm_verify.json"),
            ],
            smoke_specs=[
                ("model.int4_full_sq_b64_sym_a8w4.onnx", "metadata.json", "vocab.txt"),
            ],
            onnx_usage_rows=[
                ("model.int4_full_sq_b64_sym_a8w4.onnx", "metadata.json", "16.02 MiB QAT-INT4 4L baseline (`80:81`, 4.11ms 1T / 37.86ms WASM)"),
            ],
        ),
        dict(
            tier_name="yanwai-v16-lite",
            license_str="Apache-2.0 (hfl/chinese-lert-base + Yanwai)",
            backbone="hfl/chinese-lert-base (12L x H768, fv=16 Speaker-Contrast + Prop 1A, 123.89M params)",
            role="Server/Cloud Multi-Turn Flagship (134.56 MiB SQ-I8, 95.3% Acc / 95.1% F1 / 0.0% FPR WATCH_CHAT_V16, Diag31 31/31, Suite H 21/0)",
            include_ckpt=True,
            highlights=[
                "134.56 MiB (119.44 MiB gz) SmoothQuant INT8 (opset 17, 4T 10.99ms med / 25.26ms chat5): WATCH_CHAT_BENCH_V16 95.3% Acc / 95.1% F1 (+32.7pp vs lite-v15!) / 0.9893 AUC / 0.0% FPR (0/192 = 100.0% precision!) / 90/96 exact pairs (c3_stealth_sarc 100.0%, c6_banter 0/48 FP).",
                "Zero legacy regression: Diag31 31/31 PERFECT, Suite H 21/0 (22/22 wins, 0.9959 AUC), SCCD 0.8710 (Imp 0.7817), COLD 0.9114 INT8, ToxiCloak 0.8218/0.8211, YOUTH_WATCH 92.2% (CtxFlip 24/24 PERFECT, 1.7% FPR).",
            ],
            onnx_files=[
                (ROOT / "onnx_v16_exp/yanwai-v16-lite/model.int8.onnx", "model.int8.onnx"),
            ],
            meta_files=[
                (ROOT / "checkpoints_v16_exp/yanwai-v16-lite/metadata.json", "metadata.json"),
            ],
            vocab_files=[
                (ROOT / "checkpoints_v16_exp/yanwai-v16-lite/vocab.txt", "vocab.txt"),
            ],
            audit_files=[
                (ROOT / "reports/v16_chat/yanwai-v16-lite_audit/yanwai-v16-lite_audit.txt", "audit/audit.txt"),
                (ROOT / "reports/v16_chat/yanwai-v16-lite_audit/yanwai-v16-lite_gate_int8.md", "audit/gate_int8.md"),
                (ROOT / "onnx_v16_exp/yanwai-v16-lite/onnx_benchmark.json", "audit/onnx_benchmark.json"),
                (ROOT / "reports/v16_chat/yanwai-v16-lite_audit/watch_chat_v16_int8.json", "audit/watch_chat_v16_int8.json"),
                (ROOT / "reports/v16_chat/yanwai-v16-lite_audit/youth_watch_int8.json", "audit/youth_watch_int8.json"),
                (ROOT / "reports/v16_chat/yanwai-v16-lite_ort_verify.json", "audit/ort_verify.json"),
            ],
            smoke_specs=[
                ("model.int8.onnx", "metadata.json", "vocab.txt"),
            ],
            onnx_usage_rows=[
                ("model.int8.onnx", "metadata.json", "134.56 MiB SmoothQuant INT8 Server Flagship (95.3%/95.1% F1, 0.0% FPR, 4T 25.26ms chat5)"),
            ],
        ),
    ]

    archives: List[Dict[str, Any]] = []
    for sp in specs:
        onnx_rec = stage_onnx_archive(
            dist_root=dist_root,
            tier_name=sp["tier_name"],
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
                ckpt_dir=ROOT / "checkpoints_v16_exp" / sp["tier_name"],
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
        "release": "yanwai-v16",
        "feature_version": 16,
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

    sha_entries = [f"{a['sha256']}  {a['name']}" for a in archives]
    sha_entries.append(f"{sha256_file(manifest_path)}  {manifest_path.name}")
    sha_path = dist_root / "SHA256SUMS-release.txt"
    sha_path.write_text("\n".join(sha_entries) + "\n", encoding="utf-8")

    print("\n=== [3/3] Verifying sha256sum -c SHA256SUMS-release.txt ===", flush=True)
    sha_cmd = (
        ["sha256sum", "-c", "SHA256SUMS-release.txt"]
        if shutil.which("sha256sum")
        else ["shasum", "-a", "256", "-c", "SHA256SUMS-release.txt"]
    )
    proc = subprocess.run(sha_cmd, cwd=str(dist_root), capture_output=True, text=True)
    print(proc.stdout.strip(), flush=True)
    if proc.returncode != 0:
        print(proc.stderr, file=sys.stderr)
        sys.exit(1)

    ok_lines = [ln for ln in proc.stdout.strip().splitlines() if ln.endswith(": OK")]
    assert len(ok_lines) == len(sha_entries), f"Expected {len(sha_entries)} OK lines, got {len(ok_lines)}"

    dist_files = sorted(p.name for p in dist_root.iterdir())
    expected_count = len(archives) + 2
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
