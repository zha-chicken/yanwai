#!/usr/bin/env python3
"""Export & Fuse Cross-Family 4-Teacher Super-Ensemble KD Cache on Base N=120,415 Pool.

1. Loads the EXACT commercial-clean N=120,415 base training pool (clean-view KD, rows_sha1=5fb6458c70fc).
2. Scores any GeminiToneNet (v12 24L) teachers on A100 bf16 (~45s each at bs=256) and saves `.npz` caches.
3. Optionally fuses ALL heterogeneous teachers (Track 1 Qwen3-Emb-4B-Causal + Qwen3-4B-Bi + v12 24L BERT)
   with z-score logit alignment, Platt-calibrated cross-family agreement weights `agree_w`, and L2-blended
   256-d feature `hint` vectors into one single super-teacher `.npz` consumed in 0.1s by every Wave 3 student!
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from scipy.special import expit

from scripts.v13_frontier.kd_fuse_cache import fuse_teacher_caches
from zhtone.data import Row
from zhtone.gemini_model import GeminiPredictor
from zhtone.gemini_train import eval_logits, load_all_corpora, pack_rows


def _base_train_rows(cold_clean_v2: str, swsr_clean: str, seed: int = 42):
    base_vocab = None
    for cand in (
        Path("data/lert-base/vocab.txt"),
        Path("checkpoints/yanwai-v10-tiny/vocab.txt"),
        Path("data/macbert-base/vocab.txt"),
    ):
        if cand.exists() and cand.stat().st_size >= 1000:
            base_vocab = cand
            break
    corpora = load_all_corpora(
        use_synth_v3=True,
        use_synth_v4=True,
        use_synth_v5=True,
        use_synth_v6=True,
        use_synth_v7=True,
        use_synth_v8=True,
        use_synth_v9=True,
        use_synth_v10=True,
        use_synth_v11=True,
        use_synth_v12=True,
        no_nc_corpora=True,
        cold_clean_v2_dir=cold_clean_v2,
        swsr_clean_csv=swsr_clean,
        glyph_aug=False,
        glyph_aug_v12=True,
        vocab_file=base_vocab,
        with_event=True,
        ctx_invariance=True,
        homophone_aug=True,
        social_boost=True,
        phonetic_boost=True,
        seed=seed,
    )
    all_train: list[Row] = []
    for rs in corpora["train"].values():
        all_train.extend(rs)
    clean_map = corpora.get("clean_reply_map") or {}
    teacher_rows: list[Row] = []
    for r in all_train:
        cre = clean_map.get(r.uid)
        if cre is not None:
            teacher_rows.append(
                Row(
                    previous=r.previous,
                    reply=cre,
                    emotion=r.emotion,
                    sarcasm=r.sarcasm,
                    hostility=r.hostility,
                    source=r.source,
                    group=r.group,
                    uid=r.uid,
                    subtype=r.subtype,
                    earlier=r.earlier,
                )
            )
        else:
            teacher_rows.append(r)
    h = hashlib.sha1()
    for r in teacher_rows:
        h.update(
            f"{r.uid}\x1f{int(r.source == 'event_synth')}\x1f{int(r.source == 'comment1000')}\x1f"
            f"{r.previous}\x1f{r.reply}\x1f{'|'.join(r.earlier)}\n".encode("utf-8")
        )
    return teacher_rows, h.hexdigest()


def _domains_for_rows(rows: list[Row]) -> list[str]:
    doms = []
    for r in rows:
        if r.source == "event_synth":
            doms.append("event")
        elif r.previous.strip() or r.earlier:
            doms.append("social")
        else:
            doms.append("standalone")
    return doms


def _platt_probs(sarc: np.ndarray, host: np.ndarray, surf: np.ndarray, domains: list[str], cal: dict):
    n = len(domains)
    p_h = np.empty((n,), dtype=np.float32)
    p_s = np.empty((n,), dtype=np.float32)
    p_f = np.empty((n,), dtype=np.float32)
    h_map = cal.get("hostility") or {}
    s_map = cal.get("sarcasm") or {}
    f_map = cal.get("surface_hostile") or {}

    def _ab(m, d):
        if d in m:
            return float(m[d][0]), float(m[d][1])
        if "social" in m:
            return float(m["social"][0]), float(m["social"][1])
        return 1.0, 0.0

    for i, d in enumerate(domains):
        col = 2 if d == "event" else (1 if d == "social" else 0)
        ha, hb = _ab(h_map, d)
        sa, sb = _ab(s_map, d)
        fa, fb = _ab(f_map, d)
        p_h[i] = float(expit(np.clip(ha * float(host[i, col]) + hb, -30.0, 30.0)))
        p_s[i] = float(expit(np.clip(sa * float(sarc[i, col]) + sb, -30.0, 30.0)))
        p_f[i] = float(expit(np.clip(fa * float(surf[i]) + fb, -30.0, 30.0)))
    return p_h, p_s, p_f


def export_gemini_teacher_npz(ckpt_dir: Path, teacher_rows: list[Row], rows_sha1: str, out_npz: Path, batch_size: int = 256):
    t0 = time.monotonic()
    dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    pred = GeminiPredictor(str(ckpt_dir), device=dev)
    t_max_len = int(pred.meta.get("max_length", 224))
    t_cldr = bool(pred.meta.get("cldr_emoji", True))
    t_packed = pack_rows(pred.tok, teacher_rows, max_len=t_max_len, cldr_emoji=t_cldr)
    use_hints = bool(getattr(pred.net, "use_v13_hint", False))
    if use_hints:
        el, sl, hl, fl, ht = eval_logits(pred.net, t_packed, pred.device, batch_size=batch_size, return_hints=True)
    else:
        el, sl, hl, fl = eval_logits(pred.net, t_packed, pred.device, batch_size=batch_size, return_hints=False)
        ht = None
    domains = _domains_for_rows(teacher_rows)
    p_h, p_s, p_f = _platt_probs(sl, hl, fl, domains, pred.meta.get("calibration") or {})
    save_dict = {
        "emo": el.astype(np.float32),
        "sarc": sl.astype(np.float32),
        "host": hl.astype(np.float32),
        "surf": fl.astype(np.float32),
        "p_host": p_h,
        "p_sarc": p_s,
        "p_surf": p_f,
        "rows_sha1": np.asarray(rows_sha1),
        "teacher_name": np.asarray(ckpt_dir.name),
    }
    if ht is not None:
        save_dict["hint"] = ht.astype(np.float32)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_npz.with_suffix(".tmp.npz")
    np.savez(str(tmp_p), **save_dict)
    os.replace(str(tmp_p), str(out_npz))
    del pred, t_packed
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(
        f"[export_bert_kd] Saved {out_npz} ({out_npz.stat().st_size / (1024 ** 2):.1f} MB, N={len(teacher_rows)}, "
        f"hint={ht is not None}, sha1={rows_sha1[:12]}) in {time.monotonic() - t0:.1f}s",
        flush=True,
    )
    return out_npz


def enrich_npz_with_platt(npz_path: Path, meta_path: Path, domains: list[str], out_path: Path) -> Path:
    """Attach calibrated p_host/p_sarc/p_surf to an existing LLM .npz so cross-family agree_w is calibrated."""
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    with np.load(str(npz_path), allow_pickle=True) as z:
        d = {k: z[k] for k in z.files}
    if "p_host" not in d:
        p_h, p_s, p_f = _platt_probs(d["sarc"], d["host"], d["surf"], domains, meta.get("calibration") or {})
        d["p_host"], d["p_sarc"], d["p_surf"] = p_h, p_s, p_f
    tmp_p = out_path.with_suffix(".tmp.npz")
    np.savez(str(tmp_p), **d)
    os.replace(str(tmp_p), str(out_path))
    return out_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cold-clean-v2", default="cl_v2_in")
    ap.add_argument("--swsr-clean", default="cl_v2_in/SexComment_clean_v2.csv")
    ap.add_argument("--bert-teachers", nargs="*", default=[], help="GeminiToneNet teacher ckpts to score into --cache-dir")
    ap.add_argument("--existing-npz", nargs="*", default=[], help="Existing .npz teacher caches (optionally NPZ:CKPT_META_DIR)")
    ap.add_argument("--weights", nargs="*", type=float, default=[], help="Fusion weights matching [existing-npz..., bert-teachers...]")
    ap.add_argument("--mode", default="logit_zscore", choices=["logit_zscore", "prob_logit", "raw"])
    ap.add_argument("--cache-dir", default="/tmp/kd_cache_v13")
    ap.add_argument("--fuse-out", default="", help="Optional output path for fused super-teacher .npz")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    teacher_rows, rows_sha1 = _base_train_rows(args.cold_clean_v2, args.swsr_clean, seed=args.seed)
    domains = _domains_for_rows(teacher_rows)
    print(f"[export_bert_kd] Base train N={len(teacher_rows)}, rows_sha1={rows_sha1[:12]}", flush=True)

    fuse_inputs: list[Path] = []
    for spec in args.existing_npz:
        if ":" in spec:
            npz_s, meta_s = spec.split(":", 1)
            npz_p = Path(npz_s)
            meta_p = Path(meta_s) / "metadata.json" if Path(meta_s).is_dir() else Path(meta_s)
            cal_p = cache_dir / f"{npz_p.stem}_cal.npz"
            enrich_npz_with_platt(npz_p, meta_p, domains, cal_p)
            fuse_inputs.append(cal_p)
        else:
            fuse_inputs.append(Path(spec))

    for ckpt_s in args.bert_teachers:
        ckpt_p = Path(ckpt_s)
        out_p = cache_dir / f"{ckpt_p.name}_{rows_sha1[:12]}.npz"
        if out_p.exists():
            print(f"[export_bert_kd] Cache hit: {out_p}", flush=True)
        else:
            export_gemini_teacher_npz(ckpt_p, teacher_rows, rows_sha1, out_p, batch_size=args.batch_size)
        fuse_inputs.append(out_p)

    if args.fuse_out and fuse_inputs:
        fused, rep = fuse_teacher_caches(fuse_inputs, weights=args.weights or None, mode=args.mode)
        ws = fused["teacher_weights"].astype(np.float64)
        h_acc = None
        h_wsum = 0.0
        for ti, p in enumerate(fuse_inputs):
            with np.load(str(p), allow_pickle=True) as z:
                if "hint" in z.files:
                    hv = z["hint"].astype(np.float32)
                    hv = hv / np.maximum(np.linalg.norm(hv, axis=-1, keepdims=True), 1e-6)
                    w = float(ws[ti])
                    h_acc = hv * w if h_acc is None else (h_acc + hv * w)
                    h_wsum += w
        if h_acc is not None and h_wsum > 0:
            h_acc = h_acc / np.maximum(np.linalg.norm(h_acc, axis=-1, keepdims=True), 1e-6)
            fused["hint"] = h_acc.astype(np.float32)
        fused["valid"] = np.ones((len(teacher_rows),), dtype=np.bool_)
        fused["rows_sha1"] = np.asarray(rows_sha1)
        out_p = Path(args.fuse_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        tmp_p = out_p.with_suffix(".tmp.npz")
        np.savez(str(tmp_p), **fused)
        os.replace(str(tmp_p), str(out_p))
        rep["hint_included"] = "hint" in fused
        rep["out_mb"] = round(out_p.stat().st_size / (1024 ** 2), 1)
        print(f"[export_bert_kd] FUSED SUPER-TEACHER -> {out_p}: {json.dumps(rep, ensure_ascii=False)}", flush=True)


if __name__ == "__main__":
    main()
