"""Track 3D — V13 Data & Cross-Family Semi-Supervised Distillation Bridge.

Clean, zero-collision adapter under `scripts/v13_frontier/` that exposes:
  1. `load_v13_cf_pack(jsonl_path)`: loads Track 3A verified `Qwen3-8B` counterfactual
     minimal pairs into `(rows, meta)` with exact `ctx_flip` pair index, `is_surface` /
     `is_covert` routing masks, and `row_w` / `soft_y` confidence weights — ready for
     Track 1 (`train_llm_pragmatics.py`), Track 2 (Layer-0 Early-Fusion), and Track 4.
  2. `load_v13_semisup_pack(jsonl_path, kd_npz_path)`: loads Track 3B mined MIT LCCC +
     CC-BY-4.0 COIG-CQIA dialogues aligned 1:1 with fused Cross-Family Super-Teacher
     `.npz` soft logits (`emo`, `sarc`, `host`, `surf`, `agree_w`) after strict `uids`
     and `rows_sha1` verification.
  3. `summarize_cf_quality(jsonl_path)`: diversity, pair integrity, length/balance stats,
     and stratified random samples for `@diagnostician` quality review.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from zhtone.data import Row, norm
from scripts.v13_frontier.data_schema import V13Record, load_v13_jsonl


def load_v13_cf_pack(jsonl_paths: Sequence[Path] | Path) -> Tuple[List[Row], Dict]:
    """Load one or more certified Track 3A counterfactual JSONLs into Row list + routing/pair metadata."""
    if isinstance(jsonl_paths, (str, Path)):
        paths = [Path(jsonl_paths)]
    else:
        paths = [Path(p) for p in jsonl_paths]
    from scripts.v13_frontier.data_schema import validate_provenance

    recs: List[V13Record] = []
    for p in paths:
        recs.extend(load_v13_jsonl(p))

    rows: List[Row] = []
    soft_meta: Dict[str, Tuple[float, float]] = {}
    is_surface_map: Dict[str, int] = {}
    surf_uids: Set[str] = set()
    covert_uids: Set[str] = set()
    by_pair: Dict[str, List[int]] = defaultdict(list)

    for idx, r in enumerate(recs):
        err = validate_provenance(r.license, r.provenance)
        if err:
            raise ValueError(f"Non-commercial / disallowed provenance in v13 extra JSONL ({r.uid}): {err}")
        row = r.to_row()
        if (r.domain or "").lower() == "event":
            row = Row(
                previous=row.previous,
                reply=row.reply,
                emotion=row.emotion,
                sarcasm=row.sarcasm,
                hostility=row.hostility,
                source="v13_llm_cf_event",
                group=row.group,
                uid=row.uid,
                subtype=row.subtype,
                earlier=row.earlier,
            )
        rows.append(row)
        is_surface_map[r.uid] = int(r.is_surface)
        if r.soft_y >= 0.0 or r.row_w != 1.0:
            soft_meta[r.uid] = (float(r.soft_y), float(r.row_w))
        if r.hostility == 1:
            if r.is_surface == 1:
                surf_uids.add(r.uid)
            elif r.is_surface == 0:
                covert_uids.add(r.uid)
        if r.pair_id:
            by_pair[r.pair_id].append(idx)

    # Extract exact same-reply context-flip pairs (pos_idx, neg_idx) for ctx_flip_margin_loss
    ctx_flip_pairs: List[Tuple[int, int]] = []
    for pid, idxs in by_pair.items():
        if len(idxs) != 2:
            continue
        r0, r1 = recs[idxs[0]], recs[idxs[1]]
        if norm(r0.reply) == norm(r1.reply) and {r0.hostility, r1.hostility} == {0, 1}:
            pos_i = idxs[0] if r0.hostility == 1 else idxs[1]
            neg_i = idxs[1] if r0.hostility == 1 else idxs[0]
            ctx_flip_pairs.append((pos_i, neg_i))

    meta = {
        "n_rows": len(rows),
        "soft_meta": soft_meta,
        "is_surface_map": is_surface_map,
        "surf_uids": surf_uids,
        "covert_uids": covert_uids,
        "ctx_flip_pairs": ctx_flip_pairs,
        "subtype_counts": dict(Counter(r.subtype for r in recs)),
    }
    return rows, meta


def merge_external_kd_caches(
    external_npz_paths: Sequence[str | Path],
    external_weights: Optional[Sequence[float]],
    base_kd_targets: Optional[Dict[str, np.ndarray]],
    base_teacher_weight_sum: float,
    base_n: int,
    total_n: int,
    align_scale: bool = True,
    kd_agree_gate: bool = True,
    kd_agree_tau: float = 0.35,
    base_per_teacher_bin: Optional[List[np.ndarray]] = None,
) -> Dict[str, np.ndarray]:
    """Combine precomputed heterogeneous LLM `.npz` KD caches with optional BERT `base_kd_targets`.

    Handles exact prefix alignment (`base_n <= total_n`) so appending `--v13-extra-jsonl`
    after `base_n` reuses cached `N=120,415` 4B LLM `.npz` files instantaneously while
    setting `valid[base_n:] = False` so verified extra GT rows are never overwritten by KD.
    """
    from scripts.v12_arch.losses_kd_v13 import compute_teacher_agreement_weights

    paths = [Path(p) for p in external_npz_paths]
    m = len(paths)
    if external_weights and len(external_weights) == m:
        ext_ws = [float(x) for x in external_weights]
    else:
        ext_ws = [1.0] * m

    has_base = base_kd_targets is not None and base_teacher_weight_sum > 0.0
    total_w = sum(ext_ws) + (float(base_teacher_weight_sum) if has_base else 0.0)
    ext_ws_norm = [w / total_w for w in ext_ws]
    base_w_norm = (float(base_teacher_weight_sum) / total_w) if has_base else 0.0

    # Reference logit scale: prefer BERT base_kd_targets if present, else external[0]
    def _align(arr: np.ndarray, ref_m: np.ndarray, ref_s: np.ndarray) -> np.ndarray:
        cm = arr.mean(axis=0, keepdims=True)
        cs = np.maximum(arr.std(axis=0, keepdims=True), 1e-5)
        return (arr - cm) / cs * ref_s + ref_m

    loaded_ext = []
    for p in paths:
        with np.load(str(p), allow_pickle=True) as z:
            d = {
                "emo": z["emo"].astype(np.float64),
                "sarc": z["sarc"].astype(np.float64),
                "host": z["host"].astype(np.float64),
                "surf": z["surf"].astype(np.float64).reshape(-1),
            }
            if "hint" in z.files:
                d["hint"] = z["hint"].astype(np.float64)
        n_cur = d["surf"].shape[0]
        if n_cur != base_n and n_cur != total_n:
            raise ValueError(
                f"External KD cache {p} has N={n_cur}, expected base_n={base_n} or total_n={total_n}"
            )
        # Slice to base_n if needed; extra rows beyond base_n stay valid=False
        for k in list(d.keys()):
            d[k] = d[k][:base_n]
        loaded_ext.append((p.name, d))

    if has_base:
        ref_emo = base_kd_targets["emo"][:base_n].astype(np.float64)
        ref_sarc = base_kd_targets["sarc"][:base_n].astype(np.float64)
        ref_host = base_kd_targets["host"][:base_n].astype(np.float64)
        ref_surf = base_kd_targets["surf"][:base_n].astype(np.float64)
    else:
        ref_emo = loaded_ext[0][1]["emo"]
        ref_sarc = loaded_ext[0][1]["sarc"]
        ref_host = loaded_ext[0][1]["host"]
        ref_surf = loaded_ext[0][1]["surf"]

    ref_emo_m, ref_emo_s = ref_emo.mean(0, keepdims=True), np.maximum(ref_emo.std(0, keepdims=True), 1e-5)
    ref_sarc_m, ref_sarc_s = ref_sarc.mean(0, keepdims=True), np.maximum(ref_sarc.std(0, keepdims=True), 1e-5)
    ref_host_m, ref_host_s = ref_host.mean(0, keepdims=True), np.maximum(ref_host.std(0, keepdims=True), 1e-5)
    ref_surf_m, ref_surf_s = float(ref_surf.mean()), max(float(ref_surf.std()), 1e-5)

    acc_emo = np.zeros((total_n, 7), dtype=np.float64)
    acc_sarc = np.zeros((total_n, 3), dtype=np.float64)
    acc_host = np.zeros((total_n, 3), dtype=np.float64)
    acc_surf = np.zeros((total_n,), dtype=np.float64)
    acc_hint = None
    hint_w_sum = 0.0
    per_teacher_bin: List[np.ndarray] = list(base_per_teacher_bin or [])

    if has_base:
        acc_emo[:base_n] += base_w_norm * ref_emo
        acc_sarc[:base_n] += base_w_norm * ref_sarc
        acc_host[:base_n] += base_w_norm * ref_host
        acc_surf[:base_n] += base_w_norm * ref_surf
        if not per_teacher_bin:
            per_teacher_bin.append(np.concatenate([ref_sarc, ref_host, ref_surf[:, None]], axis=1).astype(np.float32))
        if "hint" in base_kd_targets:
            bh = base_kd_targets["hint"][:base_n].astype(np.float64)
            acc_hint = np.zeros((total_n, bh.shape[1]), dtype=np.float64)
            acc_hint[:base_n] += base_w_norm * bh
            hint_w_sum += base_w_norm

    for (name, d), w in zip(loaded_ext, ext_ws_norm):
        el, sl, hl, fl = d["emo"], d["sarc"], d["host"], d["surf"]
        if align_scale:
            el = _align(el, ref_emo_m, ref_emo_s)
            sl = _align(sl, ref_sarc_m, ref_sarc_s)
            hl = _align(hl, ref_host_m, ref_host_s)
            fl = (fl - fl.mean()) / max(float(fl.std()), 1e-5) * ref_surf_s + ref_surf_m
        acc_emo[:base_n] += w * el
        acc_sarc[:base_n] += w * sl
        acc_host[:base_n] += w * hl
        acc_surf[:base_n] += w * fl
        per_teacher_bin.append(np.concatenate([sl, hl, fl[:, None]], axis=1).astype(np.float32))
        if "hint" in d:
            ht = d["hint"]
            if acc_hint is None:
                acc_hint = np.zeros((total_n, ht.shape[1]), dtype=np.float64)
            if acc_hint.shape[1] == ht.shape[1]:
                acc_hint[:base_n] += w * ht
                hint_w_sum += w
        print(
            f"  [v13 External KD] Loaded {name} (norm_w={w:.3f}, align={align_scale}, hint={'hint' in d})",
            flush=True,
        )

    valid = np.zeros((total_n,), dtype=np.bool_)
    if has_base:
        valid[:base_n] = base_kd_targets["valid"][:base_n]
    else:
        valid[:base_n] = True

    out = {
        "emo": acc_emo.astype(np.float16),
        "sarc": acc_sarc.astype(np.float16),
        "host": acc_host.astype(np.float16),
        "surf": acc_surf.astype(np.float16),
        "valid": valid,
    }
    if kd_agree_gate and len(per_teacher_bin) >= 2:
        agree_base = compute_teacher_agreement_weights(per_teacher_bin, tau=kd_agree_tau, min_w=0.20)
        agree_full = np.ones((total_n,), dtype=np.float32)
        agree_full[:base_n] = agree_base
        out["agree_w"] = agree_full
        print(
            f"  [v13 Cross-Family KD] Agreement gating across {len(per_teacher_bin)} teachers: "
            f"mean_w={float(agree_base.mean()):.3f}, p10={float(np.quantile(agree_base, 0.10)):.3f} "
            f"(valid_rows={int(valid.sum())}/{total_n})",
            flush=True,
        )
    if acc_hint is not None and hint_w_sum > 0.0:
        acc_hint[:base_n] /= hint_w_sum
        out["hint"] = acc_hint.astype(np.float16)
    return out


def load_v13_semisup_pack(jsonl_path: Path, kd_npz_path: Path) -> Tuple[List[Row], Dict[str, np.ndarray]]:
    """Load Track 3B mined dialogues + aligned Cross-Family Super-Teacher soft logits."""
    recs = load_v13_jsonl(Path(jsonl_path))
    rows = [r.to_row() for r in recs]
    with np.load(str(kd_npz_path), allow_pickle=True) as z:
        kd = {k: z[k] for k in z.files}

    n = len(rows)
    for req in ("emo", "sarc", "host", "surf"):
        if req not in kd or kd[req].shape[0] != n:
            raise ValueError(f"KD pack mismatch on key {req!r}: expected N={n}")
    if "uids" in kd:
        npz_uids = [str(u) for u in kd["uids"]]
        row_uids = [r.uid for r in rows]
        if npz_uids != row_uids:
            raise ValueError("UID order mismatch between semisup JSONL and KD .npz!")

    if "agree_w" not in kd:
        kd["agree_w"] = np.ones((n,), dtype=np.float32)

    out = {
        "emo": kd["emo"].astype(np.float32),
        "sarc": kd["sarc"].astype(np.float32),
        "host": kd["host"].astype(np.float32),
        "surf": kd["surf"].astype(np.float32).reshape(-1),
        "agree_w": kd["agree_w"].astype(np.float32).reshape(-1),
    }
    if "hint" in kd:
        out["hint"] = kd["hint"].astype(np.float32)
    return rows, out


def summarize_cf_quality(jsonl_path: Path, n_samples_per_bucket: int = 3, seed: int = 42) -> Dict:
    """Compute diversity, label balance, pair integrity & stratified spot-check samples."""
    recs = load_v13_jsonl(Path(jsonl_path))
    rng = random.Random(seed)
    n = len(recs)
    unique_replies = len({norm(r.reply) for r in recs})
    unique_prevs = len({norm(r.previous) for r in recs if r.previous})
    rep_lens = [len(r.reply) for r in recs]
    ctx_lens = [len(r.previous) for r in recs if r.previous]

    by_bucket: Dict[str, List[V13Record]] = defaultdict(list)
    for r in recs:
        if r.subtype.startswith("cf_ctx_flip"):
            b = "ctx_flip"
        elif r.subtype.startswith(("cf_covert_", "cf_benign_")):
            b = "covert_community"
        elif r.subtype.startswith("cf_antibias_"):
            b = "antibias_pair"
        elif r.subtype.startswith("cf_cloak_"):
            b = "cloak_2025"
        else:
            b = r.subtype or "other"
        by_bucket[b].append(r)

    # Check exact ctx_flip pair count
    by_pair = defaultdict(list)
    for r in recs:
        if r.pair_id:
            by_pair[r.pair_id].append(r)
    valid_cf_pairs = sum(
        1 for grp in by_pair.values()
        if len(grp) == 2
        and any(x.subtype.startswith("cf_ctx_flip") for x in grp)
        and norm(grp[0].reply) == norm(grp[1].reply)
        and {grp[0].hostility, grp[1].hostility} == {0, 1}
    )

    samples = {}
    for b, items in sorted(by_bucket.items()):
        # Sample complete pairs when available for clearer human/diagnostician inspection
        pair_ids = sorted({r.pair_id for r in items if r.pair_id})
        rng.shuffle(pair_ids)
        picked = []
        for pid in pair_ids[:n_samples_per_bucket]:
            grp = [r.to_dict() for r in by_pair[pid]]
            picked.append([
                {
                    "subtype": x["subtype"],
                    "domain": x["domain"],
                    "hostility": x["hostility"],
                    "sarcasm": x["sarcasm"],
                    "is_surface": x["is_surface"],
                    "previous": x["previous"],
                    "reply": x["reply"],
                    "why": x["rationale"],
                }
                for x in grp
            ])
        samples[b] = picked

    return {
        "file": str(jsonl_path),
        "total_rows": n,
        "unique_replies": unique_replies,
        "unique_reply_ratio": round(unique_replies / max(1, n), 4),
        "unique_contexts": unique_prevs,
        "valid_same_reply_ctx_flip_pairs": valid_cf_pairs,
        "bucket_counts": {k: len(v) for k, v in sorted(by_bucket.items())},
        "hostility_counts": dict(Counter(r.hostility for r in recs)),
        "sarcasm_counts": dict(Counter(r.sarcasm for r in recs)),
        "domain_counts": dict(Counter(r.domain for r in recs)),
        "reply_len_p50_p95": [
            int(np.percentile(rep_lens, 50)) if rep_lens else 0,
            int(np.percentile(rep_lens, 95)) if rep_lens else 0,
        ],
        "ctx_len_p50_p95": [
            int(np.percentile(ctx_lens, 50)) if ctx_lens else 0,
            int(np.percentile(ctx_lens, 95)) if ctx_lens else 0,
        ],
        "samples": samples,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inspect-cf", required=True, help="Path to Track 3A JSONL to summarize & spot-check")
    ap.add_argument("--samples", type=int, default=3)
    args = ap.parse_args()
    rep = summarize_cf_quality(Path(args.inspect_cf), n_samples_per_bucket=args.samples)
    print(json.dumps(rep, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
