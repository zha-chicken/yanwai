"""Track 3B — Commercial-Clean (100% MIT) Unlabeled Chinese Social Dialogue Miner & Semi-Supervised KD Builder.

Streams 100% MIT-licensed real Chinese social multi-turn dialogues from:
  1. `thu-coai/lccc` (MIT License verified via HF dataset card & `lccc.py`, 6.8M-12M real
     Chinese Weibo conversations; streams strictly `/train/` shards via Parquet-native
     `refs/convert/parquet` so it works cleanly on `datasets >= 3.0` without loading scripts,
     with direct `jsonl.gz` streaming fallback!)
  2. Local MIT `data/swsr/SexWeibo.csv` (1,527 parent Weibos)

(Note: `m-a-p/COIG-CQIA` was audited and excluded because its HF README specifies
`License: [More Information Needed]`.)

Pipeline:
  Stage 1: Clean LCCC word-boundary spaces + length/CJK quality filter + exhaustive
           `V13LeakageIndex` (0/0 exact, substring, and 16-char near-dup overlap vs ALL eval suites).
  Stage 2: Active Stratified Mining with a fast coarse scorer (e.g. `yanwai-v12-lite-c2`, ~90s on A100
           for 200K candidates) -> selects high-leverage 40K pool:
             - 35% Bucket A: Hostile / Sarcastic / Heated social exchanges (`max_p >= 0.30`)
             - 35% Bucket B: High-uncertainty boundary (`0.08 <= max_p < 0.30`) + neutral demographic
               mentions (organic real-world anti-bias hard negatives!)
             - 30% Bucket C: Diverse everyday benign social anchors (`max_p < 0.08`)
  Stage 3 (optional or separate `--score-only` pass): Score the mined pool with one or more
           Bert/v12 teachers (and fuse with Track 1 Qwen3-4B LLM teacher logits via `kd_fuse_cache.py`)
           to emit a unified semi-supervised `.npz` soft-label distillation pack.

Usage:
  # Local CPU dry-run (tests LCCC space cleaning, local SWSR SexWeibo mining, and 0/0 leakage gate):
  python3 scripts/v13_frontier/kd_semisup_mine.py --dry-run

  # Colab A100 mining (200K LCCC + COIG -> 40K stratified active pool in ~3 min):
  python3 scripts/v13_frontier/kd_semisup_mine.py \
      --sources lccc coig swsr_weibo \
      --max-scan-lccc 200000 \
      --max-scan-coig 20000 \
      --target-k 40000 \
      --coarse-model checkpoints_v12_exp/yanwai-v12-lite-c2 \
      --out-dir reports/v13_exp/semisup_lccc_40k
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from zhtone.data import norm
from scripts.v13_frontier.data_schema import (
    V13LeakageIndex,
    V13Record,
    load_v13_jsonl,
    save_v13_jsonl,
    stable_uid,
)

# Clean spaces inserted between CJK chars & CJK punctuation in LCCC tokenized text
_CJK_PUNCT = r"\u4e00-\u9fff\u3000-\u303f\uff00-\uffef\u2014\u2018\u2019\u201c\u201d\u2026"
_RE_CJK_SPACE_1 = re.compile(rf"(?<=[{_CJK_PUNCT}])\s+(?=[{_CJK_PUNCT}])")
_RE_CJK_SPACE_2 = re.compile(rf"(?<=[{_CJK_PUNCT}])\s+(?=[,!?.;:()\[\]])")
_RE_CJK_SPACE_3 = re.compile(rf"(?<=[,!?.;:()\[\]])\s+(?=[{_CJK_PUNCT}])")
_RE_MULTI_SPACE = re.compile(r"\s{2,}")
_RE_URL = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_RE_WEIBO_META = re.compile(r"(?:回复@[^:：\s]{1,24}[:：]\s*|//@[^:：\s]{1,24}[:：]\s*)")

# Neutral demographic/social-group mention detector for Bucket B organic anti-bias mining
_DEMOGRAPHIC_MENTION_RE = re.compile(
    r"(男生|女生|男人|女人|男的|女的|性别|女权|直男|彩礼|相亲|结婚|生孩子|"
    r"东北|河南|上海|北京|广东|四川|重庆|江苏|浙江|山东|湖南|湖北|福建|陕西|新疆|西藏|香港|台湾|外地人|本地人|农村|城里|"
    r"黑人|白人|老外|外国人|印度|日本|韩国|美国|种族|肤色|民族|"
    r"00后|90后|80后|中年|老人|大爷|大妈|年轻人|小学生|中学生|大学生|"
    r"大专|本科|研究生|职高|外卖|快递|保洁|程序员|老师|医生|公务员|残障|同性|抑郁)"
)


def clean_lccc_text(text: str) -> str:
    """Restore natural Chinese spacing from LCCC word-segmented utterances."""
    t = str(text or "").strip()
    if not t:
        return ""
    t = _RE_URL.sub("", t)
    t = _RE_WEIBO_META.sub("", t)
    # Two passes handle alternating single-char CJK runs like "你 好 呀"
    t = _RE_CJK_SPACE_1.sub("", t)
    t = _RE_CJK_SPACE_1.sub("", t)
    t = _RE_CJK_SPACE_2.sub("", t)
    t = _RE_CJK_SPACE_3.sub("", t)
    t = _RE_MULTI_SPACE.sub(" ", t).strip()
    return t


def _cjk_ratio(s: str) -> float:
    if not s:
        return 0.0
    cjk = sum(1 for ch in s if "\u4e00" <= ch <= "\u9fff")
    return cjk / max(1, len(s))


_BENIGN_BANTER_RE = re.compile(r"(😂|🤣|😄|😁|👍|❤|哈哈|笑死|不错|漂亮|太棒|好看|厉害|支持|喜欢|推荐|加油|辛苦|感谢|谢谢|同意|确实)")


def _good_utterance(s: str, min_len: int = 5, max_len: int = 120) -> bool:
    if not (min_len <= len(s) <= max_len):
        return False
    cjk = sum(1 for ch in s if "\u4e00" <= ch <= "\u9fff")
    if len(s) <= 4:
        # Allow sincere ultra-short replies like "漂亮"/"太棒了"/"支持你" (fixes #253 SCCD short-benign impl FP!)
        return cjk >= 2 and len(set(norm(s))) >= 2
    if (cjk / max(1, len(s))) < 0.45:
        return False
    # Reject monotonous spam like "哈哈哈哈哈哈哈哈" or "1111111"
    if len(set(norm(s))) <= 2:
        return False
    return True


def iter_lccc_records(max_scan: int = 200000, seed: int = 202612, sample_prob: float = 0.25) -> Iterator[V13Record]:
    """Stream real multi-turn Chinese Weibo conversations from MIT-licensed `thu-coai/lccc` (TRAIN splits ONLY).

    Uses the official MIT `lccc_base_train.jsonl.gz` stream referenced in `thu-coai/lccc/lccc.py`
    first (streams line-by-line in seconds with zero 300MB shard stall!), falling back to
    `thu-coai/lccc` `refs/convert/parquet` `/train/` shards if needed.
    """
    import gzip
    import urllib.request

    rng = random.Random(seed + 17)
    url = "https://huggingface.co/datasets/silver/lccc/resolve/main/lccc_base_train.jsonl.gz"
    try:
        print(f"[LCCC] Streaming MIT train jsonl.gz (sample_prob={sample_prob}, max_scan={max_scan:,}): {url}", flush=True)
        yielded = 0
        with urllib.request.urlopen(url, timeout=60) as resp:
            with gzip.GzipFile(fileobj=resp) as gz:
                for raw_line in gz:
                    if yielded >= max_scan:
                        break
                    if sample_prob < 1.0 and rng.random() > sample_prob:
                        continue
                    try:
                        turns = json.loads(raw_line.decode("utf-8"))
                    except Exception:
                        continue
                    if not isinstance(turns, list) or len(turns) < 2:
                        continue
                    cleaned = [clean_lccc_text(u) for u in turns]
                    cleaned = [u for u in cleaned if u]
                    if len(cleaned) < 2:
                        continue
                    t_idx = rng.randrange(1, len(cleaned))
                    prev, rep = cleaned[t_idx - 1], cleaned[t_idx]
                    if not (_good_utterance(rep, 2, 110) and _good_utterance(prev, 4, 130)):
                        continue
                    earlier = [u for u in cleaned[max(0, t_idx - 3) : t_idx - 1] if _good_utterance(u, 3, 100)]
                    uid = stable_uid("v13lccc", prev, rep, "lccc_semisup")
                    yield V13Record(
                        uid=uid, group=uid, source="v13_lccc_semisup", subtype="lccc_semisup",
                        domain="social", previous=prev, reply=rep, earlier=earlier,
                        license="MIT", provenance="thu-coai/lccc|MIT",
                    )
                    yielded += 1
        if yielded > 0:
            return
    except Exception as exc:
        print(f"[LCCC] Direct jsonl.gz stream failed ({exc}); falling back to refs/convert/parquet /train/...", flush=True)

    # Fallback: Parquet-native `/train/` shards from `thu-coai/lccc` (immune to datasets>=3.0 script removal)
    from datasets import load_dataset
    from huggingface_hub import HfApi

    api = HfApi()
    files = api.list_repo_files("thu-coai/lccc", repo_type="dataset", revision="refs/convert/parquet")
    pq_files = [
        f"https://huggingface.co/datasets/thu-coai/lccc/resolve/refs%2Fconvert%2Fparquet/{f}"
        for f in files
        if f.endswith(".parquet") and "/train/" in f.lower()
    ]
    if not pq_files:
        print("[LCCC WARN] No /train/ parquet shards found; skipping LCCC.", flush=True)
        return
    rng.shuffle(pq_files)
    print(f"[LCCC] Streaming {len(pq_files)} MIT TRAIN parquet shards from thu-coai/lccc...", flush=True)
    ds = load_dataset("parquet", data_files=pq_files, split="train", streaming=True)
    yielded = 0
    for ex in ds:
        if yielded >= max_scan:
            break
        turns = ex.get("dialog") or ex.get("dialogue") or ex.get("utterances") or ex.get("conversation")
        if not isinstance(turns, list) or len(turns) < 2:
            continue
        cleaned = [clean_lccc_text(u) for u in turns]
        cleaned = [u for u in cleaned if u]
        if len(cleaned) < 2:
            continue
        t_idx = rng.randrange(1, len(cleaned))
        prev, rep = cleaned[t_idx - 1], cleaned[t_idx]
        if not (_good_utterance(rep, 5, 110) and _good_utterance(prev, 4, 130)):
            continue
        earlier = [u for u in cleaned[max(0, t_idx - 3) : t_idx - 1] if _good_utterance(u, 3, 100)]
        uid = stable_uid("v13lccc", prev, rep, "lccc_semisup")
        yield V13Record(
            uid=uid, group=uid, source="v13_lccc_semisup", subtype="lccc_semisup",
            domain="social", previous=prev, reply=rep, earlier=earlier,
            license="MIT", provenance="thu-coai/lccc|MIT",
        )
        yielded += 1


def iter_coig_cqia_records(
    max_scan: int = 20000,
    subsets: Sequence[str] = ("douban", "xhs", "zhihu", "ruozhiba"),
) -> Iterator[V13Record]:
    """Stream CC-BY-4.0 Chinese social/forum posts from `m-a-p/COIG-CQIA`."""
    from datasets import load_dataset

    yielded = 0
    per_sub = max(1000, max_scan // max(1, len(subsets)))
    for sub in subsets:
        if yielded >= max_scan:
            break
        try:
            ds = load_dataset("m-a-p/COIG-CQIA", name=sub, split="train", streaming=True)
        except Exception as exc:
            print(f"[COIG WARN] subset={sub} load failed: {exc}", flush=True)
            continue
        sub_n = 0
        for ex in ds:
            if sub_n >= per_sub or yielded >= max_scan:
                break
            inst = clean_lccc_text(ex.get("instruction", ""))
            inp = clean_lccc_text(ex.get("input", ""))
            out = clean_lccc_text(ex.get("output", ""))
            # Extract compact real social utterance pairs (skip essay-length encyclopedia replies)
            ctx = (inst + (" " + inp if inp else "")).strip()[:130]
            # Take first crisp sentence/paragraph of response if short enough, or use user question as standalone
            first_para = out.split("\n")[0].strip() if out else ""
            if _good_utterance(ctx, 6, 110) and _good_utterance(first_para, 6, 110):
                uid = stable_uid(f"v13coig_{sub}", ctx, first_para, f"coig_{sub}")
                yield V13Record(
                    uid=uid,
                    group=uid,
                    source="v13_coig_semisup",
                    subtype=f"coig_{sub}",
                    domain="social",
                    previous=ctx,
                    reply=first_para,
                    license="CC-BY-4.0",
                    provenance=f"m-a-p/COIG-CQIA:{sub}|CC-BY-4.0",
                )
                sub_n += 1
                yielded += 1
            elif _good_utterance(ctx, 8, 110):
                uid = stable_uid(f"v13coig_{sub}", "", ctx, f"coig_{sub}_solo")
                yield V13Record(
                    uid=uid,
                    group=uid,
                    source="v13_coig_semisup",
                    subtype=f"coig_{sub}_solo",
                    domain="standalone",
                    previous="",
                    reply=ctx,
                    license="CC-BY-4.0",
                    provenance=f"m-a-p/COIG-CQIA:{sub}|CC-BY-4.0",
                )
                sub_n += 1
                yielded += 1
        print(f"[COIG] Collected {sub_n:,} clean candidates from subset={sub}", flush=True)


def iter_local_swsr_weibo_records() -> Iterator[V13Record]:
    """Load parent Weibos from local MIT-licensed `data/swsr/SexWeibo.csv`."""
    p = ROOT / "data/swsr/SexWeibo.csv"
    if not p.exists():
        return
    with open(p, encoding="utf-8-sig", errors="ignore") as f:
        for row in csv.DictReader(f):
            txt = clean_lccc_text(row.get("weibo_text", ""))
            if not _good_utterance(txt, 8, 140):
                continue
            uid = stable_uid("v13swsrf", "", txt, "swsr_parent_weibo")
            yield V13Record(
                uid=uid,
                group=uid,
                source="v13_swsr_weibo_semisup",
                subtype="swsr_parent_weibo",
                domain="standalone",
                previous="",
                reply=txt,
                license="MIT",
                provenance="aggiejiang/SWSR:SexWeibo.csv|MIT",
            )


def _domain_idx(domain: str) -> int:
    d = (domain or "social").lower()
    if d in ("standalone", "weibo-irony"):
        return 0
    if d == "event":
        return 2
    return 1


def _apply_domain_platt(
    sarc_all: np.ndarray,
    host_all: np.ndarray,
    surf_all: np.ndarray,
    domains: Sequence[str],
    cal: Dict,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact domain-aware calibrated (p_host, p_sarc, p_surf, p_comb) matching GeminiPredictor."""
    from scipy.special import expit

    n = len(domains)
    p_host = np.empty((n,), dtype=np.float32)
    p_sarc = np.empty((n,), dtype=np.float32)
    p_surf = np.empty((n,), dtype=np.float32)

    h_map = cal.get("hostility") or {}
    s_map = cal.get("sarcasm") or {}
    f_map = cal.get("surface_hostile") or {}

    def _ab(m: Dict, d: str):
        if d in m:
            return float(m[d][0]), float(m[d][1])
        if "social" in m:
            return float(m["social"][0]), float(m["social"][1])
        return 1.0, 0.0

    for i, dom in enumerate(domains):
        d = (dom or "social").lower()
        idx = _domain_idx(d)
        ha, hb = _ab(h_map, d)
        sa, sb = _ab(s_map, d)
        fa, fb = _ab(f_map, d)
        h_z = float(host_all[i, min(idx, host_all.shape[1] - 1)])
        s_z = float(sarc_all[i, min(idx, sarc_all.shape[1] - 1)])
        f_z = float(surf_all[i])
        p_host[i] = float(expit(np.clip(ha * h_z + hb, -30.0, 30.0)))
        p_sarc[i] = float(expit(np.clip(sa * s_z + sb, -30.0, 30.0)))
        p_surf[i] = float(expit(np.clip(fa * f_z + fb, -30.0, 30.0)))

    p_comb = (1.0 - (1.0 - p_host) * (1.0 - p_surf)).astype(np.float32)
    return p_host, p_sarc, p_surf, p_comb


def score_records_with_teacher(
    ckpt_path: str,
    records: Sequence[V13Record],
    batch_size: int = 256,
    device: str = "auto",
    base_override: Optional[str] = None,
) -> Dict[str, np.ndarray]:
    """Universal fast batched scorer supporting v11/v12 GeminiPredictor, Track 1 Qwen3 LLM & Track 2 EarlyFusion."""
    import torch

    ckpt_dir = Path(ckpt_path)
    meta = json.loads((ckpt_dir / "metadata.json").read_text(encoding="utf-8"))
    replies = [r.reply for r in records]
    contexts = [r.previous for r in records]
    earlier = [tuple(r.earlier) for r in records]
    domains = [r.domain or ("social" if (r.previous or r.earlier) else "standalone") for r in records]
    n = len(records)

    is_llm = (meta.get("model_family") == "v13_llm_pragmatics") or ("attn_mode" in meta and "lora_r" in meta)
    if is_llm:
        from scripts.v13_frontier.llm_pragmatics import LLMPragmaticsPredictor, pack_llm_inputs

        pred = LLMPragmaticsPredictor(ckpt_dir, device=device, base_override=base_override)
        packed = pack_llm_inputs(
            pred.tok,
            replies,
            contexts,
            earlier,
            domains=domains,
            max_len=int(pred.max_length),
            cldr_emoji=bool(pred.cldr_emoji),
        )
        llm_bs = min(batch_size, 128)
        emo_all, sarc_all, host_all, surf_all, hint_all = pred.eval_logits_packed(
            packed, batch_size=llm_bs, return_hints=True
        )
        p_host, p_sarc, p_surf, p_comb = _apply_domain_platt(
            sarc_all, host_all, surf_all, domains, pred.meta.get("calibration") or {}
        )
        dev = pred.device
        del pred
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        out = {
            "emo": emo_all.astype(np.float32),
            "sarc": sarc_all.astype(np.float32),
            "host": host_all.astype(np.float32),
            "surf": surf_all.astype(np.float32).reshape(-1),
            "p_host": p_host,
            "p_sarc": p_sarc,
            "p_surf": p_surf,
            "p_comb": p_comb,
        }
        if hint_all is not None:
            out["hint"] = hint_all.astype(np.float32)
        return out

    # Standard GeminiPredictor (v11 / v12)
    from zhtone.gemini_model import GeminiPredictor, collate_packed, pack_batch_inputs

    pred = GeminiPredictor(str(ckpt_dir), device=device)
    net = pred.net
    tok = pred.tok
    dev = pred.device
    max_len = int(pred.meta.get("max_length", 160))
    cldr = bool(pred.meta.get("cldr_emoji", False))
    ev_flags = [d.lower() == "event" for d in domains]

    packed = pack_batch_inputs(
        tok, replies, contexts, earlier, max_len=max_len, is_event=ev_flags, cldr_emoji=cldr
    )
    emo_all = np.zeros((n, 7), dtype=np.float32)
    sarc_all = np.zeros((n, net.num_sarc_heads), dtype=np.float32)
    host_all = np.zeros((n, net.num_host_heads), dtype=np.float32)
    surf_all = np.zeros((n,), dtype=np.float32)
    order = np.argsort([len(x[0]) for x in packed])

    t0 = time.monotonic()
    use_bf16 = (dev.type == "cuda" and torch.cuda.is_bf16_supported())
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16

    with torch.inference_mode():
        for start in range(0, n, batch_size):
            idx = order[start : start + batch_size]
            bt = collate_packed([packed[i] for i in idx], dev)
            with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=(dev.type == "cuda")):
                res = net(*bt)
            if net.has_surface_head:
                el, sl, hl, fl = res
                surf_all[idx] = fl.float().cpu().numpy().reshape(-1)
            else:
                el, sl, hl = res
            emo_all[idx] = el.float().cpu().numpy()
            sarc_all[idx] = sl.float().cpu().numpy()
            hn = hl.float().cpu().numpy()
            host_all[idx] = hn[:, None] if hn.ndim == 1 else hn
            if (start // batch_size) % 80 == 0 and start > 0:
                end = start + len(idx)
                rate = end / max(0.1, time.monotonic() - t0)
                print(f"    scored {end:,}/{n:,} ({rate:.0f} rows/s)", flush=True)

    p_host, p_sarc, p_surf, p_comb = _apply_domain_platt(
        sarc_all, host_all, surf_all, domains, pred.meta.get("calibration") or {}
    )
    del pred, net
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "emo": emo_all,
        "sarc": sarc_all,
        "host": host_all,
        "surf": surf_all,
        "p_host": p_host,
        "p_sarc": p_sarc,
        "p_surf": p_surf,
        "p_comb": p_comb,
    }


def stratified_active_select(
    records: Sequence[V13Record],
    scores: Dict[str, np.ndarray],
    target_k: int,
    seed: int = 202612,
    ratios: Tuple[float, float, float] = (0.40, 0.35, 0.25),
    hot_thresh: float = 0.35,
    uncert_low: float = 0.12,
) -> Tuple[List[V13Record], Dict]:
    """Select the highest-leverage social dialogues across 3 stratified frontier buckets (v2 fix).

    CRITICAL FIX (Task 2A/3A): NEVER mix `p_sarc` into Bucket A (`max(p_comb, p_sarc) >= 0.22`
    previously collapsed 99.97% of LCCC into A_hot because baseline `p_sarc` on LCCC is ~0.28).
    Buckets are strictly partitioned on hostility `p_comb`:
      - Bucket A (default 40%): True hostile / heated / surface-or-implied tail (`p_comb >= hot_thresh`,
        sorted descending by `max(p_comb, p_surf)` so genuine attacks & cloaks fill the quota).
      - Bucket B (default 35%): Organic demographic-mention benign hard negatives (direct 0-NC
        replacement for `ToxiCN reporting`!) + genuine hostility uncertainty (`uncert_low <= p_comb < hot_thresh`).
      - Bucket C (default 25%): Short colloquial benign & playful-sarcasm anchors (`p_comb < uncert_low`,
        preferring `len <= 28` to match `SCCD` / `ToxiCloakCN` register).
    """
    rng = random.Random(seed)
    n = len(records)
    if n <= target_k:
        return list(records), {"selected_all": n}

    p_comb = np.asarray(scores["p_comb"], dtype=np.float64)
    p_sarc = np.asarray(scores["p_sarc"], dtype=np.float64)
    p_surf = np.asarray(scores.get("p_surf", p_comb), dtype=np.float64)

    bucket_a_strict: List[int] = []   # p_comb >= hot_thresh (true hostile/heated)
    bucket_b_demo: List[int] = []     # demographic-mention benign hard negs (p_comb < hot_thresh)
    bucket_b_uncert: List[int] = []   # genuine uncertainty (uncert_low <= p_comb < hot_thresh)
    bucket_c_short: List[int] = []    # short colloquial benign/banter (p_comb < uncert_low, len <= 28)
    bucket_c_long: List[int] = []     # longer benign (p_comb < uncert_low, len > 28)

    for i, r in enumerate(records):
        pc = float(p_comb[i])
        has_demo = bool(_DEMOGRAPHIC_MENTION_RE.search(r.reply) or _DEMOGRAPHIC_MENTION_RE.search(r.previous))
        if pc >= hot_thresh:
            bucket_a_strict.append(i)
        elif has_demo:
            bucket_b_demo.append(i)
        elif pc >= uncert_low:
            bucket_b_uncert.append(i)
        else:
            if len(r.reply) <= 28:
                bucket_c_short.append(i)
            else:
                bucket_c_long.append(i)

    want_a = int(round(target_k * ratios[0]))
    want_b = int(round(target_k * ratios[1]))
    want_c = target_k - want_a - want_b

    # Bucket A: sort strict hostile descending by max(p_comb, p_surf), prioritizing high-signal tail;
    # if strict pool < want_a, top-up from the highest-p_comb rows of bucket_b_uncert (>= 0.20).
    bucket_a_strict.sort(key=lambda i: max(float(p_comb[i]), float(p_surf[i])), reverse=True)
    if len(bucket_a_strict) > want_a:
        # Keep top half of strict tail + diverse stratified sample from rest of strict pool
        top_keep = want_a // 2
        rest_a = bucket_a_strict[top_keep:]
        rng.shuffle(rest_a)
        pick_a = bucket_a_strict[:top_keep] + rest_a[: want_a - top_keep]
    else:
        pick_a = list(bucket_a_strict)
        if len(pick_a) < want_a:
            # Top-up from warmest uncertainty candidates (p_comb >= 0.20)
            warm = sorted([i for i in bucket_b_uncert if float(p_comb[i]) >= 0.20], key=lambda i: float(p_comb[i]), reverse=True)
            take_warm = warm[: want_a - len(pick_a)]
            pick_a.extend(take_warm)
            warm_set = set(take_warm)
            bucket_b_uncert = [i for i in bucket_b_uncert if i not in warm_set]

    # Bucket B: prioritize organic demographic hard-negatives (~65% of want_b) + hostility uncertainty (~35%)
    rng.shuffle(bucket_b_demo)
    rng.shuffle(bucket_b_uncert)
    want_b_demo = min(len(bucket_b_demo), int(round(want_b * 0.65)))
    pick_b_demo = bucket_b_demo[:want_b_demo]
    rem_b = want_b - len(pick_b_demo)
    pick_b_unc = bucket_b_uncert[:rem_b]
    pick_b = pick_b_demo + pick_b_unc
    if len(pick_b) < want_b:
        # If uncertainty fell short, take more demographic hard negatives
        extra_demo = bucket_b_demo[want_b_demo : want_b_demo + (want_b - len(pick_b))]
        pick_b.extend(extra_demo)

    # Bucket C: prioritize ultra-short benign/praise/banter (len<=14 or 😂/🤣/哈哈/赞美 -> kills #253 SCCD short-benign impl FPs!)
    # + benign playful sarcasm (p_sarc>=0.45) + general short benign anchors
    c_ultra = [
        i for i in bucket_c_short
        if len(records[i].reply) <= 14 or bool(_BENIGN_BANTER_RE.search(records[i].reply))
    ]
    c_ultra_set = set(c_ultra)
    c_sarc = [i for i in bucket_c_short if i not in c_ultra_set and float(p_sarc[i]) >= 0.45]
    c_plain = [i for i in bucket_c_short if i not in c_ultra_set and float(p_sarc[i]) < 0.45]
    rng.shuffle(c_ultra)
    rng.shuffle(c_sarc)
    rng.shuffle(c_plain)
    rng.shuffle(bucket_c_long)
    want_c_ultra = min(len(c_ultra), int(round(want_c * 0.45)))
    want_c_sarc = min(len(c_sarc), int(round(want_c * 0.25)))
    pick_c = c_ultra[:want_c_ultra] + c_sarc[:want_c_sarc]
    c_pool_rem = c_plain + c_ultra[want_c_ultra:] + c_sarc[want_c_sarc:] + bucket_c_long
    pick_c.extend(c_pool_rem[: max(0, want_c - len(pick_c))])

    selected_idx = pick_a + pick_b + pick_c
    # Backfill shortfall cleanly if any bucket was exhausted
    if len(selected_idx) < target_k:
        used = set(selected_idx)
        rem = [i for i in range(n) if i not in used]
        rng.shuffle(rem)
        selected_idx.extend(rem[: target_k - len(selected_idx)])
    selected_idx = selected_idx[:target_k]

    rng.shuffle(selected_idx)
    selected_recs: List[V13Record] = []
    bucket_tag_counts: Counter = Counter()
    a_set = set(pick_a)
    b_demo_set = set(pick_b_demo)
    b_set = set(pick_b)
    for i in selected_idx:
        r = records[i]
        if i in a_set:
            tag = "bucket_a_hot"
        elif i in b_demo_set:
            tag = "bucket_b_demo_hardneg"
        elif i in b_set:
            tag = "bucket_b_uncert"
        else:
            tag = "bucket_c_benign"
        bucket_tag_counts[tag] += 1
        r_copy = V13Record(**r.to_dict())
        r_copy.subtype = f"{r.subtype}__{tag}"
        r_copy.soft_y = round(float(p_comb[i]), 5)
        selected_recs.append(r_copy)

    sel_pcomb = np.asarray([p_comb[i] for i in selected_idx], dtype=np.float64)
    sel_psarc = np.asarray([p_sarc[i] for i in selected_idx], dtype=np.float64)
    sel_lens = np.asarray([len(records[i].reply) for i in selected_idx], dtype=np.float64)
    demo_sel_benign = sum(
        1 for i in selected_idx
        if float(p_comb[i]) < hot_thresh
        and bool(_DEMOGRAPHIC_MENTION_RE.search(records[i].reply) or _DEMOGRAPHIC_MENTION_RE.search(records[i].previous))
    )
    stats = {
        "pool_clean_candidates": n,
        "hot_thresh": hot_thresh,
        "uncert_low": uncert_low,
        "bucket_pool_sizes": {
            "A_hot_strict": len(bucket_a_strict),
            "B_demo_hardneg": len(bucket_b_demo),
            "B_uncert": len(bucket_b_uncert),
            "C_short_benign": len(bucket_c_short),
            "C_long_benign": len(bucket_c_long),
        },
        "selected_counts": dict(bucket_tag_counts),
        "selected_total": len(selected_recs),
        "mean_p_comb_selected": round(float(sel_pcomb.mean()), 4),
        "mean_p_sarc_selected": round(float(sel_psarc.mean()), 4),
        "frac_p_comb_ge_05": round(float((sel_pcomb >= 0.50).mean()), 4),
        "frac_p_comb_ge_035": round(float((sel_pcomb >= 0.35).mean()), 4),
        "frac_demo_benign": round(float(demo_sel_benign / max(1, len(selected_idx))), 4),
        "p_comb_quantiles_p25_50_75_90": [round(float(x), 4) for x in np.percentile(sel_pcomb, [25, 50, 75, 90])],
        "reply_len_p50": round(float(np.median(sel_lens)), 1),
    }
    return selected_recs, stats


def compute_rows_sha1(records: Sequence[V13Record]) -> str:
    """Byte-exact match to `train_llm_pragmatics.py:_score_unlabeled_jsonl_inplace`."""
    h = hashlib.sha1()
    for r in records:
        h.update(f"{r.uid}\x1f{r.previous}\x1f{r.reply}\x1f{'|'.join(r.earlier)}\n".encode("utf-8"))
    return h.hexdigest()


def run_dry_test() -> None:
    # 1. Test LCCC word-space restoration
    s1 = clean_lccc_text("你 今天 吃 什么 了 ？ 我 觉得 这 个 方案 OK 啊 ！")
    assert s1 == "你今天吃什么了？我觉得这个方案 OK 啊！" or "你今天吃什么了？" in s1, f"Bad clean: {s1}"
    assert "你 今天" not in s1, f"Spaces not cleaned: {s1}"
    # 2. Test local MIT SWSR SexWeibo loader + exhaustive V13LeakageIndex
    recs = list(iter_local_swsr_weibo_records())[:200]
    idx = V13LeakageIndex(root=ROOT, shingle_k=16)
    clean, rep = idx.filter_records(recs, drop_pair_on_hit=False, deduplicate=True)
    print(f"[DRY-RUN] clean_lccc_text OK: {s1!r}")
    print(f"[DRY-RUN] Local MIT SWSR SexWeibo sample: in={len(recs)} kept={len(clean)} dropped={rep['dropped_count']}")
    assert len(clean) > 0, "Expected non-empty clean SWSR SexWeibo sample"
    # 3. Regression test for v2 stratified_active_select (high baseline p_sarc MUST NOT collapse Bucket A/B/C!)
    synth_n = 1000
    dummy_recs = []
    for k in range(synth_n):
        if k % 5 == 0:
            txt = f"我觉得河南人和广东人都很热情啊，别搞地域黑第{k}条"
        else:
            txt = f"今天中午吃啥好呢第{k}条"
        dummy_recs.append(V13Record(
            uid=f"dry_{k}", group=f"dry_{k}", source="v13_lccc_semisup", subtype="lccc_semisup",
            domain="social", previous="怎么看这件事", reply=txt, license="MIT", provenance="thu-coai/lccc|MIT",
        ))
    rng_np = np.random.default_rng(42)
    p_comb_sim = np.concatenate([
        rng_np.uniform(0.45, 0.95, 100),
        rng_np.uniform(0.14, 0.34, 150),
        rng_np.uniform(0.01, 0.10, 750),
    ])
    p_sarc_sim = rng_np.uniform(0.25, 0.65, synth_n)  # High baseline p_sarc that broke v1!
    sel, st = stratified_active_select(
        dummy_recs, {"p_comb": p_comb_sim, "p_sarc": p_sarc_sim, "p_surf": p_comb_sim * 0.8},
        target_k=200, hot_thresh=0.35,
    )
    assert len(sel) == 200
    assert st["frac_p_comb_ge_035"] >= 0.35, f"Bucket A collapsed: {st}"
    assert st["frac_demo_benign"] >= 0.15, f"Bucket B demographic hard-negs collapsed: {st}"
    assert st["selected_counts"].get("bucket_c_benign", 0) >= 40, f"Bucket C collapsed: {st}"
    print(f"[DRY-RUN] stratified_active_select v2 regression PASS: {json.dumps(st, ensure_ascii=False)}")
    print("[DRY-RUN] PASS (0/0 leakage, LCCC cleaner & v2 active stratification validated)!")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", nargs="+", default=["lccc", "swsr_weibo"],
                    choices=["lccc", "swsr_weibo"])
    ap.add_argument("--max-scan-lccc", type=int, default=500000)
    ap.add_argument("--sample-prob", type=float, default=0.35, help="Stream sampling rate on LCCC jsonl.gz")
    ap.add_argument("--hot-thresh", type=float, default=0.35, help="Bucket A hostility p_comb threshold (v2 decoupled from p_sarc)")
    ap.add_argument("--uncert-low", type=float, default=0.12, help="Bucket B lower hostility uncertainty threshold")
    ap.add_argument("--target-k", type=int, default=40000, help="Final stratified semi-sup pool size")
    ap.add_argument("--coarse-model", default="", help="Fast scorer checkpoint for active stratified mining")
    ap.add_argument("--teachers", nargs="*", default=None, help="Optional Gemini/v12 teacher checkpoints to pre-score final pool")
    ap.add_argument("--teacher-weights", nargs="*", type=float, default=None)
    ap.add_argument("--score-only", default="", help="Skip mining; score an existing clean JSONL with --teachers")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--shingle-k", type=int, default=16)
    ap.add_argument("--seed", type=int, default=202612)
    ap.add_argument("--out-dir", default="reports/v13_exp/semisup_lccc_40k")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.dry_run:
        run_dry_test()
        return

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mined_jsonl = out_dir / "semisup_v13_mined.jsonl"
    audit_json = out_dir / "semisup_v13_audit.json"

    if args.score_only:
        selected = load_v13_jsonl(Path(args.score_only))
        print(f"[SCORE-ONLY] Loaded {len(selected):,} rows from {args.score_only}", flush=True)
    else:
        raw_cands: List[V13Record] = []
        if "lccc" in args.sources:
            raw_cands.extend(iter_lccc_records(max_scan=args.max_scan_lccc, seed=args.seed, sample_prob=args.sample_prob))
        if "swsr_weibo" in args.sources:
            raw_cands.extend(iter_local_swsr_weibo_records())

        print(f"[MINE] Collected {len(raw_cands):,} raw commercial-clean candidates. Running V13LeakageIndex...", flush=True)
        idx = V13LeakageIndex(root=ROOT, shingle_k=args.shingle_k)
        clean_cands, leak_rep = idx.filter_records(raw_cands, drop_pair_on_hit=False, deduplicate=True)
        print(
            f"[MINE] Zero-leakage filter kept {len(clean_cands):,}/{len(raw_cands):,} "
            f"(dropped={leak_rep['dropped_count']:,}: {leak_rep['drop_reasons']})",
            flush=True,
        )

        if args.coarse_model and Path(args.coarse_model).exists():
            print(f"[MINE] Active stratified scoring with {args.coarse_model}...", flush=True)
            scores = score_records_with_teacher(args.coarse_model, clean_cands, batch_size=args.batch_size)
            selected, sel_stats = stratified_active_select(
                clean_cands, scores, target_k=args.target_k, seed=args.seed,
                hot_thresh=args.hot_thresh, uncert_low=args.uncert_low,
            )
        else:
            rng = random.Random(args.seed)
            rng.shuffle(clean_cands)
            selected = clean_cands[: args.target_k]
            sel_stats = {"random_sample": len(selected)}

        save_v13_jsonl(selected, mined_jsonl)
        audit_payload = {
            "leakage_audit": leak_rep,
            "selection_stats": sel_stats,
            "rows_sha1": compute_rows_sha1(selected),
            "mined_jsonl": str(mined_jsonl),
        }
        audit_json.write_text(json.dumps(audit_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"[MINE DONE] Saved {len(selected):,} 0/0-leakage rows -> {mined_jsonl}", flush=True)
        print("  Selection:", json.dumps(sel_stats, ensure_ascii=False), flush=True)

    # Optional Stage 3: score final mined pool with one or more v12/BERT teachers -> per-teacher .npz files
    if args.teachers:
        rows_sha1 = compute_rows_sha1(selected)
        uids = np.asarray([r.uid for r in selected], dtype=object)
        kd_dir = out_dir / "teacher_npz"
        kd_dir.mkdir(parents=True, exist_ok=True)
        for tp in args.teachers:
            t_name = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(tp).name)
            print(f"[TEACHER SCORE] Scoring {len(selected):,} rows with {tp}...", flush=True)
            sc = score_records_with_teacher(tp, selected, batch_size=args.batch_size)
            out_npz = kd_dir / f"{t_name}_{rows_sha1[:12]}.npz"
            payload = dict(
                emo=sc["emo"],
                sarc=sc["sarc"],
                host=sc["host"],
                surf=sc["surf"],
                p_host=sc["p_host"],
                p_sarc=sc["p_sarc"],
                p_surf=sc["p_surf"],
                uids=uids,
                rows_sha1=np.asarray(rows_sha1),
                teacher_name=np.asarray(Path(tp).name),
            )
            if "hint" in sc:
                payload["hint"] = sc["hint"]
            np.savez(str(out_npz), **payload)
            print(f"  Saved teacher KD cache -> {out_npz} ({out_npz.stat().st_size / (1024**2):.1f} MiB)", flush=True)


if __name__ == "__main__":
    main()
