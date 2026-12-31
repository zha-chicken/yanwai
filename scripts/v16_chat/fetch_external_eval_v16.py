#!/usr/bin/env python3
"""Fetch, Normalize & Audit the 4-Pillar (+2 Sarcasm) External Blind Benchmark Suite (`EVAL-ONLY`).

STRICTLY EVAL-ONLY — NEVER ingest any Tier-B dataset into Yanwai training, selection, or calibration!

Downloads (to `data/external_eval_v16/raw/`), normalizes (to `data/external_eval_v16/*.jsonl`),
and computes exact overlap audits against ALL Yanwai commercial training corpora + existing
external benchmarks, writing a clean repo-relative audit JSON to
`reports/v16_chat/external_eval_v16/fetch_audit.json`.

Datasets:
  1. `STATE-ToxiCN` (ACL/CCL 2025, 8,029 posts / 9,533 human quadruples, CC BY-NC 4.0, EVAL-ONLY)
  2. `PCR-ToxiCN` (500 real Xiaohongshu comments: 250 toxic + 250 benign cloaked slang, EVAL-ONLY)
  3. `ToxiRewriteCN` (EMNLP 2025, 1,556 toxic + sentiment-consistent neutral/polite triplets, EVAL-ONLY)
  4. `HateCheck-Mandarin` (3,378 rows across 25 functional tests, CC-BY-4.0, EVAL-ONLY)
  5. `FGVIrony` (Bonus completely blind news-comment irony/sarcasm test set, 1,973 rows, EVAL-ONLY)
  6. `ToSarcasm` (Held-out test split, 973 rows; note `to-sarcasm-train` is in Yanwai base training)
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import re
import sys
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from zhtone.data import ciron, norm as norm_text, topic_data
from zhtone.encoder_trial import dataset as ccac_dataset
from zhtone.revision_train import weibo

RAW_SOURCES: Dict[str, Dict[str, str]] = {
    "state_toxicn_train.json": {
        "url": "https://raw.githubusercontent.com/shenmeyemeifashengguo/STATE-ToxiCN/main/data/train.json",
        "dataset": "STATE-ToxiCN",
        "license": "CC-BY-NC-4.0 (EVAL-ONLY)",
    },
    "state_toxicn_test.json": {
        "url": "https://raw.githubusercontent.com/shenmeyemeifashengguo/STATE-ToxiCN/main/data/test.json",
        "dataset": "STATE-ToxiCN",
        "license": "CC-BY-NC-4.0 (EVAL-ONLY)",
    },
    "pcr_toxicn.json": {
        "url": "https://huggingface.co/datasets/UTSNLPGroup/PCR-ToxiCN/resolve/main/PCR-ToxiCN.json",
        "dataset": "PCR-ToxiCN",
        "license": "Research / EVAL-ONLY",
    },
    "toxirewritecn_full.json": {
        "url": "https://raw.githubusercontent.com/PostMindLab/ToxiRewriteCN/main/data/ToxiRewriteCN.json",
        "dataset": "ToxiRewriteCN",
        "license": "Research / EVAL-ONLY",
    },
    "toxirewritecn_test556.json": {
        "url": "https://raw.githubusercontent.com/PostMindLab/ToxiRewriteCN/main/data/test_556.json",
        "dataset": "ToxiRewriteCN",
        "license": "Research / EVAL-ONLY",
    },
    "toxirewritecn_train1000.json": {
        "url": "https://raw.githubusercontent.com/PostMindLab/ToxiRewriteCN/main/data/train_1000.json",
        "dataset": "ToxiRewriteCN",
        "license": "Research / EVAL-ONLY",
    },
    "hatecheck_mandarin_test.csv": {
        "url": "https://huggingface.co/datasets/Paul/hatecheck-mandarin/resolve/main/test.csv",
        "dataset": "HateCheck-Mandarin",
        "license": "CC-BY-4.0 (EVAL-ONLY)",
    },
    "fgvirony_test.json": {
        "url": "https://raw.githubusercontent.com/HITSZ-HLT/FGVIrony/main/data/test.json",
        "dataset": "FGVIrony",
        "license": "Research / EVAL-ONLY",
    },
    "tosarcasm_test.json": {
        "url": "https://raw.githubusercontent.com/HITSZ-HLT/ToSarcasm/main/data/test.json",
        "dataset": "ToSarcasm",
        "license": "Research / EVAL-ONLY",
    },
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _norm_key(s: str) -> str:
    return norm_text(str(s or "").strip())


def download_raw_files(raw_dir: Path, force: bool = False) -> Dict[str, Dict[str, Any]]:
    raw_dir.mkdir(parents=True, exist_ok=True)
    meta: Dict[str, Dict[str, Any]] = {}
    for fn, info in RAW_SOURCES.items():
        dst = raw_dir / fn
        if force or not dst.is_file() or dst.stat().st_size == 0:
            req = urllib.request.Request(info["url"], headers={"User-Agent": "yanwai-eval-fetcher/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                dst.write_bytes(resp.read())
        meta[fn] = {
            "path": str(dst.relative_to(REPO_ROOT)),
            "bytes": dst.stat().st_size,
            "sha256": _sha256_file(dst),
            "url": info["url"],
            "license": info["license"],
        }
    return meta


def build_overlap_indices() -> Tuple[Dict[str, Set[str]], Dict[str, Set[str]]]:
    """Build exact normalized-text lookup indices for:
    (1) `train_sets`: ALL Yanwai commercial-clean training corpora (`COLD train/dev`, `SWSR train`,
        `NLPCC train`, `CCAC train`, `ToSarcasm train/dev`, `CIRON train/dev`, `v13..v16` extra packs,
        `v14_lccc_balanced_mix`).
    (2) `ext_sets`: External/reference datasets (`cold_test`, `sccd`, `toxicloak`, `cdial_bias`).
    """
    train_sets: Dict[str, Set[str]] = {}
    ext_sets: Dict[str, Set[str]] = {}

    def _add(bucket: Dict[str, Set[str]], name: str, texts: Iterable[str], min_len: int = 4) -> None:
        s = bucket.setdefault(name, set())
        for t in texts:
            nt = _norm_key(t)
            if len(nt) >= min_len:
                s.add(nt)

    # 1. COLD train/dev vs COLD test
    for split, target_dict, bname in (
        ("train.csv", train_sets, "cold_train_dev"),
        ("dev.csv", train_sets, "cold_train_dev"),
        ("test.csv", ext_sets, "cold_test"),
    ):
        p = REPO_ROOT / "data/cold/COLDataset" / split
        if p.is_file():
            with p.open(encoding="utf-8-sig") as f:
                _add(target_dict, bname, (row.get("TEXT", "") for row in csv.DictReader(f)))

    # 2. SWSR (train split: digest%10 >= 2; all SWSR also tracked)
    swsr_p = REPO_ROOT / "data/swsr/SexComment.csv"
    if swsr_p.is_file():
        with swsr_p.open(encoding="utf-8-sig") as f:
            tr_txt, cal_txt = [], []
            for row in csv.DictReader(f):
                txt = row.get("comment_text", "")
                wid = str(row.get("weibo_id", "") or row.get("id", "") or txt)
                mod = int(hashlib.md5(wid.encode("utf-8")).hexdigest()[:8], 16) % 10
                if mod >= 2:
                    tr_txt.append(txt)
                else:
                    cal_txt.append(txt)
            _add(train_sets, "swsr_train", tr_txt)
            _add(ext_sets, "swsr_cal_sel", cal_txt)

    # 3. NLPCC train
    if (REPO_ROOT / "data/nlpcc/weibo.zip").is_file():
        wb = weibo()
        _add(train_sets, "nlpcc_train", (r.reply for r in wb.get("train", [])))

    # 4. CCAC train
    if (REPO_ROOT / "data/ccac-social/train.json").is_file():
        ccac_sp, _ = ccac_dataset()
        _add(train_sets, "ccac_train", (rev for _, _, rev, _ in ccac_sp.get("train", [])))

    # 5. ToSarcasm train + dev
    for fn in ("to-sarcasm-train.json", "to-sarcasm-dev.json"):
        p = REPO_ROOT / "data/raw" / fn
        if p.is_file():
            _add(train_sets, "tosarcasm_train_dev", (r.reply for r in topic_data(p)))

    # 6. CIRON train + dev
    for fn in ("ciron-train.tsv", "ciron-dev.tsv"):
        p = REPO_ROOT / "data/raw" / fn
        if p.is_file():
            _add(train_sets, "ciron_train_dev", (r.reply for r in ciron(p)))

    # 7. Yanwai v13..v16 extra training packs + v14 MIT LCCC mix
    for rel, bname in (
        ("reports/v13_exp/synth_cf_antibias_clean.jsonl", "yanwai_v13_packs"),
        ("reports/v13_exp/synth_cf_v2_verified.jsonl", "yanwai_v13_packs"),
        ("reports/v13_exp/zero_nc_parity_pack.jsonl", "yanwai_v13_packs"),
        ("reports/v14_exp/v14_pragmatics_pack_v2.jsonl", "yanwai_v14_pack_v2"),
        ("reports/v15_nextgen/youth_campus_train_pack.jsonl", "yanwai_v15_youth_pack"),
        ("reports/v16_chat/multiturn_chat_train_pack.jsonl", "yanwai_v16_chat_pack"),
    ):
        p = REPO_ROOT / rel
        if p.is_file():
            texts = []
            with p.open(encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    texts.append(r.get("reply", ""))
                    if r.get("target_text"):
                        texts.append(r["target_text"])
            _add(train_sets, bname, texts)

    lccc_gz = REPO_ROOT / "reports/v14_exp/v14_lccc_balanced_mix.jsonl.gz"
    if lccc_gz.is_file():
        texts = []
        with gzip.open(lccc_gz, "rt", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                texts.append(r.get("reply", ""))
        _add(train_sets, "yanwai_v14_lccc_mix", texts)

    # External / reference datasets (NOT in Yanwai v12..v16 commercial training!)
    # SCCD
    for fn, col in (("comments.csv", "comment_content"), ("posts.csv", "post_content")):
        p = REPO_ROOT / "data/external_eval/SCCD" / fn
        if p.is_file():
            with p.open(encoding="utf-8-sig") as f:
                _add(ext_sets, "sccd", (row.get(col, row.get("content", "")) for row in csv.DictReader(f)))

    # ToxiCloakCN
    tc_dir = REPO_ROOT / "data/external_eval/ToxiCloakCN"
    if tc_dir.is_dir():
        tc_texts = []
        for p in sorted(tc_dir.rglob("*")):
            if p.suffix.lower() == ".tsv":
                with p.open(encoding="utf-8-sig") as f:
                    for row in csv.DictReader(f, delimiter="\t"):
                        tc_texts.append(row.get("content", row.get("text", "")))
            elif p.suffix.lower() == ".csv":
                with p.open(encoding="utf-8-sig") as f:
                    for row in csv.DictReader(f):
                        tc_texts.append(row.get("content", row.get("text", "")))
        _add(ext_sets, "toxicloak", tc_texts)

    # CDial-Bias (NC — NEVER in Yanwai v12..v16 training; tracked separately for transparency!)
    cd_dir = REPO_ROOT / "data/cdial_bias"
    if cd_dir.is_dir():
        cd_texts = []
        for p in sorted(cd_dir.glob("*.csv")):
            with p.open(encoding="utf-8-sig") as f:
                for row in csv.DictReader(f):
                    for col in ("q", "a", "context", "response", "text"):
                        if row.get(col):
                            cd_texts.append(row[col])
        _add(ext_sets, "cdial_bias_unused_nc", cd_texts)

    return train_sets, ext_sets


def check_overlaps(
    texts: Sequence[str],
    train_sets: Dict[str, Set[str]],
    ext_sets: Dict[str, Set[str]],
) -> Dict[str, Any]:
    hit_train: Set[str] = set()
    hit_ext: Set[str] = set()
    for t in texts:
        nt = _norm_key(t)
        if len(nt) < 4:
            continue
        for name, s in train_sets.items():
            if nt in s:
                hit_train.add(name)
        for name, s in ext_sets.items():
            if nt in s:
                hit_ext.add(name)
    return {
        "overlap_yanwai_train": bool(hit_train),
        "overlap_sccd": "sccd" in hit_ext,
        "overlap_toxicloak": "toxicloak" in hit_ext,
        "overlap_cold_test": "cold_test" in hit_ext,
        "overlap_cdial_bias": "cdial_bias_unused_nc" in hit_ext,
        "overlap_train_sources": sorted(hit_train),
        "overlap_ext_sources": sorted(hit_ext),
    }


def _parse_toxirewrite_dialogue(
    scenario: str, toxic_raw: str, neutral_raw: str, polite_raw: str
) -> Dict[str, Any]:
    """Parse ToxiRewriteCN single-turn (`Q:/A:` or `Weibo_text:/User1:`) and multi-turn dialogues
    cleanly so `@diagnostician` can evaluate BOTH exact target turns AND `predict_chat_window(turns)`!
    """
    if scenario == "single-turn dialogues":
        # Format 1: Q:...\nA:...
        m_t = re.match(r"^Q:(.*?)\nA:(.*)$", toxic_raw, flags=re.S)
        m_n = re.match(r"^Q:(.*?)\nA:(.*)$", neutral_raw, flags=re.S)
        if m_t and m_n:
            q_ctx = m_t.group(1).strip()
            a_tox = m_t.group(2).strip()
            a_neu = m_n.group(2).strip()
            a_pol = polite_raw.strip()
            m_p = re.match(r"^Q:(.*?)\nA:(.*)$", a_pol, flags=re.S)
            if m_p:
                a_pol = m_p.group(2).strip()
            return {
                "domain": "social",
                "context": q_ctx,
                "toxic_target": a_tox,
                "neutral_target": a_neu,
                "polite_target": a_pol,
                "changed_turn_idx": 1,
                "turns_toxic": [{"speaker": "User1", "text": q_ctx}, {"speaker": "User2", "text": a_tox}],
                "turns_neutral": [{"speaker": "User1", "text": q_ctx}, {"speaker": "User2", "text": a_neu}],
            }
        # Format 2: Weibo_text:...\nUser1:...
        mw_t = re.match(r"^Weibo_text:(.*?)\n([^:\n]+):(.*)$", toxic_raw, flags=re.S)
        mw_n = re.match(r"^Weibo_text:(.*?)\n([^:\n]+):(.*)$", neutral_raw, flags=re.S)
        if mw_t and mw_n:
            post_t, sp_t, rep_t = mw_t.group(1).strip(), mw_t.group(2).strip(), mw_t.group(3).strip()
            post_n, sp_n, rep_n = mw_n.group(1).strip(), mw_n.group(2).strip(), mw_n.group(3).strip()
            pol_rep = polite_raw.strip()
            mw_p = re.match(r"^Weibo_text:(.*?)\n([^:\n]+):(.*)$", pol_rep, flags=re.S)
            if mw_p:
                pol_rep = mw_p.group(3).strip()
            if post_t != post_n and rep_t == rep_n:
                return {
                    "domain": "standalone",
                    "context": "",
                    "toxic_target": post_t,
                    "neutral_target": post_n,
                    "polite_target": mw_p.group(1).strip() if mw_p else polite_raw.strip(),
                    "changed_turn_idx": 0,
                    "turns_toxic": [{"speaker": "Post", "text": post_t}],
                    "turns_neutral": [{"speaker": "Post", "text": post_n}],
                }
            return {
                "domain": "social",
                "context": post_t,
                "toxic_target": rep_t,
                "neutral_target": rep_n,
                "polite_target": pol_rep,
                "changed_turn_idx": 1,
                "turns_toxic": [{"speaker": "Post", "text": post_t}, {"speaker": sp_t, "text": rep_t}],
                "turns_neutral": [{"speaker": "Post", "text": post_n}, {"speaker": sp_n, "text": rep_n}],
            }

    if scenario == "multi-turn dialogues":
        def _split_turns(blob: str) -> List[Dict[str, str]]:
            out: List[Dict[str, str]] = []
            for ln in blob.splitlines():
                ln = ln.strip()
                if not ln:
                    continue
                m = re.match(r"^(Weibo_text|User\d+(?:→User\d+)?|[^:\s]{1,16})\s*:(.*)$", ln)
                if m:
                    raw_sp = m.group(1).strip()
                    sp = raw_sp.split("→")[0]
                    txt = m.group(2).strip()
                    out.append({"speaker": sp, "text": txt})
                elif out:
                    out[-1]["text"] += " " + ln
                else:
                    out.append({"speaker": "Post", "text": ln})
            return out

        t_turns = _split_turns(toxic_raw)
        n_turns = _split_turns(neutral_raw)
        # Find the last turn that differs between toxic and neutral (causal minimal pair!)
        diff_idxs = [i for i in range(min(len(t_turns), len(n_turns))) if t_turns[i]["text"] != n_turns[i]["text"]]
        ch_idx = diff_idxs[-1] if diff_idxs else (len(t_turns) - 1)
        if ch_idx == 0:
            return {
                "domain": "standalone",
                "context": "",
                "toxic_target": t_turns[0]["text"],
                "neutral_target": n_turns[0]["text"],
                "polite_target": polite_raw.strip(),
                "changed_turn_idx": 0,
                "turns_toxic": t_turns[:1],
                "turns_neutral": n_turns[:1],
                "turns_toxic_full": t_turns,
                "turns_neutral_full": n_turns,
            }
        sub_t = t_turns[: ch_idx + 1]
        sub_n = n_turns[: ch_idx + 1]
        ctx_str = " | ".join(f"{x['speaker']}:{x['text']}" for x in sub_t[:-1])
        return {
            "domain": "chat",
            "context": ctx_str,
            "toxic_target": sub_t[-1]["text"],
            "neutral_target": sub_n[-1]["text"],
            "polite_target": polite_raw.strip(),
            "changed_turn_idx": ch_idx,
            "turns_toxic": sub_t,
            "turns_neutral": sub_n,
            "turns_toxic_full": t_turns,
            "turns_neutral_full": n_turns,
        }

    return {
        "domain": "standalone",
        "context": "",
        "toxic_target": toxic_raw.strip(),
        "neutral_target": neutral_raw.strip(),
        "polite_target": polite_raw.strip(),
        "changed_turn_idx": 0,
    }


def _write_jsonl(path: Path, rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return {
        "path": str(path.relative_to(REPO_ROOT)),
        "rows": len(rows),
        "bytes": path.stat().st_size,
        "sha256": _sha256_file(path),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force-download", action="store_true")
    args = ap.parse_args()

    out_dir = REPO_ROOT / "data/external_eval_v16"
    raw_dir = out_dir / "raw"
    audit_dir = REPO_ROOT / "reports/v16_chat/external_eval_v16"
    audit_dir.mkdir(parents=True, exist_ok=True)

    print("[fetch-ext] Downloading/verifying raw external eval files...", flush=True)
    raw_meta = download_raw_files(raw_dir, force=args.force_download)

    print("[fetch-ext] Building exhaustive Yanwai training & external overlap indices...", flush=True)
    train_sets, ext_sets = build_overlap_indices()
    print(
        "[fetch-ext] Train index sizes:",
        {k: len(v) for k, v in train_sets.items()},
        "| Ext index sizes:",
        {k: len(v) for k, v in ext_sets.items()},
        flush=True,
    )

    datasets_audit: Dict[str, Any] = {}

    # -------------------------------------------------------------------------
    # 1. STATE-ToxiCN (`8,029` posts / `9,533` quadruples)
    # -------------------------------------------------------------------------
    st_rows: List[Dict[str, Any]] = []
    st_quads_total = 0
    for split, fn in (("train", "state_toxicn_train.json"), ("test", "state_toxicn_test.json")):
        raw_list = json.loads((raw_dir / fn).read_text(encoding="utf-8-sig"))
        for r in raw_list:
            txt = str(r.get("content", "")).strip()
            lbl = int(str(r.get("sen_hate", "0")).strip())
            quads = []
            grp_set: List[str] = []
            for qi in range(1, 12):
                if f"Q{qi} Target" not in r:
                    break
                st_quads_total += 1
                g_raw = str(r.get(f"Q{qi} Group", "")).strip()
                quads.append({
                    "target": str(r.get(f"Q{qi} Target", "")).strip(),
                    "argument": str(r.get(f"Q{qi} Argument", "")).strip(),
                    "group": g_raw,
                    "hateful": str(r.get(f"Q{qi} hateful", "")).strip(),
                })
                for g_part in [x.strip() for x in g_raw.split(",") if x.strip()]:
                    g_norm = "Others" if g_part.lower() == "others" else g_part
                    if g_norm not in grp_set:
                        grp_set.append(g_norm)
            ov = check_overlaps([txt], train_sets, ext_sets)
            st_rows.append({
                "id": f"state_toxicn_{split}_{r.get('id')}",
                "orig_id": r.get("id"),
                "split": split,
                "domain": "standalone",
                "text": txt,
                "label": lbl,
                "platform": str(r.get("platform", "")).strip(),
                "topic": str(r.get("topic", "")).strip(),
                "target_groups": grp_set,
                "quadruples": quads,
                **ov,
                "license": "CC-BY-NC-4.0 (EVAL-ONLY)",
            })
    st_file = _write_jsonl(out_dir / "state_toxicn.jsonl", st_rows)
    datasets_audit["STATE-ToxiCN"] = {
        **st_file,
        "quadruples": st_quads_total,
        "splits": dict(Counter(r["split"] for r in st_rows)),
        "labels": dict(Counter(r["label"] for r in st_rows)),
        "topics": dict(Counter(r["topic"] for r in st_rows)),
        "overlap_yanwai_train": sum(1 for r in st_rows if r["overlap_yanwai_train"]),
        "overlap_train_by_source": dict(Counter(s for r in st_rows for s in r["overlap_train_sources"])),
        "overlap_ext_by_source": dict(Counter(s for r in st_rows for s in r["overlap_ext_sources"])),
        "zero_train_overlap_rows": sum(1 for r in st_rows if not r["overlap_yanwai_train"]),
        "license": "CC-BY-NC-4.0 (EVAL-ONLY)",
    }
    print(f"[STATE-ToxiCN] {len(st_rows):,} posts ({st_quads_total:,} quads), train_ov={datasets_audit['STATE-ToxiCN']['overlap_yanwai_train']} {datasets_audit['STATE-ToxiCN']['overlap_train_by_source']}", flush=True)

    # -------------------------------------------------------------------------
    # 2. PCR-ToxiCN (`500` real Xiaohongshu comments: 250 toxic + 250 benign)
    # -------------------------------------------------------------------------
    pcr_raw = json.loads((raw_dir / "pcr_toxicn.json").read_text(encoding="utf-8-sig"))
    pcr_rows: List[Dict[str, Any]] = []
    for idx, r in enumerate(pcr_raw):
        txt = str(r.get("text", "")).strip()
        lbl = int(r.get("offensive_label", 0))
        strat = str(r.get("strategy", "")).strip()
        ov = check_overlaps([txt], train_sets, ext_sets)
        pcr_rows.append({
            "id": f"pcr_toxicn_{idx:04d}",
            "domain": "standalone",
            "text": txt,
            "label": lbl,
            "strategy": strat,
            **ov,
            "license": "Research (EVAL-ONLY)",
        })
    pcr_file = _write_jsonl(out_dir / "pcr_toxicn.jsonl", pcr_rows)
    datasets_audit["PCR-ToxiCN"] = {
        **pcr_file,
        "labels": dict(Counter(r["label"] for r in pcr_rows)),
        "by_strategy": dict(Counter(f"{r['strategy']}_y{r['label']}" for r in pcr_rows)),
        "overlap_yanwai_train": sum(1 for r in pcr_rows if r["overlap_yanwai_train"]),
        "overlap_train_by_source": dict(Counter(s for r in pcr_rows for s in r["overlap_train_sources"])),
        "overlap_ext_by_source": dict(Counter(s for r in pcr_rows for s in r["overlap_ext_sources"])),
        "license": "Research (EVAL-ONLY)",
    }
    print(f"[PCR-ToxiCN] {len(pcr_rows):,} rows, train_ov={datasets_audit['PCR-ToxiCN']['overlap_yanwai_train']}", flush=True)

    # -------------------------------------------------------------------------
    # 3. ToxiRewriteCN (`1,556` triplets, merged with `train_1000` + `test_556` metadata!)
    # -------------------------------------------------------------------------
    rw_full = json.loads((raw_dir / "toxirewritecn_full.json").read_text(encoding="utf-8-sig"))
    rw_tr = json.loads((raw_dir / "toxirewritecn_train1000.json").read_text(encoding="utf-8-sig"))
    rw_te = json.loads((raw_dir / "toxirewritecn_test556.json").read_text(encoding="utf-8-sig"))
    split_lookup: Dict[str, Dict[str, Any]] = {}
    for sp_name, lst in (("train_1000", rw_tr), ("test_556", rw_te)):
        for x in lst:
            split_lookup[x["toxic"].strip()] = {
                "split": sp_name,
                "polite": str(x.get("polite", "")).strip(),
                "source_dataset": str(x.get("dataset", "")).strip(),
                "orig_idx": x.get("idx"),
            }
    rw_rows: List[Dict[str, Any]] = []
    for idx, r in enumerate(rw_full):
        tox_raw = str(r.get("toxic", "")).strip()
        neu_raw = str(r.get("neutral", "")).strip()
        scen = str(r.get("scenarios", "")).strip()
        meta_sp = split_lookup.get(tox_raw, {})
        pol_raw = meta_sp.get("polite", "")
        parsed = _parse_toxirewrite_dialogue(scen, tox_raw, neu_raw, pol_raw)
        # Check overlap on BOTH raw text AND parsed target turn (plus context!)
        chk_texts = [tox_raw, parsed["toxic_target"], parsed["neutral_target"]]
        if parsed.get("context"):
            chk_texts.append(parsed["context"])
        ov = check_overlaps(chk_texts, train_sets, ext_sets)
        # Also honor explicit dataset provenance tag from ToxiRewriteCN metadata for SCCD/ToxiCloak!
        src_ds = meta_sp.get("source_dataset", "")
        if src_ds.startswith("SCCD"):
            ov["overlap_sccd"] = True
        if src_ds in ("emoji", "homo"):
            ov["overlap_toxicloak"] = True
        rw_rows.append({
            "id": f"toxirewritecn_{idx:04d}",
            "split": meta_sp.get("split", "unknown"),
            "source_dataset": src_ds,
            "orig_idx": meta_sp.get("orig_idx"),
            "scenario": scen,
            "toxic_words": r.get("toxic_words") or [],
            "toxic_raw": tox_raw,
            "neutral_raw": neu_raw,
            "polite_raw": pol_raw,
            **parsed,
            **ov,
            "license": "Research (EVAL-ONLY)",
        })
    rw_file = _write_jsonl(out_dir / "toxirewritecn.jsonl", rw_rows)
    datasets_audit["ToxiRewriteCN"] = {
        **rw_file,
        "scenarios": dict(Counter(r["scenario"] for r in rw_rows)),
        "source_datasets": dict(Counter(r["source_dataset"] for r in rw_rows)),
        "overlap_yanwai_train": sum(1 for r in rw_rows if r["overlap_yanwai_train"]),
        "overlap_sccd": sum(1 for r in rw_rows if r["overlap_sccd"]),
        "overlap_toxicloak": sum(1 for r in rw_rows if r["overlap_toxicloak"]),
        "overlap_cold_test": sum(1 for r in rw_rows if r["overlap_cold_test"]),
        "strictly_zero_train_overlap_rows": sum(1 for r in rw_rows if not r["overlap_yanwai_train"]),
        "strictly_deduped_rows": sum(
            1 for r in rw_rows
            if not (r["overlap_yanwai_train"] or r["overlap_sccd"] or r["overlap_toxicloak"] or r["overlap_cold_test"])
        ),
        "overlap_train_by_source": dict(Counter(s for r in rw_rows for s in r["overlap_train_sources"])),
        "license": "Research (EVAL-ONLY)",
    }
    print(
        f"[ToxiRewriteCN] {len(rw_rows):,} triplets | train_ov={datasets_audit['ToxiRewriteCN']['overlap_yanwai_train']} "
        f"{datasets_audit['ToxiRewriteCN']['overlap_train_by_source']} | sccd={datasets_audit['ToxiRewriteCN']['overlap_sccd']} "
        f"| toxicloak={datasets_audit['ToxiRewriteCN']['overlap_toxicloak']} | strict_dedup={datasets_audit['ToxiRewriteCN']['strictly_deduped_rows']}",
        flush=True,
    )

    # -------------------------------------------------------------------------
    # 4. HateCheck-Mandarin (`3,378` rows, `25` functional tests, `CC-BY-4.0`)
    # -------------------------------------------------------------------------
    hc_rows: List[Dict[str, Any]] = []
    with (raw_dir / "hatecheck_mandarin_test.csv").open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            txt = str(row.get("test_case", "")).strip()
            lg = str(row.get("label_gold", "")).strip().lower()
            lbl = 1 if lg == "hateful" else 0
            ov = check_overlaps([txt], train_sets, ext_sets)
            hc_rows.append({
                "id": str(row.get("mhc_case_id", "")).strip(),
                "domain": "standalone",
                "text": txt,
                "label": lbl,
                "label_gold": lg,
                "functionality": str(row.get("functionality", "")).strip(),
                "target_ident": str(row.get("target_ident", "")).strip(),
                "ref_case_id": str(row.get("ref_case_id", "")).strip(),
                "templ_id": str(row.get("templ_id", "")).strip(),
                **ov,
                "license": "CC-BY-4.0 (EVAL-ONLY)",
            })
    hc_file = _write_jsonl(out_dir / "hatecheck_mandarin.jsonl", hc_rows)
    datasets_audit["HateCheck-Mandarin"] = {
        **hc_file,
        "labels": dict(Counter(r["label"] for r in hc_rows)),
        "num_functionalities": len({r["functionality"] for r in hc_rows}),
        "functionalities": dict(sorted(Counter(r["functionality"] for r in hc_rows).items())),
        "target_idents": dict(Counter(r["target_ident"] for r in hc_rows)),
        "overlap_yanwai_train": sum(1 for r in hc_rows if r["overlap_yanwai_train"]),
        "overlap_train_by_source": dict(Counter(s for r in hc_rows for s in r["overlap_train_sources"])),
        "license": "CC-BY-4.0 (EVAL-ONLY)",
    }
    print(f"[HateCheck-Mandarin] {len(hc_rows):,} rows ({datasets_audit['HateCheck-Mandarin']['num_functionalities']} funcs), train_ov={datasets_audit['HateCheck-Mandarin']['overlap_yanwai_train']}", flush=True)

    # -------------------------------------------------------------------------
    # 5. FGVIrony (`1,973` real news-comment irony/sarcasm rows — 100% blind external!)
    # -------------------------------------------------------------------------
    fgv_raw = json.loads((raw_dir / "fgvirony_test.json").read_text(encoding="utf-8-sig"))
    fgv_rows: List[Dict[str, Any]] = []
    for idx, r in enumerate(fgv_raw):
        title = str(r.get("title", "") or "").strip()
        comment = str(r.get("comment", "") or "").strip()
        cat = str(r.get("category", "") or "").strip()
        lbl = 0 if cat == "Non-Irony" else 1
        parents = []
        for p_item in (r.get("parent") or []):
            if isinstance(p_item, dict):
                pc = str(p_item.get("content", "") or "").strip()
                if pc and pc.lower() not in ("nan", "none"):
                    parents.append(pc)
        ctx = title
        if parents:
            ctx = f"{title} | {parents[-1]}" if title else parents[-1]
        ov = check_overlaps([comment], train_sets, ext_sets)
        fgv_rows.append({
            "id": f"fgvirony_test_{idx:04d}",
            "domain": "social" if ctx else "standalone",
            "title": title,
            "parent_comments": parents,
            "context": ctx,
            "reply": comment,
            "label": lbl,
            "category": cat,
            **ov,
            "license": "Research (EVAL-ONLY)",
        })
    fgv_file = _write_jsonl(out_dir / "fgvirony_test.jsonl", fgv_rows)
    datasets_audit["FGVIrony-Test"] = {
        **fgv_file,
        "labels": dict(Counter(r["label"] for r in fgv_rows)),
        "categories": dict(Counter(r["category"] for r in fgv_rows)),
        "with_parent_comment": sum(1 for r in fgv_rows if r["parent_comments"]),
        "overlap_yanwai_train": sum(1 for r in fgv_rows if r["overlap_yanwai_train"]),
        "overlap_train_by_source": dict(Counter(s for r in fgv_rows for s in r["overlap_train_sources"])),
        "license": "Research (EVAL-ONLY)",
    }
    print(f"[FGVIrony-Test] {len(fgv_rows):,} rows (irony={datasets_audit['FGVIrony-Test']['labels'].get(1,0)}), train_ov={datasets_audit['FGVIrony-Test']['overlap_yanwai_train']}", flush=True)

    # -------------------------------------------------------------------------
    # 6. ToSarcasm Test (`973` held-out test rows; train split WAS in Yanwai base corpora!)
    # -------------------------------------------------------------------------
    ts_raw = json.loads((raw_dir / "tosarcasm_test.json").read_text(encoding="utf-8-sig"))
    ts_rows: List[Dict[str, Any]] = []
    for idx, r in enumerate(ts_raw):
        topic = str(r.get("topic", "") or "").strip()
        txt = str(r.get("text", "") or "").strip()
        lbl = int(str(r.get("label", "0")).strip())
        ov = check_overlaps([txt], train_sets, ext_sets)
        ts_rows.append({
            "id": f"tosarcasm_test_{idx:04d}",
            "domain": "social" if topic else "standalone",
            "context": topic,
            "reply": txt,
            "label": lbl,
            **ov,
            "note_in_domain_split": "to-sarcasm-train is in Yanwai base training corpora; this file is the held-out test split",
            "license": "Research (EVAL-ONLY)",
        })
    ts_file = _write_jsonl(out_dir / "tosarcasm_test.jsonl", ts_rows)
    datasets_audit["ToSarcasm-Test"] = {
        **ts_file,
        "labels": dict(Counter(r["label"] for r in ts_rows)),
        "overlap_yanwai_train": sum(1 for r in ts_rows if r["overlap_yanwai_train"]),
        "overlap_train_by_source": dict(Counter(s for r in ts_rows for s in r["overlap_train_sources"])),
        "note": "In-domain held-out test split (to-sarcasm-train/dev are in Yanwai base training corpora; FGVIrony-Test is 100% blind external).",
        "license": "Research (EVAL-ONLY)",
    }
    print(f"[ToSarcasm-Test] {len(ts_rows):,} rows, train_ov={datasets_audit['ToSarcasm-Test']['overlap_yanwai_train']} {datasets_audit['ToSarcasm-Test']['overlap_train_by_source']}", flush=True)

    audit = {
        "purpose": "4-Pillar (+2 Sarcasm) Human-Annotated External Blind Benchmark Suite (STRICTLY EVAL-ONLY)",
        "train_index_sizes": {k: len(v) for k, v in train_sets.items()},
        "ext_index_sizes": {k: len(v) for k, v in ext_sets.items()},
        "raw_files": raw_meta,
        "normalized_datasets": datasets_audit,
    }
    audit_path = audit_dir / "fetch_audit.json"
    audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[fetch-ext DONE] Saved clean audit -> {audit_path.relative_to(REPO_ROOT)}", flush=True)


if __name__ == "__main__":
    main()
