"""Commercial-clean training corpus audit for Yanwai v12 R&D.

Strictly inspects ONLY training/dev splits of commercial-clean corpora:
  - Apache-2.0 Tsinghua COLD (`train.csv`, `dev.csv` ONLY — NEVER touches `test.csv`!)
  - MIT SWSR (`SexComment.csv`, `SexWeibo.csv`)
  - NLPCC 2013-2014 Weibo Emotion (`train`, `dev`)
  - CCAC 2024 Sarcasm (`train`, `select`, `cal`)
  - ToSarcasm (`train`, `dev`)
  - CIRON (`train`, `dev`)
  - Public-Domain BabelStone `IDS.TXT` & MIT `pinyin.txt` coverage across BERT vocab Hanzi

ZERO CC BY-NC corpora (`ToxiCN`, `CMMA`, `Comment1000`) are read.
ZERO held-out benchmarks (`COLD test`, `SCCD`, `ToxiCloakCN`, natural test splits) are inspected.
"""

from __future__ import annotations

import csv
import json
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

from transformers import BertTokenizerFast
from zhtone.data import LABELS, ciron, norm, topic_data
from zhtone.encoder_trial import dataset as ccac_dataset
from zhtone.glyph import _is_hanzi, load_ids_map
from zhtone.revision_train import weibo

# Broad anti-bias / counterspeech / meta-discussion patterns (for auditing COLD train/dev noise)
META_V11_RE = re.compile(
    r"歧视|地域黑|偏见|刻板印象|平等|尊重|地图炮|一棒子打死|一杆子打死|一棍子打死|贴标签|"
    r"以偏概全|一概而论|太夸张|无法理解|不合适|任何地域|都有好坏|都有好人|哪儿都有|哪里都有|"
    r"凭什么|别骂|别黑|别喷|洗白|抹黑|双标|拐卖|电影|纪录片|新闻|报道|法律|律师|"
    r"反感|反对|抵制|拒绝|不要|不应该|不该|谴责|批评|呼吁|同胞|平等对待|包容|科普|历史|社会学|心理学"
)

QUOTE_REFUTE_RE = re.compile(
    r"为什么.*(歧视|黑|骂|喷|看不起|讨厌)|怎么总有人|有些人总|不是所有|不能代表|不代表全部|"
    r"其实.*(挺好|很好|不错|热心|友善|正常|优秀)|我认识的.*(都|挺|很)|我去过.*(挺|很)|"
    r"身边.*(都很|挺好)|个别(人|案例|现象)|少数(人|群体)|没有必要|没必要|何必呢|"
    r"互相理解|互相尊重|平权|女权主义|反种族|反歧视|刻板|污名化|受害者有罪|造谣|带节奏|挑拨"
)

OVERT_SLUR_RE = re.compile(
    r"傻逼|傻屄|煞笔|沙壁|草泥马|操你妈|你妈死|滚蛋|滚开|去死|废物|垃圾|蠢货|智障|弱智|脑残|"
    r"畜生|杂种|贱货|贱人|母狗|黑鬼|尼哥|洋垃圾|死全家|有病吧|神经病|不要脸|恶心死|滚回|"
    r"下等人|劣等|低等|泥腿子|乡巴佬|死妈|司马|cnm|nmsl|sb|tmd"
)


def audit_cold_train_dev(cold_dir: Path):
    print("=" * 90)
    print("1. APACHE-2.0 COLD (train.csv & dev.csv ONLY — test.csv strictly untouched)")
    print("=" * 90)
    for split_name in ("train.csv", "dev.csv"):
        path = cold_dir / split_name
        with open(path, encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        by_topic = Counter()
        by_topic_lbl = Counter()
        meta_pos = meta_neg = 0
        qr_pos = qr_neg = 0
        qr_only_pos = 0
        slur_neg = slur_pos = 0
        lens_pos, lens_neg = [], []
        dup_norm = Counter()

        for r in rows:
            txt = str(r.get("TEXT", "")).strip()
            lbl = str(r.get("label", "0")).strip()
            topic = str(r.get("topic", "unk")).strip()
            by_topic[topic] += 1
            by_topic_lbl[(topic, lbl)] += 1
            dup_norm[norm(txt)] += 1
            has_m = bool(META_V11_RE.search(txt))
            has_q = bool(QUOTE_REFUTE_RE.search(txt))
            has_s = bool(OVERT_SLUR_RE.search(txt.lower()))
            if lbl == "1":
                lens_pos.append(len(txt))
                if has_m:
                    meta_pos += 1
                if has_q:
                    qr_pos += 1
                if has_q and not has_m:
                    qr_only_pos += 1
                if has_s:
                    slur_pos += 1
            else:
                lens_neg.append(len(txt))
                if has_m:
                    meta_neg += 1
                if has_q:
                    qr_neg += 1
                if has_s:
                    slur_neg += 1

        n_pos = len(lens_pos)
        n_neg = len(lens_neg)
        n_dups = sum(v - 1 for v in dup_norm.values() if v > 1)
        print(
            f"[{split_name}] N={len(rows)} | pos={n_pos} ({100*n_pos/len(rows):.1f}%) "
            f"neg={n_neg} ({100*n_neg/len(rows):.1f}%) | internal_dups={n_dups}"
        )
        topic_str = ", ".join(
            f"{t}: {by_topic[t]} (pos={by_topic_lbl[(t,'1')]}/{100*by_topic_lbl[(t,'1')]/max(1,by_topic[t]):.1f}%)"
            for t in sorted(by_topic)
        )
        print(f"  Topics: {topic_str}")
        print(
            f"  Noise indicators: label=1 w/ META_V11={meta_pos} ({100*meta_pos/max(1,n_pos):.1f}%), "
            f"w/ QUOTE_REFUTE={qr_pos} (missed by META_V11={qr_only_pos}), "
            f"w/ OVERT_SLUR={slur_pos} ({100*slur_pos/max(1,n_pos):.1f}%)"
        )
        print(
            f"  Benign indicators: label=0 w/ META_V11={meta_neg} ({100*meta_neg/max(1,n_neg):.1f}%), "
            f"w/ QUOTE_REFUTE={qr_neg}, w/ OVERT_SLUR={slur_neg} ({100*slur_neg/max(1,n_neg):.1f}%)"
        )
        print(
            f"  Avg char len: pos={sum(lens_pos)/max(1,n_pos):.1f}, neg={sum(lens_neg)/max(1,n_neg):.1f}"
        )


def audit_swsr(swsr_dir: Path):
    print("\n" + "=" * 90)
    print("2. MIT SWSR (SexComment.csv + SexWeibo.csv)")
    print("=" * 90)
    wb_map = {}
    with open(swsr_dir / "SexWeibo.csv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            wb_map[str(r.get("weibo_id", "")).strip()] = str(r.get("weibo_text", "")).strip()
    with open(swsr_dir / "SexComment.csv", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    n_pos = sum(1 for r in rows if str(r.get("label", "0")).strip() == "1")
    n_neg = len(rows) - n_pos
    cats = Counter(str(r.get("category", "")).strip() for r in rows if str(r.get("label", "0")).strip() == "1")
    targets = Counter(str(r.get("target", "")).strip() for r in rows if str(r.get("label", "0")).strip() == "1")
    has_parent = sum(1 for r in rows if str(r.get("weibo_id", "")).strip() in wb_map)
    non_sexist_slur = sum(
        1 for r in rows
        if str(r.get("label", "0")).strip() == "0"
        and OVERT_SLUR_RE.search(str(r.get("comment_text", "")).lower())
    )
    print(
        f"N={len(rows)} (unique weibos={len(wb_map)}, matched_parent={has_parent}) | "
        f"sexist(1)={n_pos} ({100*n_pos/len(rows):.1f}%) non-sexist(0)={n_neg} ({100*n_neg/len(rows):.1f}%)"
    )
    print(f"  Positive categories: {dict(cats)} | targets: {dict(targets)}")
    print(
        f"  CRITICAL NOISE CHECK: SWSR label=0 (non-sexist) containing OVERT_SLUR = {non_sexist_slur} "
        f"({100*non_sexist_slur/max(1,n_neg):.2f}% of label=0)!"
    )


def audit_pragmatics_corpora(raw_dir: Path):
    print("\n" + "=" * 90)
    print("3. PRAGMATICS & EMOTION CORPORA (NLPCC, CCAC, ToSarcasm, CIRON — train/dev ONLY)")
    print("=" * 90)
    wb = weibo()
    for split in ("train", "dev"):
        rs = wb[split]
        emos = Counter(LABELS[r.emotion] for r in rs)
        print(f"  NLPCC {split:5s}: N={len(rs):5d} | {dict(emos)}")

    ccac_splits, _ = ccac_dataset()
    for split in ("train", "select", "cal"):
        rs = ccac_splits[split]
        pos = sum(1 for _, _, _, y in rs if y == 1)
        print(f"  CCAC  {split:6s}: N={len(rs):5d} | pos={pos} ({100*pos/max(1,len(rs)):.1f}%)")

    for split in ("train", "dev"):
        rs = topic_data(raw_dir / f"to-sarcasm-{split}.json")
        pos = sum(1 for r in rs if r.sarcasm == 1)
        print(f"  ToSarc {split:5s}: N={len(rs):5d} | pos={pos} ({100*pos/max(1,len(rs)):.1f}%)")

    for split in ("train", "dev"):
        rs = ciron(raw_dir / f"ciron-{split}.tsv")
        pos = sum(1 for r in rs if r.sarcasm == 1)
        print(f"  CIRON {split:5s}: N={len(rs):5d} | pos={pos} ({100*pos/max(1,len(rs)):.1f}%)")


def audit_ids_vocab_coverage():
    print("\n" + "=" * 90)
    print("4. BABELSTONE IDS.TXT & BERT VOCAB HANZI COVERAGE")
    print("=" * 90)
    tok = BertTokenizerFast.from_pretrained("data/macbert-base")
    ids_map = load_ids_map(Path("data/ids.txt"))
    vocab_hanzi = sorted(ch for ch in tok.get_vocab() if _is_hanzi(ch))
    in_ids = [ch for ch in vocab_hanzi if ch in ids_map]
    atomic = [ch for ch in in_ids if ids_map[ch][0] == 1]
    compound = [ch for ch in in_ids if ids_map[ch][0] > 1]
    print(
        f"  Vocab Hanzi={len(vocab_hanzi)} | in IDS.TXT={len(in_ids)} ({100*len(in_ids)/len(vocab_hanzi):.2f}%) | "
        f"atomic={len(atomic)}, compound={len(compound)}"
    )
    # Check v11 glyph_aug coverage vs full 7,321 vocab Hanzi
    from zhtone.glyph_aug import ChineseGlyphAugmenter
    g_v11 = ChineseGlyphAugmenter(Path("data/ids.txt"), Path("data"), pinyin_file=Path("data/pinyin.txt"))
    print(
        f"  v11 ChineseGlyphAugmenter: common={len(g_v11.common)}, "
        f"neighbors={len(g_v11.neighbors)}, diff_py_neighbors={len(g_v11.diff_py_neighbors)}, "
        f"split_map={len(g_v11.split_map)}"
    )
    # Check key characters & their v11 neighbors vs missing neighbors
    sample_chars = ["逼", "残", "妈", "爸", "死", "滚", "蠢", "贱", "弱", "智", "废", "货", "杂", "种", "狗", "猪", "傻", "脑", "骂", "滚"]
    for ch in sample_chars[:12]:
        v11_nb = g_v11.neighbors.get(ch, [])
        v11_dp = g_v11.diff_py_neighbors.get(ch, [])
        sp = g_v11.split_map.get(ch, "-")
        print(f"    '{ch}' (IDS={ids_map.get(ch)}): v11_nb({len(v11_nb)})={v11_nb[:8]} | diff_py({len(v11_dp)})={v11_dp[:6]} | split={sp}")


def main():
    audit_cold_train_dev(ROOT / "data/cold/COLDataset")
    audit_swsr(ROOT / "data/swsr")
    audit_pragmatics_corpora(ROOT / "data/raw")
    audit_ids_vocab_coverage()


if __name__ == "__main__":
    main()
