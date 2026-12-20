"""Inspect label noise patterns in commercial-clean training corpora ONLY:
  1. COLD train.csv (`label=1` mislabeled anti-bias/quote-refute/news, `label=0` mislabeled slurs)
  2. MIT SWSR SexComment.csv (`label=0` non-sexist general cyberbullying/profanity!)
NEVER reads COLD test.csv or any held-out benchmark.
"""

import csv
import os
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

from scripts.v12_data.audit_corpora_v12 import META_V11_RE, OVERT_SLUR_RE, QUOTE_REFUTE_RE


def inspect_swsr_noise():
    print("=" * 90)
    print("SWSR label=0 (non-sexist) rows containing general profanity / overt insults:")
    print("=" * 90)
    with open(ROOT / "data/swsr/SexComment.csv", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    neg_slurs = [
        r for r in rows
        if str(r.get("label", "0")).strip() == "0"
        and OVERT_SLUR_RE.search(str(r.get("comment_text", "")).lower())
    ]
    print(f"Total SWSR label=0 with overt slur regex: {len(neg_slurs)} / {sum(1 for r in rows if str(r.get('label'))=='0')}")
    rng = random.Random(42)
    for r in rng.sample(neg_slurs, min(20, len(neg_slurs))):
        txt = str(r.get("comment_text", "")).replace("\n", " ")[:110]
        print(f"  [wid={r.get('weibo_id')}] {txt}")

    # Also check milder cyberbullying / insult terms in SWSR label=0
    mild_cb = re.compile(r"有病|智商|脑子|滚|恶心|吐了|丑|胖|穷|蠢|笨|傻|垃圾|废物|闭嘴|喷子|杠精|傻子|神经|疯子|变态|无耻|不要脸|丢人|笑死|沙雕|叼|草|妈的|卧槽|我操|他妈|去死|死吧")
    neg_mild = [
        r for r in rows
        if str(r.get("label", "0")).strip() == "0"
        and mild_cb.search(str(r.get("comment_text", "")))
    ]
    print(f"\nTotal SWSR label=0 with broader insult/profanity terms: {len(neg_mild)} / {sum(1 for r in rows if str(r.get('label'))=='0')} ({100*len(neg_mild)/5876:.1f}%)")
    for r in rng.sample(neg_mild, min(20, len(neg_mild))):
        txt = str(r.get("comment_text", "")).replace("\n", " ")[:110]
        print(f"  [wid={r.get('weibo_id')}] {txt}")


def inspect_cold_train_noise():
    print("\n" + "=" * 90)
    print("COLD train.csv label=1 rows with QUOTE_REFUTE (missed by v11 META_V11_RE):")
    print("=" * 90)
    with open(ROOT / "data/cold/COLDataset/train.csv", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    qr_missed = [
        r for r in rows
        if str(r.get("label", "0")).strip() == "1"
        and QUOTE_REFUTE_RE.search(str(r.get("TEXT", "")))
        and not META_V11_RE.search(str(r.get("TEXT", "")))
    ]
    print(f"Total COLD train label=1 matching QUOTE_REFUTE but NOT META_V11_RE: {len(qr_missed)}")
    rng = random.Random(42)
    for r in rng.sample(qr_missed, min(20, len(qr_missed))):
        txt = str(r.get("TEXT", "")).replace("\n", " ")[:110]
        print(f"  [{r.get('topic'):6s}] {txt}")

    print("\nCOLD train.csv label=0 rows containing OVERT_SLUR:")
    neg_slurs = [
        r for r in rows
        if str(r.get("label", "0")).strip() == "0"
        and OVERT_SLUR_RE.search(str(r.get("TEXT", "")).lower())
    ]
    print(f"Total COLD train label=0 with overt slur regex: {len(neg_slurs)}")
    for r in rng.sample(neg_slurs, min(15, len(neg_slurs))):
        txt = str(r.get("TEXT", "")).replace("\n", " ")[:110]
        print(f"  [{r.get('topic'):6s}] {txt}")


if __name__ == "__main__":
    inspect_swsr_noise()
    inspect_cold_train_noise()
