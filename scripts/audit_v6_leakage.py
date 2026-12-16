"""Strict zero-leakage and preprocessing audit for Yanwai v6 before training."""

import csv
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import numpy as np
from zhtone.data import ciron, norm, split_data, topic_data
from zhtone.encoder_trial import dataset as ccac_dataset
from zhtone.event_synth import build_event_rows
from zhtone.gemini_model import normalize_text
from zhtone.homophone_aug import MandarinHomophoneAugmenter
from zhtone.phrase_train import comments
from zhtone.revision_train import weibo
from zhtone.yanwai_v6_synth import build_yanwai_v6_rows
from zhtone.yanwai_v7_synth import build_yanwai_v7_rows
from zhtone.yanwai_v8_synth import build_yanwai_v8_event_rows, build_yanwai_v8_rows
from zhtone.yanwai_v9_synth import build_yanwai_v9_event_rows, build_yanwai_v9_rows
from zhtone.yanwai_v10_synth import build_yanwai_v10_event_rows, build_yanwai_v10_rows
from zhtone.yanwai_v11_synth import build_yanwai_v11_event_rows, build_yanwai_v11_rows


def main():
    social_boost = "--social-boost" in sys.argv
    synth_v7 = "--synth-v7" in sys.argv
    synth_v8 = "--synth-v8" in sys.argv
    synth_v9 = "--synth-v9" in sys.argv
    synth_v10 = "--synth-v10" in sys.argv
    synth_v11 = "--synth-v11" in sys.argv
    ev_tr, ev_cal = build_event_rows(include_v6=True)
    if synth_v11:
        v6_rows = build_yanwai_v11_rows(include_social_v6=True)
        ev11_tr, ev11_cal = build_yanwai_v11_event_rows()
        ev_tr = ev_tr + ev11_tr
        ev_cal = ev_cal + ev11_cal
        prefixes = ("v6_", "ev_v6_", "v7_", "v8_", "ev_v8_", "v9_", "v9ev_", "v10_", "v10ev_", "v11_", "v11ev_")
        tag = "yanwai_v11_synth"
    elif synth_v10:
        v6_rows = build_yanwai_v10_rows(include_social_v6=True)
        ev10_tr, ev10_cal = build_yanwai_v10_event_rows()
        ev_tr = ev_tr + ev10_tr
        ev_cal = ev_cal + ev10_cal
        prefixes = ("v6_", "ev_v6_", "v7_", "v8_", "ev_v8_", "v9_", "v9ev_", "v10_", "v10ev_")
        tag = "yanwai_v10_synth"
    elif synth_v9:
        v6_rows = build_yanwai_v9_rows(include_social_v6=True)
        ev9_tr, ev9_cal = build_yanwai_v9_event_rows()
        ev_tr = ev_tr + ev9_tr
        ev_cal = ev_cal + ev9_cal
        prefixes = ("v6_", "ev_v6_", "v7_", "v8_", "ev_v8_", "v9_", "v9ev_")
        tag = "yanwai_v9_synth"
    elif synth_v8:
        v6_rows = build_yanwai_v8_rows(include_social_v6=True)
        ev8_tr, ev8_cal = build_yanwai_v8_event_rows()
        ev_tr = ev_tr + ev8_tr
        ev_cal = ev_cal + ev8_cal
        prefixes = ("v6_", "ev_v6_", "v7_", "v8_", "ev_v8_")
        tag = "yanwai_v8_synth"
    elif synth_v7:
        v6_rows = build_yanwai_v7_rows(include_social_v6=True)
        prefixes = ("v6_", "ev_v6_", "v7_")
        tag = "yanwai_v7_synth"
    else:
        v6_rows = build_yanwai_v6_rows(include_social_v6=social_boost)
        prefixes = ("v6_", "ev_v6_")
        tag = "yanwai_v6_synth"
    all_synth = v6_rows + ev_tr + ev_cal
    v6_only = [r for r in all_synth if r.group.startswith(prefixes)]
    v8_only = [r for r in all_synth if r.group.startswith(("v8_", "ev_v8_", "v9_", "v9ev_", "v10_", "v10ev_", "v11_", "v11ev_"))]
    v9_only = [r for r in all_synth if r.group.startswith(("v9_", "v9ev_", "v10_", "v10ev_", "v11_", "v11ev_"))]
    v10_only = [r for r in all_synth if r.group.startswith(("v10_", "v10ev_"))]
    v11_only = [r for r in all_synth if r.group.startswith(("v11_", "v11ev_"))]
    print(
        f"{tag}={len(v6_rows)} (social_boost={social_boost or synth_v7 or synth_v8 or synth_v9 or synth_v10 or synth_v11}) "
        f"| event train={len(ev_tr)} cal={len(ev_cal)} | audited_new={len(v6_only)} "
        f"(v8..v11={len(v8_only)}, v10_only={len(v10_only)}, v11_only={len(v11_only)})"
    )

    # 1. All 7 natural test splits
    raw = ROOT / "data" / "raw"
    wb = weibo()
    sp = split_data(raw, include_test=True)
    ccac_splits, _ = ccac_dataset()
    nat_test = {
        norm(r.reply)
        for r in wb["test"] + sp["test"] + topic_data(raw / "to-sarcasm-test.json") + ciron(raw / "ciron-test.tsv")
    }
    nat_test |= {norm(rev) for _, _, rev, _ in ccac_splits["test"]}
    nat_test |= {norm(t) for t, _ in comments("1000_for_test.csv")}
    nat_hits = [r.reply for r in all_synth if norm(r.reply) in nat_test]
    print(f"1. Overlap vs ALL 7 natural test splits: {len(nat_hits)} {nat_hits[:3]}")

    # 2. SCCD comments (>= 5 chars to ignore generic 2-4 char fillers like '确实如此' / '支持维权' if any)
    with open(ROOT / "data/external_eval/SCCD/comments.csv", encoding="utf-8-sig") as f:
        sccd_all = {norm(row["comment_content"]) for row in csv.DictReader(f)}
    sccd_5 = {s for s in sccd_all if len(s) >= 5}
    sccd_exact = [r.reply for r in v6_only if norm(r.reply) in sccd_all]
    sccd_long = [r.reply for r in v6_only if norm(r.reply) in sccd_5]
    print(f"2. New v6 overlap vs SCCD (all / >=5 chars): {len(sccd_exact)} / {len(sccd_long)} {sccd_exact[:6]}")

    # 3. ToxiCloakCN strictly gradient-unseen slice (all 5 variants)
    split_map = {norm(r.reply): s for s, rs in sp.items() for r in rs}
    cloak_dir = ROOT / "data/external_eval/ToxiCloakCN/Datasets"
    with open(cloak_dir / "base_data.tsv", encoding="utf-8-sig") as f:
        cb = list(csv.DictReader(f, delimiter="\t"))
    unseen_idx = [i for i, r in enumerate(cb) if split_map.get(norm(r["content"])) != "train"]
    cloak_unseen = set()
    for rel in [
        "base_data.tsv",
        "Only_Keywords/homo_keyword.csv",
        "Full_Perturbation/homo_full.tsv",
        "Only_Keywords/emoji_keyword.csv",
        "Full_Perturbation/emoji_full.tsv",
    ]:
        delim = "\t" if rel.endswith(".tsv") else ","
        with open(cloak_dir / rel, encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f, delimiter=delim))
        for i in unseen_idx:
            t = rows[i].get("content", rows[i].get("text", ""))
            if len(norm(t)) >= 4:
                cloak_unseen.add(norm(t))
    cloak_hits = [r.reply for r in v6_only if norm(r.reply) in cloak_unseen]
    print(f"3. New v6 overlap vs ToxiCloakCN unseen slice: {len(cloak_hits)} {cloak_hits[:3]}")

    # 4. Blind hash check vs optional local blind audit files (pass via YANWAI_BLIND_FILES=a.json:b.json)
    import os
    blind_paths = [Path(p) for p in os.environ.get("YANWAI_BLIND_FILES", "").split(":") if p.strip()]
    for p_user in blind_paths:
        if p_user.exists():
            raw_txt = p_user.read_text(encoding="utf-8", errors="ignore")
            u_texts = {norm(m) for m in re.findall(r"[\"']([^\"']{4,})[\"']", raw_txt)}
            hits = [r.reply for r in v6_only if norm(r.reply) in u_texts]
            print(f"4. New blind overlap vs {p_user.name}: {len(hits)} {hits[:5]}")

    held_out_short = {
        norm(s) for s in [
            "我操你妈", "我操你妈你妈死了", "你妈死了", "操你妈", "草泥马",
            "傻逼", "你个傻逼", "滚蛋", "你去死吧", "你有病吧", "你就是个废物",
            "cnm", "nmsl", "你可真准时啊，太阳都下班了",
            "傻福", "大傻福", "你个傻福", "真是个傻福", "傻福玩意", "傻福东西",
            "傻人有傻福", "脑花", "煞笔", "沙比", "死冯", "杂仲", "天狗", "天🐶",
            "你父巴女马全一夕七了", "不愧是你。",
        ]
    }
    short_hits = [r.reply for r in v8_only if norm(r.reply) in held_out_short]
    print(f"4b. v8..v11 overlap vs held-out website/short/glyph probes: {len(short_hits)} {short_hits}")

    # 5. Demo script, IM stream eval, COLD test & stress-test overlap check
    cold_test = ROOT / "data/cold/COLDataset/test.csv"
    if cold_test.exists():
        with open(cold_test, encoding="utf-8-sig") as f:
            cold_set = {norm(row["TEXT"]) for row in csv.DictReader(f) if len(norm(row["TEXT"])) >= 4}
        cold_hits = [r.reply for r in v9_only if norm(r.reply) in cold_set]
        print(f"5a. v9..v11 overlap vs human-annotated COLD test ({len(cold_set)}): {len(cold_hits)} {cold_hits[:5]}")

    for stress_name in ["v8_stress_test.sh", "v9_stress_test.sh", "v9_run_v8_tests.sh", "v10_stress_test.sh", "v10_full_stress_test.sh"]:
        stress_path = ROOT / stress_name
        if stress_path.exists():
            stxt = stress_path.read_text(encoding="utf-8")
            sqs = {norm(m) for m in re.findall(r"['\"]([^'\"]{4,})['\"]", stxt)}
            shits = [r.reply for r in v9_only if norm(r.reply) in sqs]
            print(f"5b. v9..v11 overlap vs held-out {stress_name}: {len(shits)} {shits[:5]}")

    for script_name in ["demo_im_stream.py", "eval_im_stream.py", "eval_suite_h_events.py", "eval_suite_i_covert.py", "eval_v5_extended.py"]:
        sp_path = ROOT / "scripts" / script_name
        if sp_path.exists():
            txt = sp_path.read_text(encoding="utf-8")
            qs = {norm(m) for m in re.findall(r"\"([^\"]{6,})\"", txt)}
            hits = [r.reply for r in v6_only if norm(r.reply) in qs]
            print(f"5. New overlap vs {script_name}: {len(hits)} {hits[:3]}")

    # 6. CLDR normalize_text verification
    print("\n6. CLDR normalize_text spot checks:")
    for s in ["这个就是一个🐶", "有些幕🔪真的是", "你这个🈵分", "菜得我都笑出声了[狗头]", "追星加👩👊，吐了"]:
        print(f"  {s!r} -> v5={normalize_text(s, cldr_emoji=False)!r} | v6={normalize_text(s, cldr_emoji=True)!r}")

    # 7. Homophone augmenter verification
    aug = MandarinHomophoneAugmenter(ROOT / "data/pinyin.txt", raw)
    rng = np.random.default_rng(42)
    tx_tr = [r for r in sp["train"] if r.source == "toxicn"]
    print(f"\n7. Homophone augmenter vocab size: {len(aug.char_to_plain)} common chars")
    for r in tx_tr[:5]:
        print(f"  orig={r.reply[:40]!r} -> pert={aug.perturb(r.reply, rng)[:40]!r}")


if __name__ == "__main__":
    main()
