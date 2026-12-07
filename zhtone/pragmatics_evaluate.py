"""Paired inference on quoted probes, additional contrasts and human-labeled benchmarks."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch

from scripts.fetch import sha, verify_data

from .data import cmma
from .model import Predictor
from .pragmatics_train import BASE, RAW
from .revision_evaluate import bench, diagnostics, one
from .social_recall_evaluate import bounds
from .train import write


def evaluate(model):
    result = {}
    for key, f in [
        ("report", "v021-report.json"),
        ("transfer", "pragmatics-transfer.json"),
        ("final_check", "pragmatics-final-check.json"),
    ]:
        rows = json.loads((Path("tests") / f).read_text())
        details = []
        groups = defaultdict(lambda: defaultdict(int))
        for section, p, r, s, h, emos in rows:
            o = one(model, r, p)
            groups[section]["n"] += 1
            groups[section]["sarcasm_flags"] += int(o["sf"])
            groups[section]["hostility_flags"] += int(o["hf"])
            groups[section]["anger"] += int(o["top"] == "anger")
            groups[section]["joy"] += int(o["top"] == "joy")
            for k, y, pred in [("s", s, o["sf"]), ("h", h, o["hf"])]:
                if y is not None:
                    groups[section][k + "_n"] += 1
                    groups[section][k + "_correct"] += int(y == pred)
            if emos:
                groups[section]["emotion_n"] += 1
                groups[section]["emotion_correct"] += int(o["top"] in emos)
            details.append(
                {
                    "group": section,
                    "previous": p,
                    "reply": r,
                    "expected_s": s,
                    "expected_h": h,
                    "allowed_emotions": emos,
                    "top": o["top"],
                    "s": o["s"],
                    "h": o["h"],
                    "sf": o["sf"],
                    "hf": o["hf"],
                }
            )
        result[key] = {"groups": groups, "rows": details}
    result["emoji"] = {
        t: {m: one(model, t + m) for m in ("", "🙂", "[微笑]", "[狗头]", "😊")}
        for t in ("你可真厉害，什么都懂", "谢谢你，真的太开心了", "今天天气真好")
    }
    # IDs selected by reading a keyword retrieval from the official TV test, before
    # scoring this slice. Labels for support are our qualitative reading, not CMMA labels.
    support_ids = {
        "C_2418_U_6",
        "C_2616_U_5",
        "C_2692_U_2",
        "C_2529_U_7",
        "C_2555_U_4",
        "C_2554_U_6",
    }
    rs = [r for r in cmma(RAW / "test.csv") if r.uid in support_ids]
    assert len(rs) == len(support_ids)
    result["natural_support"] = [
        dict(id=r.uid, official_sarcasm=r.sarcasm, **one(model, r.reply, r.previous))
        for r in rs
    ]
    result["old_probes"] = diagnostics(model)
    result["benchmarks"] = bench(model)
    for v in result["benchmarks"].values():
        if "default" in v:
            b = v["default"]
            b["false_positive_binomial95"] = bounds(b["fp"], b["fp"] + b["tn"])
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--output", default="reports/pragmatics-v03.json")
    opts = ap.parse_args()
    torch.set_num_threads(4)
    verify_data(RAW)
    out = {}
    for label, p in [("v0.2.1", BASE), ("v0.3", opts.model)]:
        print("Scoring", label, flush=True)
        m = Predictor(p)
        out[label] = evaluate(m)
        out[label]["metadata_sha256"] = sha(p / "metadata.json")
        print(
            label,
            [
                (
                    k,
                    out[label]["benchmarks"][k]["default"]["fp"],
                    out[label]["benchmarks"][k]["default"]["tp"],
                )
                for k in ("ToSarcasm", "Comment1000", "ToxiCN")
            ],
            flush=True,
        )
    write(opts.output, out)
