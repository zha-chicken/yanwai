"""Paired evaluation of the saved v0.3 reference and frozen stance candidate."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts.fetch import sha, verify_data

from .data import toxicn
from .metrics import binary_metrics
from .model import Predictor
from .pragmatics_evaluate import evaluate as previous_suite
from .revision import clean
from .revision_evaluate import one
from .stance import masked
from .stance_train import BASE, RAW
from .train import write


def read(f):
    return json.loads((Path("tests") / f).read_text())


def probes(m, rows):
    out = []
    for group, prev, text, s, h, em in rows:
        x = one(m, text, prev)
        out.append(
            dict(
                group=group,
                previous=prev,
                reply=text,
                expected_s=s,
                expected_h=h,
                allowed_emotions=em,
                **x,
            )
        )
    return out


def evaluate(m):
    out = previous_suite(m)
    out["quoted_v03"] = probes(m, read("v03-report.json"))
    out["fresh_controls"] = probes(m, read("stance-controls.json"))
    out["postfreeze"] = probes(m, read("stance-postfreeze.json"))
    rows = read("stance-transfer.json")
    tt = probes(
        m,
        [
            (g, "", r, None, int(i == 0), [])
            for g, *rs in rows
            for i, r in enumerate(rs)
        ],
    )
    clean_pairs = sum(
        tt[i]["h"] > max(tt[i + 1]["h"], tt[i + 2]["h"]) for i in range(0, len(tt), 3)
    )
    th = {"default": m.thresholds(None, "standalone")["hostility"]}
    out["stance_transfer"] = {
        "rows": tt,
        "ranked_above_both": clean_pairs,
        "metrics": binary_metrics(
            np.array([x["expected_h"] for x in tt]), np.array([x["h"] for x in tt]), th
        ),
    }
    ts = [r for r in toxicn(RAW / "tox-test.json") if masked(clean(r.reply)[0])]
    _, _, hs = m.probabilities([r.reply for r in ts], [""] * len(ts), "standalone")
    out["natural_role_mentions"] = binary_metrics(
        np.array([r.hostility for r in ts]), hs, th
    )
    out["work_request_emoji"] = {
        p: {
            mkr: one(m, "好的，知道了" + mkr, p)
            for mkr in ("", "🙂", "[微笑]", "[狗头]", "😊")
        }
        for p in ("麻烦今晚加班把这十份报告改完。", "资料已经归好类，明天随时来看。")
    }
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--output", default="reports/stance-v04.json")
    a = p.parse_args()
    torch.set_num_threads(4)
    verify_data(RAW)
    results = {}
    for key, folder in [("v0.3", BASE), ("v0.4", a.model)]:
        print("Scoring", key, flush=True)
        result = evaluate(Predictor(folder))
        result["metadata_sha256"] = sha(folder / "metadata.json")
        result["weights_sha256"] = sha(
            folder / ("stance.npz" if key == "v0.4" else "pragmatics.npz")
        )
        results[key] = result
        print(key, result["benchmarks"]["ToSarcasm"]["default"], flush=True)
    write(a.output, results)
