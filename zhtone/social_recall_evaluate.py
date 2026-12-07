"""Evaluate a locked operating point. No threshold search, training or file edits to models."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import beta

from scripts.fetch import DATA, sha

from .data import norm, topic_data
from .metrics import binary_metrics, summary
from .model import Predictor
from .train import write

BASE = Path("artifacts/v0.2")
RAW = Path("data/raw")


def load(split):
    name = "to-sarcasm-" + split + ".json"
    if sha(RAW / name) != DATA[name][1]:
        raise ValueError(f"Unexpected {name}")
    return topic_data(RAW / name)


def bounds(k, n):
    if not n:
        return None
    return [
        float(beta.ppf(0.025, k, n - k + 1)) if k else 0.0,
        float(beta.ppf(0.975, k + 1, n - k)) if k < n else 1.0,
    ]


def clustered(y, flags, groups):
    _, ix = np.unique(groups, return_inverse=True)
    mat = np.column_stack(
        [np.bincount(ix, weights=w) for w in ((1 - y) * flags, 1 - y, y * flags, y)]
    )
    rng = np.random.default_rng(71541)
    draws = mat[rng.integers(0, len(mat), (3000, len(mat)))].sum(1)
    return {
        "fpr": np.quantile(draws[:, 0] / draws[:, 1], [0.025, 0.975]).tolist(),
        "recall": np.quantile(draws[:, 2] / draws[:, 3], [0.025, 0.975]).tolist(),
    }


def evaluate(new, released=None):
    tr, va, rs = [load(split) for split in ("train", "dev", "test")]
    known = {norm(r.previous) for r in tr}
    seen = {(norm(r.previous), norm(r.reply)) for r in tr + va}
    groups = np.array([norm(r.previous) for r in rs])
    new_topic = np.array([g not in known for g in groups])
    clean = np.array([(norm(r.previous), norm(r.reply)) not in seen for r in rs])
    y = np.array([r.sarcasm for r in rs])
    out = {
        "test_n": len(rs),
        "test_topics": len(set(groups)),
        "test_new_train_topics": len(set(groups[new_topic])),
        "test_overlap_train_or_dev_pairs": int((~clean).sum()),
        "models": {},
    }
    p0 = None
    models = [("v0.2", BASE), ("candidate", new)]
    if released is not None:
        models.append(("released", released))
    for name, folder in models:
        m = Predictor(folder)
        e, p, h = m.probabilities(
            [r.reply for r in rs], [r.previous for r in rs], "social"
        )
        if not all(np.isfinite(a).all() for a in (e, p, h)):
            raise ValueError("Nonfinite output")
        ts = {
            k: m.thresholds(None if k == "default" else k, "social")["sarcasm"]
            for k in ("default", "balanced", "sensitive", "cautious")
        }
        b = binary_metrics(y, p, ts)
        t = ts["default"]
        st = b["default"]
        b["binomial95"] = {
            "fpr": bounds(st["fp"], st["fp"] + st["tn"]),
            "recall": bounds(st["tp"], st["tp"] + st["fn"]),
        }
        b["topic_bootstrap95"] = clustered(y, p >= t, groups)
        b["unseen_train_topics"] = summary(y[new_topic], p[new_topic], t)
        b["unique_to_test"] = summary(y[clean], p[clean], t)
        b["sha256_metadata"] = sha(folder / "metadata.json")
        if p0 is None:
            p0 = (e, p, h)
        else:
            b["max_sarcasm_score_change"] = float(np.abs(p - p0[1]).max())
            b["max_emotion_change"] = float(np.abs(e - p0[0]).max())
            b["max_hostility_change"] = float(np.abs(h - p0[2]).max())
        out["models"][name] = b
        probe = json.loads(Path("tests/report-probes.json").read_text())
        for k in ("cold_pairs", "context_controls"):
            b[k] = [m.predict(r, previous=c)["flags"]["sarcasm"] for c, r in probe[k]]
    ref = out["models"]["v0.2"]["balanced"]
    selected = out["models"]["candidate"]["default"]
    # Use the known balanced operating point if the experiment adds no recall under the limit.
    out["candidate_passes"] = bool(
        selected["recall"] > ref["recall"] and selected["false_positive_rate"] < 0.10
    )
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--released", type=Path)
    parser.add_argument("--output", default="reports/social-recall.json")
    args = parser.parse_args()
    torch.set_num_threads(4)
    result = evaluate(args.model, args.released)
    write(args.output, result)
    for k, b in result["models"].items():
        print(
            k,
            b["default"],
            "fpr CI",
            b["binomial95"]["fpr"],
            "unseen",
            b["unseen_train_topics"],
        )
    print("Candidate passes:", result["candidate_passes"])
