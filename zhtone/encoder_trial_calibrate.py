"""Lock the secondary nominal policy and checkpoint digests before unseen-topic scoring."""

import argparse
from pathlib import Path

import numpy as np
import torch

from scripts.fetch import sha

from .encoder_trial import (
    BASE,
    MODES,
    OUT,
    SEEDS,
    TARGETS,
    dataset,
    fields,
    infer,
    pairs,
)
from .encoder_trial_evaluate import load_trial, read
from .metrics import summary
from .model import Predictor
from .train import write


def nominal(scores, labels, q):
    neg = np.sort(scores[labels == 0])[::-1]
    # Under the strict inequality the maximum FP count is ceil(q*N)-1.
    k = max(0, int(np.ceil(q * len(neg))) - 1)
    return float(np.nextafter(neg[k], np.inf))


def run(out):
    if (out / "policies.json").exists():
        raise FileExistsError(out / "policies.json")
    if not read(out / "locked.json")["complete"]:
        raise ValueError("Incomplete training")
    data, _ = dataset()
    rs = data["cal"]
    ref = Predictor(BASE)
    t, p, y, _ = fields(rs)
    x = pairs(ref, rs)
    all_scores = {"v0.3": ref.probabilities(t, p, "social")[1]}
    hashes = {"v0.3": sha(BASE / "SHA256SUMS")}
    for seed in SEEDS:
        for mode in MODES:
            name = f"{mode}-{seed}"
            _, net, info = load_trial(out / name)
            all_scores[name] = infer(net, x, "cpu")
            hashes[name] = info["sha256"]
    result = {}
    for name, s in all_scores.items():
        thresholds = {k: nominal(s, y, q) for k, q in TARGETS.items()}
        result[name] = {
            "checkpoint_sha256": hashes[name],
            "thresholds": thresholds,
            "calibration": {k: summary(y, s, t) for k, t in thresholds.items()},
        }
    write(out / "policies.json", result)
    print("Locked secondary thresholds using calibration topics only.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, default=OUT)
    a = p.parse_args()
    torch.set_num_threads(4)
    run(a.run)
