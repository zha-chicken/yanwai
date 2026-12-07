"""Select the cautious social sarcasm cutoff on development topics only."""

from pathlib import Path

import numpy as np

from .data import topic_data
from .domain_train import cap, part
from .metrics import summary
from .model import Predictor
from .train import write


def calibrate(folder, raw):
    folder = Path(folder)
    if (folder / "release.json").exists():
        raise ValueError("Cannot recalibrate a saved release")
    m = Predictor(folder)
    if not m.modern:
        raise ValueError("Requires format 4")
    rs = [r for r in topic_data(Path(raw) / "to-sarcasm-dev.json") if part(r) == "op"]
    _, p, _ = m.probabilities([r.reply for r in rs], [r.previous for r in rs], "social")
    y = np.array([r.sarcasm for r in rs])
    # One false alarm per 100 negatives is the development budget, not a test guarantee.
    # Round up to avoid basing flags on differences between inference backends.
    cutoff = max(
        m.thresholds("balanced", "social")["sarcasm"],
        np.ceil(cap(p, y, 0.01) * 1000) / 1000,
    )
    policy = m.meta["revision"]["binary_calibration"]["social"]
    policy["thresholds"]["cautious"] = float(cutoff)
    policy["cautious_development"] = dict(fpr_budget=0.01, **summary(y, p, cutoff))
    m.meta["sarcasm_domains"]["social"]["thresholds"]["cautious"] = float(cutoff)
    m.meta["default_profiles"]["social"] = "cautious"
    write(folder / "metadata.json", m.meta)
    return policy["cautious_development"]
