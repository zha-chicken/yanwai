"""Locked standalone model evaluation. Research scores and authored wording checks are reported separately."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts.fetch import sha, verify_data
from scripts.fetch_ciron import verified

from .data import ciron, cmma, topic_data, toxicn
from .examples import augmentation
from .metrics import binary_metrics
from .model import Predictor
from .phrase_examples import examples
from .phrase_train import V2, V3, comments, key, pools
from .train import write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=V2)
    parser.add_argument("--model", type=Path, default=V3)
    parser.add_argument("--output", default="reports/standalone-v3.json")
    args = parser.parse_args()
    torch.set_num_threads(4)
    old, new = Predictor(args.base), Predictor(args.model)
    if sha(args.model / "standalone.npz") != new.meta["standalone_sha256"]:
        raise ValueError("Unexpected standalone readout")
    root = Path("data/raw")
    verify_data(root)
    report = {
        "hash": new.meta["standalone_sha256"],
        "parameters": new.meta["parameters"],
    }
    parts = pools()
    # Include all material that could have influenced the frozen encoder/readouts or their calibration.
    known = {key(t) for items in parts.values() for t, _ in items} | {
        key(t) for t, _, _ in examples()
    }
    known.update(key(r.reply) for r in augmentation())
    for split in ("train", "dev"):
        for rows in (
            cmma(root / (split + ".csv")),
            topic_data(root / ("to-sarcasm-" + split + ".json")),
            ciron(verified(root, split)),
        ):
            known.update(key(r.reply) for r in rows)
    known.update(key(r.reply) for r in toxicn(root / "tox-train.json"))

    def metrics(items, k):
        texts = [t for t, _ in items]
        y = np.array([v for _, v in items])
        out = {}
        for name, m, d in (("v2", old, "social"), ("v3", new, "standalone")):
            _, s, h = m.probabilities(texts, [""] * len(items), d)
            p = s if k == "sarcasm" else h
            th = {
                kk: m.thresholds(pp, d)[k]
                for kk, pp in (
                    ("default", None),
                    ("balanced", "balanced"),
                    ("sensitive", "sensitive"),
                )
            }
            out[name] = binary_metrics(y, p, th)
        return out

    for name, items, target in (
        ("comment1000", comments("1000_for_test.csv"), "sarcasm"),
        (
            "toxicn",
            [(r.reply, r.hostility) for r in toxicn(root / "tox-test.json")],
            "hostility",
        ),
    ):
        report[name] = metrics(items, target)
        seen = set(known)
        held = []
        for t, y in items:
            if key(t) not in seen:
                held.append((t, y))
                seen.add(key(t))
        report[name + "_unique_unseen"] = metrics(held, target)
        if name == "comment1000":
            short = [(t, y) for t, y in held if len(key(t)) <= 16]
            if len({y for _, y in short}) == 2:
                report["short_comments_unique_unseen"] = metrics(short, target)
        print(name, [(k, v["default"]) for k, v in report[name].items()], flush=True)
    rows = topic_data(root / "to-sarcasm-test.json")
    text, prev = [r.reply for r in rows], [r.previous for r in rows]
    a, b = old.probabilities(text, prev), new.probabilities(text, prev)
    diff = [float(np.abs(x - y).max()) for x, y in zip(a, b)]
    if any(diff):
        raise AssertionError("Unexpected contextual score change")
    report["social_with_topic"] = {
        "maximum_absolute_change": diff,
        "default_sarcasm": binary_metrics(
            np.array([r.sarcasm for r in rows]),
            b[1],
            {"at_default": new.thresholds(None, "social")["sarcasm"]},
        )["at_default"],
    }
    report["authored_checks"] = []
    cases = json.loads(Path("tests/standalone-cases.json").read_text())
    for kind, t, s, h in cases:
        if key(t) in {key(z) for z, _, _ in examples()}:
            raise ValueError("Overlapping authored check")
        d = {
            "kind": kind,
            "text": t,
            "expected_sarcasm": s,
            "expected_hostility": h,
            "seen_in_development": key(t) in known,
        }
        for name, m in (("v2", old), ("v3", new)):
            a = m.predict(t)
            d[name] = {
                k: a[k]
                for k in (
                    "sarcasm_probability",
                    "implied_hostility_probability",
                    "flags",
                )
            }
            if "sarcasm_decision" in a:
                d[name]["sarcasm_decision"] = a["sarcasm_decision"]
            if "wording_reading" in a:
                d[name]["wording_reading"] = a["wording_reading"]
        report["authored_checks"].append(d)
    write(args.output, report)


if __name__ == "__main__":
    main()
