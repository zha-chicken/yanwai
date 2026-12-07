"""Train two standalone binary readouts. No neural weights or v2 cutoffs are changed."""

import argparse
import csv
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit

from scripts.fetch import sha, verify_data
from scripts.fetch_comments import REV, verified

from .data import Row, digest, norm, split_data
from .domain_train import cap, decision, extract, fit, platt
from .model import Predictor
from .phrase_examples import examples
from .phrases import LABELS, features
from .train import write

V2 = Path("artifacts/zh-tone-v2")
V3 = Path("artifacts/zh-tone-v3")


def key(text):
    t = norm(text)
    return "".join(ch for ch in t if ch.isalnum()) or t


def comments(filename):
    with verified(filename).open(encoding="utf-8-sig", newline="") as f:
        return [
            (r["Comment"].strip(), int(r["irony"]))
            for r in csv.DictReader(f)
            if r["Comment"].strip()
        ]


def pools():
    # Only the official test text is used here to exclude overlap. Do not inspect its labels when fitting.
    with verified("1000_for_test.csv").open(encoding="utf-8-sig", newline="") as f:
        held = {key(r["Comment"]) for r in csv.DictReader(f)}
    groups = {}
    for t, label in comments("emoji_comments.csv"):
        k = key(t)
        if k not in held:
            groups.setdefault(k, []).append((t, label))
    parts = {k: [] for k in ("train", "cal", "op")}
    for k, rs in groups.items():
        if len({l for _, l in rs}) != 1:
            continue
        n = digest("phrase-calibration-2026:" + k) % 10
        parts["cal" if n == 0 else "op" if n == 1 else "train"].append(rs[0])
    return parts


def row(t, y):
    return Row("", t, -1, y, -1, "standalone", "", "")


def tensors(model, items):
    F, _, y = extract(model, [row(t, y) for t, y in items])
    return F, features([t for t, _ in items]), y


def run(src, dst, device):
    if src.resolve() == dst.resolve():
        raise ValueError("Choose a separate output folder")
    print("Training standalone readouts on", device, flush=True)
    root = Path("data/raw")
    verify_data(root, include_test=False)
    model = Predictor(src, device)
    if model.meta["format_version"] != 2:
        raise ValueError("This trainer takes a frozen v2 checkpoint")
    sp = pools()
    # Respect the inherited ToxiCN training split. Split its held-back development rows by post for calibration/thresholds.
    tox = split_data(root)
    tp = {k: [] for k in sp}
    for k in ("train", "cal", "select"):
        for r in tox[k]:
            if r.source == "toxicn":
                tp["train" if k == "train" else "cal" if k == "cal" else "op"].append(
                    (r.reply, r.hostility)
                )
    out, info = {}, {}
    for name, data, idx in (("sarcasm", sp, 1), ("hostility", tp, 2)):
        # Authored examples help the rare phrase families. They never set probability calibration or cutoffs.
        items = data["train"] + [(r[0], r[idx]) for r in examples()]
        F, X, y = tensors(model, items)
        weight = np.r_[np.ones(len(data["train"])), np.full(len(examples()), 4.0)]
        w = fit(F, X, y, weight, reg=2.0)
        out.update(
            {
                name + "_dense": w[0],
                name + "_text": w[1],
                name + "_bias": np.asarray(w[2]),
            }
        )
        F, X, y = tensors(model, data["cal"])
        a, b = platt(decision(w, F, X), y)
        F, X, y = tensors(model, data["op"])
        p = expit(a * decision(w, F, X) + b)
        th = {k: cap(p, y, t) for k, t in (("balanced", 0.05), ("sensitive", 0.12))}
        info[name] = {
            "platt": [a, b],
            "thresholds": th,
            "counts": {k: len(v) for k, v in data.items()},
            "source": "Comment1000" if name == "sarcasm" else "ToxiCN implicit hate",
            "authored_train_examples": len(examples()),
            "op_negatives": int((y == 0).sum()),
            "op_false_positives": {
                k: int(((p >= t) & (y == 0)).sum()) for k, t in th.items()
            },
        }
        print(name, info[name], flush=True)
    shutil.copytree(src, dst, dirs_exist_ok=True)
    np.savez_compressed(dst / "standalone.npz", **out)
    m = dict(
        model.meta,
        format_version=3,
        standalone=info,
        standalone_features=list(LABELS),
        standalone_parameters=sum(v.size for v in out.values()),
        auto_without_context="standalone",
    )
    m["parameters"] += m["standalone_parameters"]
    m["default_profiles"] = dict(m["default_profiles"], standalone="balanced")
    m["standalone_sha256"] = sha(dst / "standalone.npz")
    write(dst / "metadata.json", m)
    prov = json.loads((src / "provenance.json").read_text())
    prov.update(
        architecture_parameters=m["parameters"],
        standalone_sha256=m["standalone_sha256"],
    )
    prov["datasets"]["Comment1000"] = REV
    write(dst / "provenance.json", prov)
    shutil.copyfile(verified("LICENSE"), dst / "notices" / "Comment1000.txt")
    with (dst / "notices" / "ATTRIBUTION.md").open("a") as f:
        f.write(
            "\n* [Comment1000](https://github.com/LIUZIPEI-RYUSHIHAI/comment1000), SinoSarcasmClassifier authors. CC BY-NC 4.0. Used only comment text and binary human labels from the emoji file, excluding test overlap. See Comment1000.txt. Added original authored contrast examples.\n"
        )
    print("Saved", dst, m["standalone_sha256"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=V2)
    p.add_argument("--out", type=Path, default=V3)
    p.add_argument(
        "--device",
        choices=["mps", "cpu", "cuda"],
        default="mps" if torch.backends.mps.is_available() else "cpu",
    )
    a = p.parse_args()
    torch.set_num_threads(4)
    run(a.base, a.out, a.device)
