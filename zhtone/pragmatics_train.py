"""Freeze v0.2.1, fit sparse logit corrections on training data, set cutoffs on development only."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import expit, logit, logsumexp, softmax

from scripts.fetch import sha, verify_data

from .data import split_data, topic_data
from .domain_train import cap, part
from .metrics import summary
from .model import Predictor
from .phrase_train import pools, row
from .pragmatics import NAMES, cues, irony_mark
from .pragmatics_examples import examples
from .revision import SYMBOLS, TO_MARK, clean
from .train import write

BASE = Path("artifacts/v0.2.1")
RAW = Path("data/raw")


def xrow(r):
    t, m = clean(r.reply)
    return cues(t, clean(r.previous)[0], m)


def parent_input(t):
    q, marks = clean(t)
    if not irony_mark(q, marks):
        return t
    return SYMBOLS.sub(
        lambda m: (
            "" if TO_MARK[m.group().lower()] in ("smile", "joke", "eye") else m.group()
        ),
        t,
    )


def fit(X, base, Y, weights):
    W = np.zeros((X.shape[1], 9))
    for j in (0, 1, 2):
        keep = Y[:, j] >= 0
        A = X[keep]
        y = Y[keep, j]
        w = weights[keep]
        w = w / w.mean()
        B = base[keep, :7] if j == 0 else base[keep, 6 + j : 7 + j]
        z0 = np.log(B.clip(1e-10)) if j == 0 else logit(B.clip(1e-9, 1 - 1e-9))

        def objective(v, A=A, y=y, w=w, z0=z0, j=j):
            V = v.reshape(A.shape[1], -1)
            z = z0 + np.dot(A, V)
            if j == 0:
                loss = logsumexp(z, axis=1) - z[np.arange(len(y)), y]
                grad = softmax(z, axis=1)
                grad[np.arange(len(y)), y] -= 1
            else:
                loss = np.logaddexp(0, z[:, 0]) - y * z[:, 0]
                grad = (expit(z[:, 0]) - y)[:, None]
            # Keep small training groups from producing unbounded multipliers.
            penalty = 0.65
            return np.dot(w, loss) + penalty * 0.5 * np.dot(v, v), (
                np.dot(A.T, grad * w[:, None]) + penalty * V
            ).ravel()

        fit = minimize(
            objective,
            np.zeros(X.shape[1] * z0.shape[1]),
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": 350, "ftol": 1e-9},
        )
        if not fit.success or not np.isfinite(fit.x).all():
            raise RuntimeError(fit.message)
        if j == 0:
            W[:, :7] = fit.x.reshape(-1, 7)
        else:
            W[:, 6 + j] = fit.x
    return W


def run(dst, device):
    if dst.exists():
        raise FileExistsError("Use a fresh candidate directory")
    verify_data(RAW, include_test=False)
    model = Predictor(BASE, device)
    splits = split_data(RAW)
    com = pools()
    au = examples()
    data = [
        (au, 2.5),
        ([r for r in splits["train"] if r.source in ("cmma", "toxicn")], 1.0),
        (topic_data(RAW / "to-sarcasm-train.json"), 1.0),
        ([row(t, y) for t, y in com["train"]], 1.0),
    ]
    X, B, Y, V = [], [], [], []
    counts = {}
    print("Preparing frozen predictions on", device, flush=True)
    for rs, w in data:
        for route in ("social", "standalone", "dialogue"):
            sel = [
                (r, xrow(r))
                for r in rs
                if (
                    "dialogue"
                    if r.source == "cmma"
                    else "social"
                    if r.previous
                    else "standalone"
                )
                == route
            ]
            sel = [(r, x) for r, x in sel if x.any()]
            if not sel:
                continue
            rows, xx = zip(*sel)
            e, s, h = model.probabilities(
                [parent_input(r.reply) for r in rows],
                [r.previous for r in rows],
                route,
                [r.earlier for r in rows] if route == "dialogue" else None,
            )
            X.extend(xx)
            B.extend(np.column_stack([e, s, h]))
            Y.extend((r.emotion, r.sarcasm, r.hostility) for r in rows)
            V.extend([w] * len(rows))
            for r in rows:
                counts[r.source] = counts.get(r.source, 0) + 1
    W = fit(np.array(X), np.array(B), np.array(Y), np.array(V))
    dst.mkdir(parents=True)
    for f in (
        "config.json",
        "vocab.txt",
        "model.safetensors",
        "revision.npz",
        "standalone.npz",
        "sarcasm.npz",
        "provenance.json",
    ):
        shutil.copyfile(BASE / f, dst / f)
    shutil.copytree(BASE / "notices", dst / "notices")
    np.savez_compressed(dst / "pragmatics.npz", weights=W)
    meta = json.loads((BASE / "metadata.json").read_text())
    meta.update(format_version=6, parameters=meta["parameters"] + W.size)
    meta["pragmatics"] = {
        "parent": "v0.2.1",
        "features": NAMES,
        "parameters": W.size,
        "active_train": counts,
        "authored_rows": len(au),
        "weights_sha256": sha(dst / "pragmatics.npz"),
    }
    write(dst / "metadata.json", meta)
    m = Predictor(dst)
    policies = {}
    for d, rs, grid in [
        (
            "social",
            [r for r in topic_data(RAW / "to-sarcasm-dev.json") if part(r) == "op"],
            [0.65, 0.70, 0.75, 0.801, 0.82, 0.83, 0.8397785859709059],
        ),
        (
            "standalone",
            [row(t, y) for t, y in com["op"]],
            [0.35, 0.38, 0.40, 0.45, 0.50, 0.53, 0.55, 0.58, 0.608],
        ),
    ]:
        _, s, _ = m.probabilities([r.reply for r in rs], [r.previous for r in rs], d)
        y = np.array([r.sarcasm for r in rs])
        old = m.thresholds(None, d)["sarcasm"]
        # Social scores separate praise-after-failure from comfort before thresholding.
        # Keep the validated global social cutoff as a floor; let evidence change the scores.
        # For context-free comments use a 12% development budget instead of 8%.
        t = max(old, cap(s, y, 0.06)) if d == "social" else min(old, cap(s, y, 0.12))
        t = float(t)
        th = (
            meta["sarcasm_domains"]["social"]["thresholds"]
            if d == "social"
            else meta["standalone"]["sarcasm"]["thresholds"]
        )
        th["balanced"] = t
        if d == "standalone":
            th["sensitive"] = min(t, float(cap(s, y, 0.18)))
        policies[d] = {
            "dev": summary(y, s, t),
            "comparisons": [summary(y, s, i) for i in grid],
        }
    meta["pragmatics"]["operating_points"] = policies
    write(dst / "metadata.json", meta)
    prov = json.loads((dst / "provenance.json").read_text())
    prov.update(
        architecture_parameters=meta["parameters"],
        parent_release="v0.2.1",
        pragmatics_sha256=sha(dst / "pragmatics.npz"),
    )
    write(dst / "provenance.json", prov)
    print(
        "Ready",
        dst,
        "active rows",
        counts,
        "thresholds",
        {k: v["dev"] for k, v in policies.items()},
        flush=True,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument(
        "--device", default="mps" if torch.backends.mps.is_available() else "cpu"
    )
    args = ap.parse_args()
    torch.set_num_threads(4)
    run(args.out, args.device)
