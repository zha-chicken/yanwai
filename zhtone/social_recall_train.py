"""Fit a small social-only readout. Test data is never loaded here."""

import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import beta

from scripts.fetch import DATA, sha

from .data import digest, norm, topic_data
from .domain_train import cap, part, platt
from .metrics import summary
from .model import Predictor
from .social_replies import features, preserve_context
from .train import write

BASE = Path("artifacts/v0.2")
RAW = Path("data/raw")


def checked(split):
    if split not in ("train", "dev"):
        raise ValueError("Training reads train and dev only")
    name = "to-sarcasm-" + split + ".json"
    f = RAW / name
    if sha(f) != DATA[name][1]:
        raise ValueError(f"Unexpected {name}")
    return topic_data(f)


def matrix(model, rows):
    F, C, _, s, _, r, p = model.probabilities(
        [x.reply for x in rows], [x.previous for x in rows], "social", components=True
    )
    u, x = features(r, p)
    return (
        np.column_stack([F, u]),
        x,
        logit(np.clip(s, 1e-8, 1 - 1e-8)),
        np.array([x.sarcasm for x in rows]),
        preserve_context(C),
    )


def pairs(rows):
    topics = defaultdict(lambda: [[], []])
    for i, r in enumerate(rows):
        topics[norm(r.previous)][r.sarcasm].append(i)
    pos, neg = [], []
    for a, b in topics.values():
        for i in b:
            # Deterministic sampling caps weight from any prolific news thread.
            q = sorted(a, key=lambda j: digest(rows[i].uid + rows[j].uid))[:3]
            pos.extend([i] * len(q))
            neg.extend(q)
    return np.asarray(pos), np.asarray(neg)


def fit(D, X, y, ij, penalty, pair_weight):
    mu = D.mean(0)
    sd = np.maximum(D.std(0), 0.06) * np.sqrt(D.shape[1])
    # Keep the small punctuation and overlap block on its own scale.
    sd[-17:] *= np.sqrt(17 / D.shape[1])
    A = sparse.hstack((sparse.csr_matrix((D - mu) / sd), X), format="csr")
    i, j = ij

    def objective(w):
        z = A @ w[:-1] + w[-1]
        loss = np.sum(np.logaddexp(0, z) - y * z)
        g = expit(z) - y
        if pair_weight and len(i):
            dz = z[i] - z[j]
            k = pair_weight * len(y) / len(i)
            loss += k * np.logaddexp(0, -dz).sum()
            v = -k * expit(-dz)
            g += np.bincount(i, weights=v, minlength=len(y)) - np.bincount(
                j, weights=v, minlength=len(y)
            )
        return loss + penalty * 0.5 * (np.dot(w[:-1], w[:-1])), np.r_[
            A.T @ g + penalty * w[:-1], g.sum()
        ]

    res = minimize(
        objective,
        np.zeros(A.shape[1] + 1),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 200, "ftol": 1e-8},
    )
    if not res.success:
        raise RuntimeError(res.message)
    d = res.x[: len(mu)] / sd
    return d, res.x[len(mu) : -1], res.x[-1] - np.dot(mu, d)


def low_recall(y, z):
    # Average recall in the region where the user will actually set a decision.
    return np.mean(
        [summary(y, z, cap(z, y, q))["recall"] for q in (0.03, 0.05, 0.075, 0.095)]
    )


def cutoff(y, p):
    n = int((y == 0).sum())
    # Guard against sampling noise on development negatives. Pre-set a 6% empirical
    # cap and a strict 10% one-sided 95% binomial upper bound.
    k = max(
        (k for k in range(int(0.06 * n) + 1) if beta.ppf(0.95, k + 1, n - k) < 0.10),
        default=None,
    )
    if k is None:
        raise ValueError("Too few negatives to calibrate with this margin")
    return float(np.ceil(cap(p, y, (k + 0.25) / n) * 1e5) / 1e5)


def train(dst):
    if dst.exists():
        raise ValueError("Choose a fresh output directory")
    model = Predictor(BASE)
    tr = checked("train")
    seen = {(norm(r.previous), norm(r.reply)) for r in tr}
    va = []
    for r in checked("dev"):
        k = (norm(r.previous), norm(r.reply))
        if k not in seen:
            va.append(r)
            seen.add(k)
    print(
        f"Extracting frozen features for {len(tr)} train and {len(va)} dev replies",
        flush=True,
    )
    D, X, _, y, _ = matrix(model, tr)
    V, L, s, Y, keep = matrix(model, va)
    ij = pairs(tr)
    g = np.array([part(r) for r in va])
    select = g == "select"
    cal = g == "cal"
    op = g == "op"
    best = (-1, None)
    history = []

    def candidate(name, z, d, l, b, bw):
        nonlocal best
        if not np.isfinite(z).all():
            raise RuntimeError("Nonfinite candidate")
        score = low_recall(Y[select], np.where(keep, s, z)[select])
        history.append({"name": name, "mean_low_fpr_recall": float(score)})
        if score > best[0]:
            best = (score, (name, z, d, l, b, bw))

    candidate("inherited", s, np.zeros(D.shape[1]), np.zeros(X.shape[1]), 0.0, 1.0)
    for pen in (1.0, 8.0):
        for pair_weight in (0.0, 1.0):
            d, l, b = fit(D, X, y, ij, pen, pair_weight)
            z = np.dot(V, d) + L @ l + b
            for blend in (0.35, 0.70):
                # The inherited path retains contextual pragmatic evidence.
                candidate(
                    f"reg={pen:g} pair={pair_weight:g} blend={blend:g}",
                    (1 - blend) * s + blend * z,
                    blend * d,
                    blend * l,
                    blend * b,
                    1 - blend,
                )
    name, z, d, l, b, bw = best[1]
    ab = platt(z[cal & ~keep], Y[cal & ~keep]) if name != "inherited" else [1.0, 0.0]
    p = expit(np.where(keep, s, ab[0] * z + ab[1]))
    bal = cutoff(Y[op], p[op])
    cuts = {
        "balanced": bal,
        "cautious": max(bal, cap(p[op], Y[op], 0.01)),
        "sensitive": min(bal, cap(p[op], Y[op], 0.12)),
    }
    print("Selected", name, "thresholds", cuts, flush=True)
    dst.mkdir(parents=True)
    for f in (
        "config.json",
        "vocab.txt",
        "revision.npz",
        "sarcasm.npz",
        "standalone.npz",
        "model.safetensors",
        "provenance.json",
    ):
        shutil.copy2(BASE / f, dst / f)
    shutil.copytree(BASE / "notices", dst / "notices")
    meta = json.loads((BASE / "metadata.json").read_text())
    if name != "inherited":
        np.savez_compressed(
            dst / "social_replies.npz", dense=d, lex=l, bias=np.array(b)
        )
        meta["format_version"] = 5
        meta["social_replies"] = {
            "base_weight": bw,
            "platt": ab,
            "sha256": sha(dst / "social_replies.npz"),
        }
        meta["parameters"] += len(d) + len(l) + 1
    else:
        # No new weights needed when a monotonic recalibration wins.
        cuts = {
            k: float(expit((logit(np.clip(t, 1e-12, 1 - 1e-12)) - ab[1]) / ab[0]))
            for k, t in cuts.items()
        }
    meta["social_experiment"] = {
        "selection": name,
        "history": history,
        "train_pairs": len(ij[0]),
        "train_n": len(y),
        "selection_n": int(select.sum()),
        "cal_n": int(cal.sum()),
        "operating_n": int(op.sum()),
        "balanced_dev": summary(
            Y[op], p[op] if name != "inherited" else expit(s[op]), cuts["balanced"]
        ),
        "dev_targets": {"empirical_max": 0.06, "one_sided_95pct_upper_max": 0.10},
    }
    meta["default_profiles"]["social"] = "balanced"
    meta["default_hostility_profiles"] = {"social": "balanced"}
    meta["sarcasm_domains"]["social"]["thresholds"] = cuts
    write(dst / "metadata.json", meta)
    provenance = json.loads((BASE / "provenance.json").read_text())
    provenance["architecture_parameters"] = meta["parameters"]
    provenance["parent_release"] = "v0.2"
    if "social_replies" in meta:
        provenance["social_replies_sha256"] = meta["social_replies"]["sha256"]
    write(dst / "provenance.json", provenance)
    print(meta["social_experiment"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    train(args.out)
