"""Train v0.2 on development data. Report examples are diagnostics and never enter a fit."""

import argparse
import json
import shutil
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import expit, logit, logsumexp, softmax

from scripts.fetch import sha, verify_data
from scripts.fetch_emotions import REV, verified

from .data import LABELS, Row, digest, split_data, topic_data
from .domain_train import cap, part
from .metrics import emotion_metrics
from .model import Predictor
from .phrase_train import key, pools, row
from .revision import pragmatic_X
from .revision_examples import examples
from .sarcasm import lexical
from .train import write

BASE = Path("artifacts/v0.1")
OUT = Path("artifacts/zh-tone-v4")
RAW = Path("data/raw")


def weibo():
    """Group by source post, remove cross-split repeats; original test XML has no labels."""
    with zipfile.ZipFile(verified()) as z:
        name = next(
            n
            for n in z.namelist()
            if n.endswith("/Training data for Emotion Classification.xml")
        )
        root = ET.fromstring(z.read(name))
    sets = {k: [] for k in ("train", "dev", "test")}
    for post in root.findall("weibo"):
        group = post.attrib["id"]
        bucket = digest("nlpcc14-v4/" + group) % 10
        split = "test" if bucket == 0 else "dev" if bucket == 1 else "train"
        for sent in post.findall("sentence"):
            tag = (
                sent.get("emotion-1-type", "none")
                if sent.get("opinionated") == "Y"
                else "none"
            )
            emo = {"none": "neutral", "happiness": "joy"}.get(tag, tag)
            if emo not in LABELS:
                continue  # 'like' is not a neutral or happy annotation.
            text = "".join(sent.itertext()).strip()
            if len(key(text)) < 2:
                continue
            sets[split].append(
                Row(
                    "",
                    text,
                    LABELS.index(emo),
                    -1,
                    -1,
                    "nlpcc",
                    group,
                    group + "/" + str(sent.get("id")),
                )
            )
    seen = set()
    for split in ("train", "dev", "test"):
        clean = []
        for r in sets[split]:
            k = key(r.reply)
            if k in seen:
                continue
            seen.add(k)
            clean.append(r)
        sets[split] = clean
    return sets


def comps(m, rs, d):
    return m.probabilities(
        [r.reply for r in rs],
        [r.previous for r in rs],
        d,
        [r.earlier for r in rs] if d == "dialogue" else None,
        components=True,
    )


def take(items, limit, seed):
    return sorted(items, key=lambda r: digest(seed + r.uid + r.reply))[:limit]


def correct_bin(X, p, y, w):
    raw = logit(np.clip(p, 1e-8, 1 - 1e-8))

    def loss(b):
        z = raw + np.dot(X, b)
        return np.sum(w * (np.logaddexp(0, z) - y * z)) + 1.6 * np.dot(b, b), np.dot(
            X.T, w * (expit(z) - y)
        ) + 3.2 * b

    result = minimize(loss, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B")
    if not result.success:
        raise RuntimeError(result.message)
    return result.x


def train_binary(m, auth, cm, sp, tp):
    blobs = []
    for rows, d, w in [
        (sp, "standalone", 1.0),
        (tp, "social", 1.0),
        (cm, "dialogue", 0.6),
        ([r for r in auth if not r.previous], "standalone", 4.0),
        ([r for r in auth if r.previous and not r.earlier], "social", 4.0),
        ([r for r in auth if r.earlier], "dialogue", 4.0),
    ]:
        _, C, _, s, h, _, _ = comps(m, rows, d)
        blobs.append(
            (
                pragmatic_X(C),
                s,
                h,
                [r.sarcasm for r in rows],
                [r.hostility for r in rows],
                np.full(len(rows), w),
            )
        )
    X, s, h, ys, yh, w = [np.concatenate(x) for x in zip(*blobs)]
    out = {}
    for k, y, p in (("s", ys, s), ("h", yh, h)):
        use = y >= 0
        out[k] = correct_bin(X[use], p[use], y[use], w[use])
    return out


def augfeatures(C, s, h, w, d):
    P = pragmatic_X(C)
    if d == "weibo-irony":
        s = np.zeros_like(s)
    else:
        s = expit(logit(np.clip(s, 1e-8, 1 - 1e-8)) + np.dot(P, w["s"]))
    h = expit(logit(np.clip(h, 1e-8, 1 - 1e-8)) + np.dot(P, w["h"]))
    return np.column_stack(
        [C, s, h, s * C[:, 12], s * C[:, 13], s * C[:, 15], s * C[:, 7]]
    )


def emotion_data(m, sets, w):
    F, Cs, E, T, P, Y, W, D = [], [], [], [], [], [], [], []
    for rows, d, weight, balance in sets:
        f, c, e, s, h, t, p = comps(m, rows, d)
        y = np.array([r.emotion for r in rows])
        freq = np.bincount(y, minlength=7)
        k = (len(y) / (7 * np.maximum(1, freq))) ** balance
        F.append(f)
        Cs.append(augfeatures(c, s, h, w, d))
        E.append(e)
        T += t
        P += p
        Y.extend(y)
        W.extend(weight * (k[y] / np.mean(k[y])))
        D.extend([d] * len(y))
    Z = np.column_stack([np.concatenate(F), np.concatenate(Cs)])
    return Z, lexical(T, P), np.concatenate(E), np.array(Y), np.array(W), np.array(D)


def fit_emotion(z, x, y, w):
    n = z.shape[1]
    l = x.shape[1]
    mean = z.mean(0)
    scale = np.maximum(0.06, z.std(0)) * np.sqrt(n)
    # Sparse authored cue columns stay meaningful even if only a few examples carry them.
    extra = n - (256 * 3 + 128 + 9)
    scale[-extra:] = np.maximum(0.4, scale[-extra:] / np.sqrt(n))
    z = (z - mean) / scale
    gold = np.eye(7)[y]

    def loss(flat):
        a = flat.reshape(-1, 7)
        logits = np.dot(z, a[:n]) + x @ a[n : n + l] + a[-1]
        dif = w[:, None] * (softmax(logits, axis=1) - gold)
        val = (
            np.dot(w, logsumexp(logits, axis=1) - logits[np.arange(len(y)), y])
            + 1.7 * np.square(a[:-1]).sum()
        )
        grad = np.vstack([np.dot(z.T, dif), x.T @ dif, dif.sum(0)])
        grad[:-1] += 3.4 * a[:-1]
        if not np.isfinite(val) or not np.isfinite(grad).all():
            raise FloatingPointError("Nonfinite training loss or gradient")
        return val, grad.ravel()

    res = minimize(
        loss,
        np.zeros((n + l + 1) * 7),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 400, "ftol": 2e-6},
    )
    print("Emotion fit", res.nit, res.message, "loss", round(res.fun, 2), flush=True)
    if not res.success:
        raise RuntimeError(res.message)
    a = res.x.reshape(-1, 7)
    return {"mean": mean, "scale": scale, "dense": a[:n], "lex": a[n:-1], "bias": a[-1]}


def run(dst, device):
    if (dst / "release.json").exists() or dst.resolve() in (
        BASE.resolve(),
        Path("artifacts/v0.2").resolve(),
        Path("artifacts/zh-tone-v3").resolve(),
    ):
        raise ValueError("Separate output required")
    verify_data(RAW, include_test=False)
    model = Predictor(BASE, device)
    model.modern = True
    model.meta["max_length"] = 128
    data = split_data(RAW)
    wb = weibo()
    au = examples()
    parts = pools()
    train_comments = [row(t, y) for t, y in parts["train"]]
    train_topics = topic_data(RAW / "to-sarcasm-train.json")
    tv = [r for r in data["train"] if r.source == "cmma"]
    print("Fitting binary residuals on", device, flush=True)
    w = train_binary(
        model,
        au,
        take(tv, 3500, "bin"),
        train_comments + [r for r in data["train"] if r.source == "toxicn"],
        train_topics,
    )
    print("Fitting emotion classifier", flush=True)
    sets = [(wb["train"], "standalone", 1.0, 0.72), (tv, "dialogue", 1.1, 0.48)]
    for d in ("standalone", "social", "dialogue"):
        rows = [
            r
            for r in au
            if r.emotion >= 0
            and ("dialogue" if r.earlier else "social" if r.previous else "standalone")
            == d
        ]
        sets.append((rows, d, 5.0, 0))
    Z, X, E, Y, W, D = emotion_data(model, sets, w)
    w.update(fit_emotion(Z, X, Y, W))
    del Z, X, E, Y, W, D
    cd = [r for r in data["cal"] if r.source == "cmma"]
    Z, X, E, Y, _, D = emotion_data(
        model, [(wb["dev"], "standalone", 1, 0), (cd, "dialogue", 1, 0)], w
    )
    z = np.dot((Z - w["mean"]) / w["scale"], w["dense"]) + X @ w["lex"] + w["bias"]
    # Macro-F1 per domain selects blend strength. Temperature selected for dev NLL;
    # keep some of the inherited model for established emotions.
    blends = {}
    for d in ("standalone", "dialogue"):
        mask = D == d

        def score(b, mask=mask):
            p = softmax((1 - b) * np.log(E[mask].clip(1e-12)) + b * z[mask], axis=1)
            return emotion_metrics(Y[mask], p)["macro_f1"]

        blends[d] = max((0.35, 0.55, 0.75, 0.9), key=score)
    blends["social"] = blends["standalone"]
    blends["weibo-irony"] = blends["standalone"]
    b = np.array([blends[d] for d in D])[:, None]

    def nll(t):
        zz = (1 - b) * np.log(E.clip(1e-12)) + b * z / t
        return np.mean(logsumexp(zz, axis=1) - zz[np.arange(len(zz)), Y])

    temperature = min((0.85, 1.0, 1.2, 1.4), key=nll)
    meta = model.meta.copy()
    meta.update(format_version=4, max_length=128)
    policies = {}
    for d, rs in [
        ("standalone", [row(t, y) for t, y in parts["op"]]),
        (
            "social",
            [r for r in topic_data(RAW / "to-sarcasm-dev.json") if part(r) == "op"],
        ),
    ]:
        _, C, _, s, _, _, _ = comps(model, rs, d)
        p = expit(logit(np.clip(s, 1e-8, 1 - 1e-8)) + np.dot(pragmatic_X(C), w["s"]))
        y = np.array([r.sarcasm for r in rs])
        # Preserve the low-false-alarm social baseline. Give standalone the larger budget.
        budgets = (0.08, 0.16) if d == "standalone" else (0.045, 0.085)
        cuts = {k: cap(p, y, v) for k, v in zip(("balanced", "sensitive"), budgets)}
        if d == "social":
            cuts["balanced"] = max(
                cuts["balanced"], meta["sarcasm_domains"][d]["thresholds"]["balanced"]
            )
        policies[d] = {"budgets": budgets, "n": len(y), "thresholds": cuts}
        if d == "standalone":
            meta["standalone"]["sarcasm"]["thresholds"] = cuts
        else:
            meta["sarcasm_domains"]["social"]["thresholds"] = cuts
    dst.mkdir(parents=True, exist_ok=True)
    for f in (
        "model.safetensors",
        "sarcasm.npz",
        "standalone.npz",
        "vocab.txt",
        "config.json",
    ):
        shutil.copyfile(BASE / f, dst / f)
    shutil.copytree(BASE / "notices", dst / "notices", dirs_exist_ok=True)
    with (dst / "notices/ATTRIBUTION.md").open("a") as out:
        out.write(
            "\nNLPCC 2014 Chinese microblog emotion classification task. Used the annotated training XML from the DinghaoXi research corpus mirror. No source posts are redistributed.\n"
        )
    np.savez_compressed(dst / "revision.npz", **w)
    meta["revision"] = {
        "emotion_blend": blends,
        "temperature": temperature,
        "binary_calibration": policies,
        "nlpcc_counts": {k: len(v) for k, v in wb.items()},
        "cmma_training_labels": dict(Counter(LABELS[r.emotion] for r in tv)),
        "authored_rows": len(au),
        "source_revision": REV,
        "sha256": sha(dst / "revision.npz"),
    }
    meta["parameters"] += sum(
        v.size for k, v in w.items() if k not in ("mean", "scale")
    )
    write(dst / "metadata.json", meta)
    prov = json.loads((BASE / "provenance.json").read_text())
    prov.update(
        architecture_parameters=meta["parameters"],
        revision_sha256=meta["revision"]["sha256"],
    )
    prov["datasets"]["NLPCC2014-mirror"] = REV
    write(dst / "provenance.json", prov)
    from .social_policy import calibrate

    calibrate(dst, RAW)
    print("Saved", dst, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument(
        "--device", default="mps" if torch.backends.mps.is_available() else "cpu"
    )
    a = p.parse_args()
    torch.set_num_threads(4)
    run(a.out, a.device)
