"""Select a domain readout, calibrate it and fit bounded false-alarm thresholds using development data only."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import expit

from scripts.fetch import sha, verify_data
from scripts.fetch_ciron import HASHES, URL, verified

from .data import ciron, cmma, digest, norm, topic_data
from .metrics import binary_metrics, summary
from .model import Predictor, batch, encode
from .sarcasm import WIDTH, context_features, lexical
from .train import buckets, write

# Social settings bound false alarms on EACH validation source, including ordinary Weibo posts.
BUDGET = {
    "dialogue": {"sensitive": 0.55, "balanced": 0.30},
    "social": {"sensitive": 0.08, "balanced": 0.04},
}


@torch.inference_mode()
def extract(model, rows):
    replies = [r.reply for r in rows]
    contexts = [r.previous for r in rows]
    pairs = encode(model.tok, replies, contexts, model.meta["max_length"])
    F = None
    for idx in buckets(pairs, np.arange(len(rows)), 96):
        _, f = model.net(
            *batch([pairs[i] for i in idx], model.device), return_features=True
        )
        v = f.cpu().float().numpy()
        if F is None:
            F = np.empty((len(rows), v.shape[1]), np.float32)
        F[idx] = v
    if rows[0].source == "cmma":
        past = context_features(
            model.net,
            model.tok,
            contexts,
            [r.earlier for r in rows],
            model.device,
            model.meta["max_length"],
            F.shape[1],
        )
        F = np.concatenate([F, past], axis=1)
    return F, lexical(replies, contexts), np.array([r.sarcasm for r in rows])


def part(r):
    group = norm(r.previous) if r.source == "tosarcasm" else r.group
    if r.source == "cmma":
        if digest(group) % 2:
            return "select"
        return ("cal", "op")[digest("operating|" + group) % 2]
    return ("select", "cal", "op", "op")[digest("domain-v2|" + group) % 4]


def cap(p, y, budget):
    """Lowest inclusive threshold that respects the negative budget, even with ties."""
    neg = np.sort(np.asarray(p)[np.asarray(y) == 0])[::-1]
    if not len(neg) or not 0 <= budget < 1:
        raise ValueError("Need negatives and a false-positive budget in [0,1)")
    return float(np.nextafter(neg[int(np.floor(len(neg) * budget))], np.inf))


def diagnostics(y, z):
    p = expit(z)
    m = binary_metrics(y, p, {})
    # Normalized partial ROC area up to FPR .10, integrated with conservative tie handling.
    f = np.linspace(0, 0.1, 21)
    r = [summary(y, p, cap(p, y, q))["recall"] for q in f]
    return {
        "ap": m["average_precision"],
        "auc": m["roc_auc"],
        "low_fpr_recall": float(np.mean(r)),
    }


def fit(F, L, y, scale, reg):
    # Normalize the learned embedding by feature, then fold normalization into the exported weights.
    mean = F.mean(0, dtype=np.float64)
    sd = np.maximum(F.std(0, dtype=np.float64), 0.05) * np.sqrt(F.shape[1])
    X = (F - mean) / sd
    n = X.shape[1]

    def objective(w):
        a = np.einsum("ij,j->i", X, w[:n]) + L @ w[n:-1] + w[-1]
        d = (expit(a) - y) * scale
        loss = np.dot(scale, np.logaddexp(0, a) - y * a) + 0.5 * reg * np.dot(
            w[:-1], w[:-1]
        )
        grad = np.r_[np.einsum("ij,i->j", X, d), L.T @ d, d.sum()]
        grad[:-1] += reg * w[:-1]
        return loss, grad

    res = minimize(
        objective,
        np.zeros(n + L.shape[1] + 1),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 200, "ftol": 1e-8},
    )
    if not res.success:
        raise RuntimeError(res.message)
    w = res.x
    return w[:n] / sd, w[n:-1], w[-1] - np.dot(mean, w[:n] / sd)


def decision(weights, F, L):
    return np.einsum("ij,j->i", F, weights[0]) + L @ weights[1] + weights[2]


def platt(z, y):
    def objective(w):
        a = z * w[0] + w[1]
        return np.mean(np.logaddexp(0, a) - a * y)

    return minimize(
        objective, [1, 0], bounds=[(0.01, 15), (-20, 20)], method="L-BFGS-B"
    ).x.tolist()


def splits(root, domain):
    def load(split):
        if domain == "dialogue":
            return cmma(root / (split + ".csv"))
        return topic_data(root / ("to-sarcasm-" + split + ".json")) + ciron(
            verified(root, split)
        )

    train, dev = load("train"), load("dev")
    # Do not select or calibrate on an exact pair previously used to fit a readout.
    pairs = {(norm(r.previous), norm(r.reply)) for r in train}
    seen, clean = set(), []
    for r in dev:
        key = norm(r.previous), norm(r.reply)
        if key not in pairs and key not in seen:
            seen.add(key)
            clean.append(r)
    return train, clean


def choose(domain, model, root):
    tr, va = splits(root, domain)
    a, b, y = extract(model, tr)
    A, B, Y = extract(model, va)
    slice_ = np.array([part(r) for r in va])
    src = np.array([r.source for r in va])
    target = "tosarcasm" if domain == "social" else "cmma"
    select = (slice_ == "select") & (src == target)
    social_aux = np.array([r.source == "ciron" for r in tr])
    legacy = np.zeros(a.shape[1])
    legacy[(a.shape[1] // 2 if domain == "dialogue" else a.shape[1]) - 2] = 1
    best = None
    history = []

    def candidate(name, w):
        nonlocal best
        v = decision(w, A, B)
        stats = diagnostics(Y[select], v[select])
        key = stats["ap"]
        if domain == "social":
            other = (slice_ == "select") & (src == "ciron")
            aux = diagnostics(Y[other], v[other])["low_fpr_recall"]
            stats["ciron_low_fpr_recall"] = aux
            # Mean of within-source recalls protects short posts from being drowned out by topic replies.
            key = 0.65 * stats["low_fpr_recall"] + 0.35 * aux
        if not np.isfinite(v).all():
            raise ValueError("Nonfinite readout")
        history.append(dict(name=name, **stats))
        if best is None or key > best[0]:
            best = key, name, w, v

    candidate("existing logit", (legacy, np.zeros(WIDTH), 0.0))
    for aux in [0.0, 0.35, 1.0] if domain == "social" else [0.0]:
        active = ~social_aux if aux == 0 else np.ones(len(tr), dtype=bool)
        wt = np.ones(active.sum())
        if aux:
            wt[social_aux] = aux * (~social_aux).sum() / social_aux.sum()
        for reg in (1.0, 8.0, 32.0):
            w = fit(a[active], b[active], y[active], wt, reg)
            candidate(f"linear reg={reg:g} auxiliary={aux:g}", w)
    _, name, w, z = best
    calibrate = (slice_ == "cal") & (src == target)
    ab = platt(z[calibrate], Y[calibrate])
    p = expit(z * ab[0] + ab[1])
    oldp = expit(
        decision((legacy, np.zeros(WIDTH), 0.0), A, B)
        * model.meta["calibration"]["sarcasm"][0]
        + model.meta["calibration"]["sarcasm"][1]
    )
    ops = {n: (slice_ == "op") & (src == n) for n in sorted(set(src))}

    def limits(scores):
        return {
            profile: max(cap(scores[m], Y[m], budget) for m in ops.values())
            for profile, budget in BUDGET[domain].items()
        }

    cuts = limits(p)
    info = {
        "selected": name,
        "platt": ab,
        "thresholds": cuts,
        "development_fpr_budgets": BUDGET[domain],
        "legacy_with_new_budgets": limits(oldp),
        "candidates": history,
        "train_counts": {
            s: sum(r.source == s for r in tr) for s in sorted({r.source for r in tr})
        },
        "selection_n": int(select.sum()),
        "calibration_n": int(calibrate.sum()),
        "operating_point": {
            n: {profile: summary(Y[m], p[m], t) for profile, t in cuts.items()}
            for n, m in ops.items()
        },
    }
    if domain == "social":
        # Standalone Weibo labels describe irony. Expose this calibration only under that name.
        cal_post = (slice_ == "cal") & (src == "ciron")
        post_ab = platt(z[cal_post], Y[cal_post])
        post_p = expit(z * post_ab[0] + post_ab[1])
        m = ops["ciron"]
        post_t = {k: cap(post_p[m], Y[m], v) for k, v in BUDGET[domain].items()}
        info["weibo_irony"] = {
            "shares_readout": "social",
            "target": "irony",
            "platt": post_ab,
            "calibration_n": int(cal_post.sum()),
            "thresholds": post_t,
            "operating_point": {
                k: summary(Y[m], post_p[m], t) for k, t in post_t.items()
            },
        }
    print(domain, name, cuts, history, flush=True)
    return w, info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="artifacts/zh-tone")
    parser.add_argument("--out", default="artifacts/zh-tone-v2")
    parser.add_argument(
        "--device", default="auto", choices=["auto", "cpu", "mps", "cuda"]
    )
    args = parser.parse_args()
    src, dst = Path(args.base), Path(args.out)
    if src.resolve() == dst.resolve():
        raise ValueError("Use a separate output folder")
    dev = (
        args.device
        if args.device != "auto"
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )
    root = Path("data/raw")
    verify_data(root, include_test=False)
    torch.set_num_threads(4)
    model = Predictor(src, dev)
    if model.meta["format_version"] != 1:
        raise ValueError("Start from the frozen v1 checkpoint")
    print("Fitting on", dev, flush=True)
    out, info = {}, {}
    for domain in ("dialogue", "social"):
        (d, l, b), info[domain] = choose(domain, model, root)
        out.update(
            {domain + "_dense": d, domain + "_lex": l, domain + "_bias": np.asarray(b)}
        )
    info["weibo-irony"] = info["social"].pop("weibo_irony")
    dst.mkdir(exist_ok=True, parents=True)
    for file in ("config.json", "vocab.txt", "model.safetensors", "provenance.json"):
        shutil.copyfile(src / file, dst / file)
    shutil.copytree(src / "notices", dst / "notices", dirs_exist_ok=True)
    with (dst / "notices" / "ATTRIBUTION.md").open("a", encoding="utf-8") as f:
        f.write(
            "\n* [Ciron](https://github.com/Christainx/Dataset_Chinese_Ciron), Xiang et al., LREC 2020. We use the published Weibo irony ratings in local research. The repository supplies no general redistribution license. Raw posts are not packaged.\n"
        )
    np.savez_compressed(dst / "sarcasm.npz", **out)
    meta = dict(
        model.meta,
        format_version=2,
        default_domain="social",
        sarcasm_domains=info,
        parameters=model.meta["parameters"] + sum(v.size for v in out.values()),
        readout_parameters=sum(v.size for v in out.values()),
        readout_sha256=sha(dst / "sarcasm.npz"),
        frozen_weights_sha256=sha(src / "model.safetensors"),
    )
    finalize(src, dst, meta)
    print("Saved", dst, meta["readout_sha256"], flush=True)


def finalize(src, dst, meta):
    meta["default_profiles"] = {
        "social": "balanced",
        "dialogue": "sensitive",
        "weibo-irony": "balanced",
    }
    write(dst / "metadata.json", meta)
    provenance = json.loads((src / "provenance.json").read_text())
    provenance["datasets"]["Ciron"] = URL.rsplit("/", 1)[-1]
    provenance["ciron_file_sha256"] = HASHES
    provenance["frozen_model_parameters"] = (
        meta["parameters"] - meta["readout_parameters"]
    )
    provenance["architecture_parameters"] = meta["parameters"]
    provenance["readout_sha256"] = meta["readout_sha256"]
    write(dst / "provenance.json", provenance)


if __name__ == "__main__":
    main()
