"""Evaluate frozen v2 policies on the official test sets using the public inference path."""

import argparse
from pathlib import Path

import numpy as np
import torch

from scripts.fetch import sha, verify_data
from scripts.fetch_ciron import verified

from .data import ciron, cmma, norm, topic_data
from .evaluate import matched
from .metrics import binary_metrics, summary
from .model import Predictor
from .train import write


def intervals(y, probabilities, cuts, groups):
    # Resample entire conversations/topics, or posts for Ciron. Paired percentile intervals.
    _, g = np.unique(groups, return_inverse=True)
    terms = []
    for p, c in zip(probabilities, cuts):
        flag = p >= c
        terms.extend(
            [
                np.bincount(g, weights=z)
                for z in ((y == 0) & flag, y == 0, (y == 1) & flag, y == 1)
            ]
        )
    table = np.array(terms).T
    rng = np.random.default_rng(37)
    by_group = rng.integers(len(table), size=(2000, len(table)))
    samples = table[by_group].sum(axis=1)
    rates = samples[:, ::2] / np.maximum(1, samples[:, 1::2])

    def ci(x):
        return np.percentile(x, [2.5, 97.5]).tolist()

    return {
        "v2_fpr": ci(rates[:, 2]),
        "v2_recall": ci(rates[:, 3]),
        "change_in_fpr": ci(rates[:, 2] - rates[:, 0]),
        "change_in_recall": ci(rates[:, 3] - rates[:, 1]),
    }


def evaluate(data, old, new, device):
    verify_data(data)
    if sha(old / "model.safetensors") != sha(new / "model.safetensors"):
        raise ValueError("Comparison requires the same frozen encoder")
    a, b = Predictor(old, device), Predictor(new, device)
    meta = b.meta
    if meta["readout_sha256"] != sha(new / "sarcasm.npz"):
        raise ValueError("Readout differs from development-selected artifact")
    report = {
        "frozen_sha256": sha(new / "model.safetensors"),
        "readout_sha256": sha(new / "sarcasm.npz"),
        "parameters": meta["parameters"],
        "default_domain": meta["default_domain"],
        "domains": {},
    }

    def sources(split):
        return {
            "cmma": cmma(data / (split + ".csv")),
            "tosarcasm": topic_data(data / ("to-sarcasm-" + split + ".json")),
            "ciron": ciron(verified(data, split)),
        }

    history = sources("train")
    for s, rows in sources("dev").items():
        history[s] += rows
    all_known = {
        (norm(r.previous), norm(r.reply)) for rows in history.values() for r in rows
    }
    topics = {norm(r.previous) for r in history["tosarcasm"]}
    for name, rows in sources("test").items():
        d = "dialogue" if name == "cmma" else "social"
        replies, ctx = [r.reply for r in rows], [r.previous for r in rows]
        y = np.array([r.sarcasm for r in rows])
        e0, p0, h0 = a.probabilities(replies, ctx)
        e, p, h = b.probabilities(replies, ctx, d, [r.earlier for r in rows])
        old_limits = {k: a.thresholds(k)["sarcasm"] for k in ("sensitive", "balanced")}
        new_limits = {k: b.thresholds(k, d)["sarcasm"] for k in old_limits}
        legacy = {
            k: v
            for k, v in meta["sarcasm_domains"][d]["legacy_with_new_budgets"].items()
        }

        def compare(
            mask,
            y=y,
            p0=p0,
            old_limits=old_limits,
            legacy=legacy,
            p=p,
            new_limits=new_limits,
        ):
            return {
                "n": int(mask.sum()),
                "v1": binary_metrics(y[mask], p0[mask], old_limits),
                "v1_threshold_only": {
                    k: summary(y[mask], p0[mask], v) for k, v in legacy.items()
                },
                "v2": binary_metrics(y[mask], p[mask], new_limits),
            }

        info = compare(np.ones(len(rows), bool))
        info["unchanged_head_max_abs_error"] = {
            "emotion": float(abs(e - e0).max()),
            "hostility": float(abs(h - h0).max()),
        }
        comparable = np.array(
            [(norm(r.previous), norm(r.reply)) not in all_known for r in rows]
        )
        info["excluding_seen_pairs"] = (
            compare(comparable)
            if not comparable.all()
            else {"n": len(rows), "same_as_full": True}
        )
        if name == "ciron":
            pi = b.probabilities(replies, ctx, "weibo-irony")[1]
            it = {k: b.thresholds(k, "weibo-irony")["sarcasm"] for k in old_limits}
            info["v2_irony_mode"] = binary_metrics(y, pi, it)
            info["irony_mode_cluster_95_sensitive"] = intervals(
                y,
                (p0, pi),
                (old_limits["sensitive"], it["sensitive"]),
                [r.group for r in rows],
            )
        if name == "cmma":
            info["v2_one_previous_line"] = binary_metrics(
                y, b.probabilities(replies, ctx, d)[1], new_limits
            )
            info["matched_with_history"] = matched(rows, p, all_known)
            info["matched_v1"] = matched(rows, p0, all_known)
        if name == "tosarcasm":
            unseen = np.array([norm(r.previous) not in topics for r in rows])
            info["unseen_topics"] = (
                compare(unseen)
                if y[unseen].size and len(np.unique(y[unseen])) == 2
                else {"n": int(unseen.sum())}
            )
        gs = (
            [norm(r.previous) for r in rows]
            if name == "tosarcasm"
            else [r.group for r in rows]
        )
        info["cluster_bootstrap_95_sensitive"] = intervals(
            y, (p0, p), (old_limits["sensitive"], new_limits["sensitive"]), gs
        )
        k = meta["default_profiles"][d]
        info["default_profile"] = k
        info["cluster_bootstrap_95_default"] = intervals(
            y, (p0, p), (old_limits["sensitive"], new_limits[k]), gs
        )
        report["domains"][name] = info
        for key in ("v1", "v1_threshold_only", "v2"):
            print(name, key, info[key]["sensitive"], flush=True)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", default="artifacts/zh-tone")
    p.add_argument("--model", default="artifacts/zh-tone-v2")
    p.add_argument("--output", default="reports/domain-v2.json")
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    torch.set_num_threads(4)
    write(a.output, evaluate(Path("data/raw"), Path(a.base), Path(a.model), a.device))


if __name__ == "__main__":
    main()
