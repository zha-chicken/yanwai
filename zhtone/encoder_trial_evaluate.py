"""Score locked CCAC models on unseen topics without refitting or threshold search."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from scripts.fetch import DATA, sha

from .data import topic_data
from .encoder_trial import (
    BASE,
    MODES,
    OUT,
    SEEDS,
    TARGETS,
    dataset,
    fields,
    h,
    infer,
    key,
    low_auc,
    pairs,
    social_net,
)
from .metrics import binary_metrics, summary
from .model import Predictor
from .social_recall_evaluate import bounds
from .train import write


def read(f):
    return json.loads(Path(f).read_text())


def load_trial(folder, ref=None):
    info = read(folder / "fit.json")
    if sha(folder / "social.safetensors") != info["sha256"]:
        raise ValueError("Trial weight hash differs")
    ref = ref or Predictor(BASE)
    net = social_net(ref, info["mode"])
    net.load_state_dict(load_file(str(folder / "social.safetensors")), strict=True)
    return ref, net.eval(), info


def topic_counts(g, y, flags):
    return np.array(
        [
            [
                int(np.sum(flags[m] & (y[m] == 1))),
                int(np.sum(y[m] == 1)),
                int(np.sum(flags[m] & (y[m] == 0))),
                int(np.sum(y[m] == 0)),
            ]
            for group in np.unique(g)
            for m in [g == group]
        ]
    )


def boot(tables):
    a, b = tables
    rng = np.random.default_rng(43213)
    idx = rng.integers(len(a), size=(5000, len(a)))

    def rates(t):
        c = t[idx].sum(1)
        return np.column_stack([c[:, 0] / c[:, 1].clip(1), c[:, 2] / c[:, 3].clip(1)])

    u = rates(a)
    v = rates(b)

    def qs(x):
        return {
            "recall": np.quantile(x[:, 0], [0.025, 0.975]).tolist(),
            "fpr": np.quantile(x[:, 1], [0.025, 0.975]).tolist(),
        }

    return qs(u), qs(u - v)


def metric(s, y, g, threshold, label, ref_s, ref_t):
    flags = s >= threshold
    out = summary(y, s, threshold)
    out["fpr_exact95"] = bounds(out["fp"], out["fp"] + out["tn"])
    tab = topic_counts(g, y, flags)
    out["topic_boot95"], out["paired_delta_vs_v03_95"] = boot(
        [tab, topic_counts(g, y, ref_s >= ref_t)]
    )
    out["topics"] = {
        str(i): {
            "tp": int(tp),
            "positive_n": int(p),
            "fp": int(fp),
            "negative_n": int(n),
        }
        for i, (tp, p, fp, n) in zip(np.unique(g), tab)
    }
    if label in TARGETS:
        out["topics_exceeding_cap"] = int(
            sum(fp / n >= TARGETS[label] for tp, p, fp, n in tab if n)
        )
        out["topics_with_negatives"] = int(sum(n > 0 for tp, p, fp, n in tab))
    return out


@torch.inference_mode()
def scores(folder, test, extra):
    ref = Predictor(BASE)
    t, p, _, _ = fields(test)
    baseline = read(folder / "baseline.json")
    ts = ref.probabilities(t, p, "social")[1]
    u, v, _, _ = fields(extra)
    out = {"v0.3": (ts, ref.probabilities(u, v, "social")[1], baseline["thresholds"])}
    xt, xe = pairs(ref, test), pairs(ref, extra)
    for seed in SEEDS:
        for mode in MODES:
            name = f"{mode}-{seed}"
            _, net, spec = load_trial(folder / name)
            out[name] = infer(net, xt, "cpu"), infer(net, xe, "cpu"), spec["thresholds"]
    return out, baseline["shipped"]


def run(folder, dest):
    locked = read(folder / "locked.json")
    if not locked["complete"] or locked["seeds"] != list(SEEDS):
        raise ValueError("Not all planned fits were locked")
    data, manifest = dataset()
    # JSON roundtrip also normalizes counter keys to strings.
    if json.loads(json.dumps(manifest)) != read(folder / "split.json"):
        raise ValueError("Input split changed")
    test = data["test"]
    files = {k: Path(f"data/raw/to-sarcasm-{k}.json") for k in ("train", "dev", "test")}
    assert all(sha(f) == DATA[f.name][1] for f in files.values())
    known = {key(r.previous) for k in ("train", "dev") for r in topic_data(files[k])}
    extra = [
        (key(r.previous), r.previous, r.reply, r.sarcasm)
        for r in topic_data(files["test"])
    ]
    nominal = read(folder / "policies.json")
    for name, spec in nominal.items():
        expected = (
            sha(BASE / "SHA256SUMS")
            if name == "v0.3"
            else sha(folder / name / "social.safetensors")
        )
        if expected != spec["checkpoint_sha256"]:
            raise ValueError("Calibration policy does not match weights")
    preds, shipped = scores(folder, test, extra)
    report = {
        "split": manifest,
        "locked": locked,
        "source_checkpoint_sha256": sha(BASE / "model.safetensors"),
        "threshold_source": "CCAC calibration topics only, using the same rule for baseline and candidates",
        "input": "current reply plus topic title",
        "models": {},
        "secondary_calibration": nominal,
    }
    for name, (ts, es, th) in preds.items():
        result = {}
        for d, rows, s, ref_s in [
            ("ccac_unseen", test, ts, preds["v0.3"][0]),
            ("tosarcasm_official", extra, es, preds["v0.3"][1]),
        ]:
            _, _, y, g = fields(rows)
            result[d] = {
                "n": len(rows),
                "auc": binary_metrics(y, s, {})["roc_auc"],
                "low_auc": low_auc(y, s),
                "cuts": {
                    k: metric(s, y, g, t, k, ref_s, preds["v0.3"][2][k])
                    for k, t in th.items()
                },
            }
            result[d]["nominal_cuts"] = {
                k: metric(s, y, g, t, k, ref_s, nominal["v0.3"]["thresholds"][k])
                for k, t in nominal[name]["thresholds"].items()
            }
            if d == "tosarcasm_official":
                for policies in ("cuts", "nominal_cuts"):
                    for v in result[d][policies].values():
                        v.pop("topics")
            if name == "v0.3":
                result[d]["shipped_default"] = summary(y, s, shipped)
            if d == "tosarcasm_official":
                mask = np.array([j not in known for j in g])
                result["tosarcasm_novel_25"] = {
                    k: summary(y[mask], s[mask], t) for k, t in th.items()
                }
        if name != "v0.3":
            result["fit"] = read(folder / name / "fit.json")
        report["models"][name] = result
    y, g = fields(test)[2:]
    report["primary_paired_recall_and_fpr_differences95"] = {}
    for label in TARGETS:
        tabs = {
            name: topic_counts(g, y, ts >= th[label])
            for name, (ts, _, th) in preds.items()
            if name == "v0.3" or name.endswith(str(SEEDS[0]))
        }
        report["primary_paired_recall_and_fpr_differences95"][label] = {
            f"{a} minus {b}": boot([ta, tb])[1]
            for i, (a, ta) in enumerate(tabs.items())
            for j, (b, tb) in enumerate(tabs.items())
            if i > j
        }
    (folder / "test-scores.csv").parent.mkdir(parents=True, exist_ok=True)
    with (folder / "test-scores.csv").open("w", newline="") as f:
        w = csv.writer(f)
        names = list(preds)
        w.writerow(["topic_id", "reply_hash", "gold", *names])
        for i, (g, _, t, y) in enumerate(test):
            w.writerow([g, h(key(t)), y, *[preds[n][0][i] for n in names]])
    write(dest, report)
    for k, v in report["models"].items():
        print(
            k,
            [
                (
                    t,
                    s["tp"],
                    s["fp"],
                    round(s["recall"], 3),
                    round(s["false_positive_rate"], 3),
                )
                for t, s in v["ccac_unseen"]["cuts"].items()
            ],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, default=OUT)
    p.add_argument("--out", type=Path, default=Path("reports/encoder-comparison.json"))
    a = p.parse_args()
    torch.set_num_threads(4)
    run(a.run, a.out)
