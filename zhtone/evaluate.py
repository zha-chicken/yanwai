"""Final evaluation. No parameter, threshold or checkpoint selection on test data."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from scripts.fetch import sha, verify_data

from .data import Row, norm, split_data, topic_data
from .metrics import binary_metrics, emotion_metrics
from .model import Predictor, calibrated, encode
from .train import infer, write


def matched(rows, p, known):
    # Keep real previous turns, from different conversations. Exclude any complete pair
    # observed in development or training. Weight repeated reply types equally.
    groups = defaultdict(lambda: [[], []])
    for r, v in zip(rows, p):
        if r.previous and (norm(r.previous), norm(r.reply)) not in known:
            groups[r.reply.strip()][r.sarcasm].append(
                (norm(r.previous), r.group, float(v))
            )
    byreply = []
    deltas = []
    total = 0
    for neg, pos in groups.values():
        ds = [p - n for c, g, p in pos for d, h, n in neg if c != d and g != h]
        if ds:
            total += len(ds)
            deltas.extend(ds)
            byreply.append(np.mean([(v > 1e-6) + 0.5 * (abs(v) <= 1e-6) for v in ds]))
    return {
        "reply_types": len(byreply),
        "opposite_label_pairs": total,
        "macro_ranking_accuracy": float(np.mean(byreply)) if byreply else None,
        "mean_probability_difference": float(np.mean(deltas)) if deltas else None,
    }


def probe(model, raw):
    rows = [
        Row(p, r, -1, s, h, "authored-check", kind, str(i))
        for i, (kind, p, r, s, h) in enumerate(raw)
    ]
    _, s, h = score(model, rows)
    pairs = []
    for k, n in Counter(x.group for x in rows).items():
        g = [i for i, r in enumerate(rows) if r.group == k]
        if (
            n == 2
            and rows[g[0]].reply == rows[g[1]].reply
            and rows[g[0]].sarcasm == 0
            and rows[g[1]].sarcasm == 1
        ):
            a, b = g
            pairs.append(
                {
                    "pair": k,
                    "reply": rows[a].reply,
                    "sincere_probability": float(s[a]),
                    "sarcastic_probability": float(s[b]),
                    "correct_order": bool(s[b] > s[a]),
                    "sincere_hostility": float(h[a]),
                    "sarcastic_hostility": float(h[b]),
                }
            )
    flags = model.meta["thresholds"]["sensitive"]
    return {
        "provenance": "Author-written diagnostics, not independently human-labeled.",
        "paired": pairs,
        "pairs_ranked_correctly": sum(x["correct_order"] for x in pairs),
        "cases": [
            {
                "case": r.group,
                "previous": r.previous,
                "reply": r.reply,
                "expected_sarcasm": r.sarcasm,
                "expected_implied_hostility": r.hostility,
                "sarcasm": float(a),
                "implied_hostility": float(b),
                "sarcasm_flag": bool(a >= flags["sarcasm"]),
                "hostility_flag": bool(b >= flags["hostility"]),
            }
            for r, a, b in zip(rows, s, h)
        ],
    }


def score(model, rows, blank=False):
    pairs = encode(
        model.tok,
        [r.reply for r in rows],
        ["" if blank else r.previous for r in rows],
        model.meta["max_length"],
    )
    logits = infer(model.net, pairs, model.device, 96)
    return calibrated(logits, model.meta["calibration"])


def rate(rows, probs, threshold, field):
    return {
        name: {"n": len(idx), "flag_rate": float(np.mean(probs[idx] >= threshold))}
        for name in sorted({field(r) for r in rows})
        for idx in [[i for i, r in enumerate(rows) if field(r) == name]]
    }


def evaluate(model_dir, data, device, challenge):
    m = Predictor(model_dir, device)
    if m.readout is not None:
        raise ValueError("Use python3 -m zhtone.domain_evaluate for v2")
    s = split_data(data, include_test=True)
    tv = [r for r in s["test"] if r.source == "cmma"]
    tox = [r for r in s["test"] if r.source == "toxicn"]
    train_pairs = {
        (norm(r.previous), norm(r.reply))
        for k in ["train", "select", "cal"]
        for r in s[k]
    }
    topic = topic_data(data / "to-sarcasm-test.json")
    earlier = topic_data(data / "to-sarcasm-train.json") + topic_data(
        data / "to-sarcasm-dev.json"
    )
    if {r.uid for r in earlier} & {r.uid for r in topic}:
        raise ValueError("Duplicate ToSarcasm context-reply pair across splits")
    train_pairs |= {(norm(r.previous), norm(r.reply)) for r in earlier}
    ts = m.meta["thresholds"]

    def both(y, p, field):
        return binary_metrics(np.asarray(y), p, {k: v[field] for k, v in ts.items()})

    e, p, _ = score(m, tv)
    en, pn, _ = score(m, tv, True)
    _, _, h = score(m, tox)
    _, q, _ = score(m, topic)
    ec = np.array([r.emotion for r in tv])
    sc = np.array([r.sarcasm for r in tv])
    hc = [r.hostility for r in tox]
    qy = [r.sarcasm for r in topic]
    return {
        "model_sha256": sha(Path(model_dir) / "model.safetensors"),
        "base": m.meta["base"],
        "parameters": m.meta["parameters"],
        "best_epoch": m.meta["best_epoch"],
        "cmma": {
            "conversations": len({r.group for r in tv}),
            "emotion": emotion_metrics(ec, e),
            "sarcasm": both(sc, p, "sarcasm"),
            "without_context_emotion": emotion_metrics(ec, en),
            "without_context_sarcasm": both(sc, pn, "sarcasm"),
            "matched_replies": matched(tv, p, train_pairs),
            "without_context_matched_replies": matched(tv, pn, train_pairs),
        },
        "tox_icn": {
            "implicit_expression": both(hc, h, "hostility"),
            "sensitive_by_expression": rate(
                tox, h, ts["sensitive"]["hostility"], lambda r: r.subtype
            ),
        },
        "tosarcasm": both(qy, q, "sarcasm"),
        "challenge": probe(m, challenge),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="artifacts/zh-tone")
    p.add_argument("--control")
    p.add_argument("--device", default="cpu")
    p.add_argument("--output", default="reports/evaluation.json")
    a = p.parse_args()
    torch.set_num_threads(4)
    root = Path("data/raw")
    verify_data(root)
    challenge = json.loads(Path("tests/challenge.json").read_text())
    report = {"model": evaluate(a.model, root, a.device, challenge)}
    if a.control:
        report["control"] = evaluate(a.control, root, a.device, challenge)
    write(a.output, report)
    for name, d in report.items():
        print(name, "emotion macro-F1", round(d["cmma"]["emotion"]["macro_f1"], 3))
        for field, k in [
            ("CMMA sarcasm", d["cmma"]["sarcasm"]),
            ("ToSarcasm", d["tosarcasm"]),
            ("ToxiCN implicit", d["tox_icn"]["implicit_expression"]),
        ]:
            v = k["sensitive"]
            print(
                field,
                {
                    n: round(v[n], 3)
                    for n in ["precision", "recall", "false_positive_rate"]
                },
            )
        print(
            "natural matched",
            d["cmma"]["matched_replies"],
            "authored",
            d["challenge"]["pairs_ranked_correctly"],
        )


if __name__ == "__main__":
    main()
