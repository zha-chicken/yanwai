"""Evaluate private, human-labeled chat CSVs locally. No fitting or external calls."""

import argparse
import csv

import numpy as np

from .data import LABELS, Row
from .evaluate import matched
from .metrics import binary_metrics, emotion_metrics, summary
from .model import DEFAULT_MODEL, Predictor
from .train import write


def audit(path, model_folder, domain=None):
    if domain == "weibo-irony":
        raise ValueError("This audit expects sarcasm labels, not irony labels")
    rows = []
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        columns = set(reader.fieldnames or [])
        if not {"conversation_id", "reply"}.issubset(
            columns
        ) or not columns.intersection({"emotion", "sarcasm", "implied_hostility"}):
            raise ValueError(
                "Supply conversation_id, reply, and at least one label column"
            )
        for i, x in enumerate(reader, 2):
            if not x["conversation_id"].strip() or not x["reply"].strip():
                raise ValueError(f"Row {i} needs conversation_id and reply")
            try:
                emotion = (
                    LABELS.index(x["emotion"].strip())
                    if x.get("emotion", "").strip()
                    else -1
                )
                binary = {"": -1, "0": 0, "1": 1}
                rows.append(
                    Row(
                        x.get("previous", ""),
                        x["reply"],
                        emotion,
                        binary[x.get("sarcasm", "").strip()],
                        binary[x.get("implied_hostility", "").strip()],
                        "private",
                        x["conversation_id"],
                        str(i),
                        earlier=tuple(
                            x[k]
                            for k in ("earlier_1", "earlier_2")
                            if x.get(k, "").strip()
                        ),
                    )
                )
            except (ValueError, KeyError) as exc:
                raise ValueError(f"Invalid label at row {i}") from exc
    if not rows:
        raise ValueError("Empty evaluation CSV")
    model = Predictor(model_folder)
    e, s, h = model.probabilities(
        [r.reply for r in rows],
        [r.previous for r in rows],
        domain,
        [r.earlier for r in rows],
    )
    routes = [model.domain_for(domain, r.previous) for r in rows]
    if len(set(routes)) == 1:
        return summarize(rows, model, routes[0], e, s, h)
    per_domain = {}
    for d in dict.fromkeys(routes):
        ix = [i for i, r in enumerate(routes) if r == d]
        per_domain[d] = summarize([rows[i] for i in ix], model, d, e[ix], s[ix], h[ix])
    return {
        "sarcasm_domain": "mixed",
        "rows": len(rows),
        "conversations": len({r.group for r in rows}),
        "scores_only": True,
        "by_domain": per_domain,
    }


def summarize(rows, model, domain, e, s, h):
    y = np.array([(r.emotion, r.sarcasm, r.hostility) for r in rows])
    report = {
        "sarcasm_domain": domain or "legacy",
        "rows": len(rows),
        "conversations": len({r.group for r in rows}),
        "scores_only": True,
    }
    if domain == "standalone":
        from .phrases import wording

        report["sarcasm_needs_context"] = sum(
            (wording(r.reply) or {}).get("reading") == "ambiguous" for r in rows
        )
    if (y[:, 0] >= 0).any():
        m = y[:, 0] >= 0
        report["emotion"] = emotion_metrics(y[m, 0], e[m])
    for j, name, pr in ((1, "sarcasm", s), (2, "hostility", h)):
        m = y[:, j] >= 0
        if not m.any():
            continue
        th = {k: model.thresholds(k, domain)[name] for k in ("sensitive", "balanced")}
        th["default"] = model.thresholds(None, domain)[name]
        if len(set(y[m, j])) < 2:
            report[name] = {
                "n": int(m.sum()),
                **{
                    k: {
                        field: value
                        for field, value in summary(y[m, j], pr[m], t).items()
                        if field
                        in (
                            ("threshold", "fp", "tn", "false_positive_rate")
                            if y[m, j][0] == 0
                            else ("threshold", "tp", "fn", "recall")
                        )
                    }
                    for k, t in th.items()
                },
                "warning": "Both positive and negative examples required for discrimination metrics",
            }
        else:
            report[name] = binary_metrics(y[m, j], pr[m], th)
    sr = [r for r in rows if r.sarcasm >= 0]
    report["same_reply_across_chats"] = matched(sr, s[y[:, 1] >= 0], set())
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--output", default="reports/private-chat-audit.json")
    p.add_argument("--domain", choices=["social", "dialogue", "standalone"])
    a = p.parse_args()
    write(a.output, audit(a.csv, a.model, a.domain))
    print("Aggregate metrics saved to", a.output)


if __name__ == "__main__":
    main()
