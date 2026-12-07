"""Render the study's result tables from the saved model/evaluation artifacts."""

import argparse
import json
from pathlib import Path

MODELS = {
    "v0.3": "v0.3 recalibrated",
    "frozen-20261206": "Frozen",
    "partial-20261206": "Final block",
    "full-20261206": "Full",
    "frozen-1729": "Frozen, repeat",
    "partial-1729": "Final block, repeat",
    "full-1729": "Full, repeat",
}


def pct(x):
    return f"{100 * x:.2f}%"


def counts(m):
    return (
        f"{m['tp']}/{m['tp'] + m['fn']} ({pct(m['recall'])})",
        f"{m['fp']}/{m['tn'] + m['fp']} ({pct(m['false_positive_rate'])})",
    )


def results(data):
    models = data["models"]
    a = []
    for tt, pol, d in [
        (
            "Primary operating points on the ten unseen CCAC topics",
            "cuts",
            "ccac_unseen",
        ),
        (
            "Secondary operating points without the safety margin",
            "nominal_cuts",
            "ccac_unseen",
        ),
        (
            "Transfer to the historical ToSarcasm official test",
            "cuts",
            "tosarcasm_official",
        ),
    ]:
        a += [
            "## " + tt,
            "",
            "| Model | Recall at 10% target | False positives | Recall at 3% target | False positives |",
            "|---|---:|---:|---:|---:|",
        ]
        for name, pretty in MODELS.items():
            m = models[name][d][pol]
            a.append(
                "| "
                + " | ".join([pretty, *counts(m["10pct"]), *counts(m["3pct"])])
                + " |"
            )
        a.append("")
    a += [
        "## Topic variation and training stability",
        "",
        "The following 95% percentile intervals resample whole test topics. Only ten topics were available. The final columns count topics whose own false-positive rate was at or above its target.",
        "",
        "| Primary model | 10% target FPR interval | 3% target FPR interval | Topics over 10% | Topics over 3% | ROC AUC |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, pretty in list(MODELS.items())[:4]:
        mm = models[name]["ccac_unseen"]
        m = mm["cuts"]
        a.append(
            "| "
            + " | ".join(
                [
                    pretty,
                    *[
                        "–".join(pct(v) for v in m[k]["topic_boot95"]["fpr"])
                        for k in ("10pct", "3pct")
                    ],
                    *[f"{m[k]['topics_exceeding_cap']}/10" for k in ("10pct", "3pct")],
                    f"{mm['auc']:.3f}",
                ]
            )
            + " |"
        )
    a += [
        "",
        "Paired changes in recall use the same resampled topics for both models and their separately locked cutoffs. Intervals are in percentage points.",
        "",
        "| Primary comparison | 10% target | 3% target |",
        "|---|---:|---:|",
    ]
    cs = data["primary_paired_recall_and_fpr_differences95"]
    for name in cs["10pct"]:
        a.append(
            "| "
            + name.replace("-20261206", "")
            + " | "
            + " | ".join(
                " to ".join(f"{100 * v:+.2f}" for v in cs[k][name]["recall"])
                for k in ["10pct", "3pct"]
            )
            + " |"
        )
    return "\n".join(a) + "\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "results", type=Path, nargs="?", default=Path("reports/encoder-comparison.json")
    )
    args = p.parse_args()
    print(results(json.loads(args.results.read_text())))
