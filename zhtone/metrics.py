import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import logsumexp
from scipy.stats import rankdata


def fit_calibration(v, y):
    out = {}
    m = y[:, 0] >= 0
    a = v[m, :7]
    t = y[m, 0]

    def nll(temp):
        z = a / temp
        return (logsumexp(z, axis=1) - z[np.arange(len(z)), t]).mean()

    out["temperature"] = float(
        minimize_scalar(nll, bounds=(0.25, 8), method="bounded").x
    )
    for j, name in [(1, "sarcasm"), (2, "hostility")]:
        m = y[:, j] >= 0
        x = v[m, 6 + j]
        t = y[m, j]

        def loss(ab, x=x, t=t):
            z = x * ab[0] + ab[1]
            return np.mean(np.logaddexp(0, z) - t * z)

        out[name] = minimize(
            loss, [1.0, 0.0], bounds=[(0.01, 10), (-12, 12)], method="L-BFGS-B"
        ).x.tolist()
    return out


def reliability(c, good, n=10):
    bins = np.minimum((c * n).astype(int), n - 1)
    return float(
        sum(abs((good[bins == i] - c[bins == i]).sum()) for i in range(n)) / len(c)
    )


def summary(y, p, t):
    pred = p >= t
    true = y.astype(bool)
    tp = int((pred & true).sum())
    fp = int((pred & ~true).sum())
    fn = int((~pred & true).sum())
    tn = len(y) - tp - fp - fn
    return {
        "threshold": float(t),
        "precision": tp / max(1, tp + fp),
        "recall": tp / max(1, tp + fn),
        "f1": 2 * tp / max(1, 2 * tp + fp + fn),
        "false_positive_rate": fp / max(1, fp + tn),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def thresholds(p, y):
    """Fit balanced F1 and a high-recall threshold with up to 8 extra validation false alarms per 100 negatives."""
    scores = [summary(y, p, t) for t in np.unique(np.r_[p, 1.0])]
    b = max(scores, key=lambda s: (s["f1"], s["precision"]))
    candidates = [
        s
        for s in scores
        if s["threshold"] <= b["threshold"]
        and s["false_positive_rate"] <= min(1.0, b["false_positive_rate"] + 0.08)
    ]
    h = max(candidates, key=lambda s: (s["recall"], s["precision"]))
    return b["threshold"], h["threshold"]


def binary_metrics(y, p, limits):
    # Group ties to avoid optimistic average precision.
    order = np.argsort(-p, kind="stable")
    ps = p[order]
    ts = y[order]
    end = np.r_[ps[:-1] != ps[1:], True]
    tp = np.cumsum(ts)[end]
    ii = np.arange(1, len(ts) + 1)[end]
    pos = y.sum()
    neg = len(y) - pos
    auc = (rankdata(p)[y == 1].sum() - pos * (pos + 1) / 2) / max(1, pos * neg)
    return {
        "n": len(y),
        "prevalence": float(y.mean()),
        "brier": float(np.mean((p - y) ** 2)),
        "ece10": reliability(p, y),
        "average_precision": float(
            np.sum(np.diff(np.r_[0, tp]) * tp / ii) / max(1, pos)
        ),
        "roc_auc": float(auc),
        "at_0.5": summary(y, p, 0.5),
        **{k: summary(y, p, t) for k, t in limits.items()},
    }


def emotion_metrics(y, p):
    from .data import LABELS

    jp = p.argmax(1)
    pred = np.eye(len(LABELS))[jp]
    ss = {
        n: summary((y == i).astype(int), pred[:, i], 0.5)["f1"]
        for i, n in enumerate(LABELS)
    }
    return {
        "n": len(y),
        "accuracy": float(np.mean(y == jp)),
        "macro_f1": float(np.mean(list(ss.values()))),
        "per_class_f1": ss,
        "ece10": reliability(p.max(1), jp == y),
        "nll": float(-np.log(p[np.arange(len(y)), y].clip(1e-12)).mean()),
    }
