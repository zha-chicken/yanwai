"""Controlled comparison of encoder adaptation on natural Chinese topic/reply pairs."""

import argparse
import hashlib
import json
import os
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from torch import nn
from torch.nn import functional as F

from scripts.fetch import sha
from scripts.fetch_ccac_social import HASHES, REV, verified

from .data import ciron, cmma, norm, topic_data, toxicn
from .metrics import summary
from .model import Predictor, batch
from .phrase_train import comments
from .revision import clean, pack
from .revision_train import weibo
from .train import buckets, write

BASE = Path("artifacts/v0.3")
OUT = Path("runs/ccac-encoder-comparison")
MODES = ("frozen", "partial", "full")
SEEDS = (20261206, 1729)
TARGETS = {"10pct": 0.10, "3pct": 0.03}
EPOCHS = 4
BS = 64


def key(x):
    return "".join(c for c in norm(x) if c.isalnum())


def h(x):
    return hashlib.sha256(x.encode()).hexdigest()


def topics_partition(titles):
    ordered = sorted(
        titles, key=lambda k: h("ccac-topic-generalization-v1/" + key(titles[k]))
    )
    if len(ordered) != 40 or len({key(x) for x in titles.values()}) != 40:
        raise ValueError("Expected forty distinct event titles")
    return {
        n: sorted(g)
        for n, g in zip(
            ("train", "select", "cal", "test"),
            (ordered[:17], ordered[17:22], ordered[22:30], ordered[30:]),
        )
    }


def previous_corpora():
    raw = Path("data/raw")
    past = set()
    topics = set()
    for split in ("train", "dev", "test"):
        rs = topic_data(raw / f"to-sarcasm-{split}.json")
        topics.update(key(r.previous) for r in rs)
        for rs2 in (rs, cmma(raw / f"{split}.csv"), ciron(raw / f"ciron-{split}.tsv")):
            past.update(key(r.reply) for r in rs2)
    for f in ("tox-train.json", "tox-test.json"):
        past.update(key(r.reply) for r in toxicn(raw / f))
    for f in ("1000_for_test.csv", "emoji_comments.csv"):
        past.update(key(t) for t, _ in comments(f))
    for rs in weibo().values():
        past.update(key(r.reply) for r in rs)
    return past, topics


def dataset():
    titles = {
        r["topicId"]: r["topicTitle"].strip()
        for r in json.loads(verified("train_topic.json").read_text())
    }
    parts = topics_partition(titles)
    past, old_topics = previous_corpora()
    if old_topics & {key(t) for t in titles.values()}:
        raise ValueError("A historical social headline overlaps CCAC")
    src = json.loads(verified("train.json").read_text())
    groups = defaultdict(set)
    for r in src:
        if r["isSarcasm"] not in (0, 1) or r["topicId"] not in titles:
            raise ValueError("Bad source row")
        groups[key(r["review"])].add((r["topicId"], r["isSarcasm"]))
    ids = {i: p for p, ii in parts.items() for i in ii}
    seen = set()
    splits = {k: [] for k in parts}
    skipped = Counter()
    for r in src:
        i, y, t = r["topicId"], r["isSarcasm"], r["review"].strip()
        k = key(t)
        why = (
            "empty"
            if not k
            else "historical_reply"
            if k in past
            else "cross_topic_or_conflict"
            if len(groups[k]) > 1
            else "duplicate"
            if k in seen
            else None
        )
        if why:
            skipped[why] += 1
            continue
        seen.add(k)
        splits[ids[i]].append((i, titles[i], t, y))
    return splits, {
        "revision": REV,
        "inputs": HASHES,
        "source_rows": len(src),
        "discarded": dict(skipped),
        "topic_ids": parts,
        "sets": {
            p: {
                "n": len(rs),
                "labels": dict(Counter(r[3] for r in rs)),
                "ordered_fingerprint": h(
                    "\n".join(
                        h(key(r[1]) + "\n" + key(r[2])) + ":" + str(r[3]) for r in rs
                    )
                ),
            }
            for p, rs in splits.items()
        },
    }


def fields(rows):
    return (
        [r[2] for r in rows],
        [r[1] for r in rows],
        np.array([r[3] for r in rows]),
        np.array([r[0] for r in rows]),
    )


def pairs(m, rows):
    t, p, _, _ = fields(rows)
    return pack(
        m.tok, [clean(x)[0] for x in t], [clean(x)[0] for x in p], [()] * len(t), 128
    )


def social_net(ref, mode):
    net = ref.net
    layer = nn.Linear(net.head.in_features, 1)
    with torch.no_grad():
        layer.weight.copy_(net.head.weight[7:8])
        layer.bias.copy_(net.head.bias[7:8])
    net.head = layer
    net.bert.requires_grad_(mode == "full")
    if mode == "partial":
        net.bert.encoder.layer[-1].requires_grad_(True)
    return net


def minibatch(x, ix, device):
    ids, typ, att = batch([x[i] for i in ix], "cpu")
    extra = (-ids.shape[1]) % 16
    return tuple(F.pad(a, (0, extra)).to(device) for a in (ids, typ, att))


@torch.inference_mode()
def infer(net, x, device):
    net.eval()
    out = np.empty(len(x), np.float64)
    for idx in buckets(x, np.arange(len(x)), 96):
        out[idx] = net(*minibatch(x, idx, device)).flatten().cpu().numpy()
    return out


def low_auc(y, s):
    # Normalized trapezoidal partial ROC area, treating tied scores as a block.
    order = np.argsort(-s, kind="stable")
    ys = y[order]
    end = np.r_[s[order][:-1] != s[order][1:], True]
    f = np.r_[0, np.cumsum(1 - ys)[end] / sum(1 - y)]
    t = np.r_[0, np.cumsum(ys)[end] / sum(y)]

    def area(q):
        i = np.searchsorted(f, q, "right")
        xs, ys = np.r_[f[:i], q], np.r_[t[:i], np.interp(q, f, t)]
        return float(np.sum(np.diff(xs) * (ys[1:] + ys[:-1]) / 2.0) / q)

    return float(np.mean([area(q) for q in TARGETS.values()]))


def lock_thresholds(s, y, g):
    """Thresholds calibrated without test data. Scores can be probabilities or logits."""
    labels = np.unique(g)
    negatives = [s[(g == t) & (y == 0)] for t in labels]
    if any(len(a) == 0 for a in negatives):
        raise ValueError("Need negatives in each calibration topic")

    def boundary(a, q):
        d = np.sort(a)[::-1]
        return float(
            np.nextafter(d[min(len(d) - 1, int(np.floor(q * len(d))))], np.inf)
        )

    rng = np.random.default_rng(819)
    samples = rng.integers(len(labels), size=(600, len(labels)))
    result = {}
    for label, q in TARGETS.items():
        # Margin for new topics and for finite negative samples. Worst of two development statistics.
        base = boundary(np.concatenate(negatives), 0.75 * q)
        boots = [
            boundary(np.concatenate([negatives[i] for i in row]), q) for row in samples
        ]
        result[label] = max(base, float(np.quantile(boots, 0.95, method="higher")))
    return result


def snapshot(net):
    return {
        k: v.detach().cpu().contiguous().clone() for k, v in net.state_dict().items()
    }


def fit(mode, seed, rows, cal, select, out, device):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    if device == "mps":
        torch.mps.manual_seed(seed)
    ref = Predictor(BASE)
    x, va, ca = (pairs(ref, r) for r in (rows, select, cal))
    net = social_net(ref, mode)
    start = snapshot(net)
    trainable = {k for k, p in net.named_parameters() if p.requires_grad}
    count = sum(p.numel() for p in net.parameters() if p.requires_grad)
    total = sum(p.numel() for p in net.parameters())
    net.to(device)
    enc = [p for p in net.bert.parameters() if p.requires_grad]
    head = list(net.combine.parameters()) + list(net.head.parameters())
    opt = torch.optim.AdamW(
        [{"params": head, "lr": 0.00030}]
        + ([{"params": enc, "lr": 0.000025}] if enc else []),
        weight_decay=0.01,
    )
    _, _, y, g = fields(rows)
    _, _, vy, _ = fields(select)
    count_by = Counter(zip(g, y))
    weights = np.array(
        [len(y) / (len(count_by) * count_by[i, j]) for i, j in zip(g, y)]
    )
    yt = torch.tensor(y, dtype=torch.float32, device=device)
    wt = torch.tensor(weights, dtype=torch.float32, device=device)
    trace = []
    best = -np.inf
    rng = np.random.default_rng(seed)
    for epoch in range(1, EPOCHS + 1):
        net.train()
        batches = buckets(x, rng.permutation(len(x)), BS, True, rng)
        loss_sum = 0.0
        for idx in batches:
            opt.zero_grad(set_to_none=True)
            ix = torch.tensor(idx, device=device)
            z = net(*minibatch(x, idx, device)).flatten()
            loss = (
                F.binary_cross_entropy_with_logits(z, yt[ix], reduction="none") * wt[ix]
            ).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in net.parameters() if p.requires_grad], 1.0
            )
            opt.step()
            loss_sum += float(loss.detach().cpu()) * len(idx)
        score = low_auc(vy, infer(net, va, device))
        trace.append(
            {"epoch": epoch, "loss": loss_sum / len(x), "selection_low_auc": score}
        )
        print(mode, seed, "epoch", epoch, trace[-1], flush=True)
        if score > best:
            best = score
            best_epoch = epoch
            state = snapshot(net)
    changed = [k for k in state if not torch.equal(start[k], state[k])]
    if set(changed) - trainable or not any(k.startswith("combine.") for k in changed):
        raise ValueError("Invalid frozen parameters")
    layers = sorted(
        {int(k.split(".")[3]) for k in changed if k.startswith("bert.encoder.layer.")}
    )
    if layers != {"frozen": [], "partial": [3], "full": [0, 1, 2, 3]}[mode]:
        raise ValueError("Unexpected changed blocks")
    if any(k.startswith("bert.embeddings.") for k in changed) != (mode == "full"):
        raise ValueError("Unexpected embedding updates")
    folder = out / f"{mode}-{seed}"
    folder.mkdir()
    save_file(state, str(folder / "social.safetensors"))
    net.to("cpu")
    net.load_state_dict(state, strict=True)
    cy, cg = fields(cal)[2:]
    cs = infer(net, ca, "cpu")
    cuts = lock_thresholds(cs, cy, cg)
    info = {
        "mode": mode,
        "seed": seed,
        "total_parameters": total,
        "trainable_parameters": count,
        "updated_encoder_blocks": layers,
        "updated_tensors": len(changed),
        "selected_epoch": best_epoch,
        "trace": trace,
        "thresholds": cuts,
        "calibration": {k: summary(cy, cs, t) for k, t in cuts.items()},
        "sha256": sha(folder / "social.safetensors"),
    }
    write(folder / "fit.json", info)
    print("Locked", mode, seed, cuts, flush=True)


def run(out, device):
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    splits, manifest = dataset()
    write(out / "split.json", manifest)
    print(
        "Training on",
        device,
        "TTY",
        os.ttyname(0) if os.isatty(0) else None,
        "process group",
        os.getpgrp(),
        "foreground group",
        os.tcgetpgrp(0) if os.isatty(0) else None,
        flush=True,
    )
    ref = Predictor(BASE)
    cal = splits["cal"]
    ct, cp, cy, cg = fields(cal)
    cs = ref.probabilities(ct, cp, "social")[1]
    cth = lock_thresholds(cs, cy, cg)
    write(
        out / "baseline.json",
        {
            "thresholds": cth,
            "shipped": ref.thresholds(None, "social")["sarcasm"],
            "calibration": {k: summary(cy, cs, t) for k, t in cth.items()},
        },
    )
    print(
        "rows",
        {k: len(r) for k, r in splits.items()},
        "baseline locked",
        cth,
        flush=True,
    )
    for seed in SEEDS:
        for mode in MODES:
            fit(mode, seed, splits["train"], cal, splits["select"], out, device)
    write(
        out / "locked.json",
        {
            "seeds": SEEDS,
            "modes": MODES,
            "epochs": EPOCHS,
            "primary_seed": SEEDS[0],
            "complete": True,
        },
    )
    print("All six fits locked", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument(
        "--device", default="mps" if torch.backends.mps.is_available() else "cpu"
    )
    a = p.parse_args()
    torch.set_num_threads(4)
    run(a.out, a.device)
