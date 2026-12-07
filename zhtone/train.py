import argparse
import json
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F
from transformers import BertConfig

from .data import LABELS, split_data, topic_data
from .examples import augmentation
from .metrics import binary_metrics, emotion_metrics, fit_calibration, thresholds
from .model import (
    MAX_LEN,
    JointModel,
    batch,
    calibrated,
    encode,
    export_config,
    tokenizer,
)


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".part")
    temp.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temp.replace(path)


def prep(tok, rows):
    return encode(tok, [r.reply for r in rows], [r.previous for r in rows]), np.array(
        [(r.emotion, r.sarcasm, r.hostility) for r in rows], dtype="int64"
    )


def buckets(pairs, order, bs, shuffle=False, rng=None):
    chunks = []
    for start in range(0, len(order), bs * 12):
        pack = sorted(order[start : start + bs * 12], key=lambda i: len(pairs[i][0]))
        chunks.extend(pack[k : k + bs] for k in range(0, len(pack), bs))
    if shuffle:
        rng.shuffle(chunks)
    return chunks


@torch.inference_mode()
def infer(net, pairs, device, bs):
    net.eval()
    v = np.empty((len(pairs), 9), dtype=np.float64)
    for idx in buckets(pairs, np.arange(len(pairs)), bs):
        v[idx] = net(*batch([pairs[i] for i in idx], device)).cpu().float().numpy()
    return v


def run(a):
    from scripts.fetch import verify_base, verify_data

    d = Path(a.base)
    dst = Path(a.out)
    dst.mkdir(parents=True, exist_ok=True)
    origin = verify_base(d)
    verify_data(Path(a.data), include_test=False)
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    device = (
        a.device
        if a.device != "auto"
        else (
            "mps"
            if torch.backends.mps.is_available()
            else "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )
    )
    torch.set_num_threads(4)
    t0 = time.monotonic()
    print("Training on", device, "from", origin, flush=True)
    tok = tokenizer(d)
    cfg = BertConfig.from_json_file(str(d / "config.json"))
    net = JointModel(cfg)
    weights = torch.load(d / "pytorch_model.bin", weights_only=True, map_location="cpu")
    enc = {
        k[5:]: v
        for k, v in weights.items()
        if k.startswith("bert.") and k[5:] in net.bert.state_dict()
    }
    net.bert.load_state_dict(enc, strict=True)
    del weights, enc
    net.to(device)
    # Preserve the original conversation boundaries in train, model selection, and calibration.
    split = split_data(a.data)
    train = split["train"]
    extra = augmentation() if a.augment_repeats else []
    if a.topic_training:
        train = train + topic_data(Path(a.data) / "to-sarcasm-train.json")
    topic_dev = topic_data(Path(a.data) / "to-sarcasm-dev.json")
    if topic_dev:
        tx, ty = prep(tok, topic_dev)
    x, y = prep(tok, train + extra)
    sx, sy = prep(tok, split["select"])
    cx, cy = prep(tok, split["cal"])
    print(
        "Source-labeled training rows",
        len(train),
        "unique authored training rows",
        len(extra),
        "selection",
        len(sx),
        "calibration",
        len(cx),
        flush=True,
    )
    # Modest minority upweighting helps recall. Calibrate on untouched natural examples.
    freq = np.bincount(y[y[:, 0] >= 0, 0], minlength=7)
    ew = torch.tensor((freq.max() / freq) ** 0.4, dtype=torch.float32, device=device)
    pos = torch.tensor([2.0, 2.0], device=device)
    opt = torch.optim.AdamW(
        [
            {"params": net.bert.parameters(), "lr": a.lr},
            {
                "params": list(net.combine.parameters()) + list(net.head.parameters()),
                "lr": a.lr * 4,
            },
        ],
        weight_decay=0.015,
    )
    rng = np.random.default_rng(a.seed)
    trace = []
    best = -1.0
    bestepoch = 0
    epoch_pat = np.r_[
        np.arange(len(train)), np.tile(np.arange(len(train), len(x)), a.augment_repeats)
    ].astype(int)
    total = a.epochs * int(np.ceil(len(epoch_pat) / a.batch_size))
    step = 0
    for ep in range(1, a.epochs + 1):
        net.train()
        order = rng.permutation(epoch_pat)
        running = 0.0
        batches = buckets(x, order, a.batch_size, True, rng)
        for bi, idx in enumerate(batches):
            step += 1
            warm = max(1, total // 15)
            factor = min(step / warm, 1.0) * (
                0.25 + 0.75 * (1 - max(0, step - warm) / max(1, total - warm))
            )
            for g, mult in zip(opt.param_groups, [1, 4]):
                g["lr"] = a.lr * factor * mult
            target = torch.from_numpy(y[idx]).to(device)
            opt.zero_grad(set_to_none=True)
            v = net(*batch([x[i] for i in idx], device))
            # Mask unknown labels instead of inventing negatives across corpora.
            em = F.cross_entropy(
                v[:, :7], target[:, 0], weight=ew, ignore_index=-1, reduction="none"
            )
            l = em.sum() / (
                ew[target[:, 0].clamp(min=0)] * (target[:, 0] >= 0)
            ).sum().clamp(min=1)
            b = target[:, 1:]
            valid = (b >= 0).to(v.dtype)
            binary = F.binary_cross_entropy_with_logits(
                v[:, 7:], b.clamp(min=0).float(), pos_weight=pos, reduction="none"
            )
            l = l + ((binary * valid).sum(0) / valid.sum(0).clamp(min=1)).sum()
            l.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            running += l.item()
            if (bi + 1) % 100 == 0:
                print(
                    f"epoch {ep}/{a.epochs}, batch {bi + 1}/{len(batches)}, loss {running / (bi + 1):.3f}",
                    flush=True,
                )
        v = infer(net, sx, device, a.batch_size)
        e, s, h = calibrated(
            v, {"temperature": 1.0, "sarcasm": [1.0, 0.0], "hostility": [1.0, 0.0]}
        )
        m = sy[:, 0] >= 0
        emo = emotion_metrics(sy[m, 0], e[m])["macro_f1"]
        aps = []
        for j, p in [(1, s), (2, h)]:
            m = sy[:, j] >= 0
            aps.append(binary_metrics(sy[m, j], p[m], {})["average_precision"])
        topic_ap = None
        if topic_dev:
            from scipy.special import expit

            tv = infer(net, tx, device, a.batch_size)
            topic_ap = binary_metrics(ty[:, 1], expit(tv[:, 7]), {})[
                "average_precision"
            ]
        score = np.mean([emo, aps[1], (aps[0] + topic_ap) / 2 if topic_dev else aps[0]])
        rec = {
            "epoch": ep,
            "loss": running / len(batches),
            "emotion_macro_f1": emo,
            "sarcasm_ap": aps[0],
            "hostility_ap": aps[1],
            "topic_sarcasm_ap": topic_ap,
            "score": float(score),
        }
        trace.append(rec)
        print("Selection", json.dumps(rec), flush=True)
        if score > best:
            best = score
            bestepoch = ep
            save_file(
                {k: t.cpu().contiguous() for k, t in net.state_dict().items()},
                str(dst / "model.safetensors.part"),
            )
            (dst / "model.safetensors.part").replace(dst / "model.safetensors")
        write(dst / "selection.json", trace)
    net.load_state_dict(load_file(str(dst / "model.safetensors")))
    v = infer(net, cx, device, a.batch_size)
    cal = fit_calibration(v, cy)
    _, s, h = calibrated(v, cal)
    th = {"balanced": {}, "sensitive": {}}
    for j, name, p in [(1, "sarcasm", s), (2, "hostility", h)]:
        m = cy[:, j] >= 0
        b, hv = thresholds(p[m], cy[m, j])
        th["balanced"][name] = b
        th["sensitive"][name] = hv
    export_config(d / "config.json", dst / "config.json")
    shutil.copyfile(d / "vocab.txt", dst / "vocab.txt")
    meta = {
        "format_version": 1,
        "base": origin,
        "labels": list(LABELS),
        "parameters": sum(p.numel() for p in net.parameters()),
        "max_length": MAX_LEN,
        "best_epoch": bestepoch,
        "calibration": cal,
        "thresholds": th,
        "training": vars(a),
        "device": device,
        "training_seconds": round(time.monotonic() - t0, 1),
        "selection_history": trace,
        "train_rows": len(train),
        "manual_augmentation_unique": len(extra),
        "selection_rows": len(sx),
        "calibration_rows": len(cx),
    }
    write(dst / "metadata.json", meta)
    print("Saved checkpoint", dst, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="data/base")
    p.add_argument("--data", default="data/raw")
    p.add_argument("--topic-training", action="store_true")
    p.add_argument("--out", default="artifacts/zh-tone")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--seed", type=int, default=37)
    p.add_argument("--lr", type=float, default=7e-5)
    p.add_argument("--augment-repeats", type=int, default=5)
    p.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    args = p.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.augment_repeats < 0:
        p.error("Invalid training dimensions")
    run(args)
