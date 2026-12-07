"""Report diagnostics versus v0.1, separate transfer examples and human-labeled benchmarks."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import BertConfig, BertForSequenceClassification

from scripts.fetch import sha, verify_base, verify_data
from scripts.fetch_ciron import verified as ciron_file

from .data import ciron, cmma, topic_data, toxicn
from .metrics import binary_metrics, emotion_metrics
from .model import Predictor, tokenizer
from .phrase_train import comments
from .revision_train import BASE, OUT, RAW, weibo
from .train import write


def read(name):
    return json.loads(Path("tests", name).read_text())


def one(m, t, p="", d=None, history=()):
    out = m.predict(t, p or None, domain=d, earlier=history)
    return {
        "top": max(out["emotions"], key=out["emotions"].get),
        "emotion": out["emotions"],
        "s": out.get("sarcasm_probability", out.get("irony_probability")),
        "h": out["implied_hostility_probability"],
        "sf": out["flags"].get("sarcasm", out["flags"].get("irony")),
        "hf": out["flags"]["implied_hostility"],
    }


def diagnostics(m):
    f = read("report-probes.json")
    x = read("revision-transfer.json")
    result = {}
    for k, rows in f.items():
        if k == "emotion":
            result[k] = [dict(expected=e, **one(m, t, p)) for e, t, p in rows]
        elif k in ("cold_pairs", "context_controls", "soft_jab_reconstructed_context"):
            result[k] = [one(m, t, p) for p, t in rows]
        elif k == "context_hostility":
            result[k] = [dict(expected=v, **one(m, t, p)) for p, t, v in rows]
        elif k == "standalone_hostility":
            result[k] = [dict(expected=v, **one(m, t)) for v, t in rows]
        elif k == "standalone_sarcasm":
            result[k] = [dict(expected=v, kind=g, **one(m, t)) for g, t, v in rows]
    result["transfer_emotion"] = [
        dict(expected=e, **one(m, t)) for e, t in x["emotion"]
    ]
    result["transfer_pairs"] = [
        [one(m, t, g), one(m, t, b)] for g, b, t in x["context"]
    ]
    result["transfer_standalone"] = [
        dict(kind=k, expected_s=s, expected_h=h, **one(m, t))
        for k, t, s, h in x["standalone"]
    ]
    result["history"] = [
        [one(m, t, p, "dialogue"), one(m, t, p, "dialogue", [h1, h2])]
        for h1, h2, p, t in x["paired_dialogue_history"]
    ]
    result["emoji"] = {
        t: [
            one(m, t + s)
            for s in ("", "🙂", "😊", "🎉", "𠀀", "[狗头]", "[微笑]", "[doge]")
        ]
        for t in (
            "谢谢你，真的太开心了",
            "恭喜你通过考试",
            "今天天气真好",
            "你可真厉害，什么都懂",
        )
    }
    bad = "我把生产数据库全删了。"
    filler = "上午大家都在例行开会，期间讨论了几份表格。" * 4
    result["long_context"] = [
        one(m, "那你可真棒啊", c) for c in (bad, bad + filler, filler + bad)
    ]
    return result


def bench(m):
    out = {}

    def em(name, rs, d):
        p, scores, _ = m.probabilities(
            [r.reply for r in rs],
            [r.previous for r in rs],
            d,
            [r.earlier for r in rs] if d == "dialogue" else None,
        )
        labels = np.asarray([r.emotion for r in rs])
        out[name] = emotion_metrics(labels, p)
        out[name]["confusion"] = (
            np.bincount(labels * 7 + p.argmax(1), minlength=49).reshape(7, 7).tolist()
        )
        if name == "CMMA":
            gold = np.array([r.sarcasm for r in rs])
            out["CMMA_sarcasm"] = binary_metrics(
                gold,
                scores,
                {
                    k: m.thresholds(pf, d)["sarcasm"]
                    for k, pf in (("default", None), ("balanced", "balanced"))
                },
            )
            ix = gold == 1
            out["CMMA_sarcastic_emotion"] = emotion_metrics(labels[ix], p[ix])
            out["CMMA_sarcastic_emotion"]["gold_joy_n"] = int((labels[ix] == 1).sum())
            out["CMMA_sarcastic_emotion"]["predicted_joy_n"] = int(
                (p[ix].argmax(1) == 1).sum()
            )

    em("NLPCC", weibo()["test"], "standalone")
    em("CMMA", cmma(RAW / "test.csv"), "dialogue")
    for name, items, d, task in [
        (
            "ToSarcasm",
            [
                (r.reply, r.previous, r.sarcasm)
                for r in topic_data(RAW / "to-sarcasm-test.json")
            ],
            "social",
            "sarcasm",
        ),
        (
            "Ciron_irony",
            [(r.reply, "", r.sarcasm) for r in ciron(ciron_file(RAW, "test"))],
            "weibo-irony",
            "sarcasm",
        ),
        (
            "Comment1000",
            [(t, "", y) for t, y in comments("1000_for_test.csv")],
            "standalone",
            "sarcasm",
        ),
        (
            "ToxiCN",
            [(r.reply, "", r.hostility) for r in toxicn(RAW / "tox-test.json")],
            "standalone",
            "hostility",
        ),
    ]:
        ts, ps, ys = zip(*items)
        _, s, h = m.probabilities(ts, ps, d)
        out[name] = binary_metrics(
            np.array(ys),
            s if task == "sarcasm" else h,
            {
                k: m.thresholds(p, d)[task]
                for k, p in (
                    ("default", None),
                    ("balanced", "balanced"),
                    ("sensitive", "sensitive"),
                )
            },
        )
    return out


def upstream():
    src = Path("data/base")
    verify_base(src)
    c = BertConfig.from_json_file(str(src / "config.json"))
    model = BertForSequenceClassification(c)
    w = torch.load(src / "pytorch_model.bin", weights_only=True, map_location="cpu")
    w.pop(
        "bert.embeddings.position_ids", None
    )  # deterministic buffer in newer Transformers
    model.load_state_dict(w, strict=True)
    model.eval()
    tok = tokenizer(src)
    items = read("report-probes.json")["emotion"]
    with torch.inference_mode():
        p = model(
            **tok([t for _, t, _ in items], padding=True, return_tensors="pt")
        ).logits
    mapping = {
        "愤怒": "anger",
        "厌恶": "disgust",
        "恐惧": "fear",
        "高兴": "joy",
        "喜好": "like",
        "悲伤": "sadness",
        "惊讶": "surprise",
    }
    pred = [mapping[c.id2label[i]] for i in p.argmax(1).tolist()]
    return {
        "top": pred,
        "correct": sum(e == v for (e, _, _), v in zip(items, pred)),
        "inputs": "reply only, original seven labels including like, no neutral class",
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, default=OUT)
    p.add_argument("--output", default="reports/revision-v02.json")
    p.add_argument("--probes-only", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(4)
    if not a.probes_only:
        verify_data(RAW)
    out = {"upstream": upstream()}
    for n, folder in (("v0.1", BASE), ("v0.2", a.model)):
        model = Predictor(folder)
        out[n] = {
            "probes": diagnostics(model),
            "metadata_sha256": sha(folder / "metadata.json"),
            "parameters": model.meta["parameters"],
        }
        if not a.probes_only:
            out[n]["benchmarks"] = bench(model)
    write(a.output, out)
    print("Saved", a.output)


if __name__ == "__main__":
    main()
