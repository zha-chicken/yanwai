"""Generate publication-grade bilingual HuggingFace Model Cards (README.md) for the yanwai-v8 family."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict

MODEL_META: Dict[str, Dict[str, str]] = {
    "yanwai-v8": {
        "title": "言外 Yanwai v8 (Flagship 24L)",
        "base_model": "hfl/chinese-roberta-wwm-ext-large",
        "params": "344.9M (24L, h=1024)",
        "tier": "Flagship Cloud / Highest Accuracy (Born-Again Dual-Teacher KD)",
        "onnx_note": "Recommended for GPU / server inference; for CPU/edge see `yanwai-v8-lite`, `yanwai-v8-mini`, or `yanwai-v8-tiny`.",
        "highlights_zh": (
            "- **外部零样本 `SCCD social_thread` 全网暴 AUC `0.8691`**（`AP 0.7111`、`BestF1 0.6690`、隐性网暴 **`0.7835`**、会话严重度相关性 **`ρ = 0.8007`** 首次突破 `0.80`）\n"
            "- **对抗伪装 `ToxiCloakCN` 严格未见集 (`N=1,149`)**：关键词谐音 **`0.8744`**（全家族新高）、全句谐音 **`0.8305`**、Emoji 伪装 **`0.9075 / 0.8668`**\n"
            "- **74 题实测盲测集 `69/74 (93.2%)`**；短文本明骂中文 `13/13`、短文本良性 `10/10` (`0` 误报)、日常 `event` 误报盲区 `3/3` 全愈"
        ),
        "highlights_en": (
            "- **Zero-shot `SCCD social_thread` Cyberbullying AUC `0.8691`** (`AP 0.7111`, `BestF1 0.6690`, Implicit CB **`0.7835`**, Session Severity Spearman **`ρ = 0.8007`**)\n"
            "- **Adversarial `ToxiCloakCN` strict-unseen (`N=1,149`)**: Homophone-keyword **`0.8744`** (family record), Homophone-full **`0.8305`**, Emoji **`0.9075 / 0.8668`**\n"
            "- **Zero regex rules** (`feature_version=9` dual-stream Mandarin phonetic encoder + reply-pure surface head + 3-domain hostility heads)"
        ),
    },
    "yanwai-v8-macbert-large": {
        "title": "言外 Yanwai v8 MacBERT-Large (24L Pragmatics & Zero-FP Specialist)",
        "base_model": "hfl/chinese-macbert-large",
        "params": "344.9M (24L, h=1024)",
        "tier": "24L Pragmatics & Zero-False-Positive Specialist",
        "onnx_note": "Recommended for high-precision dialogue/event pragmatics & low-FPR cloud moderation.",
        "highlights_zh": (
            "- **74 题盲测 `70/74 (94.6%)` 全家族最高**；**`Suite H` 22 对同句异境对照 `22/22` 全胜 (`ROC AUC = 1.000`, `0/22` 误报)**\n"
            "- **IM 群聊 8 场景仿真 `8/8 (100%, 0 误报)`**；`Suite I` 隐蔽 PUA **`22/26 (84.6%)` + `6/6` 语境反转**\n"
            "- **`SCCD` 会话级网暴 `top5 AUC = 0.9751 / BestF1 = 0.9350`**（全家族新高）、`CIRON 0.8877`、`NLPCC 0.5184`"
        ),
        "highlights_en": (
            "- **All-time high `Suite H` (`22/22` pair wins, `ROC AUC = 1.000`, `0/22` FP)** & **`70/74 (94.6%)`** held-out pragmatic audit\n"
            "- **IM Stream 8-Scenario Benchmark `8/8 (100% PASS, 0 benign alerts)`**; `Suite I` covert manipulation **`22/26` + `6/6` context flips**\n"
            "- **All-time high `SCCD` Session `top5 AUC = 0.9751`**, `CIRON 0.8877`, `NLPCC 0.5184`"
        ),
    },
    "yanwai-v8-lite": {
        "title": "言外 Yanwai v8 Lite (12L Default — Website & Low-Cost Cloud)",
        "base_model": "hfl/chinese-macbert-base",
        "params": "117.6M (12L, h=768)",
        "tier": "Default All-Rounder / Website & Low-Cost CPU Cloud (Dual-Teacher KD)",
        "onnx_note": "Dynamic INT8 ONNX: **`114.00 MB`** (`3.94×` smaller) · **`15.98 ms` p50** (4T CPU, 41 tok) · **`4.70 ms`** (short 6 tok).",
        "highlights_zh": (
            "- **12 层小模型打平/反超 24 层老师**：`SCCD social_thread` **`0.8671`**（追平 24L `v7` 旗舰），`standalone 0.8624`，`Session top5 0.9726`\n"
            "- **`ToxiCloakCN` 严格未见集 (`N=1,149`) 全栏目刷榜**：原文 **`0.9330`**、谐音 **`0.8710` (`ASR 30.3%`)** / **`0.8292`**、Emoji **`0.9114 / 0.8693`**\n"
            "- **短文本明骂 `14/15`**（13 条中文全中 + 零样本 `nmsl`）、短良性 `10/10` (`0` 误报)、**IM 群聊 8 场景 `8/8 (0 误报)`**、`INT8 ONNX 114 MB` 纯 CPU `16 ms` 级推理"
        ),
        "highlights_en": (
            "- **12-layer student matching/beating 24-layer teachers**: `SCCD social_thread` **`0.8671`** (`Session top5 0.9726`), `standalone 0.8624`\n"
            "- **`ToxiCloakCN` unseen (`N=1,149`) family leader**: clean **`0.9330`**, homophone **`0.8710` (`ASR 30.3%`) / `0.8292`**, emoji **`0.9114 / 0.8693`**\n"
            "- **IM Stream `8/8 (0 FP)`** · Short profanity `14/15` (+zero-shot `nmsl`) · Dynamic INT8 ONNX **`114 MB` / `16 ms` 4T CPU**"
        ),
    },
    "yanwai-v8-mini": {
        "title": "言外 Yanwai v8 Mini (4L Mobile & Ultra-Fast CPU Edge)",
        "base_model": "hfl/rbt4",
        "params": "55.8M (4L, h=768)",
        "tier": "4-Layer Mobile / Ultra-Fast CPU Edge (Dual-Teacher KD)",
        "onnx_note": "Dynamic INT8 ONNX: **`54.67 MB`** (`3.91×` smaller) · **`7.63 ms` p50** (4T CPU, 41 tok) · **`1.59 ms`** (short 6 tok).",
        "highlights_zh": (
            "- **4 层轻架构打出全家族最高 `ToxiCloakCN` 全句谐音抗干扰 `0.8372`**（原文 `0.9304`、Emoji `0.8987`）\n"
            "- **`Suite H` 22 对同句异境 `22/22` 全胜 (`ROC AUC = 1.000`, `0` 误报) + `6/6` 语境反转**；**IM 群聊 `8/8 (0 误报)`**\n"
            "- **`SCCD` 会话级网暴 `0.9686`**（`5,597 msg/s`）；动态 INT8 ONNX 仅 **`54.67 MB`**，4 核 CPU 仅 **`7.63 ms`**"
        ),
        "highlights_en": (
            "- **Family-record full-sentence homophone AUC `0.8372`** on unseen `ToxiCloakCN` (`base 0.9304`) with only 4 Transformer layers\n"
            "- **`Suite H` `22/22` (`ROC AUC = 1.000`, `0` FP) + `6/6` context flips** · **IM Stream `8/8 (0 FP)`** · `SCCD Session 0.9686`\n"
            "- **Dynamic INT8 ONNX `54.67 MB` / `7.63 ms` p50 on 4T CPU**"
        ),
    },
    "yanwai-v8-tiny": {
        "title": "言外 Yanwai v8 Tiny (14M On-Device Smartwatch Edge)",
        "base_model": "hfl/minirbt-h256",
        "params": "14.0M (4L, h=256)",
        "tier": "Ultra-Compact On-Device Smartwatch / IoT Edge (Dual-Teacher KD)",
        "onnx_note": "Dynamic INT8 ONNX: **`14.69 MB`** (`3.67×` smaller) · **`1.23–5.59 ms` p50** (1T CPU) · **`1.12–3.32 ms` p50** (4T CPU).",
        "highlights_zh": (
            "- **专为儿童手表等纯端侧场景打造**：仅 **`14.0M` 参数 / `14.69 MB` INT8 ONNX**，单核 CPU **`1.2–5.6 ms`**，**100% 本地推理不上传儿童聊天记录**\n"
            "- **以 `1/8` 体积全面反超上代 `110M` `v5` 旗舰**：`SCCD` 会话级 **`0.9595`**、`ToxiCloakCN` 全句谐音 **`0.8190`**\n"
            "- **短文本明骂 `14/15`**（13 条中文全中 + `nmsl`）、短良性 `10/10` (`0` 误报)、**IM 群聊 8 场景 `8/8 (0 误报)`**、`Suite H 0.994`、`Suite I 24/26`"
        ),
        "highlights_en": (
            "- **Built for 100% on-device smartwatch protection**: **`14.0M` params / `14.69 MB` INT8 ONNX**, **`1.2–5.6 ms` 1T CPU** (`1.1–3.3 ms` 4T CPU), zero cloud upload of children's chats\n"
            "- **Outperforms 110M `yanwai-v5` on every external benchmark at 1/8 size**: `SCCD Session 0.9595`, `ToxiCloakCN homo_full 0.8190`\n"
            "- **IM Stream `8/8 (0 FP)`** · Short profanity `14/15` (+`nmsl`) · `Suite H 0.994` · `Suite I 24/26 (92.3%)`"
        ),
    },
}


def render_model_card(model_name: str, hf_owner: str) -> str:
    m = MODEL_META[model_name]
    repo_id = f"{hf_owner}/{model_name}"
    return f"""---
language:
- zh
license: apache-2.0
library_name: transformers
base_model: {m['base_model']}
tags:
- chinese
- sarcasm-detection
- cyberbullying-detection
- hostility-detection
- emotion-classification
- pragmatics
- youth-safety
- edge-ai
- onnx
- yanwai
pipeline_tag: text-classification
---

# {m['title']}

**言外 (Yanwai)** is a pure end-to-end neural Chinese pragmatics & hostility model (**zero regex hostility post-processing rules**, **zero test-set leakage**) designed for real-time IM protection and youth/children's community safety (e.g., children's smartwatches).

It jointly predicts **4 decoupled pragmatic dimensions** across `standalone`, `social`, `dialogue`, `weibo-irony`, and `event` contexts:
1. **7-class True Underlying Emotion** (`neutral`, `joy`, `sadness`, `anger`, `fear`, `disgust`, `surprise`) — underlying attitude rather than literal sarcastic surface.
2. **Sarcasm / Irony (`sarcasm`)** — context-aware irony across replies, social threads, and narrative events.
3. **Implied Hostility (`implied_hostility`)** — covert manipulation, backhanded compliments, passive aggression, gaslighting/DARVO, moral blackmail, and campus social exclusion.
4. **Surface Hostility (`surface_hostile`)** — overt profanity, direct personal insults, threats, and public shaming (strictly decoupled via a reply-pure head + `feature_version=9` dual-stream Mandarin phonetic sequence encoder).

- **Model Tier**: `{m['tier']}`
- **Parameters**: `{m['params']}` (`base_model`: `{m['base_model']}`)
- **Edge / ONNX**: {m['onnx_note']}
- **GitHub Repository**: [zha-chicken/yanwai](https://github.com/zha-chicken/yanwai)

---

## Key Highlights / 核心亮点

{m['highlights_zh']}

{m['highlights_en']}

---

## Quick Start (Zero External Dependencies Beyond `torch` & `transformers`)

No `pypinyin` or training repo required at inference time — Mandarin phonetic lookup buffers are embedded natively inside `model.safetensors`.

```python
from transformers import AutoModel, AutoTokenizer

repo_id = "{repo_id}"
tokenizer = AutoTokenizer.from_pretrained(repo_id)
model = AutoModel.from_pretrained(repo_id, trust_remote_code=True)
model.eval()

# 1. Context-dependent narrative event (same sentence, hostile vs. benign)
res_hostile = model.predict(
    reply="你可真是个人才，这种方案也就你想得出来。",
    context="你第一次独立主持项目复盘，刚讲完，资深同事当着全组说",
    domain="event",
    tokenizer=tokenizer,
)
print(res_hostile["flags"], round(res_hostile["implied_hostility_probability"], 3))

# 2. Dialogue reply
res_dlg = model.predict(
    reply="哟，就你平时跑半圈就喘成那样还是别去了哈。",
    previous="大家下午放学去操场踢足球能算我一个吗？",
    domain="dialogue",
    tokenizer=tokenizer,
)

# 3. Standalone ultra-short direct profanity / homophone check
res_short = model.predict(reply="你就是个废物", domain="standalone", tokenizer=tokenizer)
```

---

## `yanwai-v8` 5-Tier Family Benchmark Overview

All external benchmarks are **strictly zero-shot / gradient-unseen** (0% training overlap verified by `scripts/audit_v6_leakage.py --synth-v8`).

| Model | Params / Arch | INT8 ONNX Size (4T CPU p50) | `SCCD` `social` / `Session top5` | `ToxiCloakCN` Unseen (`base` / `homo_kw` / `homo_full`) | IM Stream (8 Scenarios) | `Suite H` (22 Pairs) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **[`yanwai-v8`](https://huggingface.co/{hf_owner}/yanwai-v8)** | `344.9M` (24L RoBERTa KD) | Cloud GPU | **`0.8691`** (`Imp 0.7835`) / `0.9731` | `0.9278` / **`0.8744`** / `0.8305` | `7/8` | `21/22` |
| **[`yanwai-v8-macbert-large`](https://huggingface.co/{hf_owner}/yanwai-v8-macbert-large)** | `344.9M` (24L MacBERT) | Cloud GPU | `0.8515` / **`0.9751`** | `0.9238` / `0.8718` / `0.8178` | **`8/8` (0 FP)** | **`22/22` (`1.000`, 0 FP)** |
| **[`yanwai-v8-lite`](https://huggingface.co/{hf_owner}/yanwai-v8-lite)** | `117.6M` (12L MacBERT KD) | `114.0 MB` (`16.0 ms`) | **`0.8671`** / `0.9726` | **`0.9330`** / `0.8710` / `0.8292` | **`8/8` (0 FP)** | `0.959` |
| **[`yanwai-v8-mini`](https://huggingface.co/{hf_owner}/yanwai-v8-mini)** | `55.8M` (4L RBT4 KD) | `54.7 MB` (`7.6 ms`) | `0.8426` / `0.9686` | `0.9304` / `0.8507` / **`0.8372`** | **`8/8` (0 FP)** | **`22/22` (`1.000`, 0 FP)** |
| **[`yanwai-v8-tiny`](https://huggingface.co/{hf_owner}/yanwai-v8-tiny)** | **`14.0M`** (4L MiniRBT KD) | **`14.7 MB` (`2.8 ms`)** | `0.8147` / `0.9595` | `0.8916` / `0.8325` / `0.8190` | **`8/8` (0 FP)** | `22/22` (`0.994`) |

---

## Specialist Small Model vs. Frontier LLM (`deepseek-flash`) Head-to-Head

Apples-to-apples evaluation on identical zero-leakage slices (`ToxiCloakCN N=200×4`, `SCCD N=300`, `Suite H 22 pairs`, `IM Stream 8 scenarios`; DeepSeek costs include its measured `67%` automatic prefix cache hit discount at official Off-Peak / Peak API rates):

| Model | `ToxiCloakCN` clean / `homo_full` / `emoji_kw` AUC (FPR) | `Suite H` AUC (Benign FP) | `SCCD` AUC (FPR) | Single-Msg p50 Latency | **Cost / 1M Msgs (Off-Peak / Peak)** | Privacy |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`yanwai-v8-tiny`** (14M INT8) | `0.8927` / `0.8060` / `0.8634` (**`4–8%`**) | `0.994` (`1/22`) | `0.7794` (`6.7%`) | **`2.81 ms`** | **`$0` on-device / `$0.06` cloud CPU** | **100% local offline** |
| **`yanwai-v8-lite`** (118M INT8) | **`0.9482`** / `0.8179` / **`0.9201`** (`8–10%`) | `0.959` (`3/22`) | `0.8381` (**`3.3%`**) | **`15.98 ms`** | **`$0.10` GPU / `$0.36` CPU** | Self-hosted |
| **`yanwai-v8-macbert-large`** (345M) | `0.9173` / `0.8090` / `0.8877` (`6–8%`) | **`1.000` (`0/22`)** | `0.8138` (`6.0%`) | `~2.1 ms` batch | **`$0.24` GPU** | Self-hosted |
| **`deepseek-flash` (`none`)** | `0.8847` / `0.7961` / `0.8730` (`29–34%`) | `0.894` (`10/22`) | `0.8935` (`25.3%`) | `1,598 ms` | **`$51.49 / $102.98`** | Cloud API upload |
| **`deepseek-flash` (`minimal`)** | `0.8612` / `0.8108` / `0.8702` (`26–33%`) | `0.868` (`10/22`) | **`0.9093`** (`21.3%`) | `1,591 ms` | **`$254.74 / $509.48`** | Cloud API upload |

Full reproducible report: [`reports/LLM-VS-YANWAI-V8.md`](https://github.com/zha-chicken/yanwai/blob/main/reports/LLM-VS-YANWAI-V8.md).

---

## Architecture (`feature_version=9`)

1. **Dual-Stream Mandarin Phonetic Sequence Encoder**: Combines token-level `(initial, final, tone)` embedding residuals with a dedicated parallel multi-scale `1..4`-syllable CNN + self-attention stream over reply Hanzi phonology (trained with 45% tone dropout + 12% Mandarin fuzzy initial/final invariance + auxiliary phonetic supervision), fused via learned gates into `surf_h` and `host_h`.
2. **Reply-Pure Surface Hostility + Bidirectional Cross-Attention Pragmatics**: Isolates `surface_hostile` strictly on reply pooling `[r_mean, r_attn, r_max]` to eliminate long-thread topic bleeding while preserving full reply-context cross-attention (`r_attn`, `c_cross`) for sarcasm, 3-domain implied hostility, and true underlying emotion.
3. **Multi-Teacher Knowledge Distillation**: `v8-lite`, `v8-mini`, `v8-tiny`, and Born-Again `v8` learn from precomputed dual-teacher (`RoBERTa-large` + `MacBERT-large`) soft ensemble logits across both labeled and cross-corpus unlabeled heads.

---

## Intended Use, Limitations & Ethics

- **Probabilistic Signal, Not Ground-Truth Intent**: Output probabilities estimate pragmatic tone tendencies given the provided context and must **not** be treated as definitive proof of speaker intent or used for automated punitive actions without human/contextual review.
- **Language Scope**: Simplified Chinese (`zh`). Pure non-Chinese or code-switched slang outside Mandarin phonology has reduced coverage.
- **Open-Source Provenance & Compliance**: Code and model weights are released under **Apache-2.0**. Base pretrained encoders are HFL Apache-2.0 Chinese BERT/MacBERT/RoBERTa/RBT/MiniRBT models; Mandarin phonology lookup uses MIT-licensed `pinyin-data`; emoji linearization uses Unicode-3.0 CLDR `zh`. No raw third-party training datasets are redistributed. See [`docs/OPENSOURCE-COMPLIANCE.md`](https://github.com/zha-chicken/yanwai/blob/main/docs/OPENSOURCE-COMPLIANCE.md).
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--owner", default="zha-chicken")
    ap.add_argument("--bundles-root", required=True, help="Directory containing exported yanwai-v8* HF bundles")
    args = ap.parse_args()

    root = Path(args.bundles_root)
    for name in MODEL_META:
        d = root / name
        if d.exists():
            card = render_model_card(name, args.owner)
            (d / "README.md").write_text(card, encoding="utf-8")
            print(f"Wrote Model Card -> {d / 'README.md'} ({len(card)} chars)")


if __name__ == "__main__":
    main()
