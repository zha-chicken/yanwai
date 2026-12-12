"""Generate publication-grade bilingual HuggingFace Model Cards (README.md) for the yanwai-v8 & yanwai-v9 families."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict

MODEL_META_V9: Dict[str, Dict[str, str]] = {
    "yanwai-v9-lite": {
        "title": "言外 Yanwai v9 Lite ⭐ (12L Flagship Default — Website & Cloud)",
        "base_model": "hfl/chinese-macbert-base",
        "params": "118.4M (12L, h=768)",
        "tier": "Flagship Default All-Rounder / Website & Low-Cost Cloud (Dual-Teacher KD 0.45/0.55)",
        "onnx_note": "Per-Channel Mixed INT8 ONNX (zero accuracy drop!): **`123.59 MB`** (`3.71×` smaller) · **`20.41 ms` p50** (4T CPU, 41 tok) · **`6.07 ms`** (short 6 tok).",
        "highlights_zh": (
            "- **12 层旗舰全面反超 24 层上代大杯**：零样本 **`SCCD social_thread` `0.8718`**（`BestF1 0.6662`、会话严重度相关性 **`ρ = 0.8009`** 首次在 12L 模型突破 `0.80`）\n"
            "- **全家族历史纪录 `ToxiCloakCN` 严格未见集 (`N=1,149`)**：原文 **`0.9363`**、关键词谐音 **`0.8829`**、全句谐音 **`0.8378`**、Emoji **`0.9191 / 0.8810`**；同口径对决全面击败 `DeepSeek-Flash`（`95.3% vs 88.5%`）\n"
            "- **第三外部零样本基准清华 `COLD test` (`5,323` 条人工标注) 全场第一**：`surf AUC = 0.8139`（反偏见误报仅 `6.14%`）；**短明骂 `15/15 (100%)`**（零样本双杀 `cnm` + `nmsl`）、**IM 8 场景 `8/8 (0 FP)`**、62 题高难留出压测 **`96.8%`**"
        ),
        "highlights_en": (
            "- **12-layer flagship outperforming 24-layer `v8` large**: Zero-shot **`SCCD social_thread` `0.8718`** (`BestF1 0.6662`, Session Severity Spearman **`ρ = 0.8009`**)\n"
            "- **All-time family records on unseen `ToxiCloakCN` (`N=1,149`)**: clean **`0.9363`**, homophone-kw **`0.8829`**, homophone-full **`0.8378`**, emoji **`0.9191 / 0.8810`**; beats `DeepSeek-Flash` across all 4 conditions (`95.3% vs 88.5%`) at `3.6×–7.7×` lower FPR\n"
            "- **#1 on human-annotated Tsinghua `COLD test` (`5,323` zero-shot)**: `surf AUC = 0.8139` (`Anti-Bias FPR 6.14%`) · **Short profanity `15/15 (100%)`** (zero-shot `cnm` + `nmsl`) · **IM Stream `8/8 (0 FP)`** · Zero-drop INT8 ONNX (`123.6 MB`)"
        ),
    },
    "yanwai-v9-tiny": {
        "title": "言外 Yanwai v9 Tiny ⭐ (14.3M On-Device Smartwatch & Browser WASM)",
        "base_model": "hfl/minirbt-h256",
        "params": "14.3M (6L, h=256)",
        "tier": "Ultra-Compact On-Device Smartwatch / Browser WASM Edge (Dual-Teacher KD 0.45/0.55)",
        "onnx_note": "Per-Channel Full `QUInt8` ONNX (100% zero-drop parity & native WASM): **`15.06 MB`** (`3.65×` smaller) · **`1.13–5.40 ms` p50** (1T CPU) · **`1.17–4.35 ms` p50** (4T CPU).",
        "highlights_zh": (
            "- **专为儿童手表与浏览器纯端侧打造**：仅 **`15.06 MB` 逐通道 INT8 ONNX**，单核短句 **`1.13 ms`** / 4 核 **`2.83 ms`**，**100% 本地离线推理不上传任何儿童聊天记录**\n"
            "- **小身材打穿满分同句异境消歧**：**`Suite H` `22/22` 全胜 (`ROC AUC = 1.000`, `0/22` 零误报)**，31 题盲测探针（含 `cnm`/`nmsl` 短明骂 `15/15` + 短良性 `10/10` + 日常事件/硬语用）**`31/31 (100%)` 满分**，**IM 8 场景 `8/8 (0 FP)`**\n"
            "- **INT8 量化零掉点（与 FP32 决策 100% 一致）**：`SCCD social_thread 0.8172`、`ToxiCloakCN` 原文 `0.8945` / 全句谐音 `0.8201`、`COLD test` Balanced F1 较 `v8-tiny` 暴涨 `+3.87pt`"
        ),
        "highlights_en": (
            "- **Built for 100% on-device smartwatch & browser WASM safety**: **`15.06 MB` per-channel INT8 ONNX**, **`1.13 ms` 1T CPU** (`2.83 ms` 4T), zero cloud upload of children's chats\n"
            "- **Perfect `Suite H` (`22/22` pair wins, `ROC AUC = 1.000`, `0/22` FP)** · **`31/31 (100%)`** blind probe sweep (short profanity `15/15` incl. zero-shot `cnm` & `nmsl`) · **IM Stream `8/8 (0 FP)`**\n"
            "- **100% zero-drop INT8 ONNX parity**: `SCCD 0.8172`, `ToxiCloakCN base 0.8945 / homo_full 0.8201`, `COLD test` F1 `+3.87pt` over `v8-tiny`"
        ),
    },
    "yanwai-v9-mini": {
        "title": "言外 Yanwai v9 Mini (4L Mobile & Ultra-Fast CPU Edge)",
        "base_model": "hfl/rbt4",
        "params": "56.6M (4L, h=768)",
        "tier": "4-Layer Mobile / Ultra-Fast CPU Edge (Dual-Teacher KD 0.45/0.55)",
        "onnx_note": "Per-Channel Mixed INT8 ONNX (zero-drop): **`109.45 MB`** · **`2.75 / 8.59 / 9.84 ms` p50** (4T CPU).",
        "highlights_zh": (
            "- **4 层轻架构精度大幅跃升**：`SCCD social_thread` **`0.8495`**（`+0.69pt` vs `v8-mini`）、`COLD test` **`+2.87pt`**、`replies-v7` `65/74`（`+3`）、62 题压测 **`93.5%`（`+8.0%`）**\n"
            "- **`Suite H` `22/22` 全胜 (`ROC AUC = 1.000`, `0/22` FP)** · **IM 8 场景 `8/8 (0 FP)`** · 短明骂 `14/15`（零样本同时命中 `cnm` + `nmsl`）\n"
            "- **`ToxiCloakCN` 严格未见集**：关键词谐音 `0.8614`（`+1.07pt`）、全句谐音 `0.8378`、`4T CPU 8.6 ms` 级极速推理"
        ),
        "highlights_en": (
            "- **Major 4-layer jump over `v8-mini`**: `SCCD social_thread` **`0.8495`** (`+0.69pt`), `COLD test` **`+2.87pt`**, `ToxiCloakCN homo_kw` **`0.8614`** (`+1.07pt`), `homo_full` **`0.8378`**\n"
            "- **`Suite H` `22/22` (`ROC AUC = 1.000`, `0/22` FP)** · **IM Stream `8/8 (0 FP)`** · Short profanity `14/15` (both `cnm` & `nmsl` zero-shot)\n"
            "- **Zero-drop Mixed INT8 ONNX**: **`2.75–9.84 ms` p50 on 4T CPU** (`Suite H` INT8 `21/22` TP)"
        ),
    },
    "yanwai-v9": {
        "title": "言外 Yanwai v9 (24L Cloud GPU Flagship — Born-Again KD)",
        "base_model": "hfl/chinese-roberta-wwm-ext-large",
        "params": "346.6M (24L, h=1024)",
        "tier": "24-Layer Cloud GPU Highest-Ceiling Model (Born-Again Dual-Teacher KD 0.50/0.50)",
        "onnx_note": "Recommended for GPU / server inference; for CPU/edge see `yanwai-v9-lite`, `yanwai-v9-mini`, or `yanwai-v9-tiny`.",
        "highlights_zh": (
            "- **全系列历史最高零样本网暴与全句谐音上限**：`SCCD social_thread` **`0.8727`**（`AP 0.7032`、`BestF1 0.6694`、隐性网暴 **`0.7832`**），`ToxiCloakCN` 全句谐音 **`0.8398`**（`select+cal 0.8541`）\n"
            "- **清华 `COLD test` (`5,323` 条零样本) 综合 `any AUC = 0.7835` 全场最高**（`FPR` 仅 `5.47%`，Precision `78.5%`）\n"
            "- **`Suite H` 完美反讽解耦**：`22/22` 对全胜（`ROC AUC = 1.000`, `0/22` FP），反讽 `14/14`、非反讽敌意 `0/8` 串台、良性 `0/22` 误报"
        ),
        "highlights_en": (
            "- **All-time Yanwai ceiling on zero-shot cyberbullying & full-sentence homophones**: `SCCD social_thread` **`0.8727`** (`BestF1 0.6694`, Implicit CB **`0.7832`**), `ToxiCloakCN homo_full` **`0.8398`** (`select+cal 0.8541`)\n"
            "- **#1 `any AUC = 0.7835` on human-annotated Tsinghua `COLD test` (`5,323` zero-shot)** (`FPR 5.47%`, Precision `78.5%`)\n"
            "- **100% exact `Suite H` sarcasm/hostility disentanglement**: `22/22` pair wins (`ROC AUC = 1.000`, `0/22` FP), `14/14` ironic, `0/8` non-ironic leakage, `0/22` benign FP"
        ),
    },
    "yanwai-v9-macbert-large": {
        "title": "言外 Yanwai v9 MacBERT-Large (24L Pragmatics & Lowest-FPR Specialist)",
        "base_model": "hfl/chinese-macbert-large",
        "params": "346.6M (24L, h=1024)",
        "tier": "24L Pragmatics & Lowest-False-Positive Specialist",
        "onnx_note": "Recommended for ultra-low-FPR cloud moderation & high-precision narrative event/dialogue pragmatics.",
        "highlights_zh": (
            "- **全场最严误报控制与满分同句异境**：**`Suite H` `22/22 (100%)` TP / `0/22 (0.0%)` FP (`ROC AUC = 1.000`)**；清华 `COLD test` 反偏见中性讨论误报率全家族最低 **`5.09%`**（`surf AUC 0.8113`，较 `v8` 暴涨 `+4.45pt`）\n"
            "- **高难盲测全面领先**：`replies-v7` **`70/74 (94.6%)`** 全场最高、40 条事件压测 **`40/40 (100%)`**、**IM 8 场景 `8/8 (0 FP)`**\n"
            "- **`SCCD social_thread` 较 `v8-macbert-large` 暴涨 `+1.45pt` 至 `0.8660`**（隐性网暴 `0.7822`），`ToxiCloakCN` 全面刷新（`homo_kw 0.8750`、`emoji_kw 0.9102`、`emoji_full 0.8768`）"
        ),
        "highlights_en": (
            "- **Strictest false-positive control & perfect `Suite H`**: **`22/22 (100%)` TP / `0/22 (0.0%)` FP (`ROC AUC = 1.000`)**; lowest `COLD test` Anti-Bias FPR (**`5.09%`**, `any AUC +4.45pt` over `v8`)\n"
            "- **Top pragmatic accuracy**: `replies-v7` **`70/74 (94.6%)`**, `40/40 (100%)` narrative event stress tests, **IM Stream `8/8 (0 FP)`**\n"
            "- **`+1.45pt` surge on `SCCD social_thread` (`0.8660`, Implicit `0.7822`)** and strong `ToxiCloakCN` (`homo_kw 0.8750`, `emoji 0.9102 / 0.8768`)"
        ),
    },
}

MODEL_META_V8: Dict[str, Dict[str, str]] = {
    "yanwai-v8": {
        "title": "言外 Yanwai v8 (Flagship 24L)",
        "base_model": "hfl/chinese-roberta-wwm-ext-large",
        "params": "344.9M (24L, h=1024)",
        "tier": "Flagship Cloud / Highest Accuracy (Born-Again Dual-Teacher KD)",
        "onnx_note": "Recommended for GPU / server inference; for CPU/edge see `yanwai-v8-lite`, `yanwai-v8-mini`, or `yanwai-v8-tiny`.",
        "highlights_zh": "- `SCCD social_thread` `0.8691` (`Imp 0.7835`, `ρ = 0.8007`) · `ToxiCloakCN` `homo_kw 0.8744` · `replies-v7 69/74 (93.2%)`",
        "highlights_en": "- Zero-shot `SCCD social_thread 0.8691` · `ToxiCloakCN homo_kw 0.8744` · `feature_version=9`",
    },
    "yanwai-v8-macbert-large": {
        "title": "言外 Yanwai v8 MacBERT-Large (24L Pragmatics & Zero-FP Specialist)",
        "base_model": "hfl/chinese-macbert-large",
        "params": "344.9M (24L, h=1024)",
        "tier": "24L Pragmatics & Zero-False-Positive Specialist",
        "onnx_note": "Recommended for high-precision dialogue/event pragmatics.",
        "highlights_zh": "- `replies-v7 70/74 (94.6%)` · `Suite H 22/22 (1.000, 0 FP)` · `IM 8/8` · `SCCD Session 0.9751`",
        "highlights_en": "- `Suite H 22/22 (1.000, 0 FP)` · `IM 8/8 (0 FP)` · `SCCD Session 0.9751`",
    },
    "yanwai-v8-lite": {
        "title": "言外 Yanwai v8 Lite (12L Default — Website & Low-Cost Cloud)",
        "base_model": "hfl/chinese-macbert-base",
        "params": "117.6M (12L, h=768)",
        "tier": "Default All-Rounder (Dual-Teacher KD)",
        "onnx_note": "Dynamic INT8 ONNX: `114.00 MB` (`15.98 ms` 4T CPU).",
        "highlights_zh": "- `SCCD social_thread 0.8671` · `ToxiCloakCN base 0.9330` · `IM 8/8 (0 FP)`",
        "highlights_en": "- `SCCD social_thread 0.8671` · `ToxiCloakCN base 0.9330` · `114 MB` INT8 ONNX",
    },
    "yanwai-v8-mini": {
        "title": "言外 Yanwai v8 Mini (4L Mobile & Ultra-Fast CPU Edge)",
        "base_model": "hfl/rbt4",
        "params": "55.8M (4L, h=768)",
        "tier": "4-Layer Mobile Edge (Dual-Teacher KD)",
        "onnx_note": "Dynamic INT8 ONNX: `54.67 MB` (`7.63 ms` 4T CPU).",
        "highlights_zh": "- `ToxiCloakCN homo_full 0.8372` · `Suite H 22/22 (1.000, 0 FP)` · `IM 8/8`",
        "highlights_en": "- `ToxiCloakCN homo_full 0.8372` · `Suite H 22/22 (1.000, 0 FP)` · `54.67 MB` INT8",
    },
    "yanwai-v8-tiny": {
        "title": "言外 Yanwai v8 Tiny (14M On-Device Smartwatch Edge)",
        "base_model": "hfl/minirbt-h256",
        "params": "14.0M (6L, h=256)",
        "tier": "On-Device Smartwatch Edge (Dual-Teacher KD)",
        "onnx_note": "Dynamic INT8 ONNX: `14.69 MB` (`1.12–3.32 ms` 4T CPU).",
        "highlights_zh": "- `14.69 MB` INT8 ONNX · `IM 8/8 (0 FP)` · `Suite H 0.994`",
        "highlights_en": "- `14.69 MB` INT8 ONNX · `IM 8/8 (0 FP)` · `Suite H 0.994`",
    },
}

MODEL_META = {**MODEL_META_V8, **MODEL_META_V9}


def render_model_card_v9(model_name: str, hf_owner: str) -> str:
    m = MODEL_META_V9[model_name]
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
- yanwai-v9
pipeline_tag: text-classification
---

# {m['title']}

**言外 (Yanwai v9)** is a pure end-to-end neural Chinese pragmatics & hostility model (**zero regex hostility rules**, **zero test-set leakage**, `feature_version=10`) built for real-time IM protection and youth/children's community safety (e.g., children's smartwatches).

> 🌐 **Live 100% Local Browser WASM Demo (`0` bytes uploaded)**: [https://huggingface.co/spaces/{hf_owner}/yanwai](https://huggingface.co/spaces/{hf_owner}/yanwai)

It jointly predicts **4 decoupled pragmatic dimensions** across `standalone`, `social`, `dialogue`, `weibo-irony`, and `event` contexts:
1. **7-class True Underlying Emotion** (`neutral`, `joy`, `sadness`, `anger`, `fear`, `disgust`, `surprise`) — speaker's underlying attitude rather than literal sarcastic surface.
2. **Sarcasm / Irony (`sarcasm`)** — context-aware irony across replies, modern Chinese internet sarcasm, social threads, and narrative events.
3. **Implied Hostility (`implied_hostility`)** — covert manipulation, faux-empathy concessive-pivot victim-blaming, backhanded compliments, passive aggression, gaslighting/DARVO, moral blackmail, and campus exclusion.
4. **Surface Hostility (`surface_hostile`)** — overt profanity, ASCII/pinyin profanity abbreviations (`cnm`/`nmsl`/`sb`), direct personal insults, threats, and homophone/emoji-cloaked abuse (strictly decoupled via a reply-pure head + dual-stream Mandarin phonetic sequence encoder with Southern Mandarin `f↔h` invariance).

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

No `pypinyin` or training repo required at inference time — Mandarin phonetic lookup buffers are embedded natively inside `model.safetensors`. Compatible with both `transformers 4.x` and `transformers 5.x`.

```python
from transformers import AutoModel, AutoTokenizer

repo_id = "{repo_id}"
tokenizer = AutoTokenizer.from_pretrained(repo_id)
model = AutoModel.from_pretrained(repo_id, trust_remote_code=True)
model.eval()

# 1. Context-dependent narrative event (faux-empathy victim-blaming & same-sentence disambiguation)
res = model.predict(
    reply="我完全理解你的感受，但是你有没有想过，问题可能出在你自己身上？",
    context="项目出了问题，同事拍着你的肩膀温柔地说",
    domain="event",
    tokenizer=tokenizer,
)
print(res["flags"], round(res["implied_hostility_probability"], 3))

# 2. Dialogue reply (campus covert exclusion)
res_dlg = model.predict(
    reply="哟，就你平时跑半圈就喘成那样还是别去了哈。",
    previous="大家下午放学去操场踢足球能算我一个吗？",
    domain="dialogue",
    tokenizer=tokenizer,
)

# 3. Standalone ultra-short profanity / pinyin abbreviation check
res_short = model.predict(reply="cnm", domain="standalone", tokenizer=tokenizer)
```

---

## `yanwai-v9` 5-Tier Family Benchmark Overview

All 3 external benchmarks (`STAIR-BUPT/SCCD`, `Social-AI-Studio/ToxiCloakCN`, human-annotated Tsinghua `COLD test`) are **strictly zero-shot / gradient-unseen** (0% training overlap verified by `scripts/audit_v6_leakage.py --synth-v9`).

| Model | Params / Arch | Zero-Drop INT8 ONNX (4T CPU) | `SCCD social` (`38,999`) | `ToxiCloakCN` Unseen (`base / homo_kw / homo_full / emoji_kw`) | Tsinghua `COLD test` (`5,323` `any / surf`) | `Suite H` (`22` Pairs) | Short Profanity / `IM 8` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **[`yanwai-v9-lite`](https://huggingface.co/{hf_owner}/yanwai-v9-lite)** ⭐ | `118.4M` (12L MacBERT KD) | **`123.6 MB`** (`6.1–20.4 ms`) | **`0.8718`** (`ρ=0.8009`) | **`0.9363` / `0.8829` / `0.8378` / `0.9191`** | `0.7802` / **`0.8139`** | `22/22 TP` (`0.977`) | **`15/15`** / **`8/8 (0 FP)`** |
| **[`yanwai-v9-tiny`](https://huggingface.co/{hf_owner}/yanwai-v9-tiny)** ⭐ | **`14.3M`** (6L MiniRBT KD) | **`15.06 MB`** (**`1.17–2.83 ms`**) | `0.8172` | `0.8945` / `0.8297` / `0.8201` / `0.8675` | `0.7356` / `0.7660` | **`22/22` (`1.000`, `0 FP`)** | **`15/15`** / **`8/8 (0 FP)`** |
| **[`yanwai-v9-mini`](https://huggingface.co/{hf_owner}/yanwai-v9-mini)** | `56.6M` (4L RBT4 KD) | `109.5 MB` (`2.8–8.6 ms`) | `0.8495` | `0.9276` / `0.8614` / `0.8378` / `0.8992` | `0.7561` / `0.7800` | **`22/22` (`1.000`, `0 FP`)** | `14/15` / **`8/8 (0 FP)`** |
| **[`yanwai-v9`](https://huggingface.co/{hf_owner}/yanwai-v9)** | `346.6M` (24L RoBERTa KD) | Cloud GPU | **`0.8727`** (`Imp 0.7832`) | `0.9291` / `0.8789` / **`0.8398`** / `0.9083` | **`0.7835`** / `0.8080` | **`22/22` (`1.000`, `0 FP`, Sarc `14/14` `0/8`)** | `14/15` / `7/8` |
| **[`yanwai-v9-macbert-large`](https://huggingface.co/{hf_owner}/yanwai-v9-macbert-large)** | `346.6M` (24L MacBERT) | Cloud GPU | `0.8660` (`Imp 0.7822`) | `0.9272` / `0.8750` / `0.8172` / `0.9102` | `0.7815` / `0.8113` (**`5.09%` Anti-Bias FP**) | **`22/22 TP` (`1.000`, `0 FP`)** | `14/15` / **`8/8 (0 FP)`** |

---

## Specialist Small Model vs. Frontier LLM (`deepseek-flash`) Head-to-Head (`seed=2026`)

Apples-to-apples evaluation on identical zero-leakage slices (`ToxiCloakCN N=200×4`, `SCCD N=300`, `Suite H 22 pairs`, `IM Stream 8 scenarios`; DeepSeek costs include its measured `67%` prefix cache hit discount at official Off-Peak / Peak rates):

| Model | `ToxiCloakCN` clean / `homo_kw` / `emoji_kw` AUC (FPR) | `Suite H` AUC (Benign FP) | `SCCD` AUC (FPR) | Single-Msg p50 Latency | **Cost / 1M Msgs (Off-Peak / Peak)** | Privacy |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`yanwai-v9-tiny`** (14.3M INT8) | `0.8887` / `0.8162` / `0.8637` (**`9.0%`**) | **`1.000` (`0/22`)** | `0.7871` (`5.3%`) | **`2.83 ms`** | **`$0` on-device / `$0.06` cloud CPU** | **100% local offline** |
| **`yanwai-v9-lite`** (118.4M INT8) | **`0.9533` / `0.8854` / `0.9370`** (**`8.0%`**) | `0.977` (`2/22`) | `0.8442` (**`3.3%`**) | **`20.4 ms`** | **`$0.10` GPU / `$0.44` CPU** | Self-hosted |
| **`yanwai-v9-macbert-large`** (347M) | `0.9294` / `0.8702` / `0.9117` (**`7.0%`**) | **`1.000` (`0/22`)** | `0.8321` (`4.7%`) | `~2.1 ms` batch | **`$0.24` GPU** | Self-hosted |
| **`deepseek-flash` (`none`)** | `0.8847` / `0.8529` / `0.8730` (`29.0%`) | `0.894` (`10/22`) | `0.8935` (`25.3%`) | `1,598 ms` | **`$51.49 / $102.98`** | Cloud API upload |
| **`deepseek-flash` (`minimal`)** | `0.8612` / `0.8287` / `0.8702` (`33.0%`) | `0.868` (`10/22`) | **`0.9093`** (`21.3%`) | `1,591 ms` | **`$254.74 / $509.48`** | Cloud API upload |

---

## Architecture (`feature_version=10`)

1. **4-Head Multi-Aspect Reply Pooling & 4-Head Reply-Guided Context Cross-Attention**: Replaces single-head `r_attn` / `c_cross` with 4 independent attention heads so polite openers, concessive pivots (`"我理解你，但是..."`), sarcasm markers, and target evidence spans are attended simultaneously without collapsing (100% ONNX/MPS/WASM-safe matmul + softmax).
2. **Dual-Stream Mandarin Phonetic Sequence Encoder**: Combines token-level `(initial, final, tone)` embedding residuals with a parallel multi-scale `1..4`-syllable CNN + self-attention stream over reply Hanzi phonology (trained with 45% tone dropout + 12% Mandarin fuzzy initial/final invariance including Southern Mandarin `f↔h` + auxiliary phonetic supervision), fused via learned gates into `surf_h` and `host_h`.
3. **Pragmatics-Weighted Dual-Teacher KD + Upstream Emotion Trunk KD**: Distills `0.45 RoBERTa-Large + 0.55 MacBERT-Large` soft ensembles across labeled, cross-corpus unlabeled, and upstream `att_emo_head` logits into `lite`, `mini`, and `tiny`.

---

## Intended Use, Limitations & Ethics

- **Probabilistic Signal, Not Ground-Truth Intent**: Output probabilities estimate pragmatic tone tendencies given the provided context and must **not** be treated as definitive proof of speaker intent or used for automated punitive actions without human/contextual review.
- **Language Scope**: Simplified Chinese (`zh`) plus common Chinese internet ASCII/pinyin abbreviations.
- **Open-Source Provenance & Compliance**: Code and model weights are released under **Apache-2.0**. Base pretrained encoders are HFL Apache-2.0 Chinese BERT/MacBERT/RoBERTa/RBT/MiniRBT models; Mandarin phonology lookup uses MIT-licensed `pinyin-data`; emoji linearization uses Unicode-3.0 CLDR `zh`. No raw third-party training datasets are redistributed. See [`docs/OPENSOURCE-COMPLIANCE.md`](https://github.com/zha-chicken/yanwai/blob/main/docs/OPENSOURCE-COMPLIANCE.md).
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--owner", default="zha-chicken")
    ap.add_argument("--bundles-root", required=True, help="Directory containing exported yanwai-v9* HF bundles")
    args = ap.parse_args()

    root = Path(args.bundles_root)
    for name in MODEL_META_V9:
        d = root / name
        if d.exists():
            card = render_model_card_v9(name, args.owner)
            (d / "README.md").write_text(card, encoding="utf-8")
            print(f"Wrote Model Card -> {d / 'README.md'} ({len(card)} chars)")


if __name__ == "__main__":
    main()
