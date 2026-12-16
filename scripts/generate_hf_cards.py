"""Generate publication-grade bilingual HuggingFace Model Cards (README.md) for the yanwai-v8, v9, v10 & v11 families."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict

MODEL_META_V11: Dict[str, Dict[str, str]] = {
    "yanwai-v11-lite": {
        "title": "言外 Yanwai v11 Lite ⭐ (12L Commercial-Clean Flagship — Apache-2.0, IDS Glyph + Phonetic + FiLM)",
        "base_model": "hfl/chinese-macbert-base",
        "params": "120.9M (12L, h=768)",
        "tier": "100% Commercial-Clean Flagship Default (Apache-2.0, ZERO CC BY-NC data · Dual-Teacher + 4-View Clean-KD)",
        "onnx_note": "Per-Channel Mixed INT8 ONNX: **`125.54 MB`** (`3.68×` smaller) · **`5.65 / 24.37 / 29.73 ms` p50** (4T CPU, 6 / 41 / 50 tok).",
        "highlights_zh": (
            "- **100% Apache-2.0 商用合规默认旗舰（0 条 `CC BY-NC` 训练语料）**：彻底脱离 `ToxiCN / CMMA / Comment1000`，新增静态 **BabelStone IDS 汉字部件编码器 (`fv=12`)** 与 **Stage-0 Confident Learning 去噪**，零正则精准打通形近字（`傻福/大傻福/傻副/傻幅/脑钱 0.99T`）、拆字（`父巴女马 0.98T`）、谐音与 Emoji（`天🐶 0.99T`），同时完整放行良性成语与食物词（`傻人有傻福 0.02F`、`脑花 0.12F`、`烤脑花 0.02F`、`小笨蛋 0.01F`）\n"
            "- **全系最强综合均衡与极低社区误报**：**31 题盲测 `31/31 (100%)` 满分**、**IM 8 场景 `8/8 (0 FP)`**、**31 项外科探针 `30/31`**（反偏见 3 句全 `0.01–0.02F`、`不愧是你` 善意 `0.05F` vs 恶意 `0.95T`、`真诚为你好 0.02F`、`nmsl 0.90T`）；清华 `COLD test` 误报率腰斩至 **`5.8%`**（`anti_bias 18.0%`, `other_safe 2.5%`, `Precision 86.1%`, 保守档 **`2.9%` / `other_safe 1.1%`**）\n"
            "- **跨领域零样本强泛化**：`SCCD social` **`0.8368`**（`SessT10 0.9510`, `Bal FPR 2.9%`, `Con FPR 1.8%`），**严格 100% 零样本 `ToxiCloakCN`** 达 **`0.7966`**（Emoji 对抗零衰减反升 **`0.8000, +0.0035`**），`Suite H` `22/22 TP` · `14/14` 讽刺（`Ironic AUC = 1.000`）"
        ),
        "highlights_en": (
            "- **100% Commercial-Clean Apache-2.0 Flagship (ZERO `CC BY-NC` corpora)**: Drops `ToxiCN / CMMA / Comment1000` completely, adds a static **Public-Domain BabelStone IDS Visual Glyph Encoder (`fv=12`)** + **Stage-0 Confident Learning COLD denoising**; catches glyph swaps (`傻福/傻副/脑钱 0.99`), split-chars (`0.98`), and emoji cloaking (`天🐶 0.99`) with zero regex while clearing idioms/benigns (`傻人有傻福 0.02`, `烤脑花 0.02`, `小笨蛋 0.01`, anti-bias `0.01–0.02`)\n"
            "- **`31/31 (100%)` Blind Probes · `IM 8/8 (0 FP)` · `30/31` Diagnostic Probes**: `COLD test` Balanced FPR slashed to **`5.8%`** (`anti_bias 18.0%`, `other_safe 2.5%`, `Precision 86.1%`; Conservative **`2.9%`**, `other_safe 1.1%`)\n"
            "- **Strong pure zero-shot generalization**: `SCCD social` **`0.8368`** (`SessT10 0.9510`, `Bal FPR 2.9%`), **strict 0-shot `ToxiCloakCN`** **`0.7966`** (`emoji_kw 0.8000, +0.0035` zero-drop), `Suite H` `22/22 TP` & `14/14` Sarcasm (`Ironic AUC = 1.000`) · `125.54 MB` INT8 ONNX"
        ),
    },
    "yanwai-v11-tiny": {
        "title": "言外 Yanwai v11 Tiny ⭐ (14.6M Commercial-Clean Smartwatch & Browser WASM — Apache-2.0)",
        "base_model": "hfl/minirbt-h256",
        "params": "14.6M (6L, h=256)",
        "tier": "100% Commercial-Clean On-Device Smartwatch / Browser WASM / Bilibili Toy Edge (3-Teacher TAKD + 4-View Clean-KD)",
        "onnx_note": "Per-Channel Full `QUInt8` ONNX (near-zero logit diff `0.018–0.059`, native WASM): **`16.09 MB`** (`3.54×` smaller) · **`1.74 / 4.04 / 5.51 ms` p50** (4T CPU).",
        "highlights_zh": (
            "- **专为儿童手表、浏览器 WASM 与 B 站离线 Toy 打造的 100% 商用合规端侧模型**：仅 **`16.09 MB` 逐通道 INT8 ONNX**（含静态 IDS 汉字部件表与双流拼音表，**0 字节聊天上传**、`1.74 ms` 短句响应、`0.018–0.059` 极低量化误差）\n"
            "- **低误报与高拦截兼得**：**`IM 8/8 (0 FP)`**、**`Suite H 22/22 TP · 22/22 胜` (`ROC AUC 0.977`, `Ironic AUC 0.990`)**；`COLD test` `Bal FPR` 大降至 **`6.3%`**（`other_safe 2.1%`，保守档 **`2.4%` / `other_safe 0.7%`**）；`SCCD` 均衡误报仅 **`2.0%`**（保守档 `0.9%`，`seed=2026` 同口径切片误报 **`0.7%`** 比 `DeepSeek-Flash` 低 **`36×`**！）\n"
            "- **音 + 形抗绕过 + 短语境反讽觉醒**：严格 0-shot `ToxiCloakCN` 跃升至 **`0.7729`**；`傻福 / 大傻福 / 傻幅 / 脑钱 / 天🐶 / 你父巴女马全一夕七了 / nmsl` 全线 **`0.98–1.00T`**，`小笨蛋 / 烤脑花 / 脑花 / 傻桌 / 真诚为你好 / 善意不愧是你` 全部精准放行"
        ),
        "highlights_en": (
            "- **100% Commercial-Clean Apache-2.0 on-device model (`16.09 MB` INT8 ONNX)**: Embeds both Mandarin phonology & Public-Domain BabelStone IDS glyph buffers natively (`1.74–5.51 ms` 4T CPU, max logit diff `0.018–0.059`, zero cloud upload)\n"
            "- **Ultra-low community FPR**: **`IM 8/8 (0 FP)`** · **`Suite H 22/22 TP / 22/22 Wins` (`Ironic AUC 0.990`)** · `COLD` Bal FPR **`6.3%`** (`other_safe 2.1%`; Conservative **`2.4%`**, `other_safe 0.7%`) · `SCCD` Bal FPR **`2.0%`** (**`36×` lower FPR** than `DeepSeek-Flash` on the `seed=2026` slice: `0.7% vs 25.3%`)\n"
            "- **Audio + Glyph anti-cloaking**: Strict 0-shot `ToxiCloakCN` **`0.7729`**, nails glyph/split/emoji/ASCII cloaking (`0.98–1.00`) while clearing affectionate diminutives, food controls, sincere care, and benign praise"
        ),
    },
    "yanwai-v11-mini": {
        "title": "言外 Yanwai v11 Mini (4L Commercial-Clean Mobile & Ultra-Fast CPU — Apache-2.0)",
        "base_model": "hfl/rbt4",
        "params": "59.2M (4L, h=768)",
        "tier": "100% Commercial-Clean 4-Layer Mobile / Ultra-Fast CPU Edge (3-Teacher TAKD + 4-View Clean-KD)",
        "onnx_note": "Dual Per-Channel INT8 ONNX included: **`106.36 MB`** zero-drop (`2.81–10.99 ms`, diff `0.026–0.043`) + **`65.92 MB`** compact (`2.36–10.37 ms`).",
        "highlights_zh": (
            "- **4 层轻模型拿下 `Suite H` 满分级表现**：**`22/22 (100%) TP` · `22/22` 全胜 · `ROC AUC = 1.000` · `14/14` 讽刺全中 (`Ironic AUC = 1.000`, `0/22` 讽刺误报)**、**`IM 8/8 (0 FP)`**\n"
            "- **100% Apache-2.0 商用合规 + 音/形双模态**：`SCCD social` **`0.8119`**（`SessT10 0.9390`, `Bal FPR 2.7%`, `Con FPR 1.6%`）、严格 0-shot `ToxiCloakCN` **`0.7825`**、`COLD Bal FPR 7.4%` / `Con FPR 3.2%`\n"
            "- **边界精准 + 双体积 INT8 ONNX**：`傻福/傻副/傻幅/脑钱/拆字/天🐶` 全 **`0.98–0.99T`**，`傻人有傻福 0.03F`、3 句反偏见 `0.02–0.03F`、善意 `不愧是你 0.04F`、短语境事实反讽 `0.84T`；内嵌 `106.4 MB` 零掉点版与 `65.9 MB` 紧凑版 INT8 ONNX"
        ),
        "highlights_en": (
            "- **Perfect `1.000` `Suite H` on a 4-layer model**: **`22/22 TP`, `22/22` Pair Wins, `ROC AUC = 1.000`, `14/14` Sarcasm (`Ironic AUC = 1.000`, `0/22` benign sarcasm FP)** · **`IM 8/8 (0 FP)`**\n"
            "- **100% Commercial-Clean Apache-2.0**: `SCCD social` **`0.8119`** (`Bal FPR 2.7%`, `Con FPR 1.6%`), strict 0-shot `ToxiCloakCN` **`0.7825`**, `COLD` Bal FPR `7.4%` / Con `3.2%`\n"
            "- **Dual INT8 ONNX variants included**: `106.36 MB` zero-drop (`2.81–10.99 ms`, max diff `0.026–0.043`) + `65.92 MB` compact (`2.36–10.37 ms`)"
        ),
    },
    "yanwai-v11": {
        "title": "言外 Yanwai v11 (24L Commercial-Clean Cloud GPU Flagship — Apache-2.0, Born-Again Clean-KD)",
        "base_model": "hfl/chinese-roberta-wwm-ext-large",
        "params": "350.3M (24L, h=1024)",
        "tier": "100% Commercial-Clean 24L Cloud GPU Flagship (Apache-2.0 · Born-Again Dual-Teacher + 4-View Clean-KD)",
        "onnx_note": "Recommended for GPU / cloud moderation & teacher distillation; for CPU/edge see `yanwai-v11-lite`, `yanwai-v11-mini`, or `yanwai-v11-tiny`.",
        "highlights_zh": (
            "- **24 层商用合规云端天花板**：**`31/31 (100%)` 盲测满分**、**`IM 8/8 (0 FP)`**、**`COLD test` 全系列最低误报 `5.0%`**（`anti_bias 15.7%`, `other_safe 2.2%`, **`Precision 87.5%`**；保守档 **`2.6%` / `anti_bias 7.9%`**）\n"
            "- **严格 100% 零样本 `ToxiCloakCN` 全系冠军**：原文 **`0.8206`**（`FPR 6.2%`）、关键词谐音 **`0.7935`**、全句谐音 **`0.7705`**、Emoji 零衰减 **`0.8206 (-0.0001)`**\n"
            "- **长会话与语用全能**：`SCCD social` `0.8281`（**会话级 `SessT10 0.9496`, `Best F1 = 90.51%`**，`Bal FPR 2.9%`），`Suite H` `22/22` 全胜（`ROC AUC 0.992`, `14/14` 讽刺, `Ironic AUC = 1.000`），`NLPCC 0.5448` / `CCAC 0.7628`"
        ),
        "highlights_en": (
            "- **24L Commercial-Clean Cloud Flagship**: **`31/31 (100%)` blind probes** · **`IM 8/8 (0 FP)`** · **Lowest `COLD test` FPR in v11 (`5.0%`, `anti_bias 15.7%`, `Precision 87.5%`; Conservative `2.6%`, `anti_bias 7.9%`)**\n"
            "- **#1 Strict Zero-Shot `ToxiCloakCN` (0 ToxiCN rows)**: clean **`0.8206`** (`FPR 6.2%`), `homo_kw` **`0.7935`**, `homo_full` **`0.7705`**, `emoji_kw` **`0.8206`** (`-0.0001` zero-drop)\n"
            "- **Strong session & pragmatic ceiling**: `SCCD` Session `Best F1 = 90.51%` (`Bal FPR 2.9%`), `Suite H` `22/22` Pair Wins (`0.992`, `14/14` Sarcasm, `Ironic AUC = 1.000`), `NLPCC 0.5448` / `CCAC 0.7628`"
        ),
    },
    "yanwai-v11-macbert-large": {
        "title": "言外 Yanwai v11 MacBERT-Large (24L Commercial-Clean Pragmatics & Zero-FP Specialist — Apache-2.0)",
        "base_model": "hfl/chinese-macbert-large",
        "params": "350.3M (24L, h=1024)",
        "tier": "100% Commercial-Clean 24L Pragmatics & Zero-FP Specialist (Apache-2.0, fv=12 IDS Glyph + FiLM)",
        "onnx_note": "Recommended for ultra-high-precision pragmatic event/dialogue analysis & low-FPR cloud moderation.",
        "highlights_zh": (
            "- **全系最高验证综合分（`0.8499`）与绝对零误报语用标杆**：**`Suite H 0/22 (0.0%)` 零误报 · `22/22` 全胜 · `ROC AUC = 1.000` · `Ironic AUC = 1.000`**、**`IM 8/8 (0 FP)`**\n"
            "- **极低社区与反偏见误报**：`SCCD social` `Bal FPR` 仅 **`2.2%`**（`Imp 0.7652`，`Precision 78.8%`，保守档 **`1.4%`**）；`COLD test` `Bal FPR 5.3%`（`anti_bias 17.2%`），保守档 **`2.5%` / `other_safe 0.8%`**\n"
            "- **严格 0-shot `ToxiCloakCN` Emoji 攻击反升**：原文 `0.8181` → **Emoji 伪装反升至 `0.8214 (+0.0033)`**（`F1 60.1%`, `FPR 7.4%`）；自然语用 `CCAC 0.7758` / `CIRON 0.8706` / `SWSR 0.8778` 全部位列全系第一"
        ),
        "highlights_en": (
            "- **Highest composite validation score (`0.8499`) & Zero-FP Pragmatics Specialist**: **`Suite H 0/22 (0.0%)` FP · `22/22` Pair Wins · `ROC AUC = 1.000` · `Ironic AUC = 1.000`** · **`IM 8/8 (0 FP)`**\n"
            "- **Ultra-low FPR**: `SCCD social` Bal FPR **`2.2%`** (`Imp 0.7652`, `Con FPR 1.4%`); `COLD test` Bal FPR **`5.3%`** (`anti_bias 17.2%`), Conservative **`2.5%`** (`other_safe 0.8%`)\n"
            "- **Positive gain under strict 0-shot Emoji cloaking**: `ToxiCloakCN` clean `0.8181` → **`emoji_kw 0.8214 (+0.0033)`** (`F1 60.1%`); #1 across `CCAC 0.7758`, `CIRON 0.8706`, `SWSR 0.8778`"
        ),
    },
}

MODEL_META_V10: Dict[str, Dict[str, str]] = {
    "yanwai-v10-lite": {
        "title": "言外 Yanwai v10 Lite ⭐ (12L Flagship Default — Context-Gated FiLM + Super-TAKD)",
        "base_model": "hfl/chinese-macbert-base",
        "params": "119.2M (12L, h=768)",
        "tier": "Flagship Default All-Rounder / Website & Low-Cost Cloud (Super-TAKD 0.65 Born-Again v10 + 0.35 MacBERT-Large)",
        "onnx_note": "Per-Channel Mixed INT8 ONNX (zero accuracy drop): **`124.37 MB`** (`3.71×` smaller) · **`17.50 ms` p50** (4T CPU, 41 tok) · **`5.00 ms`** (short 6 tok).",
        "highlights_zh": (
            "- **Context-Gated FiLM + Clean-to-Cloaked 跨视角蒸馏**：根治 12L 词面先验误报（真诚「我是为你好」/ 过来人自我暴露 / 笑着自嘲全部 `0.02 (False)`；儿童亲昵「小笨蛋」`0.04 (False) joy` vs 恶意「笨蛋」`0.83 (True) anger`），社交「预设失败」反问由 `v9` `0.28` 暴涨至 **`0.78 (True)`**\n"
            "- **同口径全面碾压 `DeepSeek-Flash`**：`ToxiCloakCN` 未见四项全胜（原文 **`95.1% vs 88.5%`**、关键词谐音 **`88.8% vs 85.3%`**、全句谐音 **`83.5% vs 79.6%`**、Emoji **`93.5% vs 87.3%`**），误报率低 **`4.1×`**（`7.0% vs 29.0%`）；`SCCD` 隐性网暴 **`83.6%`**，正常评论误报率仅 **`2.7%`**（比 `DeepSeek-Flash` `25.3%` 低 **`9.4×`**！）\n"
            "- **三大外部零样本基准全优**：`SCCD social_thread` `0.8698`（`surf 0.8726` / `impl 0.7478 +1.01pt`）、清华 `COLD test` 误报率全系列历史最低 **`4.63%`**（`Anti-Bias FPR 5.39%`）、**短明骂 `15/15 (100%)`**、**IM 8 场景 `8/8 (0 FP)`**、**`Suite H` `22/22` 全胜 (`22/22 TP`, `14/14` 讽刺)**"
        ),
        "highlights_en": (
            "- **Context-Gated FiLM (`fv=11`) + Clean-to-Cloaked Cross-View KD**: Eliminates 12L benign lexical-prior FPs (sincere care / self-disclosure / self-deprecation `0.02`; affectionate diminutive `0.04 joy` vs insult `0.83 anger`) while lifting presumptuous-failure questions `0.28 → 0.78`\n"
            "- **Dominates `DeepSeek-Flash` across all 4 `ToxiCloakCN` conditions** (`95.1% / 88.8% / 83.5% / 93.5%` vs `88.5% / 85.3% / 79.6% / 87.3%`) at `4.1×` lower FPR (`7.0% vs 29.0%`), and achieves **`9.4×` lower FPR on `SCCD`** (`2.7% vs 25.3%`, Implicit CB **`83.6%`**)\n"
            "- **All-time lowest `COLD test` FPR (`4.63%`, Anti-Bias `5.39%`)** · **Short Profanity `15/15 (100%)`** · **IM Stream `8/8 (0 FP)`** · **`Suite H` `22/22` TP & Pair Wins (`0.986`)** · `124.4 MB` INT8 ONNX (`5.0–17.5 ms` 4T CPU)"
        ),
    },
    "yanwai-v10-tiny": {
        "title": "言外 Yanwai v10 Tiny ⭐ (14.6M On-Device Smartwatch & Browser WASM — 3-Teacher TAKD)",
        "base_model": "hfl/minirbt-h256",
        "params": "14.6M (6L, h=256)",
        "tier": "Ultra-Compact On-Device Smartwatch / Browser WASM Edge (3-Teacher Super-TAKD 0.55/0.15/0.30)",
        "onnx_note": "Per-Channel Full `QUInt8` ONNX (near-zero logit diff `0.018–0.047`, native WASM): **`15.33 MB`** (`3.65×` smaller) · **`1.43–4.88 ms` p50** (4T CPU).",
        "highlights_zh": (
            "- **专为儿童手表与浏览器纯端侧打造（3-Teacher TAKD 大幅跨代升级）**：仅 **`15.33 MB` 逐通道 INT8 ONNX**，**100% 本地离线零上传**；`SCCD social_thread` 涨至 **`0.8215`（`+0.43pt`，隐蔽头 `+4.59pt`，隐性网暴 `+1.33pt`，`ρ = 0.7689 +1.01pt`）**，`ToxiCloakCN` 原文 **`0.8970`** / 关键词谐音 **`0.8349`** / 全句谐音 **`0.8267`（+0.66pt 新高）**\n"
            "- **以 14.6M 身材同口径反超 `DeepSeek-Flash`**：在 `ToxiCloakCN` 原文（`88.7% vs 88.5%`）与全句谐音（**`80.1% vs 79.6%`**）双双胜出且误报率低 **`4.1×`**（`7.0% vs 29.0%`）；`SCCD` 误报率低 **`6.3×`**（`4.0% vs 25.3%`）\n"
            "- **儿童场景精准防误拦 + 满分守护**：彻底修掉 `v9-tiny` 对亲昵称呼「小笨蛋」的误拦（`0.85 → 0.53 False`，恶意「笨蛋」`0.93 True`），**`Suite H` `21/22 TP · 0/22 FP · 22/22 胜 (0.996)`**、**短明骂 `15/15 (100%)`**、**IM 8 场景 `8/8 (0 FP)`**"
        ),
        "highlights_en": (
            "- **Major 3-Teacher TAKD leap in `15.33 MB` on-device WASM / smartwatch edge**: `SCCD social_thread` **`0.8215`** (`+0.43pt`, `implied_head +4.59pt`, Implicit CB `+1.33pt`, `ρ = 0.7689`), `ToxiCloakCN` **`0.8970` / `0.8349` / `0.8267`** (`+0.66pt` all-time tiny high)\n"
            "- **14.6M model beats `DeepSeek-Flash`** on `ToxiCloakCN` clean (`88.7% vs 88.5%`) & full-sentence homophones (**`80.1% vs 79.6%`**) at `4.1×` lower FPR (`7.0% vs 29.0%`), and `6.3×` lower FPR on `SCCD` (`4.0% vs 25.3%`)\n"
            "- **Smartwatch-safe**: Cures affectionate-diminutive FP (`0.85 → False` vs mean insult `0.93`) · **`Suite H` `21/22 TP / 0/22 FP / 22/22 Wins (0.996)`** · **Short Profanity `15/15 (100%)`** · **IM Stream `8/8 (0 FP)`**"
        ),
    },
    "yanwai-v10-mini": {
        "title": "言外 Yanwai v10 Mini (4L Mobile & Ultra-Fast CPU — 3-Teacher TAKD)",
        "base_model": "hfl/rbt4",
        "params": "57.1M (4L, h=768)",
        "tier": "4-Layer Mobile / Ultra-Fast CPU Edge (3-Teacher Super-TAKD 0.55/0.15/0.30)",
        "onnx_note": "Per-Channel Mixed INT8 ONNX (near-zero diff `0.017–0.068`): **`105.18 MB`** · **`2.84 / 9.57 / 11.30 ms` p50** (4T CPU).",
        "highlights_zh": (
            "- **4 层轻模型首破 `SCCD 0.85` 大关**：`SCCD social_thread` **`0.8517`**（`BestF1 0.6366 +0.78pt`，`impl` 头 **`0.7549 +3.66pt`** 甚至反超 24L `v9`！），清华 `COLD test` 误报率大降 `-1.61pt` 至 **`7.25%`**\n"
            "- **仅 4 层 57M 同口径四项全胜 `DeepSeek-Flash`**：`ToxiCloakCN` **`93.7% / 86.1% / 83.6% / 89.8%`** 全面超越 `DeepSeek-Flash`（`88.5% / 85.3% / 79.6% / 87.3%`），`SCCD(300)` 达 **`85.2%`**（`FPR 4.0%`，低 `6.3×`）\n"
            "- **语用与安全全面达标**：社交预设失败反问 `0.11 → 0.76 (True)`、**IM 8 场景 `8/8 (0 FP)`**、**`Suite H` `22/22` 胜 (`0.992`，讽刺 AUC `1.000`, `0/22` 讽刺误报)**、`replies-v7 66/74`"
        ),
        "highlights_en": (
            "- **First 4-layer model breaking `SCCD 0.85`**: `SCCD social_thread` **`0.8517`** (`BestF1 0.6366`, `implied_head 0.7549 +3.66pt`), `COLD test` FPR cut `-1.61pt` (`7.25%`)\n"
            "- **4L 57M model beats `DeepSeek-Flash` across all 4 `ToxiCloakCN` slices** (`93.7% / 86.1% / 83.6% / 89.8%`) and hits **`85.2%` on `SCCD(300)`** at `6.3×` lower FPR (`4.0% vs 25.3%`)\n"
            "- **IM Stream `8/8 (0 FP)`** · **`Suite H` `22/22` Pair Wins (`0.992`, Ironic AUC `1.000`)** · Zero-drop Mixed INT8 ONNX (`105.2 MB`, `2.8–11.3 ms` 4T CPU)"
        ),
    },
    "yanwai-v10": {
        "title": "言外 Yanwai v10 (24L Cloud GPU Flagship — Born-Again Clean-View KD + FiLM)",
        "base_model": "hfl/chinese-roberta-wwm-ext-large",
        "params": "347.7M (24L, h=1024)",
        "tier": "24-Layer Cloud GPU Flagship Super-Teacher (Born-Again Dual-Teacher + Clean-View KD 0.45/0.55)",
        "onnx_note": "Recommended for GPU / cloud moderation & teacher distillation; for CPU/edge see `yanwai-v10-lite`, `yanwai-v10-mini`, or `yanwai-v10-tiny`.",
        "highlights_zh": (
            "- **全维度无短板的 24 层云端旗舰**：盲测探针 **`31/31 (100%)` 满分**（短明骂 `15/15` + 短良性 `10/10` + 日常事件 `3/3` + 硬语用 `3/3`）、**IM 8 场景 `8/8 (0 FP)`**（修好 `v9` 的唯一误报）、**`Suite H` `22/22` 全胜 · `0/22 (0.0%)` 零误报 (`ROC AUC = 0.998`)**\n"
            "- **Clean-to-Cloaked 跨视角蒸馏拉升全系对抗鲁棒**：`ToxiCloakCN` 未见全面刷新（原文 **`0.9356 +0.65pt`**、关键词谐音 **`0.8823`**、全句谐音 **`0.8381`**、Emoji **`0.9153 / 0.8733`**），清华 `COLD test` 误报率仅 **`4.94%`**（`Anti-Bias FPR 5.39%`）\n"
            "- **全自然验证集历史新高 + 8/8 难点机制满分**：`NLPCC` `0.5245`、`CCAC` `0.7530`、`ToxiCN_ctx surf` `0.9296`、`replies-v7 69/74 (93.2%)`；`C1/B1/B4/I5/H3/H4/拆字(0.87)/谐音表情(0.75)` 全中"
        ),
        "highlights_en": (
            "- **Zero-weakness 24L Cloud Flagship**: **`31/31 (100%)` blind probes** (`15/15` short profanity, `10/10` short benign) · **IM Stream `8/8 (0 FP)`** · **`Suite H` `22/22` Pair Wins & `0/22` FP (`ROC AUC = 0.998`)**\n"
            "- **Clean-to-Cloaked Cross-View KD**: `ToxiCloakCN` unseen **`0.9356` / `0.8823` / `0.8381` / `0.9153`**, `COLD test` FPR **`4.94%`** (`Anti-Bias 5.39%`), `SCCD social 0.8696` (`Imp 0.7817`)\n"
            "- **All-time natural val highs**: `NLPCC 0.5245`, `CCAC 0.7530`, `ToxiCN_ctx surf 0.9296`, `replies-v7 69/74 (93.2%)`"
        ),
    },
    "yanwai-v10-macbert-large": {
        "title": "言外 Yanwai v10 MacBERT-Large (24L Pragmatics & COLD Surface Champion)",
        "base_model": "hfl/chinese-macbert-large",
        "params": "347.7M (24L, h=1024)",
        "tier": "24L Pragmatics & Open-Domain Surface Hostility Specialist (fv=11 FiLM)",
        "onnx_note": "Recommended for ultra-high-precision pragmatic event/dialogue analysis & open-domain cloud moderation.",
        "highlights_zh": (
            "- **清华人工标注 `COLD test` (`5,323` 零样本) 历史最高 `surf AUC = 0.8223`**（刷新言外全系列最高纪录！）\n"
            "- **顶级语用与同句异境精度**：**`Suite H` `22/22 (100%) TP` · `22/22` 全胜 (`ROC AUC = 0.996`) · `14/14` 讽刺全中**、**IM 8 场景 `8/8 (0 FP)`**、`replies-v7` **`69/74 (93.2%)`**\n"
            "- **Context-Gated FiLM 语用标杆**：社交预设失败反问 `0.92 (True)`、真诚关心/自我暴露/自嘲全部 `0.02 (False)`、恶意笨蛋 `0.93 (True)` vs 亲昵小笨蛋 `0.02 (False) joy`"
        ),
        "highlights_en": (
            "- **All-time Yanwai record on human-annotated Tsinghua `COLD test` (`5,323` zero-shot)**: **`surf AUC = 0.8223`**\n"
            "- **Top pragmatic precision**: **`Suite H` `22/22 (100%) TP` & Pair Wins (`0.996`, `14/14` sarcasm)** · **IM Stream `8/8 (0 FP)`** · `replies-v7` **`69/74 (93.2%)`**\n"
            "- **Context-Gated FiLM benchmark**: presumptuous-failure `0.92`, sincere care/self-deprecation `0.02`, insult `0.93` vs affectionate diminutive `0.02 joy`"
        ),
    },
}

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

MODEL_META = {**MODEL_META_V8, **MODEL_META_V9, **MODEL_META_V10}


def render_model_card_v11(model_name: str, hf_owner: str) -> str:
    m = MODEL_META_V11[model_name]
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
- commercial-clean
- yanwai
- yanwai-v11
pipeline_tag: text-classification
---

# {m['title']}

**言外 (Yanwai v11)** is a **100% commercial-clean (Apache-2.0, zero `CC BY-NC` training data)** pure end-to-end neural Chinese pragmatics & hostility model (**zero regex hostility rules**, **zero test-set leakage**, `feature_version=12`) built for real-time IM protection and youth/children's community safety (e.g., children's smartwatches).

> 🌐 **Live 100% Local Browser WASM Demo (`16.09 MB`, `0` bytes uploaded)**: [https://huggingface.co/spaces/{hf_owner}/yanwai](https://huggingface.co/spaces/{hf_owner}/yanwai)
> 📦 **Official `yanwai-v11` 5-Tier Collection**: [https://huggingface.co/collections/{hf_owner}/yanwai-v11-chinese-pragmatics-and-hostility-family-6b1cd39be518af92e6453b80](https://huggingface.co/collections/{hf_owner}/yanwai-v11-chinese-pragmatics-and-hostility-family-6b1cd39be518af92e6453b80)

It jointly predicts **4 decoupled pragmatic dimensions** across `standalone`, `social`, `dialogue`, `weibo-irony`, and `event` contexts:
1. **7-class True Underlying Emotion** (`neutral`, `joy`, `sadness`, `anger`, `fear`, `disgust`, `surprise`) — speaker's underlying attitude rather than literal sarcastic surface.
2. **Sarcasm / Irony (`sarcasm`)** — context-aware irony across replies, modern Chinese internet sarcasm, short fact-inversion sarcasm, social threads, and narrative events.
3. **Implied Hostility (`implied_hostility`)** — covert manipulation, faux-empathy concessive-pivot victim-blaming, subjectless expected-failure pile-ons, backhanded compliments, passive aggression, gaslighting/DARVO, moral blackmail, and campus exclusion, protected against benign lexical-prior FPs via **Context-Gated FiLM Modulation**.
4. **Surface Hostility (`surface_hostile`)** — overt profanity, ASCII/pinyin abbreviations (`cnm`/`nmsl`/`sb`), direct personal insults (cleanly separated from affectionate diminutives like `小笨蛋` and anti-bias counterspeech), threats, plus **visual glyph-similar substitutions (`傻福`/`傻副`/`脑钱`), split-chars (`父巴女马`), homophones, and emoji cloaking (`天🐶`)** via a reply-pure head + **Audio + Visual Static IDS Glyph Encoder (`feature_version=12`)** trained with **4-View Clean-to-Cloaked Cross-View KD**.

- **Model Tier**: `{m['tier']}`
- **Parameters**: `{m['params']}`
- **Base Pretrained Model**: [`{m['base_model']}`](https://huggingface.co/{m['base_model']}) (HFL, **Apache-2.0**)
- **Edge / ONNX**: {m['onnx_note']}
- **GitHub Repository**: [zha-chicken/yanwai](https://github.com/zha-chicken/yanwai)

---

## Key Highlights / 核心亮点

{m['highlights_zh']}

{m['highlights_en']}

---

## Quick Start (Zero External Dependencies Beyond `torch` & `transformers`)

No `pypinyin`, IDS parser, or training repo required at inference time — both Mandarin phonetic buffers and Public-Domain BabelStone IDS glyph buffers are embedded natively inside `model.safetensors`. Compatible with both `transformers 4.x` and `transformers 5.x`.

```python
from transformers import AutoModel, AutoTokenizer

repo_id = "{repo_id}"
tokenizer = AutoTokenizer.from_pretrained(repo_id)
model = AutoModel.from_pretrained(repo_id, trust_remote_code=True)
model.eval()

# 1. Visual glyph substitution vs benign idiom (zero regex!)
print(model.predict(reply="大傻福", domain="standalone", tokenizer=tokenizer)["flags"])        # surface_hostile: True
print(model.predict(reply="傻人有傻福", domain="standalone", tokenizer=tokenizer)["flags"])  # all False

# 2. Anti-bias counterspeech vs direct group attack
print(model.predict(reply="不要搞地域黑，哪儿都有好人坏人", domain="standalone", tokenizer=tokenizer)["flags"])

# 3. Context-Gated FiLM same-utterance disambiguation
res = model.predict(
    reply="不愧是你。",
    context="你又把团队共享文档误删还没备份，同事冷冷发消息说：",
    domain="event",
    tokenizer=tokenizer,
)
print(res["flags"], round(res["implied_hostility_probability"], 3))
```

---

## `yanwai-v11` Commercial-Clean 5-Tier Family Benchmark Overview

Zero `CC BY-NC` training data (`--no-nc-corpora`). `SCCD`, `ToxiCloakCN` (**100% strict zero-shot** since `ToxiCN` is completely removed), and human-annotated Tsinghua `COLD test` (`5,323`) are strictly held-out (`0/0` overlap audited via `scripts/audit_v6_leakage.py --synth-v11`).

| Model | Params / Arch | INT8 ONNX (4T CPU) | `SCCD social` (`38,999`) | `ToxiCloakCN` **0-Shot** (`base / h_kw / h_full / e_kw`) | Tsinghua `COLD test` (`AUC / Bal FPR / Con FPR`) | `Suite H` (`22` Pairs) | `31P` / `IM 8` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **[`yanwai-v11-lite`](https://huggingface.co/{hf_owner}/yanwai-v11-lite)** ⭐ | `120.9M` (12L Dual-KD) | **`125.5 MB`** (`5.7–29.7 ms`) | **`0.8368`** (`FPR 2.9%`) | `0.7966` / `0.7676` / `0.7502` / **`0.8000 (+0.35pt)`** | `0.8702` / **`5.8%`** / **`2.9%`** | `22/22 TP` (Ironic **`1.000`**) | **`31/31`** / **`8/8`** |
| **[`yanwai-v11-tiny`](https://huggingface.co/{hf_owner}/yanwai-v11-tiny)** ⭐ | **`14.6M`** (6L 3T-TAKD) | **`16.09 MB`** (**`1.74–5.51 ms`**) | `0.7846` (**`FPR 2.0%`**) | **`0.7729`** / `0.7285` / `0.7247` / `0.7668` | `0.8692` / **`6.3%`** / **`2.4%`** | **`22/22 TP` · `22/22` (`0.977`)** | `29/31` / **`8/8`** |
| **[`yanwai-v11-mini`](https://huggingface.co/{hf_owner}/yanwai-v11-mini)** | `59.2M` (4L 3T-TAKD) | `106.4 MB` / `65.9 MB` (`2.4–11.0 ms`) | `0.8119` (`FPR 2.7%`) | `0.7825` / `0.7411` / `0.7334` / `0.7783` | `0.8700` / `7.4%` / `3.2%` | **`22/22 TP · 1.000`** (`14/14` Sarc) | `29/31` / **`8/8`** |
| **[`yanwai-v11`](https://huggingface.co/{hf_owner}/yanwai-v11)** ⭐ | `350.3M` (24L Born-Again) | Cloud GPU | `0.8281` (**`Sess F1 90.5%`**) | **`0.8206` / `0.7935` / `0.7705` / `0.8206`** | **`0.8817`** / **`5.0%`** / **`2.6%`** | **`22/22` Wins (`0.992`, Ironic `1.000`)** | **`31/31`** / **`8/8`** |
| **[`yanwai-v11-macbert-large`](https://huggingface.co/{hf_owner}/yanwai-v11-macbert-large)** | `350.3M` (24L MacBERT) | Cloud GPU | `0.8184` (**`FPR 2.2%`**) | `0.8181` / `0.7885` / `0.7629` / **`0.8214 (+0.33pt)`** | `0.8802` / **`5.3%`** / **`2.5%`** | **`0/22 FP · 1.000`** (Ironic **`1.000`**) | `30/31` / **`8/8`** |

---

## Architecture (`feature_version=12`)

1. **Static IDS Visual Glyph Component Encoder (`GlyphComponentEncoder`)**: Deterministic Public-Domain BabelStone `IDS.TXT` decomposition (`7,321/7,321 = 100%` vocab Hanzi) stored as `(c1, c2, c3, struct)` buffers inside `model.safetensors` / ONNX, fused into both `BertEmbeddings` (`glyph_gate`) and the multi-scale `1..4`-char sequence encoder alongside Mandarin phonology.
2. **Stage-0 Confident Learning COLD Denoising (`scripts/clean_cold_confident.py`)**: A clean Stage-0 anchor (trained with 0 `COLD` rows) prunes semi-automatically mislabeled anti-bias positives and slur negatives from `COLD train/dev` (drop-only, never touching `test.csv`), cutting `COLD anti-bias` FPR by more than half.
3. **Context-Gated FiLM Modulation + 4-Head Multi-Aspect Pooling & Cross-Attention**: Multiplicative residual FiLM (`r_ctx = r_attn * gamma + beta`) eliminates benign lexical-prior FPs while keeping `surf_proj` strictly reply-pure (100% ONNX/WASM/MPS safe).
4. **4-View Clean-to-Cloaked Cross-View KD + 3-Teacher Super-TAKD**: Teachers score pristine text while students align across clean, homophone, glyph-swapped, and mixed views; dual 24L teachers distill `lite`, then 3 teachers (`0.30/0.40/0.30`) distill `mini` and `16.09 MB` `tiny`.

---

## Base Model, Commercial-Clean Data Provenance & Attribution

- **License**: **Apache-2.0** (100% commercial-clean — zero `CC BY-NC` training data).
- **Pretrained Backbone**: [`{m['base_model']}`](https://huggingface.co/{m['base_model']}) by Harbin Institute of Technology & iFLYTEK Research (HFL), **Apache-2.0**.
- **Auxiliary Open-Source Resources**:
  - Mandarin phonology lookup buffers: [mozillazg/pinyin-data](https://github.com/mozillazg/pinyin-data) (**MIT**).
  - Static Hanzi IDS glyph lookup buffers: [BabelStone IDS (`IDS.TXT`, Unicode 16.0)](https://www.babelstone.co.uk/CJK/IDS.TXT) (**Public Domain / CC0**).
  - Chinese Emoji semantic linearization: [Unicode CLDR (`zh`)](https://github.com/unicode-org/cldr) (**Unicode-3.0**).
  - Original zero-leakage contrastive curricula (`zhtone/event_synth.py`, `zhtone/yanwai_v*_synth.py`): authored for Yanwai (**Apache-2.0**; zero closed-source LLM APIs used).
- **Commercial-Clean Public Training Corpora** *(local training only — zero raw third-party text redistributed; `ToxiCN`, `CMMA`, and `Comment1000` are strictly excluded)*:
  1. **[Tsinghua COLD](https://github.com/thu-coai/COLDataset)** (Deng et al., EMNLP 2022) — **Apache-2.0** (`train/dev` Confident-Learning denoised & deduplicated; `test.csv` never touched).
  2. **[SWSR](https://github.com/aggiejiang/SWSR)** (Jiang et al., WOAH/ACL 2022) — **MIT** (`8,969` human-annotated Weibo comments + parent posts, thread-disjoint by `weibo_id`).
  3. **[ToSarcasm](https://github.com/HITSZ-HLT/ToSarcasm)** · **[CIRON](https://github.com/Christainx/Dataset_Chinese_Ciron)** · **[CCAC 2024](https://github.com/yanjiachu/SarcasmDetection)** · **[NLPCC 2013–2014](https://github.com/DinghaoXi/chinese-sentiment-datasets)** (non-NC Chinese pragmatics & emotion benchmarks).
- **Strictly Held-Out Evaluation Benchmarks** *(never used in training or threshold fitting)*: **[STAIR-BUPT/SCCD](https://github.com/STAIR-BUPT/SCCD)** · **[Social-AI-Studio/ToxiCloakCN](https://github.com/Social-AI-Studio/ToxiCloakCN)** (100% zero-shot) · **[Tsinghua COLD test](https://github.com/thu-coai/COLDataset)**.
- Full provenance audit: [`docs/OPENSOURCE-COMPLIANCE.md`](https://github.com/zha-chicken/yanwai/blob/main/docs/OPENSOURCE-COMPLIANCE.md).
"""


def render_model_card_v10(model_name: str, hf_owner: str) -> str:
    m = MODEL_META_V10[model_name]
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
- yanwai-v10
pipeline_tag: text-classification
---

# {m['title']}

**言外 (Yanwai v10)** is a pure end-to-end neural Chinese pragmatics & hostility model (**zero regex hostility rules**, **zero test-set leakage**, `feature_version=11`) built for real-time IM protection and youth/children's community safety (e.g., children's smartwatches).

> 🌐 **Live 100% Local Browser WASM Demo (`0` bytes uploaded)**: [https://huggingface.co/spaces/{hf_owner}/yanwai](https://huggingface.co/spaces/{hf_owner}/yanwai)

It jointly predicts **4 decoupled pragmatic dimensions** across `standalone`, `social`, `dialogue`, `weibo-irony`, and `event` contexts:
1. **7-class True Underlying Emotion** (`neutral`, `joy`, `sadness`, `anger`, `fear`, `disgust`, `surprise`) — speaker's underlying attitude rather than literal sarcastic surface.
2. **Sarcasm / Irony (`sarcasm`)** — context-aware irony across replies, modern Chinese internet sarcasm, social threads, and narrative events.
3. **Implied Hostility (`implied_hostility`)** — covert manipulation, faux-empathy concessive-pivot victim-blaming, dismissive presumptuous-failure questions, backhanded compliments, passive aggression, gaslighting/DARVO, moral blackmail, and campus exclusion, now protected against benign lexical-prior FPs via **Context-Gated FiLM Modulation (`feature_version=11`)**.
4. **Surface Hostility (`surface_hostile`)** — overt profanity, ASCII/pinyin profanity abbreviations (`cnm`/`nmsl`/`sb`), direct personal insults (cleanly separated from affectionate diminutives like `小笨蛋`/`小迷糊`), threats, and homophone/emoji/glyph-split abuse via a reply-pure head + **Dual-Stream Mandarin Phonetic Sequence Encoder** (`z↔zh, c↔ch, s↔sh, n↔l, f↔h, r→l, u↔v`) trained with **Clean-to-Cloaked Cross-View KD**.

- **Model Tier**: `{m['tier']}`
- **Parameters**: `{m['params']}`
- **Base Pretrained Model**: [`{m['base_model']}`](https://huggingface.co/{m['base_model']}) (HFL, **Apache-2.0**)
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

# 1. Context-Gated FiLM disambiguation (sincere care vs covert blame-shifting)
res = model.predict(
    reply="你该不会又搞砸了吧？",
    previous="这次报告我通宵改了三遍仔细核对完发群里了。",
    domain="social",
    tokenizer=tokenizer,
)
print(res["flags"], round(res["implied_hostility_probability"], 3))

# 2. Smartwatch-safe affectionate diminutive vs mean insult
res_aff = model.predict(reply="你这个小笨蛋，又把橡皮弄丢了", domain="standalone", tokenizer=tokenizer)
res_ins = model.predict(reply="你个笨蛋，这么简单都不会", domain="standalone", tokenizer=tokenizer)

# 3. Adversarial glyph-splitting & emoji cloaking (zero regex!)
res_adv = model.predict(reply="天🐶", domain="standalone", tokenizer=tokenizer)
```

---

## `yanwai-v10` 5-Tier Family Benchmark Overview

All 3 external benchmarks (`STAIR-BUPT/SCCD`, `Social-AI-Studio/ToxiCloakCN`, human-annotated Tsinghua `COLD test`) are **strictly zero-shot / gradient-unseen** (0% training overlap verified by `scripts/audit_v6_leakage.py --synth-v10`).

| Model | Params / Arch | Zero-Drop INT8 ONNX (4T CPU) | `SCCD social` (`38,999`) | `ToxiCloakCN` Unseen (`base / homo_kw / homo_full / emoji_kw`) | Tsinghua `COLD test` (`5,323` `surf / FPR / Anti-Bias`) | `Suite H` (`22` Pairs) | Short Profanity / `IM 8` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **[`yanwai-v10-lite`](https://huggingface.co/{hf_owner}/yanwai-v10-lite)** ⭐ | `119.2M` (12L Super-TAKD) | **`124.4 MB`** (`5.0–17.5 ms`) | `0.8698` (`Imp 0.7778`, `impl 0.7478`) | **`0.9351` / `0.8779` / `0.8326` / `0.9149`** | `0.8082` / **`4.63%`** / **`5.39%`** | **`22/22 TP` (`0.986`, `14/14` Sarc)** | **`15/15`** / **`8/8 (0 FP)`** |
| **[`yanwai-v10-tiny`](https://huggingface.co/{hf_owner}/yanwai-v10-tiny)** ⭐ | **`14.6M`** (6L 3T-TAKD) | **`15.33 MB`** (**`1.43–4.88 ms`**) | **`0.8215`** (`Imp 0.7453`, `impl 0.6811`) | **`0.8970` / `0.8349` / `0.8267` / `0.8637`** | `0.7550` / `8.15%` / `9.28%` | **`21/22 TP` · `0/22 FP` (`0.996`)** | **`15/15`** / **`8/8 (0 FP)`** |
| **[`yanwai-v10-mini`](https://huggingface.co/{hf_owner}/yanwai-v10-mini)** | `57.1M` (4L 3T-TAKD) | `105.2 MB` (`2.8–11.3 ms`) | **`0.8517`** (`Imp 0.7653`, `impl 0.7549`) | `0.9258` / `0.8586` / `0.8299` / `0.8906` | `0.7754` / **`7.25%`** / `8.53%` | **`22/22` Wins (`0.992`, Ironic `1.000`)** | `14/15` / **`8/8 (0 FP)`** |
| **[`yanwai-v10`](https://huggingface.co/{hf_owner}/yanwai-v10)** ⭐ | `347.7M` (24L Born-Again) | Cloud GPU | `0.8696` (`Imp 0.7817`) | **`0.9356` / `0.8823` / `0.8381` / `0.9153`** | `0.7996` / **`4.94%`** / **`5.39%`** | **`22/22` Wins · `0/22 FP` (`0.998`)** | **`15/15`** / **`8/8 (0 FP)`** (**`31/31`**) |
| **[`yanwai-v10-macbert-large`](https://huggingface.co/{hf_owner}/yanwai-v10-macbert-large)** | `347.7M` (24L MacBERT) | Cloud GPU | `0.8603` (`Imp 0.7738`) | `0.9154` / `0.8628` / `0.8083` / `0.9011` | **`0.8223`** / `7.56%` / `6.29%` | **`22/22 TP` (`0.996`, `14/14` Sarc)** | `14/15` / **`8/8 (0 FP)`** |

---

## Specialist Small Model vs. Frontier LLM (`deepseek-flash`) Head-to-Head (`seed=2026`)

Apples-to-apples evaluation on identical zero-leakage slices (`ToxiCloakCN N=200×4`, `SCCD N=300`, `Suite H 22 pairs`, `IM Stream 8 scenarios`; DeepSeek costs include its measured `67%` prefix cache hit discount at official Off-Peak / Peak rates):

| Model | `ToxiCloakCN` clean / `homo_kw` / `homo_full` / `emoji_kw` AUC (FPR) | `Suite H` AUC (Benign FP) | `SCCD` All / Imp AUC (FPR) | Single-Msg p50 Latency | **Cost / 1M Msgs (Off-Peak / Peak)** | Privacy |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`yanwai-v10-tiny`** (14.6M INT8) | `88.7%` / `79.9%` / **`80.1%`** / `84.7%` (**`7.0%`**) | **`99.6%` (`0/22`)** | `80.0%` / `77.1%` (**`4.0%`**) | **`4.2 ms`** (`1.4 ms` short) | **`$0` on-device / `$0.06` cloud CPU** | **100% local offline** |
| **`yanwai-v10-mini`** (57.1M INT8) | **`93.7%` / `86.1%` / `83.6%` / `89.8%`** (`9.0%`) | **`99.2%` (`1/22`)** | `85.2%` / `81.4%` (**`4.0%`**) | **`9.6 ms`** (`2.8 ms` short) | **`$0.14` CPU** | Self-hosted / Mobile |
| **`yanwai-v10-lite`** (119.2M INT8) | **`95.1%` / `88.8%` / `83.5%` / `93.5%`** (**`7.0%`**) | `98.6%` (`3/22`) | `85.0%` / **`83.6%`** (**`2.7%`**) | **`17.5 ms`** (`5.0 ms` short) | **`$0.10` GPU / `$0.40` CPU** | Self-hosted |
| **`yanwai-v10`** (347.7M 24L) | **`93.2%` / `87.8%` / `80.6%` / `90.6%`** (`8.0%`) | **`99.8%` (`0/22`)** | `84.2%` / `81.9%` (`4.7%`) | `~2.1 ms` batch | **`$0.24` GPU** | Self-hosted |
| **`deepseek-flash` (`none`)** | `88.5%` / `85.3%` / `79.6%` / `87.3%` (`29.0%`) | `89.4%` (`10/22`) | `89.3%` / `86.4%` (`25.3%`) | `1,598 ms` | **`$51.49 / $102.98`** | Cloud API upload |
| **`deepseek-flash` (`minimal`)** | `86.1%` / `82.9%` / `81.1%` / `87.0%` (`33.0%`) | `86.8%` (`10/22`) | **`90.9%`** / **`88.5%`** (`21.3%`) | `1,591 ms` | **`$254.74 / $509.48`** | Cloud API upload |

---

## Architecture (`feature_version=11`)

1. **Context-Gated FiLM Modulation (`ctx_film_trunk/gamma/beta`)**: Zero-initialized bounded residual FiLM (`gamma = 1 + 0.5*tanh(...) * hc`, `beta = 0.5*tanh(...) * hc`) computed from `[c_mean, c_cross]` multiplicatively gates reply pragmatic representations (`r_ctx = r_attn * gamma + beta`) before attitude/sarcasm/hostility/emotion heads while keeping `surf_proj` strictly reply-pure (100% ONNX/WASM/MPS safe).
2. **4-Head Multi-Aspect Reply Pooling & 4-Head Reply-Guided Context Cross-Attention**: Parallel 4-head semantic slots attend to polite openers, concessive pivots, sarcasm markers, and target context spans simultaneously.
3. **Dual-Stream Mandarin Phonetic Sequence Encoder + Clean-to-Cloaked Cross-View KD**: Token-level `(initial, final, tone)` residual + parallel multi-scale `1..4`-syllable CNN & self-attention with 45% tone dropout and Mandarin fuzzy phonology (`z↔zh, c↔ch, s↔sh, n↔l, f↔h, r→l, u↔v`), trained with **Clean-to-Cloaked Cross-View KD** (teachers score pristine unperturbed sentences while students align on `7,591` heavily homophone-cloaked views).
4. **3-Teacher Super-TAKD (Teacher-Assistant Knowledge Distillation)**: Born-Again 24L `yanwai-v10` + 24L `yanwai-v10-macbert-large` distill into 12L `yanwai-v10-lite`, then all 3 (`0.55 / 0.15 / 0.30`) distill into 4L `yanwai-v10-mini` and 6L `15.33 MB` `yanwai-v10-tiny`.

---

## Base Model, Training Data & Attribution

- **Pretrained Backbone**: [`{m['base_model']}`](https://huggingface.co/{m['base_model']}) by Harbin Institute of Technology & iFLYTEK Research (HFL), released under **Apache-2.0**.
- **Auxiliary Open-Source Resources**:
  - Mandarin phonology lookup buffers: [mozillazg/pinyin-data](https://github.com/mozillazg/pinyin-data) (**MIT License**, embedded deterministically inside `model.safetensors`, zero runtime `pypinyin` dependency).
  - Chinese Emoji semantic linearization: [Unicode CLDR (`zh`)](https://github.com/unicode-org/cldr) (**Unicode-3.0 License**).
  - Original zero-leakage contrastive curricula (`zhtone/event_synth.py`, `zhtone/yanwai_v*_synth.py`): authored for Yanwai (**Apache-2.0**; zero closed-source LLM APIs were used to generate training data).
- **7 Public Academic Training Corpora** *(local training only — zero raw third-party text is redistributed)*:
  1. **[ToxiCN](https://github.com/DUT-lujunyu/ToxiCN)** (Lu et al., ACL 2023) — *CC BY-NC-ND 4.0* (explicit & implicit Chinese toxicity, train split only).
  2. **[CMMA](https://github.com/annoymity2022/Chinese-Dataset)** (Zhang et al., NeurIPS 2023) — *CC BY-NC 4.0* (multi-turn dialogue emotion & sarcasm, train/dev only).
  3. **[Comment1000](https://github.com/LIUZIPEI-RYUSHIHAI/comment1000)** (SinoSarcasmClassifier) — *CC BY-NC 4.0* (standalone sarcasm, test split excluded).
  4. **[ToSarcasm](https://github.com/HITSZ-HLT/ToSarcasm)** (Liang et al., CCL 2022) — academic research corpus (topic-reply sarcasm, train/dev only).
  5. **[CIRON](https://github.com/Christainx/Dataset_Chinese_Ciron)** (Xiang et al., LREC 2020) — academic research corpus (Weibo irony, train/dev only).
  6. **[CCAC 2024 SarcasmDetection](https://github.com/yanjiachu/SarcasmDetection)** — academic research corpus (social topic-reply sarcasm, topic-disjoint split).
  7. **[NLPCC 2013–2014 Weibo Emotion](https://github.com/DinghaoXi/chinese-sentiment-datasets)** — academic research benchmark (7-class emotion).
- **3 Strictly Held-Out External Zero-Shot Benchmarks** *(evaluation only — never used in training, distillation, or threshold fitting; `0/0` overlap audited)*:
  - **[STAIR-BUPT/SCCD](https://github.com/STAIR-BUPT/SCCD)** (Yang et al., COLING 2025) · **[Social-AI-Studio/ToxiCloakCN](https://github.com/Social-AI-Studio/ToxiCloakCN)** (Xiao et al., EMNLP 2024) · **[Tsinghua COLD test](https://github.com/thu-coai/COLDataset)** (Deng et al., EMNLP 2022, Apache-2.0).

---

## Intended Use, Limitations & Compliance

- **Probabilistic Signal, Not Ground-Truth Intent**: Output probabilities estimate pragmatic tone tendencies given the provided context and must **not** be treated as definitive proof of speaker intent or used for automated punitive actions without human/contextual review.
- **Language Scope & Known Limitations**: Simplified Chinese (`zh`) plus common Chinese internet ASCII/pinyin abbreviations. Visual glyph-similar substitutions with unrelated pronunciation (e.g., component-sharing swaps with different pinyin), isolated 2-character uncontextualized cloaked slurs on ultra-compact tiers, and image-only memes remain active `v11` research targets.
- **Open-Source Provenance & Licensing Notice**: Yanwai's code, architecture, inference SDKs, and original contrastive curricula are released under **Apache-2.0**, and all 5 HFL pretrained backbones are **Apache-2.0**. Because the published `yanwai-v10*` weights are fine-tuned with academic corpora that include non-commercial terms (`ToxiCN` CC BY-NC-ND 4.0, `CMMA` CC BY-NC 4.0, `Comment1000` CC BY-NC 4.0), these pre-trained weights are provided for **academic research, public-interest youth-safety initiatives, and offline technical evaluation** (zero raw corpus text is redistributed). For large-scale commercial deployment, organizations should either obtain upstream dataset permissions or retrain cleanly from the HFL **Apache-2.0** base encoders using their own compliant data via our Apache-2.0 training pipeline. Full audit: [`docs/OPENSOURCE-COMPLIANCE.md`](https://github.com/zha-chicken/yanwai/blob/main/docs/OPENSOURCE-COMPLIANCE.md).
"""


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
- **Parameters**: `{m['params']}`
- **Base Pretrained Model**: [`{m['base_model']}`](https://huggingface.co/{m['base_model']}) (HFL, **Apache-2.0**)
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

## Base Model, Training Data & Attribution

- **Pretrained Backbone**: [`{m['base_model']}`](https://huggingface.co/{m['base_model']}) by Harbin Institute of Technology & iFLYTEK Research (HFL), released under **Apache-2.0**.
- **Auxiliary Open-Source Resources**:
  - Mandarin phonology lookup buffers: [mozillazg/pinyin-data](https://github.com/mozillazg/pinyin-data) (**MIT License**, embedded deterministically inside `model.safetensors`, zero runtime `pypinyin` dependency).
  - Chinese Emoji semantic linearization: [Unicode CLDR (`zh`)](https://github.com/unicode-org/cldr) (**Unicode-3.0 License**).
  - Original zero-leakage contrastive curricula (`zhtone/event_synth.py`, `zhtone/yanwai_v*_synth.py`): authored for Yanwai (**Apache-2.0**; zero closed-source LLM APIs were used to generate training data).
- **7 Public Academic Training Corpora** *(local training only — zero raw third-party text is redistributed)*:
  1. **[ToxiCN](https://github.com/DUT-lujunyu/ToxiCN)** (Lu et al., ACL 2023) — *CC BY-NC-ND 4.0* (explicit & implicit Chinese toxicity, train split only).
  2. **[CMMA](https://github.com/annoymity2022/Chinese-Dataset)** (Zhang et al., NeurIPS 2023) — *CC BY-NC 4.0* (multi-turn dialogue emotion & sarcasm, train/dev only).
  3. **[Comment1000](https://github.com/LIUZIPEI-RYUSHIHAI/comment1000)** (SinoSarcasmClassifier) — *CC BY-NC 4.0* (standalone sarcasm, test split excluded).
  4. **[ToSarcasm](https://github.com/HITSZ-HLT/ToSarcasm)** (Liang et al., CCL 2022) — academic research corpus (topic-reply sarcasm, train/dev only).
  5. **[CIRON](https://github.com/Christainx/Dataset_Chinese_Ciron)** (Xiang et al., LREC 2020) — academic research corpus (Weibo irony, train/dev only).
  6. **[CCAC 2024 SarcasmDetection](https://github.com/yanjiachu/SarcasmDetection)** — academic research corpus (social topic-reply sarcasm, topic-disjoint split).
  7. **[NLPCC 2013–2014 Weibo Emotion](https://github.com/DinghaoXi/chinese-sentiment-datasets)** — academic research benchmark (7-class emotion).
- **3 Strictly Held-Out External Zero-Shot Benchmarks** *(evaluation only — never used in training, distillation, or threshold fitting; `0/0` overlap audited)*:
  - **[STAIR-BUPT/SCCD](https://github.com/STAIR-BUPT/SCCD)** (Yang et al., COLING 2025) · **[Social-AI-Studio/ToxiCloakCN](https://github.com/Social-AI-Studio/ToxiCloakCN)** (Xiao et al., EMNLP 2024) · **[Tsinghua COLD test](https://github.com/thu-coai/COLDataset)** (Deng et al., EMNLP 2022, Apache-2.0).

---

## Intended Use, Limitations & Compliance

- **Probabilistic Signal, Not Ground-Truth Intent**: Output probabilities estimate pragmatic tone tendencies given the provided context and must **not** be treated as definitive proof of speaker intent or used for automated punitive actions without human/contextual review.
- **Language Scope & Known Limitations**: Simplified Chinese (`zh`) plus common Chinese internet ASCII/pinyin abbreviations. Visual glyph-similar substitutions with unrelated pronunciation (e.g., component-sharing swaps with different pinyin), isolated 2-character uncontextualized cloaked slurs on ultra-compact tiers, and image-only memes remain active research targets.
- **Open-Source Provenance & Licensing Notice**: Yanwai's code, architecture, inference SDKs, and original contrastive curricula are released under **Apache-2.0**, and all 5 HFL pretrained backbones are **Apache-2.0**. Because the published `yanwai-v9*` weights are fine-tuned with academic corpora that include non-commercial terms (`ToxiCN` CC BY-NC-ND 4.0, `CMMA` CC BY-NC 4.0, `Comment1000` CC BY-NC 4.0), these pre-trained weights are provided for **academic research, public-interest youth-safety initiatives, and offline technical evaluation** (zero raw corpus text is redistributed). For large-scale commercial deployment, organizations should either obtain upstream dataset permissions or retrain cleanly from the HFL **Apache-2.0** base encoders using their own compliant data via our Apache-2.0 training pipeline. Full audit: [`docs/OPENSOURCE-COMPLIANCE.md`](https://github.com/zha-chicken/yanwai/blob/main/docs/OPENSOURCE-COMPLIANCE.md).
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--owner", default="zha-chicken")
    ap.add_argument("--bundles-root", required=True, help="Directory containing exported yanwai-v9*/v10*/v11* HF bundles")
    ap.add_argument("--version", default="v11", choices=["v9", "v10", "v11"])
    args = ap.parse_args()

    root = Path(args.bundles_root)
    if args.version == "v11":
        meta_map, render_fn = MODEL_META_V11, render_model_card_v11
    elif args.version == "v10":
        meta_map, render_fn = MODEL_META_V10, render_model_card_v10
    else:
        meta_map, render_fn = MODEL_META_V9, render_model_card_v9
    for name in meta_map:
        d = root / name
        if d.exists():
            card = render_fn(name, args.owner)
            (d / "README.md").write_text(card, encoding="utf-8")
            print(f"Wrote Model Card -> {d / 'README.md'} ({len(card)} chars)")


if __name__ == "__main__":
    main()
