---
language:
- zh
license: cc-by-nc-4.0
library_name: transformers
base_model: hfl/chinese-roberta-wwm-ext-large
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

# 言外 Yanwai v10 (24L Cloud GPU Flagship — Born-Again Clean-View KD + FiLM)

> ⚠️ **Legacy Academic Release (`CC BY-NC 4.0` Weights)**: Yanwai code & SDKs are **Apache-2.0**, while legacy `v1..v10` weights carry `CC BY-NC 4.0` non-commercial terms due to upstream `ToxiCN`/`CMMA`/`Comment1000`. For **100% commercial-clean (`Apache-2.0` / `MIT`, zero `CC BY-NC`)** deployment, please use [`yanwai-v11+`](https://huggingface.co/collections/zha-chicken/yanwai-v11-chinese-pragmatics-and-hostility-family-6b1cd39be518af92e6453b80), [`yanwai-santa`](https://huggingface.co/collections/zha-chicken/yanwai-santa-14b-distilled-zero-nc-pragmatics-family-6b30961306fc856a2c44a4b8), [`yanwai-nextgen`](https://github.com/zha-chicken/yanwai/releases/tag/yanwai-nextgen), or [`yanwai-v16`](https://github.com/zha-chicken/yanwai/releases/tag/yanwai-v16).

**言外 (Yanwai v10)** is a pure end-to-end neural Chinese pragmatics & hostility model (**zero regex hostility rules**, **zero test-set leakage**, `feature_version=11`) built for real-time IM protection and youth/children's community safety (e.g., children's smartwatches).

> 🌐 **Live 100% Local Browser WASM Demo (`0` bytes uploaded)**: [https://huggingface.co/spaces/zha-chicken/yanwai](https://huggingface.co/spaces/zha-chicken/yanwai)

It jointly predicts **4 decoupled pragmatic dimensions** across `standalone`, `social`, `dialogue`, `weibo-irony`, and `event` contexts:
1. **7-class True Underlying Emotion** (`neutral`, `joy`, `sadness`, `anger`, `fear`, `disgust`, `surprise`) — speaker's underlying attitude rather than literal sarcastic surface.
2. **Sarcasm / Irony (`sarcasm`)** — context-aware irony across replies, modern Chinese internet sarcasm, social threads, and narrative events.
3. **Implied Hostility (`implied_hostility`)** — covert manipulation, faux-empathy concessive-pivot victim-blaming, dismissive presumptuous-failure questions, backhanded compliments, passive aggression, gaslighting/DARVO, moral blackmail, and campus exclusion, now protected against benign lexical-prior FPs via **Context-Gated FiLM Modulation (`feature_version=11`)**.
4. **Surface Hostility (`surface_hostile`)** — overt profanity, ASCII/pinyin profanity abbreviations (`cnm`/`nmsl`/`sb`), direct personal insults (cleanly separated from affectionate diminutives like `小笨蛋`/`小迷糊`), threats, and homophone/emoji/glyph-split abuse via a reply-pure head + **Dual-Stream Mandarin Phonetic Sequence Encoder** (`z↔zh, c↔ch, s↔sh, n↔l, f↔h, r→l, u↔v`) trained with **Clean-to-Cloaked Cross-View KD**.

- **Model Tier**: `24-Layer Cloud GPU Flagship Super-Teacher (Born-Again Dual-Teacher + Clean-View KD 0.45/0.55)`
- **Parameters**: `347.7M (24L, h=1024)`
- **Base Pretrained Model**: [`hfl/chinese-roberta-wwm-ext-large`](https://huggingface.co/hfl/chinese-roberta-wwm-ext-large) (HFL, **Apache-2.0**)
- **Edge / ONNX**: Recommended for GPU / cloud moderation & teacher distillation; for CPU/edge see `yanwai-v10-lite`, `yanwai-v10-mini`, or `yanwai-v10-tiny`.
- **GitHub Repository**: [zha-chicken/yanwai](https://github.com/zha-chicken/yanwai)

---

## Key Highlights / 核心亮点

- **全维度无短板的 24 层云端旗舰**：盲测探针 **`31/31 (100%)` 满分**（短明骂 `15/15` + 短良性 `10/10` + 日常事件 `3/3` + 硬语用 `3/3`）、**IM 8 场景 `8/8 (0 FP)`**（修好 `v9` 的唯一误报）、**`Suite H` `22/22` 全胜 · `0/22 (0.0%)` 零误报 (`ROC AUC = 0.998`)**
- **Clean-to-Cloaked 跨视角蒸馏拉升全系对抗鲁棒**：`ToxiCloakCN` 未见全面刷新（原文 **`0.9356 +0.65pt`**、关键词谐音 **`0.8823`**、全句谐音 **`0.8381`**、Emoji **`0.9153 / 0.8733`**），清华 `COLD test` 误报率仅 **`4.94%`**（`Anti-Bias FPR 5.39%`）
- **全自然验证集历史新高 + 8/8 难点机制满分**：`NLPCC` `0.5245`、`CCAC` `0.7530`、`ToxiCN_ctx surf` `0.9296`、`replies-v7 69/74 (93.2%)`；`C1/B1/B4/I5/H3/H4/拆字(0.87)/谐音表情(0.75)` 全中

- **Zero-weakness 24L Cloud Flagship**: **`31/31 (100%)` blind probes** (`15/15` short profanity, `10/10` short benign) · **IM Stream `8/8 (0 FP)`** · **`Suite H` `22/22` Pair Wins & `0/22` FP (`ROC AUC = 0.998`)**
- **Clean-to-Cloaked Cross-View KD**: `ToxiCloakCN` unseen **`0.9356` / `0.8823` / `0.8381` / `0.9153`**, `COLD test` FPR **`4.94%`** (`Anti-Bias 5.39%`), `SCCD social 0.8696` (`Imp 0.7817`)
- **All-time natural val highs**: `NLPCC 0.5245`, `CCAC 0.7530`, `ToxiCN_ctx surf 0.9296`, `replies-v7 69/74 (93.2%)`

---

## Quick Start (Zero External Dependencies Beyond `torch` & `transformers`)

No `pypinyin` or training repo required at inference time — Mandarin phonetic lookup buffers are embedded natively inside `model.safetensors`. Compatible with both `transformers 4.x` and `transformers 5.x`.

```python
from transformers import AutoModel, AutoTokenizer

repo_id = "zha-chicken/yanwai-v10"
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
| **[`yanwai-v10-lite`](https://huggingface.co/zha-chicken/yanwai-v10-lite)** ⭐ | `119.2M` (12L Super-TAKD) | **`124.4 MB`** (`5.0–17.5 ms`) | `0.8698` (`Imp 0.7778`, `impl 0.7478`) | **`0.9351` / `0.8779` / `0.8326` / `0.9149`** | `0.8082` / **`4.63%`** / **`5.39%`** | **`22/22 TP` (`0.986`, `14/14` Sarc)** | **`15/15`** / **`8/8 (0 FP)`** |
| **[`yanwai-v10-tiny`](https://huggingface.co/zha-chicken/yanwai-v10-tiny)** ⭐ | **`14.6M`** (6L 3T-TAKD) | **`15.33 MB`** (**`1.43–4.88 ms`**) | **`0.8215`** (`Imp 0.7453`, `impl 0.6811`) | **`0.8970` / `0.8349` / `0.8267` / `0.8637`** | `0.7550` / `8.15%` / `9.28%` | **`21/22 TP` · `0/22 FP` (`0.996`)** | **`15/15`** / **`8/8 (0 FP)`** |
| **[`yanwai-v10-mini`](https://huggingface.co/zha-chicken/yanwai-v10-mini)** | `57.1M` (4L 3T-TAKD) | `105.2 MB` (`2.8–11.3 ms`) | **`0.8517`** (`Imp 0.7653`, `impl 0.7549`) | `0.9258` / `0.8586` / `0.8299` / `0.8906` | `0.7754` / **`7.25%`** / `8.53%` | **`22/22` Wins (`0.992`, Ironic `1.000`)** | `14/15` / **`8/8 (0 FP)`** |
| **[`yanwai-v10`](https://huggingface.co/zha-chicken/yanwai-v10)** ⭐ | `347.7M` (24L Born-Again) | Cloud GPU | `0.8696` (`Imp 0.7817`) | **`0.9356` / `0.8823` / `0.8381` / `0.9153`** | `0.7996` / **`4.94%`** / **`5.39%`** | **`22/22` Wins · `0/22 FP` (`0.998`)** | **`15/15`** / **`8/8 (0 FP)`** (**`31/31`**) |
| **[`yanwai-v10-macbert-large`](https://huggingface.co/zha-chicken/yanwai-v10-macbert-large)** | `347.7M` (24L MacBERT) | Cloud GPU | `0.8603` (`Imp 0.7738`) | `0.9154` / `0.8628` / `0.8083` / `0.9011` | **`0.8223`** / `7.56%` / `6.29%` | **`22/22 TP` (`0.996`, `14/14` Sarc)** | `14/15` / **`8/8 (0 FP)`** |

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

- **Pretrained Backbone**: [`hfl/chinese-roberta-wwm-ext-large`](https://huggingface.co/hfl/chinese-roberta-wwm-ext-large) by Harbin Institute of Technology & iFLYTEK Research (HFL), released under **Apache-2.0**.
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
