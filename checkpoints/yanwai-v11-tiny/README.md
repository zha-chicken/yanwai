---
language:
- zh
license: apache-2.0
library_name: transformers
base_model: hfl/minirbt-h256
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

# 言外 Yanwai v11 Tiny ⭐ (14.6M Commercial-Clean Smartwatch & Browser WASM — Apache-2.0)

**言外 (Yanwai v11)** is a **100% commercial-clean (Apache-2.0, zero `CC BY-NC` training data)** pure end-to-end neural Chinese pragmatics & hostility model (**zero regex hostility rules**, **zero test-set leakage**, `feature_version=12`) built for real-time IM protection and youth/children's community safety (e.g., children's smartwatches).

> 🌐 **Live 100% Local Browser WASM Demo (`16.09 MB`, `0` bytes uploaded)**: [https://huggingface.co/spaces/zha-chicken/yanwai](https://huggingface.co/spaces/zha-chicken/yanwai)
> 📦 **Official `yanwai-v11` 5-Tier Collection**: [https://huggingface.co/collections/zha-chicken/yanwai-v11-chinese-pragmatics-and-hostility-family-6b1cd39be518af92e6453b80](https://huggingface.co/collections/zha-chicken/yanwai-v11-chinese-pragmatics-and-hostility-family-6b1cd39be518af92e6453b80)

It jointly predicts **4 decoupled pragmatic dimensions** across `standalone`, `social`, `dialogue`, `weibo-irony`, and `event` contexts:
1. **7-class True Underlying Emotion** (`neutral`, `joy`, `sadness`, `anger`, `fear`, `disgust`, `surprise`) — speaker's underlying attitude rather than literal sarcastic surface.
2. **Sarcasm / Irony (`sarcasm`)** — context-aware irony across replies, modern Chinese internet sarcasm, short fact-inversion sarcasm, social threads, and narrative events.
3. **Implied Hostility (`implied_hostility`)** — covert manipulation, faux-empathy concessive-pivot victim-blaming, subjectless expected-failure pile-ons, backhanded compliments, passive aggression, gaslighting/DARVO, moral blackmail, and campus exclusion, protected against benign lexical-prior FPs via **Context-Gated FiLM Modulation**.
4. **Surface Hostility (`surface_hostile`)** — overt profanity, ASCII/pinyin abbreviations (`cnm`/`nmsl`/`sb`), direct personal insults (cleanly separated from affectionate diminutives like `小笨蛋` and anti-bias counterspeech), threats, plus **visual glyph-similar substitutions (`傻福`/`傻副`/`脑钱`), split-chars (`父巴女马`), homophones, and emoji cloaking (`天🐶`)** via a reply-pure head + **Audio + Visual Static IDS Glyph Encoder (`feature_version=12`)** trained with **4-View Clean-to-Cloaked Cross-View KD**.

- **Model Tier**: `100% Commercial-Clean On-Device Smartwatch / Browser WASM / Bilibili Toy Edge (3-Teacher TAKD + 4-View Clean-KD)`
- **Parameters**: `14.6M (6L, h=256)`
- **Base Pretrained Model**: [`hfl/minirbt-h256`](https://huggingface.co/hfl/minirbt-h256) (HFL, **Apache-2.0**)
- **Edge / ONNX**: Per-Channel Full `QUInt8` ONNX (near-zero logit diff `0.018–0.059`, native WASM): **`16.09 MB`** (`3.54×` smaller) · **`1.74 / 4.04 / 5.51 ms` p50** (4T CPU).
- **GitHub Repository**: [zha-chicken/yanwai](https://github.com/zha-chicken/yanwai)

---

## Key Highlights / 核心亮点

- **专为儿童手表、浏览器 WASM 与 B 站离线 Toy 打造的 100% 商用合规端侧模型**：仅 **`16.09 MB` 逐通道 INT8 ONNX**（含静态 IDS 汉字部件表与双流拼音表，**0 字节聊天上传**、`1.74 ms` 短句响应、`0.018–0.059` 极低量化误差）
- **低误报与高拦截兼得**：**`IM 8/8 (0 FP)`**、**`Suite H 22/22 TP · 22/22 胜` (`ROC AUC 0.977`, `Ironic AUC 0.990`)**；`COLD test` `Bal FPR` 大降至 **`6.3%`**（`other_safe 2.1%`，保守档 **`2.4%` / `other_safe 0.7%`**）；`SCCD` 均衡误报仅 **`2.0%`**（保守档 `0.9%`，`seed=2026` 同口径切片误报 **`0.7%`** 比 `DeepSeek-Flash` 低 **`36×`**！）
- **音 + 形抗绕过 + 短语境反讽觉醒**：严格 0-shot `ToxiCloakCN` 跃升至 **`0.7729`**；`傻福 / 大傻福 / 傻幅 / 脑钱 / 天🐶 / 你父巴女马全一夕七了 / nmsl` 全线 **`0.98–1.00T`**，`小笨蛋 / 烤脑花 / 脑花 / 傻桌 / 真诚为你好 / 善意不愧是你` 全部精准放行

- **100% Commercial-Clean Apache-2.0 on-device model (`16.09 MB` INT8 ONNX)**: Embeds both Mandarin phonology & Public-Domain BabelStone IDS glyph buffers natively (`1.74–5.51 ms` 4T CPU, max logit diff `0.018–0.059`, zero cloud upload)
- **Ultra-low community FPR**: **`IM 8/8 (0 FP)`** · **`Suite H 22/22 TP / 22/22 Wins` (`Ironic AUC 0.990`)** · `COLD` Bal FPR **`6.3%`** (`other_safe 2.1%`; Conservative **`2.4%`**, `other_safe 0.7%`) · `SCCD` Bal FPR **`2.0%`** (**`36×` lower FPR** than `DeepSeek-Flash` on the `seed=2026` slice: `0.7% vs 25.3%`)
- **Audio + Glyph anti-cloaking**: Strict 0-shot `ToxiCloakCN` **`0.7729`**, nails glyph/split/emoji/ASCII cloaking (`0.98–1.00`) while clearing affectionate diminutives, food controls, sincere care, and benign praise

---

## Quick Start (Zero External Dependencies Beyond `torch` & `transformers`)

No `pypinyin`, IDS parser, or training repo required at inference time — both Mandarin phonetic buffers and Public-Domain BabelStone IDS glyph buffers are embedded natively inside `model.safetensors`. Compatible with both `transformers 4.x` and `transformers 5.x`.

```python
from transformers import AutoModel, AutoTokenizer

repo_id = "zha-chicken/yanwai-v11-tiny"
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
| **[`yanwai-v11-lite`](https://huggingface.co/zha-chicken/yanwai-v11-lite)** ⭐ | `120.9M` (12L Dual-KD) | **`125.5 MB`** (`5.7–29.7 ms`) | **`0.8368`** (`FPR 2.9%`) | `0.7966` / `0.7676` / `0.7502` / **`0.8000 (+0.35pt)`** | `0.8702` / **`5.8%`** / **`2.9%`** | `22/22 TP` (Ironic **`1.000`**) | **`31/31`** / **`8/8`** |
| **[`yanwai-v11-tiny`](https://huggingface.co/zha-chicken/yanwai-v11-tiny)** ⭐ | **`14.6M`** (6L 3T-TAKD) | **`16.09 MB`** (**`1.74–5.51 ms`**) | `0.7846` (**`FPR 2.0%`**) | **`0.7729`** / `0.7285` / `0.7247` / `0.7668` | `0.8692` / **`6.3%`** / **`2.4%`** | **`22/22 TP` · `22/22` (`0.977`)** | `29/31` / **`8/8`** |
| **[`yanwai-v11-mini`](https://huggingface.co/zha-chicken/yanwai-v11-mini)** | `59.2M` (4L 3T-TAKD) | `106.4 MB` / `65.9 MB` (`2.4–11.0 ms`) | `0.8119` (`FPR 2.7%`) | `0.7825` / `0.7411` / `0.7334` / `0.7783` | `0.8700` / `7.4%` / `3.2%` | **`22/22 TP · 1.000`** (`14/14` Sarc) | `29/31` / **`8/8`** |
| **[`yanwai-v11`](https://huggingface.co/zha-chicken/yanwai-v11)** ⭐ | `350.3M` (24L Born-Again) | Cloud GPU | `0.8281` (**`Sess F1 90.5%`**) | **`0.8206` / `0.7935` / `0.7705` / `0.8206`** | **`0.8817`** / **`5.0%`** / **`2.6%`** | **`22/22` Wins (`0.992`, Ironic `1.000`)** | **`31/31`** / **`8/8`** |
| **[`yanwai-v11-macbert-large`](https://huggingface.co/zha-chicken/yanwai-v11-macbert-large)** | `350.3M` (24L MacBERT) | Cloud GPU | `0.8184` (**`FPR 2.2%`**) | `0.8181` / `0.7885` / `0.7629` / **`0.8214 (+0.33pt)`** | `0.8802` / **`5.3%`** / **`2.5%`** | **`0/22 FP · 1.000`** (Ironic **`1.000`**) | `30/31` / **`8/8`** |

---

## Architecture (`feature_version=12`)

1. **Static IDS Visual Glyph Component Encoder (`GlyphComponentEncoder`)**: Deterministic Public-Domain BabelStone `IDS.TXT` decomposition (`7,321/7,321 = 100%` vocab Hanzi) stored as `(c1, c2, c3, struct)` buffers inside `model.safetensors` / ONNX, fused into both `BertEmbeddings` (`glyph_gate`) and the multi-scale `1..4`-char sequence encoder alongside Mandarin phonology.
2. **Stage-0 Confident Learning COLD Denoising (`scripts/clean_cold_confident.py`)**: A clean Stage-0 anchor (trained with 0 `COLD` rows) prunes semi-automatically mislabeled anti-bias positives and slur negatives from `COLD train/dev` (drop-only, never touching `test.csv`), cutting `COLD anti-bias` FPR by more than half.
3. **Context-Gated FiLM Modulation + 4-Head Multi-Aspect Pooling & Cross-Attention**: Multiplicative residual FiLM (`r_ctx = r_attn * gamma + beta`) eliminates benign lexical-prior FPs while keeping `surf_proj` strictly reply-pure (100% ONNX/WASM/MPS safe).
4. **4-View Clean-to-Cloaked Cross-View KD + 3-Teacher Super-TAKD**: Teachers score pristine text while students align across clean, homophone, glyph-swapped, and mixed views; dual 24L teachers distill `lite`, then 3 teachers (`0.30/0.40/0.30`) distill `mini` and `16.09 MB` `tiny`.

---

## Base Model, Commercial-Clean Data Provenance & Attribution

- **License**: **Apache-2.0** (100% commercial-clean — zero `CC BY-NC` training data).
- **Pretrained Backbone**: [`hfl/minirbt-h256`](https://huggingface.co/hfl/minirbt-h256) by Harbin Institute of Technology & iFLYTEK Research (HFL), **Apache-2.0**.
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
