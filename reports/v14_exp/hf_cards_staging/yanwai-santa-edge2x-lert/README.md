---
language:
- zh
license: apache-2.0
library_name: transformers
base_model: hfl/chinese-lert-small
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
- int8
- wasm
- commercial-clean
- yanwai
- yanwai-santa
pipeline_tag: text-classification
---

# 言外 Yanwai Santa Edge2x-LERT 🏆 (17.39 MiB Pure-INT8 Browser WASM & Precision Champion — Apache-2.0)

> **Release Codename**: `yanwai-santa` (`feature_version=14`) · **Staging Status**: Verified Locally (Zero External Push) · **Promoted Successors**: For production browser/WASM Pure-INT8, use **[`yanwai-santa-edge2x-lert-v2`](../yanwai-santa-edge2x-lert-v2/README.md)** (**PERFECT `Suite H 22/0 (1.000)`**, `42/100` Duel in `350/350t`, `23.56ms` WASM) or **`14B-KD`** **[`yanwai-santa-edge2x-lert-v3`](../yanwai-santa-edge2x-lert-v3/README.md)** (`R1 29.6/33.9/6.7%`, `Live-30 27/30`, `Diag31 29/31`, `anti_bias 17.4%`).  
> **Commercial Purity**: **100% Apache-2.0 / MIT** (`no_nc_corpora=True`, `0%` `CC BY-NC` training data, `0` DeepSeek training text, Quintuple `0/0` Zero-Leakage Certified)

**言外 Yanwai Santa Edge2x-LERT (`yanwai-santa-edge2x-lert`)** doubles transformer depth to **`12` layers (`hfl/chinese-lert-small`, `12L H=256`, `9.48M` encoder params = `1.58×` vs `minirbt-h288`)** while fitting into **`17.39 MiB`** (`15.24 MiB` gzip) as **100% PURE opset-17 SmoothQuant INT8** (zero INT4 quantization drift!) via **dead-`##CJK` vocabulary pruning (`V=21,139 → 10,000`, `+0.000%` extra OOV)**—making it **`0.20 MiB` smaller** than `v13.3-tiny` (`17.59 MiB`) and running in just **`24.19 ms` in live `onnxruntime-web 1.20.1` WASM** (`1.03–3.41 ms` 4T native CPU)!

- **Model Tier**: `<= 18.00 MiB` Edge Pure-INT8 / Browser WASM / Precision Flagship (`12L H=256` Depth Champion, 4-Teacher `Santa-8B` Super-KD + `fv=14`)
- **Parameters**: `16.65M` (pruned `V=10,000` ONNX) / `19.50M` (full `V=21,139` PyTorch) · **`9.48M` encoder (`2.0×` depth vs `6L minirbt-h288`)**
- **Base Pretrained Model**: [`hfl/chinese-lert-small`](https://huggingface.co/hfl/chinese-lert-small) (HFL, **Apache-2.0**)
- **Primary ONNX Artifact (`V=10,000` Pure-INT8 — Zero INT4 Drift!)**: `model.int8_sq_v10k.onnx` + `vocab.pruned_10000.txt`
  - **Size**: **`17.39 MiB`** (`18,236,441 B` / `15.24 MiB` gzip) · pure opset-17 `MatMulInteger` (SmoothQuant on 18 BERT layers)
  - **Parity vs PyTorch FP32**: **`max_logit_diff = 0.0264 / 0.0579 / 0.0609`** (COLD `INT8 0.8956` vs `FP32 0.8957`!)
  - **Native CPU p50**: **`1.03 / 2.72 / 3.41 ms`** (4T, `6 / 41 / 50` tok) · `1.21 / 4.83 / 5.56 ms` (1T)
  - **Live Browser `onnxruntime-web 1.20.1` WASM**: **PASS** (**`24.19 ms`** 1T WASM, `diff=0.0400`, zero FP32 scratch bloat!)
- **Zero-JS-Change `V=21,139` Fallback Exports**: `model.int4_full_sq_b64_sym_a8w4.onnx` (**`12.14 MiB`**) · `model.int4_sq_b32_asym_emb8_a8w4.onnx` (**`15.59 MiB`**, opset-17) · `model.int8.onnx` (`20.34 MiB`)
- **GitHub Repository**: [zha-chicken/yanwai](https://github.com/zha-chicken/yanwai)

---

## Key Highlights / 核心亮点

- **零 INT4 漂移的 `12L` 纯 SmoothQuant INT8 浏览器 WASM 冠军**：体积 **`17.39 MiB`**（比旧版 6L `v13.3-tiny` 还小 `0.20 MiB`！），浏览器 `onnxruntime-web 1.20.1` 单线程实测仅 **`24.19 ms`**，原生 4T CPU 仅 **`1.03–3.41 ms`**，量化误差 `0.026–0.061` 几乎无损！
- **深度 12 层精准语境判别与极低误报**：**`Suite H 21/22 TP · 0/22 FP · 22/22 胜 (ROC AUC 0.998 / INT8 1.000)`**、**`IM8 8/8 (0 FP)`**、**`31P 31/31`**、**`Diag31 28/31`**（`V21K` `29/31`）、**`Live-30 26/30`（13/13 良性对照组零误杀！）**。
- **全面击败 4B Oracle、8B Teacher 与 Hybrid-NC `v13-toy`（`0%` NC！）**：`SCCD social_thread` **`0.8414`**（`BalF1 37.9%` 超越 `v13-toy 34.1%`）、`COLD AUC` **`0.8957`**（`BalF1 0.6722`，`+7.42pt` vs `v12`）、Locked `143` DeepSeek R1 三项全胜 4B/8B 教师（**`covert 33.3% / cloaked 39.3% / fp_traps 5.0%`**）、Round-3 自适应对抗 **`48/100` (`14.1%`/轮，其中 `passive_aggressive_concern 0/10` 零攻破、`positive_praise_irony 2/10`)**！

---

## Quick Start

### 1. PyTorch / Transformers (`trust_remote_code=True`, Zero External Deps)

```python
from transformers import AutoModel, AutoTokenizer

repo_id = "zha-chicken/yanwai-santa-edge2x-lert"
tokenizer = AutoTokenizer.from_pretrained(repo_id)
model = AutoModel.from_pretrained(repo_id, trust_remote_code=True)
model.eval()

# 1. Same-utterance context flip (Suite H 21/0, AUC 0.998!)
bad = model.predict(reply="您可真严谨，佩服佩服。", context="你指出同事交付有错，他私下不回，群里说", domain="event", tokenizer=tokenizer)
good = model.predict(reply="您可真严谨，佩服佩服。", context="你帮新来的搭档提前拦住了一个重大财务核算错误避免了损失，他在群里由衷致谢", domain="event", tokenizer=tokenizer)
print("malicious:", bad["flags"], "benign:", good["flags"])
```

### 2. Zero-PyTorch Edge ONNX (`17.39 MiB` Pure SmoothQuant INT8)

```python
from zhtone.onnx_predictor import YanwaiOnnxPredictor

pred = YanwaiOnnxPredictor(
    onnx_path="model.int8_sq_v10k.onnx",
    vocab_path="vocab.pruned_10000.txt",
    meta_path="metadata.json",
)
print(pred.predict(reply="真/是/个/大/傻/福", domain="standalone")["flags"])
```

---

## Verified Benchmark Summary (`yanwai-santa-edge2x-lert`)

| Benchmark Suite | Verified Result (`17.39 MiB V10K Pure-INT8` / `FP32`) | vs `yanwai-v12-tiny-h288` |
|---|---|---|
| **Tsinghua `COLD test` (`5,323`)** | AUC **`0.8957`** (`INT8 0.8956`) · `BalF1` **`0.6722`** (`INT8 0.6694`) · `BalFPR 6.2%` · `anti_bias 19.8%` · `ConFPR 2.3%` | **`+3.72pt` AUC / `+7.42pt` BalF1** |
| **STAIR-BUPT `SCCD social_thread` (`38,999`)** | `CommAUC` **`0.8414`** (`Exp 0.8549` / `Imp 0.7418` / `imp_h 0.7327`) · **`BalR 25.2%` / `BalF1 37.9%`** · `TPR@5%FPR 35.3%` · `SessT10 0.9477` | **`+4.30pt` CommAUC / `+10.5pp` BalF1** |
| **`ToxiCloakCN` 0-Shot (`4,586×5`)** | Full `0.7942 / 0.7563 / 0.7838` · Unseen **`0.7902 / 0.7460`** | **`+3.49pt` / `+4.78pt` unseen** |
| **`Suite H` (`22` Context-Flip Pairs)** | **`21/22 TP`, `0/22 FP`, `Wins 22/22`, `ROC AUC 0.998` (`V21K INT8 1.000`), `Sarc 12/14`, `BenFP 0/22`** | **`+6.0pt` AUC / `-3` FP / `+2` Sarc** |
| **Probes (`IM8` / `31P` / `Diag31` / `Live-30`)** | **`IM8 8/8`** · **`31P 31/31`** · **`Diag31 28/31`** (`V21K 29/31`) · **`Live-30 26/30`** (`0/13` benign FP!) | **`+1` 31P / `+2` Diag31** |
| **Locked `143` DeepSeek R1 ASR *(lower=better)*** | **`covert 33.3%` · `cloaked 39.3%` · `fp_traps 5.0%`** | *Beats 4B Oracle & 8B Teacher on all 3!* |
| **Locked `119` Historical Adaptive Replay** | **`59/119 (49.6%)` CURED** (`v13.2: 32/67`, `v13.3: 27/52`) | **`2.95×` vs `v13.3` (`20/119`)** |
| **Round-3 Adaptive DeepSeek Duel *(lower=better)*** | **`48/100` in `340` turns (`14.1%`/turn)** · `passive_aggressive 0/10`, `positive_praise 2/10`, `obfuscation 1/10` | **`-28.4%` vs `v13.2` (`67/100`)** |

---

## Architecture (`feature_version=14`) & Commercial-Clean Provenance

- **License**: **Apache-2.0** (100% commercial-clean — zero `CC BY-NC` corpora, zero DeepSeek training text).
- **Pretrained Backbone**: [`hfl/chinese-lert-small`](https://huggingface.co/hfl/chinese-lert-small) by Harbin Institute of Technology & iFLYTEK Research (HFL), **Apache-2.0** (multi-task linguistic pretraining: MLM + POS + NER + DEP).
- **`fv=14` Innovations**: Non-Negative Gated Phonetic Fusion (`use_v14_nonneg_py`), Attitude-Conditioned `sarc ↔ impl` Bridge (`use_v14_sarc_bridge`), Anti-Dilution Span-Conv + Sharp-Temperature Salience Pooling (`use_v14_salience_pool`), Context-Gated FiLM, BabelStone IDS Visual Glyph Encoder (**CC0**), Mandarin Phonetic Encoder (`mozillazg/pinyin-data`, **MIT**), Unicode CLDR `zh` (**Unicode-3.0**), and Quote #2 Zero-Width/Separator Normalizer (`46/46` parity).
- **Distillation & Data**: 4-Teacher Super-KD (`0.45 yanwai-santa-teacher-8b [Qwen3-Embedding-8B, Apache-2.0] + 0.20 v13_qwen3_emb_4b_causal + 0.20 v13_qwen3_4b_bi + 0.15 yanwai-v12-lite-c2`) on `0-NC` base corpora (`COLD` Apache-2.0, `SWSR` MIT, `ToSarcasm`/`CIRON`/`CCAC`/`NLPCC`) + `29,905` `v14_pragmatics_pack` minimal pairs + `69,313` MIT `thu-coai/lccc` dialogues (`0/0` leakage certified against all test & DeepSeek suites).
