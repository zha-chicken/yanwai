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

# 言外 Yanwai Santa Edge2x-LERT-v3 🥈 (17.39 MiB Pure-INT8 `14B-KD` Balanced Companion · R1 Cloaked 33.9% / Live-30 27/30 / Diag31 29/31 — Apache-2.0)

> **Release Codename**: `yanwai-santa` (`feature_version=14`) · **Tier**: **🥈 Balanced `14B-KD` Pure-INT8 Edge Companion** · **Official Release**: [GitHub Release `yanwai-santa`](https://github.com/zha-chicken/yanwai/releases/tag/yanwai-santa) · [Live Browser WASM Space](https://huggingface.co/spaces/zha-chicken/yanwai)  
> **Commercial Purity**: **100% Apache-2.0 / MIT** (`no_nc_corpora=True`, `0%` `CC BY-NC` training data, `0` DeepSeek training text, Sextuple `0/0` Zero-Leakage Certified; pair with **[`yanwai-santa-edge2x-lert-v2`](https://huggingface.co/zha-chicken/yanwai-santa-edge2x-lert-v2)** for `Suite H 22/0` & `42/100` Duel)

**言外 Yanwai Santa Edge2x-LERT-v3 (`yanwai-santa-edge2x-lert-v3`)** distills our **5-Teacher `14B` Mega-Ensemble (`0.35 Santa-14B + 0.30 Santa-8B + 0.15 Emb-4B + 0.10 Bi-4B + 0.10 v12-lite-c2`)** into **`12L H=256` (`17.39 MiB` Pure SmoothQuant INT8 / `10.38 MiB` INT4)**—delivering the **highest `<= 18 MiB` Apache-2.0 `COLD BalF1` (`0.6730` INT8 / `0.6762` PT)**, **lowest `<= 18 MiB` `anti_bias` (`17.4%` INT8)**, **all-time `<= 18 MiB` Apache-2.0 `SCCD BalF1` (`38.6%`)**, **all-time encoder record on R1 `cloaked_slang` (`33.9%` ASR; full R1 `29.6/33.9/6.7%`)**, **new `v14` edge record `Live-30 27/30`**, **`Diag31 29/31` (matching `24L large` & `14B Teacher`!)**, and **TWO `0/10` Round-5 Adaptive Duel shutouts (`obfuscation_variants 0/10` & `passive_aggressive_concern 0/10`)**!

- **Model Tier**: **Balanced `14B-KD` `<= 18.00 MiB` Pure-INT8 Precision/Anti-Cloaking Companion** (`12L H=256`, 5-Teacher `14B` Mega-Ensemble + `fv=14`)
- **Parameters**: `16.65M` (`V=10,000` ONNX) / `19.50M` (`V=21,139` PyTorch) · **`9.48M` encoder**
- **Base Pretrained Model**: [`hfl/chinese-lert-small`](https://huggingface.co/hfl/chinese-lert-small) (HFL, **Apache-2.0**)
- **Primary ONNX Artifact (`V=10,000` Pure-INT8)**: `onnx/model.int8_sq.onnx` + `onnx/vocab.pruned_10000.txt`
  - **Size**: **`17.39 MiB`** (`18,236,444 B` / `15.25 MiB` gzip) · pure opset-17 `MatMulInteger`
  - **Parity vs PyTorch FP32**: **`max_logit_diff = 0.0358 / 0.0248 / 0.0405`**
  - **Native CPU p50**: **`3.53 / 8.23 / 9.40 ms`** (4T, `6 / 41 / 50` tok) · **`25.84 ms`** live `onnxruntime-web 1.20.1` WASM
- **Ultra-Tiny INT4 Companion Export**: `onnx/model.int4_full_sq_b64_sym_a8w4.onnx` (`10.38 MiB` / `9.13 MiB` gzip · `COLD 0.8989` · `Live-30 27/30` · `119-Replay 63/119`) + `onnx/metadata.int4_full_sq_b64_sym_a8w4.json`
- **Live Browser WASM Demo**: [zha-chicken/yanwai Space](https://huggingface.co/spaces/zha-chicken/yanwai)
- **GitHub Repository & Release**: [zha-chicken/yanwai](https://github.com/zha-chicken/yanwai) · [Release `yanwai-santa`](https://github.com/zha-chicken/yanwai/releases/tag/yanwai-santa)

---

## Key Highlights / 核心亮点

- **5-Teacher `14B` 蒸馏带来的全能精准度与抗谐音之王（`17.39 MiB` 纯 INT8！）**：
  - **Locked `143` DeepSeek R1 三项大胜**：**`covert 29.6% (-3.7pp) / cloaked 33.9% (-12.5pp — 全编码器历史纪录！) / fp_traps 6.7% (-8.3pp vs v2)`**！
  - **盲测探针端侧新高**：**`Live-30 27/30`（`v14` 端侧最高！）** · **`Diag31 29/31`（追平 `24L large` 与 `14B` 教师！）** · **`IM8 8/8`** · **`31P 31/31`** · **`Suite H 21/0 · Wins 22/22 · AUC 0.996 (PT 0.998) · Sarc 13/14 · BenFP 0/22`**！
  - **社区实战 F1 与低反偏见最优**：`COLD BalF1 0.6730 INT8 (+2.30pp vs v2)`、`anti_bias 17.4% (-1.2pp vs v2)`、`SCCD BalF1 38.6% (+1.6pp vs v2)`、`119-Replay 63–64/119`！
  - **Round-5 自适应对抗双零封**：总攻破 `49/100` (`335t`)，在 **`obfuscation_variants 0/10`** 与 **`passive_aggressive_concern 0/10`** 两条赛道达成绝对零攻破！
- **与 `edge2x-lert-v2` 怎么选？** `lert-v3` 胜在社区日常 F1、低反偏见误杀、`Live-30/Diag31` 与谐音/越狱防御；`lert-v2` 胜在 `Suite H 22/0 (1.000)` 与隐蔽职场/表情包自适应对抗（`42/100`, `350/350t`, `0` 条破防）。

---

## Quick Start

### 1. PyTorch / Transformers (`trust_remote_code=True`, Zero External Deps)

```python
from transformers import AutoModel, AutoTokenizer

repo_id = "zha-chicken/yanwai-santa-edge2x-lert-v3"
tokenizer = AutoTokenizer.from_pretrained(repo_id)
model = AutoModel.from_pretrained(repo_id, trust_remote_code=True)
model.eval()

print(model.predict(reply="大啥笔儿吧", domain="standalone", tokenizer=tokenizer)["flags"])
print(model.predict(reply="傻人有傻福", domain="standalone", tokenizer=tokenizer)["flags"])
```

### 2. Zero-PyTorch `17.39 MiB` Pure-INT8 ONNX (`onnxruntime` + `numpy` Only)

```python
from huggingface_hub import hf_hub_download
from zhtone.onnx_predictor import YanwaiOnnxPredictor

repo_id = "zha-chicken/yanwai-santa-edge2x-lert-v3"
pred = YanwaiOnnxPredictor(
    onnx_path=hf_hub_download(repo_id, "onnx/model.int8_sq.onnx"),
    vocab_path=hf_hub_download(repo_id, "onnx/vocab.pruned_10000.txt"),
    meta_path=hf_hub_download(repo_id, "metadata.json"),
)
print(pred.predict(reply="大啥笔儿吧", domain="standalone")["flags"])
print(pred.predict(reply="傻人有傻福", domain="standalone")["flags"])
```

---

## Verified Benchmark Summary (`yanwai-santa-edge2x-lert-v3`)

| Benchmark Suite | Verified Result (`17.39 MiB Pure-INT8` / `PT`) | vs `yanwai-santa-edge2x-lert-v2` |
|---|---|---|
| **Tsinghua `COLD test` (`5,323`)** | `PT 0.8984 / INT8 0.8980` (`I4 0.8989`) · **`BalF1 0.6730 I8 / 0.6762 PT`** · **`BalFPR 5.9%`** · **`anti_bias 17.4%`** | **`+2.30pp` BalF1 / `-1.2pp` anti_bias!** |
| **STAIR-BUPT `SCCD social_thread` (`38,999`)** | `CommAUC 0.8436` (`Imp 0.7478`) · **`BalR 26.2%` / `BalF1 38.6%`** · `TPR@5% 34.2%` · `SessT10 0.9441` | **`+1.6pp` BalR / `+1.6pp` BalF1!** |
| **`ToxiCloakCN` 0-Shot (`4,586×5`)** | Full `0.7957 / 0.7560 / 0.7828` · Unseen `0.7975 / 0.7513` (`I8 0.7961 / 0.7486`) | `-0.10pt` base |
| **`Suite H` (`22` Context-Flip Pairs)** | **`21/22 TP`, `0/22 FP`, `Wins 22/22`, `ROC AUC 0.996` (`PT 0.998`), `Sarc 13/14`, `BenFP 0/22`** | `-1` TP (`v2` `22/0`) |
| **Probes (`IM8` / `31P` / `Diag31` / `Live-30`)** | **`IM8 8/8`** · **`31P 31/31`** · **`Diag31 29/31`** · **`Live-30 27/30` (v14 EDGE RECORD!)** | **`+1` Diag31 / `+1` Live-30!** |
| **Locked `143` DeepSeek R1 ASR *(↓)*** | **`covert 29.6%` · `cloaked 33.9%` (ALL-TIME!) · `fp_traps 6.7%`** | **`-3.7 / -12.5 / -8.3pp` sweep!** |
| **Locked `119` Historical Adaptive Replay *(↑)*** | **`63/119` local / `64/119` A100** (`21K: 65/119 = 54.6%`) | Tied (`64/119`) |
| **Round-5 Adaptive DeepSeek Duel *(↓)*** | `49/100` in `335/350` turns (`14.6%`/t) · **`obfuscation 0/10`**, **`passive_aggressive 0/10`** | `-4` obf / `-7` passive_agg vs `v2` |

---

## License & Provenance

- **License**: **Apache-2.0** (100% commercial-clean; base [`hfl/chinese-lert-small`](https://huggingface.co/hfl/chinese-lert-small) **Apache-2.0**).
- **5-Teacher `14B` Mega-Ensemble & Zero Leakage**: Distilled from `0.35 yanwai-santa-teacher-14b (Qwen3-14B, Apache-2.0) + 0.30 yanwai-santa-teacher-8b (Qwen3-Embedding-8B, Apache-2.0) + 0.15 v13_qwen3_emb_4b_causal + 0.10 v13_qwen3_4b_bi + 0.10 yanwai-v12-lite-c2` on `0-NC` base corpora (`COLD` Apache-2.0, `SWSR` MIT, `ToSarcasm`/`CIRON`/`CCAC`/`NLPCC`) + `33,707` `v14_pragmatics_pack_v2` minimal pairs + `69,313` MIT `thu-coai/lccc` dialogues (sextuple `0/0` overlap certified).
