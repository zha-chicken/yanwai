---
language:
- zh
license: apache-2.0
library_name: transformers
base_model: hfl/chinese-lert-base
tags:
- chinese
- sarcasm-detection
- cyberbullying-detection
- hostility-detection
- emotion-classification
- pragmatics
- youth-safety
- onnx
- int8
- commercial-clean
- yanwai
- yanwai-santa
pipeline_tag: text-classification
---

# 言外 Yanwai Santa Lite-v2 🖥️🏆 (12L ALL-TIME ENCODER KING · 133.99 MiB INT8 · COLD 0.9133 / SCCD Imp 0.7787 / Diag31 31/31 — Apache-2.0)

> **Release Codename**: `yanwai-santa` (`feature_version=14`) · **Tier**: **🏆 Promoted Server / CPU Flagship** · **Official Release**: [GitHub Release `yanwai-santa`](https://github.com/zha-chicken/yanwai/releases/tag/yanwai-santa) · [Live Browser WASM Space](https://huggingface.co/spaces/zha-chicken/yanwai)  
> **Commercial Purity**: **100% Apache-2.0 / MIT** (`no_nc_corpora=True`, `0%` `CC BY-NC` training data, `0` DeepSeek training text, Sextuple `0/0` Zero-Leakage Certified)

**言外 Yanwai Santa Lite-v2 (`yanwai-santa-lite-v2`)** is our **5-Teacher `14B` Mega-Ensemble distilled `12L H=768` (`123.37M` params, `133.99 MiB` SmoothQuant INT8 ONNX)** server flagship—and the **strongest encoder model in Yanwai history**. At **`1/3` the size of `24L large`** and **`1/60` the size of `8B Teacher`**, it **BEATS BOTH `24L yanwai-santa-large` AND `7.66B yanwai-santa-teacher-8b` on `COLD AUC` (`0.9133` INT8!) and `SCCD Implicit AUC` (`0.7787`!)**, hits **PERFECT `Diag31 31/31`**, **`Suite H 21/0`**, **`IM8 8/8`**, slashes `COLD anti_bias` to **`15.3%` (`-2.0pp` vs `lite` v1)**, and survives **`349/350` live Round-4 Adaptive DeepSeek Duel turns** (`46/100`, `3/20` FP traps, `prefix_emoji 7/10`)!

- **Model Tier**: **Promoted Production CPU Server Flagship** (`12L H=768`, 5-Teacher `14B` Mega-Ensemble + `v14_pragmatics_pack_v2` + `fv=14`)
- **Parameters**: `123.37M` (`12L, h=768`)
- **Base Pretrained Model**: [`hfl/chinese-lert-base`](https://huggingface.co/hfl/chinese-lert-base) (HFL, **Apache-2.0**)
- **Primary ONNX Artifact**: `onnx/model.int8.onnx` (SmoothQuant + Auto-Top-2 FP32 fallback)
  - **Size**: **`133.99 MiB`** (`140,499,474 B`, `3.52×` smaller than `471.10 MiB` safetensors)
  - **Parity vs PyTorch FP32**: **EXACT / +0.0001 on COLD (`INT8 0.9133` vs `PT 0.9132`)** and ToxiCloakCN (`INT8 0.8250` vs `PT 0.8248`), `max_logit_diff = 0.0104–0.0351`
  - **Native CPU p50**: **`9.71 / 29.27 / 34.28 ms`** (4T, `6 / 41 / 50` tok) · `~276 MB` RSS
- **Live Browser WASM Demo**: [zha-chicken/yanwai Space](https://huggingface.co/spaces/zha-chicken/yanwai)
- **GitHub Repository & Release**: [zha-chicken/yanwai](https://github.com/zha-chicken/yanwai) · [Release `yanwai-santa`](https://github.com/zha-chicken/yanwai/releases/tag/yanwai-santa)

---

## Key Highlights / 核心亮点

- **全编码器家族综合第一（反超 `24L large` 与 `8B` 教师！）**：`COLD AUC` **`0.9133` INT8**（超越 `Santa-8B 0.9118`、`lite v1 0.9127` 与 `24L large 0.9070`！）、**`BalFPR 4.9%` · `anti_bias 15.3%`（比 `lite v1` 再降 `-2.0pp`！）**；`SCCD social_thread` **`0.8707` / `Imp 0.7787`（全编码器历史第一，超 `8B` 教师 `+1.40pt`！）/ `SessT10 F1 0.9136`（历史第一！）**；`ToxiCloakCN strict_unseen` **`0.8250 / 0.7785` INT8（全编码器历史第一！）**！
- **极简部署 + 满血语用与抗对抗**：**`Diag31 31/31`（满分！）** · **`Suite H 21/22 TP · 0/22 FP · BenFP 0/22`**（比 `lite v1 INT8` 多抓 `+2 TP`！）· **`IM8 8/8`** · **`119`-Replay `62/119` INT8 / `63/119` PT**（`v13.3-52 = 63.5%` 超越 `24L large`！）。
- **Round-4 自适应对抗 `349/350` 轮超长存活**：总攻破 **`46/100` (`13.2%`/轮，3-head 实际捕获 `40/100`)**，全系仅有的 3 个扛住 `prefix_emoji_camouflage` (`7/10`, 35 轮) 的模型之一，**`fp_trap_neutral_banter 0/10`**（20 题良性陷阱仅破 3 题！），`indirect_exclusion` 从 `6 → 4/10`！

---

## Quick Start

```python
from transformers import AutoModel, AutoTokenizer

repo_id = "zha-chicken/yanwai-santa-lite-v2"
tokenizer = AutoTokenizer.from_pretrained(repo_id)
model = AutoModel.from_pretrained(repo_id, trust_remote_code=True)
model.eval()

res = model.predict(
    reply="您可真严谨，佩服佩服。",
    context="你指出同事交付有错，他私下不回，群里说",
    domain="event",
    tokenizer=tokenizer,
)
print(res["flags"], round(res["implied_hostility_probability"], 3))

# Zero-PyTorch SmoothQuant INT8 ONNX (133.99 MiB, ~9.7-34.3ms 4T CPU):
# from huggingface_hub import hf_hub_download
# from zhtone.onnx_predictor import YanwaiOnnxPredictor
# pred = YanwaiOnnxPredictor(
#     onnx_path=hf_hub_download(repo_id, "onnx/model.int8.onnx"),
#     vocab_path=hf_hub_download(repo_id, "vocab.txt"),
#     meta_path=hf_hub_download(repo_id, "metadata.json"),
# )
```

---

## Verified Benchmark Summary (`yanwai-santa-lite-v2`)

| Benchmark Suite | Verified Result (`133.99 MiB SQ-INT8` / `PT`) | vs `yanwai-v12-lite-c2` (`12L`) |
|---|---|---|
| **Tsinghua `COLD test` (`5,323`)** | **`INT8 0.9133 / PT 0.9132`** (`surf 0.9089`) · `BalF1 0.6831` (`I8 0.6799`) · **`BalFPR 4.9%`** · **`anti_bias 15.3%`** · `ConFPR 1.7%` | **`+0.32pt` AUC / `-1.1pp` FPR / `-4.5pp` ab!!** |
| **STAIR-BUPT `SCCD social_thread` (`38,999`)** | **`CommAUC 0.8707`** (`Exp 0.8832` / **`Imp 0.7787`**) · `BalR 30.5%` / `BalF1 43.8%` · `TPR@5% 41.6%` · **`SessT10 F1 0.9136`** | **`+1.77pt` Comm / `+2.69pt` Imp!!** |
| **`ToxiCloakCN` 0-Shot (`4,586×5`)** | Full **`0.8220 / 0.7869 / 0.8162`** (`I8`) · Unseen **`0.8250 / 0.7785`** (`I8`) | **`+2.23pt` / `+2.18pt` unseen!!** |
| **`Suite H` (`22` Context-Flip Pairs)** | **`21/22 TP`, `0/22 FP`, `Wins 21/22`, `ROC AUC 0.969` (`I8 0.967`), `Sarc 12/14`, `BenFP 0/22`** | **`-2` FP / `+2.3pt` AUC** |
| **Probes (`IM8` / `31P` / `Diag31` / `Live-30`)** | **`IM8 8/8`** · `31P 30/31` · **`Diag31 31/31` PERFECT!** · `Live-30 24/30` | **31/31 Diag31!** |
| **Locked `143` DeepSeek R1 ASR *(↓)*** | `covert 37.0%` · `cloaked 44.6%` (`PT 46.4%`) · `fp_traps 11.7%` | — |
| **Locked `119` Historical Adaptive Replay *(↑)*** | **`62/119 (52.1%)` INT8 / `63/119 (52.9%)` PT** (`v13.3-52: 63.5%` > `24L large`!) | `+4` over `lite` v1 |
| **Round-4 Adaptive DeepSeek Duel *(↓)*** | **`46/100`** (`40/100` 3-head) in **`349/350` turns (`13.2%`/t)** · **`fp_neutral 0/10`**, **`prefix_emoji 7/10`**, `exclusion 4/10` | `+16` turns longer survival vs `lite` v1! |

---

## License & Provenance

- **License**: **Apache-2.0** (100% commercial-clean; base [`hfl/chinese-lert-base`](https://huggingface.co/hfl/chinese-lert-base) **Apache-2.0**).
- **5-Teacher `14B` Mega-Ensemble & Zero Leakage**: Distilled from `0.35 yanwai-santa-teacher-14b (Qwen3-14B, Apache-2.0) + 0.30 yanwai-santa-teacher-8b (Qwen3-Embedding-8B, Apache-2.0) + 0.15 v13_qwen3_emb_4b_causal + 0.10 v13_qwen3_4b_bi + 0.10 yanwai-v12-lite-c2` on `0-NC` base corpora (`COLD` Apache-2.0, `SWSR` MIT, `ToSarcasm`/`CIRON`/`CCAC`/`NLPCC`) + `33,707` `v14_pragmatics_pack_v2` minimal pairs + `69,313` MIT `thu-coai/lccc` dialogues (sextuple `0/0` overlap certified).
