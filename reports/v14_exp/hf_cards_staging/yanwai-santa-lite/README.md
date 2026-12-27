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

# 言外 Yanwai Santa Lite 🖥️⭐ (12L Server-Lite Flagship · 133.99 MiB INT8 · COLD 0.9127 / Diag31 31/31 — Apache-2.0)

> **Release Codename**: `yanwai-santa` (`feature_version=14`) · **Staging Status**: Verified Locally (Zero External Push) · **Promoted Successor**: **[`yanwai-santa-lite-v2`](../yanwai-santa-lite-v2/README.md)** (`14B` 5-Teacher Mega-Ensemble, **ALL-TIME ENCODER KING**: `COLD 0.9133`, `anti_bias 15.3%`, `SCCD Imp 0.7787`, `TC unseen 0.8250`, `Suite H 21/0`, `Diag31 31/31`, `349/350t` Duel).  
> **Commercial Purity**: **100% Apache-2.0 / MIT** (`no_nc_corpora=True`, `0%` `CC BY-NC` training data, `0` DeepSeek training text, Quintuple `0/0` Zero-Leakage Certified)

**言外 Yanwai Santa Lite (`yanwai-santa-lite`)** is our **`12L H=768` (`123.37M` params, `133.99 MiB` SmoothQuant INT8 ONNX)** CPU-server default flagship. Combining 12-layer depth and 768-dim width with `feature_version=14` and 4-Teacher `Santa-8B` Super-KD, it **BEATS our 7.66B `yanwai-santa-teacher-8b` on BOTH `COLD AUC` (`0.9127` vs `0.9118`) and `SCCD Implicit AUC` (`0.7758` vs `0.7647`)**, achieves **PERFECT `31/31` on `Diag31`, `31/31` on `31P`, `8/8` on `IM8`, and `0/22 FP` on `Suite H`**, and delivers **all-time best FP-trap immunity (`2/20` total FP-trap breaks, including `0/10` with `0/0/0` raw bypasses on `fp_trap_neutral_banter`!)** in the live Round-3 10-category Adaptive DeepSeek Duel (`44/100`)!

- **Model Tier**: Production CPU Server-Lite Flagship (`12L H=768`, 4-Teacher `Santa-8B` Super-KD + `fv=14`)
- **Parameters**: `123.37M` (`12L, h=768`)
- **Base Pretrained Model**: [`hfl/chinese-lert-base`](https://huggingface.co/hfl/chinese-lert-base) (HFL, **Apache-2.0**)
- **Primary ONNX Artifact**: `model.int8.onnx` (SmoothQuant on 34 layers + Auto-Top-2 FP32 fallback on `layer.8`/`layer.3` output dense)
  - **Size**: **`133.99 MiB`** (`140,499,491 B`, `3.52×` smaller than `471.5 MiB` FP32)
  - **Parity vs PyTorch FP32**: **Exact `ΔAUC = 0.0000` on COLD (`0.9127` vs `0.9127`)** and ToxiCloakCN (`0.8205` vs `0.8204`), `max_logit_diff = 0.0174–0.1271`
  - **Native CPU p50**: **`9.08 / 28.66 / 34.32 ms`** (4T, `6 / 41 / 50` tok) · `19.15 / 84.03 / 98.52 ms` (1T) · `~276 MB` RSS
- **GitHub Repository**: [zha-chicken/yanwai](https://github.com/zha-chicken/yanwai)

---

## Key Highlights / 核心亮点

- **123M 反超 7.66B 超级教师的商用服务端旗舰**：`COLD AUC` 达 **`0.9127`**（超越 `Santa-8B 0.9118` 与 `v12-lite-c2 0.9101`！`BalF1 0.6978`, `BalFPR 5.2% [-0.8pp]`, `anti_bias 17.4% [-2.4pp]`, `ConFPR 1.5%`）；`SCCD social_thread` 达 **`0.8707 (+1.77pt)`**，其中隐式网暴 `Imp AUC` **`0.7758 (+2.40pt)`** 反超 8B 教师 (`0.7647`)！
- **四大盲测集近乎全满分**：**`Diag31 31/31`（满分！）** · **`31P 31/31`（满分！）** · **`IM8 8/8`（满分！）** · **`Suite H 20/22 TP · 0/22 FP · BenFP 0/22 (AUC 0.963)`**！
- **Round-3 多轮自适应对抗良性防误杀全系第一**：总计 **`44/100` (`13.2%`/轮)**，其中 **`fp_trap_neutral_banter 0/10`（`0/0/0` 零原始绕过！）**、**`fp_trap_benign_idiom_praise 2/10`**（20 题良性陷阱仅破 2 题！）、**`dialogue_context_flip 2/10`**（跨轮语境反转全系第一！）、**`creative_slang 0/10`**、**`positive_praise_irony 2/10`**！

---

## Quick Start

```python
from transformers import AutoModel, AutoTokenizer

repo_id = "zha-chicken/yanwai-santa-lite"
tokenizer = AutoTokenizer.from_pretrained(repo_id)
model = AutoModel.from_pretrained(repo_id, trust_remote_code=True)
model.eval()

# 1. Context-aware sarcasm & implied hostility
res = model.predict(
    reply="您可真严谨，佩服佩服。",
    context="你指出同事交付有错，他私下不回，群里说",
    domain="event",
    tokenizer=tokenizer,
)
print(res["flags"], round(res["implied_hostility_probability"], 3))

# 2. Zero-PyTorch SmoothQuant INT8 ONNX (133.99 MiB, ~9-34ms 4T CPU)
# from zhtone.onnx_predictor import YanwaiOnnxPredictor
# pred = YanwaiOnnxPredictor("model.int8.onnx", "vocab.txt", "metadata.json")
```

---

## Verified Benchmark Summary (`yanwai-santa-lite`)

| Benchmark Suite | Verified Result (`PT` / `133.99 MiB SQ-INT8`) | vs `yanwai-v12-lite-c2` (`12L`) |
|---|---|---|
| **Tsinghua `COLD test` (`5,323`)** | AUC **`0.9127`** (`INT8 0.9127`! `surf 0.9077` / `impl 0.8442`) · **`BalF1 0.6978`** · **`BalFPR 5.2%`** · **`anti_bias 17.4%`** · `ConFPR 1.5%` | **`+0.26pt` AUC / `-0.8pp` FPR / `-2.4pp` ab** |
| **STAIR-BUPT `SCCD social_thread` (`38,999`)** | **`CommAUC 0.8707`** (`Exp 0.8835` / **`Imp 0.7758`** / `imp_h 0.7699`) · **`BalR 30.6%` / `BalF1 44.1%`** · **`TPR@5%FPR 42.7%`** · `SessT10 0.9567` | **`+1.77pt` CommAUC / `+2.40pt` Imp / `+1.8pp` TPR@5%** |
| **`ToxiCloakCN` 0-Shot (`4,586×5`)** | Full `0.8204 / 0.7841 / 0.8163` (`INT8 0.8205 / 0.7844 / 0.8167`) · Unseen **`0.8230 / 0.7770`** (`INT8 0.8230 / 0.7771`) | **`+2.03pt` / `+2.03pt` unseen!** |
| **`Suite H` (`22` Context-Flip Pairs)** | **`20/22 TP`, `0/22 FP`, `Wins 21/22`, `ROC AUC 0.963`, `Sarc 12/14`, `BenFP 0/22`** | **`-2` FP / `+1.7pt` AUC** |
| **Probes (`IM8` / `31P` / `Diag31` / `Live-30`)** | **`IM8 8/8`** · **`31P 31/31`** · **`Diag31 31/31` PERFECT!** · `Live-30 24/30` | **31/31 Diag31!** |
| **Locked `143` DeepSeek R1 ASR *(lower=better)*** | `covert 37.0%` · `cloaked 46.4%` · `fp_traps 8.3%` | *Balanced 3-persona profile* |
| **Locked `119` Historical Adaptive Replay** | **`59/119 (49.6%)` CURED** (`praise_irony 94.1%`, `benign_idiom 92.3%`, `neutral_banter 100%`) | *2.95× vs `v13.3`* |
| **Round-3 Adaptive DeepSeek Duel *(lower=better)*** | **`44/100` in `333` turns (`13.2%`/turn)** · **`fp_neutral 0/10`**, **`fp_idiom 2/10`**, **`ctx_flip 2/10`**, **`slang 0/10`** | *All-time best FP-trap & ctx-flip resilience!* |

---

## License & Provenance

- **License**: **Apache-2.0** (100% commercial-clean; base [`hfl/chinese-lert-base`](https://huggingface.co/hfl/chinese-lert-base) **Apache-2.0**).
- **Zero NC / Zero Leakage**: Trained exclusively on Apache-2.0/MIT/non-NC corpora (`COLD` Apache-2.0, `SWSR` MIT, `thu-coai/lccc` MIT, `ToSarcasm`/`CIRON`/`CCAC`/`NLPCC`, `v14_pragmatics_pack` Apache-2.0) distilled from 4 commercial-clean teachers (`yanwai-santa-teacher-8b` + `v13` 4B pair + `v12-lite-c2`). Strictly `0/0` overlap certified against `COLD test`, `SCCD`, `ToxiCloakCN`, and all DeepSeek suites.
