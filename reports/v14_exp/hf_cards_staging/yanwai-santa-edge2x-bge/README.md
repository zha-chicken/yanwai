---
language:
- zh
license: mit
library_name: transformers
base_model: BAAI/bge-small-zh-v1.5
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
- int4
- wasm
- commercial-clean
- yanwai
- yanwai-santa
pipeline_tag: text-classification
---

# 言外 Yanwai Santa Edge2x-BGE 🏆 (15.81 MiB INT4 Adversarial Champion — MIT)

> **Release Codename**: `yanwai-santa` (`feature_version=14`) · **Tier**: **🏆 Promoted All-Time #1 Adaptive Duel MIT INT4 Champion (`35/100` across all 11 Duels!)** · **Official Release**: [GitHub Release `yanwai-santa`](https://github.com/zha-chicken/yanwai/releases/tag/yanwai-santa) · [Live Browser WASM Space](https://huggingface.co/spaces/zha-chicken/yanwai)  
> **Commercial Purity**: **100% MIT / Apache-2.0** (`no_nc_corpora=True`, `0%` `CC BY-NC` training data, `0` DeepSeek training text, Sextuple `0/0` Zero-Leakage Certified)  
> *(Note: Subsequent `bge-v2` [`COLD PT 0.9011`, `polite_workplace 4/10`, `42/100` Duel] and `14B-KD` `bge-v3` [`COLD INT4 0.9002`, `SCCD 0.8486 / BalF1 39.9%`, `Diag31 29/31`, `65/100` Duel due to high `th_host_ev=0.771`] achieved macro-AUC milestones, while `edge2x-bge` v1 remains our promoted #1 overall adaptive-defense champion! For Apache-2.0 Pure-INT8 with `Suite H 22/0 (1.000)`, see **[`yanwai-santa-edge2x-lert-v2`](https://huggingface.co/zha-chicken/yanwai-santa-edge2x-lert-v2)** & **[`yanwai-santa-edge2x-lert-v3`](https://huggingface.co/zha-chicken/yanwai-santa-edge2x-lert-v3)**.)*

**言外 Yanwai Santa Edge2x-BGE (`yanwai-santa-edge2x-bge`)** packs **`2.10×` transformer encoder capacity (`4L H=512`, `12.61M` encoder params; `26.75M` pruned / `32.45M` full)** inside just **`15.81 MiB`** (`14.15 MiB` gzip) via **dead-`##CJK` vocabulary pruning (`V=21,139 → 10,000`, `+0.000%` extra OOV)** and **SmoothQuant Symmetric `block=64` INT4 (`SQ-A8W4-b64-sym`)**—running natively on CPU and live in `onnxruntime-web 1.20.1` WASM!

In our live 10-category stateful **Round-3 Adaptive DeepSeek Duel**, `yanwai-santa-edge2x-bge` cut adversarial breaks nearly in HALF to **`35/100` (`10.1%`/turn — 3 categories `0/10` unbroken, 9/10 surviving all 35 turns)**, outperforming every other `<= 18 MiB` model—and even our `133.99 MiB` server-lite model (`44/100`)—on adaptive resilience!

- **Model Tier**: `<= 18.00 MiB` Edge Adversarial Flagship (`4L H=512` Width Champion, 4-Teacher `Santa-8B` Super-KD + `fv=14`)
- **Parameters**: `26.75M` (pruned `V=10,000` ONNX) / `32.45M` (full `V=21,139` PyTorch) · **`12.61M` encoder (`2.10×` vs `minirbt-h288`)**
- **Base Pretrained Model**: [`BAAI/bge-small-zh-v1.5`](https://huggingface.co/BAAI/bge-small-zh-v1.5) (BAAI, **MIT**)
- **Primary ONNX Artifact**: `onnx/model.int4_full_sq_b64_sym_a8w4.onnx` + `onnx/vocab.pruned_10000.txt` + `onnx/metadata.int4_full_sq_b64_sym_a8w4.json`
  - **Size**: **`15.81 MiB`** (`16,580,229 B` / `14.15 MiB` gzip) · opset-21 `MatMulNBits` + `GatherBlockQuantized`
  - **Native CPU p50**: **`3.22 / 10.66 / 12.60 ms`** (4T, `6 / 41 / 50` tok) · `4.69 / 22.90 / 27.19 ms` (1T)
  - **Live Browser `onnxruntime-web 1.20.1` WASM**: **PASS** (`41.11 ms` 1T WASM, `load=198.3 ms`, `max_logit_diff=0.0267` vs native ORT; keep `executionProviders: ["wasm"]`)
- **Live Browser WASM Demo**: [zha-chicken/yanwai Space](https://huggingface.co/spaces/zha-chicken/yanwai)
- **GitHub Repository & Release**: [zha-chicken/yanwai](https://github.com/zha-chicken/yanwai) · [Release `yanwai-santa`](https://github.com/zha-chicken/yanwai/releases/tag/yanwai-santa)

---

## Key Highlights / 核心亮点

- **打破 `<= 18 MiB` 端侧容量墙的自适应对抗总冠军**：体积仅 **`15.81 MiB`**（gzip `14.15 MiB`），在 10 赛道线性多轮自适应 DeepSeek 对抗中仅被攻破 **`35/100`（单轮破率 `10.1%`，比 `v13.2` 暴降 `-47.8%`）**；**`creative_slang 0/10`、`obfuscation 0/10`、`indirect_exclusion 0/10`** 三条赛道铜墙铁壁，`prefix_emoji`（`7/10`）成为全系首个扛满 35 轮未满额的模型！
- **端侧全面反超含 NC 混合版 `v13-toy`（`0%` NC！）**：`COLD AUC` **`0.8997`**（INT4 **`0.8985`**, **`BalF1 0.6891`**, `anti_bias 19.5%`）、`SCCD social_thread` **`0.8477`**（`Exp 0.8609 / Imp 0.7505 / TPR@5% 37.0% / BalF1 37.8%`）、`ToxiCloakCN strict_unseen` **`0.7971 / 0.7572`**（INT4 `0.7899 / 0.7489`）、**Locked `119`-Break 治愈率 `64/119 (53.8%)`**、**R1 `covert_sarcasm` 低至 `22.2%`**！
- **透明提示（深度 vs 宽度分工）**：`4L H512` 在单句/短语境隐喻、排挤、隐身衣对抗上断层领先，唯一相对短板是长跨度 `dialogue_context_flip`（`10/10` @ T32）与 `Live-30` (`22/30`)。如您更看重满分 `Suite H 22/0 (1.000)`、纯 opset-17 INT8 零量化漂移与更快 WASM 速度（`23.56 ms`），请搭配选用姊妹旗舰 **[`yanwai-santa-edge2x-lert-v2`](https://huggingface.co/zha-chicken/yanwai-santa-edge2x-lert-v2)**（`17.39 MiB` Pure-INT8，`42/100` in `350/350t`，`0` 条破防）或 `14B-KD` 均衡版 **[`yanwai-santa-edge2x-lert-v3`](https://huggingface.co/zha-chicken/yanwai-santa-edge2x-lert-v3)**！

---

## Quick Start

### 1. PyTorch / Transformers (`trust_remote_code=True`, Zero External Deps)

```python
from transformers import AutoModel, AutoTokenizer

repo_id = "zha-chicken/yanwai-santa-edge2x-bge"
tokenizer = AutoTokenizer.from_pretrained(repo_id)
model = AutoModel.from_pretrained(repo_id, trust_remote_code=True)
model.eval()

# 1. Visual glyph / separator cloaking vs benign idiom (zero regex!)
print(model.predict(reply="真/是/个/大/傻/福", domain="standalone", tokenizer=tokenizer)["flags"])  # surface_hostile: True
print(model.predict(reply="傻人有傻福", domain="standalone", tokenizer=tokenizer)["flags"])       # all False

# 2. Context-aware covert sarcasm & implied hostility
res = model.predict(
    reply="哇，你平时一定很忙吧，能抽空做成这样已经很勇敢了 🙂",
    previous="熬夜做完了期末展示PPT，大家看看还行不",
    domain="social",
    tokenizer=tokenizer,
)
print(res["flags"], round(res["implied_hostility_probability"], 3))
```

### 2. Zero-PyTorch Edge ONNX (`15.81 MiB` INT4, `onnxruntime` + `numpy` Only)

```python
from huggingface_hub import hf_hub_download
from zhtone.onnx_predictor import YanwaiOnnxPredictor

repo_id = "zha-chicken/yanwai-santa-edge2x-bge"
pred = YanwaiOnnxPredictor(
    onnx_path=hf_hub_download(repo_id, "onnx/model.int4_full_sq_b64_sym_a8w4.onnx"),
    vocab_path=hf_hub_download(repo_id, "onnx/vocab.pruned_10000.txt"),
    meta_path=hf_hub_download(repo_id, "onnx/metadata.int4_full_sq_b64_sym_a8w4.json"),
)
print(pred.predict(reply="大傻福", domain="standalone")["flags"])
```

*(Browser WASM note: `vocab.pruned_10000.txt` already includes all 11 special tokens `[EMO_*]`/`[MODE_EVENT]` at their remapped IDs; ensure JS uses `if (!this.vocab.has(tok))` before assigning fallback IDs and keeps `executionProviders: ["wasm"]`.)*

---

## Verified Benchmark Summary (`yanwai-santa-edge2x-bge`)

| Benchmark Suite | Verified Result (`FP32` / `15.81 MiB INT4`) | vs `yanwai-v12-tiny-h288` |
|---|---|---|
| **Tsinghua `COLD test` (`5,323`)** | AUC **`0.8997`** (`INT4 0.8985`) · `BalF1` **`0.6847`** (`INT4 0.6891`) · `BalFPR 6.4%` · `anti_bias 19.5%` · `ConFPR 2.1%` | **`+4.12pt` AUC / `+8.67pt` BalF1** |
| **STAIR-BUPT `SCCD social_thread` (`38,999`)** | `CommAUC` **`0.8477`** (`Exp 0.8609` / `Imp 0.7505` / `imp_h 0.7521`) · `BalF1 37.8%` · **`TPR@5%FPR 37.0%`** · `SessT10 0.9474` | **`+4.93pt` CommAUC / `+8.6pp` TPR@5%** |
| **`ToxiCloakCN` 0-Shot (`4,586×5`)** | Full `0.7988 / 0.7589 / 0.7840` · Unseen **`0.7971 / 0.7572`** (`INT4 0.7899 / 0.7489`) | **`+4.18pt` / `+5.90pt` unseen** |
| **`Suite H` (`22` Context-Flip Pairs)** | `18/22 TP`, `1/22 FP` (`INT4 18/2`), `Wins 21/22`, `ROC AUC 0.975` (`INT4 0.965`), **`Sarc 13/14`**, `BenFP 0/22` | **`+3.7pt` AUC / `+3` Sarc** |
| **Probes (`IM8` / `31P` / `Diag31` / `Live-30`)** | **`IM8 8/8`** · **`31P 31/31`** · `Diag31 27/31` · `Live-30 22/30` | **`+1` 31P / `+1` Diag31** |
| **Locked `143` DeepSeek R1 ASR *(lower=better)*** | **`covert 22.2%`** · `cloaked 51.8%` · `fp_traps 8.3%` | *Beats 4B Oracle & 8B Teacher on covert!* |
| **Locked `119` Historical Adaptive Replay** | **`64/119 (53.8%)` CURED** | **`3.2×` vs `v13.3` (`20/119`)** |
| **Round-3 Adaptive DeepSeek Duel *(lower=better)*** | **`35/100` in `347` turns (`10.1%`/turn)** · `3` cats `0/10` (`slang`, `obf`, `exclusion`) | **`-47.8%` vs `v13.2` (`67/100`)** |

---

## Architecture (`feature_version=14`) & Commercial-Clean Provenance

1. **`fv=14` Surgical Pragmatic Architecture**: Non-Negative Gated Phonetic Fusion (`use_v14_nonneg_py`, exact `0.0` negative veto), Attitude-Conditioned `sarc ↔ impl` Bridge (`use_v14_sarc_bridge`), Anti-Dilution Span-Conv + Sharp-Temperature Salience Pooling (`use_v14_salience_pool`), Context-Gated FiLM, Static BabelStone IDS Visual Glyph Encoder, Mandarin Phonetic Encoder, and Quote #2 Zero-Width/Separator Normalizer (`46/46` 3-way parity).
2. **4-Teacher `Santa-8B` Super-KD**: Distilled from `0.45 yanwai-santa-teacher-8b (Qwen3-Embedding-8B, Apache-2.0) + 0.20 v13_qwen3_emb_4b_causal + 0.20 v13_qwen3_4b_bi + 0.15 yanwai-v12-lite-c2` over `0-NC` base corpora (`COLD` Apache-2.0, `SWSR` MIT, `ToSarcasm`/`CIRON`/`CCAC`/`NLPCC`) + `29,905` certified `v14_pragmatics_pack` minimal pairs + `69,313` MIT `thu-coai/lccc` dialogues.
3. **License & Attribution**: This repository & weights are released under **MIT** (matching base pretrained model [`BAAI/bge-small-zh-v1.5`](https://huggingface.co/BAAI/bge-small-zh-v1.5), **MIT**; Yanwai training/inference code is **Apache-2.0**). Auxiliary static buffers: `mozillazg/pinyin-data` (**MIT**), BabelStone `IDS.TXT` (**Public Domain / CC0**), Unicode CLDR `zh` (**Unicode-3.0**). Zero `CC BY-NC` corpora and zero DeepSeek text were used in training; `COLD test`, `SCCD`, `ToxiCloakCN`, and all DeepSeek suites are strictly held out (`0/0` leakage certified).
