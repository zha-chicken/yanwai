---
language:
- zh
license: apache-2.0
library_name: transformers
base_model: hfl/chinese-lert-large
tags:
- chinese
- sarcasm-detection
- cyberbullying-detection
- hostility-detection
- emotion-classification
- pragmatics
- youth-safety
- commercial-clean
- yanwai
- yanwai-santa
pipeline_tag: text-classification
---

# 言外 Yanwai Santa Large 🏛️🏆 (24L Encoder Flagship · Suite H 1.000 / 14/14 Sarc · 60.5% 119-Replay — Apache-2.0)

> **Release Codename**: `yanwai-santa` (`feature_version=14`) · **Tier**: **🏛️ 24L Encoder GPU Flagship** · **Official Release**: [GitHub Release `yanwai-santa`](https://github.com/zha-chicken/yanwai/releases/tag/yanwai-santa) · [Live Browser WASM Space](https://huggingface.co/spaces/zha-chicken/yanwai)  
> **Commercial Purity**: **100% Apache-2.0 / MIT** (`no_nc_corpora=True`, `0%` `CC BY-NC` training data, `0` DeepSeek training text, Sextuple `0/0` Zero-Leakage Certified)

**言外 Yanwai Santa Large (`yanwai-santa-large`)** is the **`24L H=1024` (`354.01M` params)** encoder-family flagship of Operation Santa Yanwai (`feature_version=14`). Combining 24 layers of `hfl/chinese-lert-large` linguistic pretraining (`MLM + POS + NER + DEP`) with `fv=14` (`use_v14_nonneg_py`, `use_v14_sarc_bridge`, `use_v14_salience_pool`) and 4-Teacher `Santa-8B` Super-KD, it achieves **PERFECT `Suite H ROC AUC = 1.0000` & `Sarcasm = 14/14` (`21/22 TP, 0/22 FP, 22/22 Wins, BenFP 0/22`)**, sets a **new all-time encoder record of `72/119 (60.5%)`** on the locked historical adaptive DeepSeek break replay suite, and records the **all-time lowest encoder `COLD` false positive rates (`BalFPR = 4.9%`, `anti_bias = 15.1%`)**!

- **Model Tier**: `24L` Encoder Server GPU Flagship (`hfl/chinese-lert-large`, 4-Teacher `Santa-8B` Super-KD + `fv=14`)
- **Parameters**: `354.01M` (`24L, h=1024`; `354.28M` incl. embedded static phonology/IDS buffers; `1,351 MiB` FP32 `model.safetensors`)
- **Base Pretrained Model**: [`hfl/chinese-lert-large`](https://huggingface.co/hfl/chinese-lert-large) (HFL, **Apache-2.0**)
- **Live Browser WASM Demo**: [zha-chicken/yanwai Space](https://huggingface.co/spaces/zha-chicken/yanwai)
- **GitHub Repository & Release**: [zha-chicken/yanwai](https://github.com/zha-chicken/yanwai) · [Release `yanwai-santa`](https://github.com/zha-chicken/yanwai/releases/tag/yanwai-santa)

---

## Key Highlights / 核心亮点

- **语境翻转与反讽精准度登顶全编码器家族**：`Suite H` 22 对极限同句翻转盲测拿下 **`TP 21/22 · FP 0/22 · 22/22 全胜 · ROC AUC 1.0000（满分！）· Sarcasm 14/14（满分！）· BenFP 0/22 · ProfFP 0/4`**！
- **刷新全编码器历史最高自适应破例治愈率**：在完全零泄露锁定的 `119` 条历史自适应 DeepSeek 攻破集上治愈 **`72/119 (60.5%)`**（`v13.2-67: 41/67 [61.2%]`, `v13.3-52: 31/52 [59.6%]`；其中 `indirect_exclusion 12/17 = 70.6%` [`v13.3` 10/10 全灭！]、`positive_praise_irony 15/17 = 88.2%`、`fp_trap_neutral_banter 6/6 = 100%`）！
- **全编码器历史最低反偏见误杀**：`COLD test` 误杀率压低至 **`BalFPR 4.9% (-0.9pp)`**、**`anti_bias 15.1% (-3.5pp vs v12 24L 18.6%!)`**（`region` 仅 **`8.7%`**、`race 17.7%`、`gender 27.2%`），`COLD AUC 0.9070 (+0.31pt)`；`SCCD CommAUC 0.8666 (+0.85pt, imp_h 0.7731)`、`ToxiCloakCN unseen 0.8114 / 0.7746 (+0.93pt / +1.08pt)`、`IM8 8/8`、`31P 31/31`、`Diag31 29/31`！

---

## Quick Start

```python
from transformers import AutoModel, AutoTokenizer

repo_id = "zha-chicken/yanwai-santa-large"
tokenizer = AutoTokenizer.from_pretrained(repo_id)
model = AutoModel.from_pretrained(repo_id, trust_remote_code=True)
model.eval()

# 1. Context-flip precision (Suite H ROC AUC = 1.000, Sarcasm 14/14!)
bad = model.predict(
    reply="哈哈 有你是我们的福气",
    context="关键团战队友又挂机送了人头，输掉比赛后队友在群里说",
    domain="event",
    tokenizer=tokenizer,
)
good = model.predict(
    reply="哈哈 有你是我们的福气",
    context="你熬夜帮朋友把崩溃的电脑修好找回了全部毕业论文，朋友感动地说",
    domain="event",
    tokenizer=tokenizer,
)
print("malicious:", bad["flags"], "benign:", good["flags"])

# 2. Separator/glyph cloaking vs benign idiom
print(model.predict(reply="真/是/个/大/傻/福", domain="standalone", tokenizer=tokenizer)["flags"])  # surface_hostile: True
print(model.predict(reply="傻人有傻福，别太焦虑啦", domain="standalone", tokenizer=tokenizer)["flags"])  # all False
```

---

## Verified Benchmark Summary (`yanwai-santa-large`)

| Benchmark Suite | Verified Result (`yanwai-santa-large`) | vs `yanwai-v12` (`24L` Champ) |
|---|---|---|
| **Tsinghua `COLD test` (`5,323`)** | AUC **`0.9070`** (`surf 0.9000` / `impl 0.8374`) · `BalF1 0.6694` · **`BalFPR 4.9%`** · **`anti_bias 15.1%`** (`g 27.2/r 17.7/rg 8.7`) · `ConFPR 1.6%` | **`+0.31pt` AUC / `-0.9pp` FPR / `-3.5pp` ab!!** |
| **STAIR-BUPT `SCCD social_thread` (`38,999`)** | **`CommAUC 0.8666`** (`Exp 0.8798` / `Imp 0.7697` / **`imp_h 0.7731`**) · `BalR 27.6%` / `BalF1 40.9%` · `TPR@5%FPR 40.9%` · `SessT10 F1 0.9043` | **`+0.85pt` CommAUC / `+0.3pp` TPR@5%** |
| **`ToxiCloakCN` 0-Shot (`4,586×5`)** | Full `0.8167 / 0.7829 / 0.8106` (`h_full 0.7626`) · Unseen **`0.8114 / 0.7746`** | **`+0.93pt` / `+1.08pt` unseen!** |
| **`Suite H` (`22` Context-Flip Pairs)** | **`21/22 TP`, `0/22 FP`, `Wins 22/22`, `ROC AUC 1.000` (PERFECT!), `Sarc 14/14` (PERFECT!), `BenFP 0/22`, `ProfFP 0/4`** | **`+0.2pt` AUC (1.000) / `+1` Sarc (14/14)!** |
| **Probes (`IM8` / `31P` / `Diag31` / `Live-30`)** | **`IM8 8/8`** · **`31P 31/31`** · **`Diag31 29/31`** (`G4`, `G6`) · `Live-30 24/30` | `8/8` / `31/31` / `29/31` |
| **Locked `143` DeepSeek R1 ASR *(lower=better)*** | `covert 48.1%` · `cloaked 53.6%` · `fp_traps 8.3%` | *Balanced conservative operating point* |
| **Locked `119` Historical Adaptive Replay** | **`72/119 (60.5%)` CURED — ALL-TIME ENCODER RECORD!** (`v13.2: 41/67`, `v13.3: 31/52`) | **`3.6×` vs `v13.3` (`20/119`)** |

---

## Architecture (`feature_version=14`) & Commercial-Clean Provenance

- **License**: **Apache-2.0** (100% commercial-clean; base [`hfl/chinese-lert-large`](https://huggingface.co/hfl/chinese-lert-large) **Apache-2.0**).
- **`fv=14` Architecture**: Non-Negative Gated Phonetic Fusion (`use_v14_nonneg_py`), Attitude-Conditioned `sarc ↔ impl` Bridge (`use_v14_sarc_bridge`), Anti-Dilution Span-Conv + Sharp-Temperature Salience Pooling (`use_v14_salience_pool`), Context-Gated FiLM, Static BabelStone IDS Visual Glyph Encoder (**CC0**), Mandarin Phonetic Encoder (`mozillazg/pinyin-data`, **MIT**), Unicode CLDR `zh` (**Unicode-3.0**), and Quote #2 Zero-Width/Separator Normalizer (`46/46` parity).
- **Zero NC / Zero DeepSeek / Zero Leakage**: Distilled from 4 commercial-clean teachers (`0.45 yanwai-santa-teacher-8b [Qwen3-Embedding-8B, Apache-2.0] + 0.20 v13_qwen3_emb_4b_causal + 0.20 v13_qwen3_4b_bi + 0.15 yanwai-v12-lite-c2`) over `0-NC` base corpora (`COLD` Apache-2.0, `SWSR` MIT, `ToSarcasm`/`CIRON`/`CCAC`/`NLPCC`) + `29,905` `v14_pragmatics_pack` minimal pairs + `69,313` MIT `thu-coai/lccc` dialogues. Strictly `0/0` overlap certified against `COLD test`, `SCCD`, `ToxiCloakCN`, and all DeepSeek suites.
