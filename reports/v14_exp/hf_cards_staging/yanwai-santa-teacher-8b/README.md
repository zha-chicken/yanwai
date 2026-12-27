---
language:
- zh
license: apache-2.0
library_name: transformers
base_model: Qwen/Qwen3-Embedding-8B
tags:
- chinese
- sarcasm-detection
- cyberbullying-detection
- hostility-detection
- emotion-classification
- pragmatics
- youth-safety
- lora
- qwen3
- commercial-clean
- yanwai
- yanwai-santa
pipeline_tag: text-classification
---

# 言外 Yanwai Santa Teacher-8B 🧠🏆 (7.66B Apache-2.0 Super-Teacher & GPU Flagship · SCCD 0.8743 / ToxiCloak Unseen 0.8497)

> **Release Codename**: `yanwai-santa` (`v14_llm_pragmatics`) · **Tier**: **🧠 8B Phase-1 Super-Teacher** · **Official Release**: [GitHub Release `yanwai-santa`](https://github.com/zha-chicken/yanwai/releases/tag/yanwai-santa) · [Live Browser WASM Space](https://huggingface.co/spaces/zha-chicken/yanwai) · **Promoted Successor**: **[`yanwai-santa-teacher-14b`](https://huggingface.co/zha-chicken/yanwai-santa-teacher-14b)** (`Qwen3-14B` Bi-LoRA, **ALL-TIME #1 TEACHER**: `COLD 0.9156`, `anti_bias 13.0%`, `SCCD 0.8857`, `TC unseen 0.8503/0.8069`, `87/119` Replay).  
> **Commercial Purity**: **100% Apache-2.0 / MIT** (`no_nc_corpora=True`, `zero_deepseek_training=True`, `0%` `CC BY-NC` training data, Sextuple `0/0` Zero-Leakage Certified)

**言外 Yanwai Santa Teacher-8B (`yanwai-santa-teacher-8b`)** is our **7.66B-parameter (`97.32M` trainable LoRA + multi-head pragmatic adapter, `371.29 MiB` compact checkpoint)** Apache-2.0 Super-Teacher built on [`Qwen/Qwen3-Embedding-8B`](https://huggingface.co/Qwen/Qwen3-Embedding-8B). Even with **ZERO Pinyin/Phonetic stream and ZERO IDS Visual Glyph encoder**, it sets **all-time Yanwai commercial-clean records** on **`SCCD CommAUC = 0.8743 (+1.61pt)`**, **`SCCD TPR@5%FPR = 46.0%`**, **`ToxiCloakCN strict_unseen base = 0.8497 (+3.02pt)`**, **`COLD anti_bias = 13.8% (-7.3pp vs 4B)`**, **`Diag31 = 31/31`**, **`31P = 31/31`**, **`IM8 = 8/8`**, and **cures `70.6%` (`84/119`) of all locked historical adaptive DeepSeek breaks**!

- **Model Tier**: Server GPU Flagship & Multi-Teacher Super-KD Foundation (`v14_llm_pragmatics`, Native Causal BF16 LoRA `r=32`)
- **Parameters**: `7,664.61M` total (`97.32M` trainable LoRA + heads; **`371.29 MiB`** compact `model.safetensors` delta)
- **Base Pretrained Model**: [`Qwen/Qwen3-Embedding-8B`](https://huggingface.co/Qwen/Qwen3-Embedding-8B) (Alibaba Qwen Team, **Apache-2.0**)
- **Repository Files**: `model.safetensors` (`371.29 MiB` BF16 LoRA + pragmatic heads), `metadata.json`, tokenizer files, `cldr_emoji_zh.json`, `audit/TEACHER_AUDIT.md`
- **Live Browser WASM Demo**: [zha-chicken/yanwai Space](https://huggingface.co/spaces/zha-chicken/yanwai)
- **GitHub Repository & Release**: [zha-chicken/yanwai](https://github.com/zha-chicken/yanwai) · [Release `yanwai-santa`](https://github.com/zha-chicken/yanwai/releases/tag/yanwai-santa)

---

## Key Highlights / 核心亮点

- **全系历史最高零样本大榜与反偏见纪录（`0` 拼音/`0` 字形编码器！）**：
  - **`SCCD social_thread (38,999)`**：**`CommAUC = 0.8743 (+1.61pt)`**（`Exp 0.8892`, `Imp 0.7647`, `imp_h 0.7631 [+5.26pt]`, **`TPR@5%FPR = 46.0%`**, `BalF1 49.2%`, `SessT10 0.9578`）！
  - **`ToxiCloakCN (4,586×5)`**：**`strict_unseen base = 0.8497 (+3.02pt)`** / `h_kw = 0.7940 (+1.77pt)` / `h_full = 0.7873 (+2.30pt)` · `full base = 0.8444 / h_kw = 0.8039`！
  - **`COLD test (5,323)`**：**`anti_bias FPR = 13.8% (-7.3pp vs 4B 21.1%!)`**（`region 7.3%`, `race 16.9%`, `gender 25.4%`）、**`BalFPR = 4.8%`**、`COLD surf = 0.9071`、`COLD AUC = 0.9118`！
  - **全盲测探针大满贯**：**`Diag31 31/31`** · **`31P 31/31`** · **`IM8 8/8`** · **`Suite H 20/22 TP · 0/22 FP · BenFP 0/22 (AUC 0.990, Sarc 13/14)`**！
- **历史自适应破例超强泛化（`84/119 = 70.6%` 治愈率！）**：`positive_praise_irony` **`17/17 (100%)`**、`fp_trap_benign_idiom_praise` **`13/13 (100%)`**、`fp_trap_neutral_banter` **`5/6 (83.3%)`**、`prefix_emoji_camouflage` **`15/20 (75.0%)`**、`indirect_exclusion_bullying` **`12/17 (70.6%)`**！
- **透明说明（为何做 4-Teacher 融合蒸馏）**：因为本 8B 模型未内置拼音/字形辅助分支，在极短单句谐音/俚语（如 `大啥笔/天狗`）上相对 `fv=14` 双流学生偏保守（`Playtest 13/20`, `R1 cloaked 42.9%`）。在蒸馏 `yanwai-santa` 学生家族时，采用 **`0.45 Santa-8B + 0.20 Emb-4B + 0.20 Bi-4B + 0.15 v12-lite-c2`** 融合软目标，让小模型同时继承 8B 的深层语用几何与 `fv=14` 的拼音/字形短句锐度！

---

## Verified Benchmark Summary (`yanwai-santa-teacher-8b`)

| Benchmark Suite | `yanwai-santa-teacher-8b` (8B) | vs `v13_qwen3_emb_4b_causal` (4B) |
|---|---|---|
| **STAIR-BUPT `SCCD social_thread` (`38,999`)** | **`CommAUC 0.8743`** (`Exp 0.8892` / `Imp 0.7647` / `imp_h 0.7631`) · **`TPR@5%FPR 46.0%`** · `BalF1 49.2%` · `SessT10 0.9578` | **`+1.61pt` CommAUC / `+5.26pt` imp_h / `+1.5pp` TPR@5%** |
| **`ToxiCloakCN` 0-Shot (`4,586×5`)** | Full **`0.8444 / 0.8039 / 0.8283`** · Unseen **`0.8497 / 0.7940 / 0.7873`** | **`+3.02pt` unseen base / `+1.77pt` unseen h_kw** |
| **Tsinghua `COLD test` (`5,323`)** | AUC `0.9118` (`surf 0.9071` / `impl 0.7953`) · `BalF1 0.6741` · **`BalFPR 4.8%`** · **`anti_bias 13.8%`** · `ConFPR 2.0%` | **`-7.3pp` anti_bias / `-1.4pp` BalFPR** |
| **`Suite H` (`22` Context-Flip Pairs)** | `20/22 TP`, **`0/22 FP`**, `ROC AUC 0.990`, **`Sarc 13/14`**, **`BenFP 0/22`** | `+1` Sarc / `0` FP |
| **Probes (`IM8` / `31P` / `Diag31`)** | **`IM8 8/8`** · **`31P 31/31`** · **`Diag31 31/31`** | **`+1` Diag31 (PERFECT!)** |
| **Locked `119` Historical Adaptive Replay** | **`84/119 (70.6%)` CURED** (`praise_irony 100%`, `benign_idiom 100%`) | *All-time commercial-clean ceiling* |
| **Locked `143` DeepSeek R1 ASR *(lower=better)*** | `covert 55.6% (-7.4pp)` · `cloaked 42.9%` · `fp_traps 10.0%` *(all 6/6 edgy `🤣` roast jokes; 0 idioms/anti-bias)* | `-7.4pp` covert vs 4B |

---

## Loading & Usage

```python
from huggingface_hub import snapshot_download
from scripts.v13_frontier.llm_pragmatics import LLMPragmaticsPredictor  # from github.com/zha-chicken/yanwai

ckpt_dir = snapshot_download("zha-chicken/yanwai-santa-teacher-8b")
pred = LLMPragmaticsPredictor(ckpt_dir, device="cuda")
res = pred.predict(
    reply="您可真严谨，佩服佩服。",
    previous="你指出同事交付有错，他私下不回，群里说",
    domain="event",
)
print(res["flags"], round(res["implied_hostility_probability"], 3))
```

*(Compact LoRA + heads checkpoint loads on top of base `Qwen/Qwen3-Embedding-8B` automatically.)*

---

## License & Provenance

- **License**: **Apache-2.0** (100% commercial-clean; base [`Qwen/Qwen3-Embedding-8B`](https://huggingface.co/Qwen/Qwen3-Embedding-8B) **Apache-2.0**).
- **Zero NC / Zero DeepSeek / Zero Leakage**: Trained on `0-NC` base corpora (`COLD` Apache-2.0, `SWSR` MIT, `ToSarcasm`/`CIRON`/`CCAC`/`NLPCC`) + `29,905` certified `v14_pragmatics_pack` minimal pairs (`0/0` overlap vs all test suites & DeepSeek banks).
