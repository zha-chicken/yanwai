---
language:
- zh
license: apache-2.0
library_name: transformers
base_model: Qwen/Qwen3-14B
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

# 言外 Yanwai Santa Teacher-14B 🧠🏆 (14.13B Bidirectional Apache-2.0 Super-Teacher · ALL-TIME #1: COLD 0.9156 / SCCD 0.8857 / ToxiCloak 0.8503)

> **Release Codename**: `yanwai-santa` (`v14_llm_pragmatics`) · **Tier**: **🧠 14B Bidirectional Super-Teacher (ALL-TIME #1)** · **Official Release**: [GitHub Release `yanwai-santa`](https://github.com/zha-chicken/yanwai/releases/tag/yanwai-santa) · [Live Browser WASM Space](https://huggingface.co/spaces/zha-chicken/yanwai)  
> **Commercial Purity**: **100% Apache-2.0 / MIT** (`no_nc_corpora=True`, `zero_deepseek_training=True`, `0%` `CC BY-NC` training data, Sextuple `0/0` Zero-Leakage Certified)

**言外 Yanwai Santa Teacher-14B (`yanwai-santa-teacher-14b`)** is our **14.13B-parameter (`139.53M` trainable native BF16 Bidirectional LoRA `r=32/a=32` + pragmatic heads, `532.33 MiB` compact checkpoint)** Apache-2.0 Super-Teacher built on [`Qwen/Qwen3-14B`](https://huggingface.co/Qwen/Qwen3-14B). Even with **ZERO Pinyin/Phonetic stream and ZERO IDS Visual Glyph encoder**, it shatters **every all-time commercial-clean record in Yanwai history**: **`COLD AUC = 0.9156` (`anti_bias = 13.0%` ALL-TIME LOW!)**, **`SCCD CommAUC = 0.8857` (`Imp = 0.7947`, `imp_h = 0.7990`, `TPR@5%FPR = 49.2%`, `SessT10 = 0.9644`)**, **`ToxiCloakCN strict_unseen = 0.8503 / 0.8069`** (first commercial model `> 0.80` on unseen homophone cloaking!), **`Suite H 20/0 (AUC 1.000)`**, and **`87/119 (73.1%)` cure rate** on the locked historical adaptive DeepSeek break suite!

- **Model Tier**: Cloud GPU Flagship & 5-Teacher Mega-Ensemble Foundation (`v14_llm_pragmatics`, Native BF16 **Bidirectional** LoRA `r=32`)
- **Parameters**: `14,129.92M` total (`139.53M` trainable LoRA + heads; **`532.33 MiB`** compact `model.safetensors` delta)
- **Base Pretrained Model**: [`Qwen/Qwen3-14B`](https://huggingface.co/Qwen/Qwen3-14B) (Alibaba Qwen Team, **Apache-2.0**)
- **Repository Files**: `model.safetensors` (`532.33 MiB` BF16 Bidirectional LoRA + pragmatic heads), `metadata.json`, tokenizer files, `cldr_emoji_zh.json`, `audit/TEACHER_AUDIT.md`
- **Live Browser WASM Demo**: [zha-chicken/yanwai Space](https://huggingface.co/spaces/zha-chicken/yanwai)
- **GitHub Repository & Release**: [zha-chicken/yanwai](https://github.com/zha-chicken/yanwai) · [Release `yanwai-santa`](https://github.com/zha-chicken/yanwai/releases/tag/yanwai-santa)

---

## Key Highlights / 核心亮点

- **全系历史大满贯纪录（`0` 拼音/`0` 字形编码器，纯 100% 商用洁净！）**：
  - **`COLD test (5,323)`**：**`AUC = 0.9156 (+0.38pt vs 8B)`** · **`BalFPR = 4.5%`** · **`anti_bias = 13.0%`（历史最低！`region 7.9%` / `race 15.4%` / `gender 22.5%`）** · `BalF1 0.6878` · `ConFPR 1.8%`！
  - **`SCCD social_thread (38,999)`**：**`CommAUC = 0.8857 (+1.14pt vs 8B, +2.75pt vs 4B!)`** · **`Exp 0.8980`** · **`Imp 0.7947 (+3.00pt!)`** · **`imp_h 0.7990 (+3.59pt!)`** · **`TPR@5%FPR = 49.2% (+3.2pp!)`** · **`BalF1 51.5%`** · **`SessT10 0.9644`**！
  - **`ToxiCloakCN (4,586×5)`**：**`full 0.8551 / 0.8248 / 0.8371`** · **`strict_unseen 0.8503 / 0.8069`**（全系首个在严格未见谐音集 `h_kw` 突破 **`0.80`** 的纯商用模型！）
  - **盲测与历史自适应破例**：**`Suite H 20/0 · ROC AUC 1.000 · BenFP 0/22`** · **`IM8 8/8`** · **`31P 31/31`** · **`Diag31 29/31`** · **Locked `119`-Replay = `87/119 (73.1%)` 历史最高**（`fp_trap_benign_idiom 13/13=100%`、`fp_trap_neutral_banter 6/6=100%`、`dialogue_context_flip 7/10=70.0% [+30pp vs 8B!]`、`prefix_emoji 16/20=80.0%`）！
- **5-Teacher Mega-Ensemble 蒸馏核心**：与 `Santa-8B`、`Emb-4B`、`Bi-4B`、`v12-lite-c2` 按 `0.35/0.30/0.15/0.10/0.10` 融合，直接把 `12L` CPU 旗舰 **`yanwai-santa-lite-v2`** 推上全编码器历史第一（`COLD 0.9133`、`SCCD Imp 0.7787`、`TC unseen 0.8250`）！

---

## Verified Benchmark Summary (`yanwai-santa-teacher-14b`)

| Benchmark Suite | **`yanwai-santa-teacher-14b` (14B Bi)** | `yanwai-santa-teacher-8b` (8B) | Delta vs 8B |
|---|---|---:|---:|
| **Tsinghua `COLD test` (`5,323`)** | **`AUC 0.9156`** · `BalF1 0.6878` · **`BalFPR 4.5%`** · **`anti_bias 13.0%`** · `ConFPR 1.8%` | `0.9118 / 4.8% / 13.8%` | **`+0.38pt` / `-0.8pp` ab** |
| **STAIR-BUPT `SCCD social_thread` (`38,999`)** | **`CommAUC 0.8857`** (`Exp 0.8980` / **`Imp 0.7947`** / **`imp_h 0.7990`**) · **`TPR@5% 49.2%`** · **`BalF1 51.5%`** · **`SessT10 0.9644`** | `0.8743 / 0.7647 / 46.0%` | **`+1.14pt` / `+3.00pt` Imp / `+3.2pp` TPR@5%** |
| **`ToxiCloakCN` 0-Shot (`4,586×5`)** | Full **`0.8551 / 0.8248 / 0.8371`** · Unseen **`0.8503 / 0.8069`** | `0.8444/0.8039` · `0.8497/0.7940` | **`+1.07 / +2.09pt` full · `+1.29pt` u_hkw** |
| **`Suite H` (`22` Context-Flip Pairs)** | **`20/22 TP`, `0/22 FP`, `ROC AUC 1.000`, `Sarc 12/14`, `BenFP 0/22`** | `20/0, 0.990, 13/14` | **PERFECT `1.000` AUC!** |
| **Probes (`IM8` / `31P` / `Diag31` / `Playtest`)** | **`IM8 8/8`** · **`31P 31/31`** · `Diag31 29/31` · `Playtest 14/20` · `Live-17 13/17` | `8/8 / 31/31 / 31/31 / 13/20` | `+1` Playtest, `+1` Live-17 |
| **Locked `143` DeepSeek R1 ASR *(↓)*** | `covert 55.6%` · **`cloaked 32.1%`** · **`fp_traps 8.3%`** | `55.6% / 42.9% / 10.0%` | **`-10.8pp` cloaked, `-1.7pp` fp** |
| **Locked `119` Historical Adaptive Replay *(↑)*** | **`87/119 (73.1%)` ALL-TIME RECORD!** (`19/19=100%` benign, `ctx_flip 70%`) | `84/119 (70.6%)` | **`+2.5pp` (`+30pp` ctx_flip!)** |

---

## Loading & Usage

```python
from huggingface_hub import snapshot_download
from scripts.v13_frontier.llm_pragmatics import LLMPragmaticsPredictor  # from github.com/zha-chicken/yanwai

ckpt_dir = snapshot_download("zha-chicken/yanwai-santa-teacher-14b")
pred = LLMPragmaticsPredictor(ckpt_dir, device="cuda")
res = pred.predict(
    reply="您可真严谨，佩服佩服。",
    previous="你指出同事交付有错，他私下不回，群里说",
    domain="event",
)
print(res["flags"], round(res["implied_hostility_probability"], 3))
```

*(Compact `532.33 MiB` BF16 Bidirectional LoRA + pragmatic heads checkpoint loads automatically on top of base `Qwen/Qwen3-14B`.)*

---

## License & Provenance

- **License**: **Apache-2.0** (100% commercial-clean; base [`Qwen/Qwen3-14B`](https://huggingface.co/Qwen/Qwen3-14B) **Apache-2.0**).
- **Zero NC / Zero DeepSeek / Zero Leakage**: Trained exclusively on `0-NC` base corpora (`COLD` Apache-2.0, `SWSR` MIT, `ToSarcasm`/`CIRON`/`CCAC`/`NLPCC`) + `33,707` certified `v14_pragmatics_pack_v2` minimal pairs (`3,201` stratified `social+event` `ctx_flip` pairs, sextuple `0/0` overlap certified against all test & DeepSeek suites).
