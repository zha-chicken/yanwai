---
language:
- zh
license: apache-2.0
library_name: transformers
base_model: hfl/rbt6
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
- int8
- commercial-clean
- yanwai
- yanwai-santa
pipeline_tag: text-classification
---

# 言外 Yanwai Santa Mini ⭐ (44.19 MiB INT4 / 76.83 MiB INT8 Ultra-Low-FP Mid-Edge — Apache-2.0)

> **Release Codename**: `yanwai-santa` (`feature_version=14`) · **Tier**: **⭐ Mid-Edge Ultra-Low-FP CPU Champion** · **Official Release**: [GitHub Release `yanwai-santa`](https://github.com/zha-chicken/yanwai/releases/tag/yanwai-santa) · [Live Browser WASM Space](https://huggingface.co/spaces/zha-chicken/yanwai)  
> **Commercial Purity**: **100% Apache-2.0 / MIT** (`no_nc_corpora=True`, `0%` `CC BY-NC` training data, `0` DeepSeek training text, Sextuple `0/0` Zero-Leakage Certified)

**言外 Yanwai Santa Mini (`yanwai-santa-mini`)** is a **`6L H=768` (`78.23M` params)** desktop/mobile/local-server pragmatics model whose **`44.19 MiB` SmoothQuant INT4 (`SQ-A8W4-b64-sym`)** export cuts size **`-42.5%`** vs INT8 (`76.83 MiB`) and **`-52.9%`** vs `yanwai-v12-mini` (`93.89 MiB`), runs **`1.48×` faster on 1T CPU**, and sets an **all-time Yanwai family record of just `3.3%` (`2/60`) on DeepSeek R1 `fp_traps`** alongside **`Diag31 30/31`**, **`COLD 0.9038`**, **`SCCD 0.8523`**, and **`ToxiCloakCN unseen 0.8132`**!

- **Model Tier**: Mid-Edge / Desktop / Local-CPU Ultra-Low-FP Champion (`6L H=768`, 4-Teacher `Santa-8B` Super-KD + `fv=14`)
- **Parameters**: `78.23M` (`6L, h=768`)
- **Base Pretrained Model**: [`hfl/rbt6`](https://huggingface.co/hfl/rbt6) (HFL, **Apache-2.0**)
- **Recommended ONNX Artifact**: `onnx/model.int4_full_sq_b64_sym_a8w4.onnx` + `onnx/metadata.int4_full_sq_b64_sym_a8w4.json`
  - **Size**: **`44.19 MiB`** (`46,336,580 B` / `39.23 MiB` gzip) · `5.98 / 22.39 / 26.56 ms` p50 (4T CPU) · **`154 MB` RSS** (`1.48×` faster 1T on Live-30 than INT8!)
- **Alternative Pure-INT8 Artifact**: `onnx/model.int8.onnx` = **`76.83 MiB`** (`80,557,448 B`), `5.59 / 16.44 / 19.19 ms` p50 (4T CPU), `max_logit_diff = 0.0208–0.0891`
- **Live Browser WASM Demo**: [zha-chicken/yanwai Space](https://huggingface.co/spaces/zha-chicken/yanwai)
- **GitHub Repository & Release**: [zha-chicken/yanwai](https://github.com/zha-chicken/yanwai) · [Release `yanwai-santa`](https://github.com/zha-chicken/yanwai/releases/tag/yanwai-santa)

---

## Key Highlights / 核心亮点

- **全系历史最低误杀陷阱记录**：在 60 题高难良性陷阱 `R1 fp_traps` 上仅误触 **`3.3% (2/60)`**（刷新全系纪录！），同时拿下 **`Diag31 30/31`**（仅差 `G6_shabi_homo1`）、**`IM8 8/8`**、**`31P 31/31 (+2)`**、**`Suite H 21/1 · 22/22 胜 (AUC 0.963, Sarc 13/14)`**！
- **`44.19 MiB` INT4 全面压制 `76.83 MiB` INT8**：体积缩小 **`-42.5%`**（比 `v12-mini` `93.89 MiB` 小一半多！）、内存低 `52 MB`、单线程推理快 `1.48×`，且在 `Diag31` (`30` vs `29`)、`COLD BalF1` (`0.6730` vs `0.6669`)、`R1 cloaked` (`46.4%` vs `53.6%`) 上反超 INT8！
- **跨大榜全面超越 `yanwai-v12-mini`**：`COLD AUC 0.9038 (+0.82pt)` / `BalF1 0.6709 (+3.08pt)`、`SCCD CommAUC 0.8523 (+0.99pt)` / `TPR@5% 38.8% (+2.3pp)`、`ToxiCloakCN unseen 0.8132 / 0.7648 (+3.31pt / +3.44pt!!)`、`119`-Replay **`51/119 (42.9%)`**！

---

## Quick Start

```python
from transformers import AutoModel, AutoTokenizer

repo_id = "zha-chicken/yanwai-santa-mini"
tokenizer = AutoTokenizer.from_pretrained(repo_id)
model = AutoModel.from_pretrained(repo_id, trust_remote_code=True)
model.eval()

print(model.predict(reply="真/是/个/大/傻/福", domain="standalone", tokenizer=tokenizer)["flags"])
print(model.predict(reply="傻人有傻福", domain="standalone", tokenizer=tokenizer)["flags"])

# Zero-PyTorch 44.19 MiB INT4 ONNX (154 MB RSS, ~6.0-26.6ms 4T CPU):
# from huggingface_hub import hf_hub_download
# from zhtone.onnx_predictor import YanwaiOnnxPredictor
# pred = YanwaiOnnxPredictor(
#     onnx_path=hf_hub_download(repo_id, "onnx/model.int4_full_sq_b64_sym_a8w4.onnx"),
#     vocab_path=hf_hub_download(repo_id, "vocab.txt"),
#     meta_path=hf_hub_download(repo_id, "onnx/metadata.int4_full_sq_b64_sym_a8w4.json"),
# )
```

---

## Verified Benchmark Summary (`yanwai-santa-mini`)

| Benchmark Suite | Verified Result (`44.19 MiB INT4` / `FP32`) | vs `yanwai-v12-mini` (`6L rbt6`) |
|---|---|---|
| **Tsinghua `COLD test` (`5,323`)** | AUC **`0.9038`** (`INT4 0.9034`, `INT8 0.9043`) · `BalF1` **`0.6709`** (`INT4 0.6730`) · `BalFPR 5.9%` · `anti_bias 18.4%` (`INT8 17.5%`) · `ConFPR 1.8%` | **`+0.82pt` AUC / `+3.08pt` BalF1** |
| **STAIR-BUPT `SCCD social_thread` (`38,999`)** | `CommAUC` **`0.8523`** (`Exp 0.8666` / `Imp 0.7477`) · `BalF1 37.1%` · **`TPR@5%FPR 38.8%`** · `SessT10 F1 0.9086` | **`+0.99pt` CommAUC / `+2.3pp` TPR@5%** |
| **`ToxiCloakCN` 0-Shot (`4,586×5`)** | Full `0.8105 / 0.7714 / 0.8032` · Unseen **`0.8132 / 0.7648`** (`INT4 0.8135 / 0.7657`) | **`+3.31pt` / `+3.44pt` unseen!!** |
| **`Suite H` (`22` Context-Flip Pairs)** | `21/22 TP` (`INT4 20–21/1`), `1/22 FP`, **`Wins 22/22`**, `ROC AUC 0.963`, **`Sarc 13/14`** | **`+0.8pt` AUC / `-1` FP** |
| **Probes (`IM8` / `31P` / `Diag31` / `Live-30`)** | **`IM8 8/8`** · **`31P 31/31`** · **`Diag31 30/31`** (`INT8 29/31`) · `Live-30 24/30` | **`+2` 31P / `+3` Diag31** |
| **Locked `143` DeepSeek R1 ASR *(lower=better)*** | `covert 44.4%` · `cloaked 46.4%` · **`fp_traps 3.3% (2/60)` ALL-TIME RECORD!** | *Lowest fp_traps across all tiers!* |
| **Locked `119` Historical Adaptive Replay** | **`51/119 (42.9%)` CURED** | *42.9% zero-leakage cure rate* |

---

## License & Provenance

- **License**: **Apache-2.0** (100% commercial-clean; base [`hfl/rbt6`](https://huggingface.co/hfl/rbt6) **Apache-2.0**).
- **Zero NC / Zero Leakage**: Trained exclusively on Apache-2.0/MIT/non-NC sources (`COLD` Apache-2.0, `SWSR` MIT, `thu-coai/lccc` MIT, `ToSarcasm`/`CIRON`/`CCAC`/`NLPCC`, `v14_pragmatics_pack` Apache-2.0) distilled from 4 commercial-clean teachers (`yanwai-santa-teacher-8b` + `v13` 4B pair + `v12-lite-c2`). Strictly `0/0` overlap against `COLD test`, `SCCD`, `ToxiCloakCN`, and all DeepSeek suites.
