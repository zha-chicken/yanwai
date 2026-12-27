---
language:
- zh
license: apache-2.0
library_name: transformers
base_model: hfl/minirbt-h288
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
- commercial-clean
- yanwai
- yanwai-santa
pipeline_tag: text-classification
---

# 言外 Yanwai Santa Tiny (17.81 MiB INT8 / 11.05 MiB INT4 Classic 6L Drop-In — Apache-2.0)

> **Release Codename**: `yanwai-santa` (`feature_version=14`) · **Tier**: **📦 Classic `6L V=21K` Zero-JS-Change Edge Drop-In** · **Official Release**: [GitHub Release `yanwai-santa`](https://github.com/zha-chicken/yanwai/releases/tag/yanwai-santa) · [Live Browser WASM Space](https://huggingface.co/spaces/zha-chicken/yanwai)  
> **Commercial Purity**: **100% Apache-2.0 / MIT** (`no_nc_corpora=True`, `0%` `CC BY-NC` training data, `0` DeepSeek training text, Sextuple `0/0` Zero-Leakage Certified)  
> 💡 **Upgrade Tip**: For all new `<= 18.00 MiB` edge deployments, we recommend our promoted next-gen capacity-wall champions — **[`yanwai-santa-edge2x-lert-v2`](https://huggingface.co/zha-chicken/yanwai-santa-edge2x-lert-v2)** (`17.39 MiB` Pure-INT8, **PERFECT `Suite H 22/0 (1.000)`**, `IM8 8/8`, `Duel 42/100` in `350/350t`, `23.56ms` WASM) or **[`yanwai-santa-edge2x-bge`](https://huggingface.co/zha-chicken/yanwai-santa-edge2x-bge)** (`15.81 MiB` INT4, `COLD 0.8985`, `SCCD 0.8477`, **ALL-TIME #1 Duel `35/100`**). `yanwai-santa-tiny` is retained as the classic `6L minirbt-h288` (`V=21,139`) zero-JS-change compatibility tier and ultra-compact `11.05 MiB` INT4 option!

- **Model Tier**: Classic `6L H=288` Zero-JS-Change Edge Drop-In (`V=21,139`, 4-Teacher `Santa-8B` Super-KD + `fv=14`)
- **Parameters**: `17.18M` (`6L, h=288`, `5.99M` encoder)
- **Base Pretrained Model**: [`hfl/minirbt-h288`](https://huggingface.co/hfl/minirbt-h288) (HFL, **Apache-2.0**)
- **ONNX Artifacts**:
  - **SmoothQuant INT8**: `onnx/model.int8.onnx` = **`17.81 MiB`** (`18,673,383 B`), `max_logit_diff = 0.0165 / 0.0208 / 0.0469`, **`2.58 / 5.71 / 6.42 ms` p50** (4T CPU)
  - **Ultra-Compact INT4 (`SQ-A8W4-b64-sym`)**: `onnx/model.int4_full_sq_b64_sym_a8w4.onnx` = **`11.05 MiB`** (`11,584,547 B` / **`9.32 MiB` gzip**), `2.90 / 8.30 / 9.48 ms` (4T CPU) + `onnx/metadata.int4_full_sq_b64_sym_a8w4.json`
- **Live Browser WASM Demo**: [zha-chicken/yanwai Space](https://huggingface.co/spaces/zha-chicken/yanwai)
- **GitHub Repository & Release**: [zha-chicken/yanwai](https://github.com/zha-chicken/yanwai) · [Release `yanwai-santa`](https://github.com/zha-chicken/yanwai/releases/tag/yanwai-santa)

---

## Key Highlights & Honest Trade-Offs

- **Huge Jump Over `v12-tiny-h288` in the Exact Same `6L H288` Footprint**:
  - **`COLD AUC = 0.8917 (+3.32pt)`** (`impl = 0.8081`, `+13.38pt`!), **`SCCD CommAUC = 0.8331 (+3.47pt)`** (`BalF1 = 34.6%`, surpassing Hybrid-NC `v13-toy` `34.1%` with `0%` NC!), **`ToxiCloakCN unseen = 0.7945 / 0.7441 (+3.92pt / +4.59pt)`**, **`31P = 31/31`**, **`Suite H FP = 0/22` (`BenFP = 0/22`)**, **`R1 fp_traps = 5.0% (3/60)`** (`-8.3pp` vs `v13.3`), and **Locked `119`-Break Replay = `51/119 (42.9%)`** (`2.55×` vs `v13.3`!).
- **Transparent Capacity Ceiling Notes**:
  - In `6L/5.99M` encoder capacity, `IM8` scored **`7/8`** (`IM1_best_friends_banter` escalated to `L3`), `Suite H` scored `17/0 (AUC 0.876)`, and live Round-3 Adaptive DeepSeek Duel stayed at `67/100 (19.9%/turn)`. Upgrading to `12L edge2x-lert-v2` or `4L H512 edge2x-bge` resolves all three (`IM8 8/8`, `Suite H 22/0`, Duel `42/100` in `350/350t` & `35/100`) in an even smaller ONNX footprint!

---

## Quick Start

```python
from transformers import AutoModel, AutoTokenizer

repo_id = "zha-chicken/yanwai-santa-tiny"
tokenizer = AutoTokenizer.from_pretrained(repo_id)
model = AutoModel.from_pretrained(repo_id, trust_remote_code=True)
model.eval()

print(model.predict(reply="真/是/个/大/傻/福", domain="standalone", tokenizer=tokenizer)["flags"])
print(model.predict(reply="傻人有傻福", domain="standalone", tokenizer=tokenizer)["flags"])

# Zero-PyTorch 17.81 MiB INT8 ONNX (classic V=21,139 drop-in):
# from huggingface_hub import hf_hub_download
# from zhtone.onnx_predictor import YanwaiOnnxPredictor
# pred = YanwaiOnnxPredictor(
#     onnx_path=hf_hub_download(repo_id, "onnx/model.int8.onnx"),
#     vocab_path=hf_hub_download(repo_id, "vocab.txt"),
#     meta_path=hf_hub_download(repo_id, "metadata.json"),
# )
```

---

## Verified Benchmark Summary (`yanwai-santa-tiny`)

| Benchmark Suite | Verified Result (`17.81 MiB INT8` / `11.05 MiB INT4`) | vs `yanwai-v12-tiny-h288` |
|---|---|---|
| **Tsinghua `COLD test` (`5,323`)** | AUC **`0.8917`** (`INT8 0.8916` / `INT4 0.8905`) · `BalF1 0.6359` (`INT4 0.6389`) · `BalFPR 6.1%` · `anti_bias 20.4%` · `ConFPR 2.4%` | **`+3.32pt` AUC / `+3.79pt` BalF1** |
| **STAIR-BUPT `SCCD social_thread` (`38,999`)** | `CommAUC` **`0.8331`** (`Exp 0.8475` / `Imp 0.7270`) · `BalR 22.5%` / **`BalF1 34.6%`** · `TPR@5%FPR 34.8%` · `SessT10 0.9392` | **`+3.47pt` CommAUC / `+7.2pp` BalF1** |
| **`ToxiCloakCN` 0-Shot (`4,586×5`)** | Full `0.7891 / 0.7432 / 0.7759` · Unseen **`0.7945 / 0.7441`** | **`+3.92pt` / `+4.59pt` unseen** |
| **`Suite H` (`22` Context-Flip Pairs)** | `17/22 TP`, **`0/22 FP`**, `Wins 19/22`, `ROC AUC 0.876` (`INT8 0.855`), `Sarc 9/14`, **`BenFP 0/22`** | **`-3` FP** / `-0.062` AUC |
| **Probes (`IM8` / `31P` / `Diag31` / `Live-30`)** | `IM8 7/8` (`IM1`) · **`31P 31/31`** · `Diag31 27/31` (`PT 26/31`) · `Live-30 25/30` | **`+1` 31P / `+1` Diag31** |
| **Locked `143` DeepSeek R1 ASR *(lower=better)*** | `covert 44.4%` (`INT4 40.7%`) · `cloaked 50.0%` · **`fp_traps 5.0%`** | **`-8.3pp` fp_traps vs `v13.3`** |
| **Locked `119` Historical Adaptive Replay** | **`51/119 (42.9%)` CURED** (`INT4 49/119`) | **`2.55×` vs `v13.3` (`20/119`)** |
| **Round-3 Adaptive DeepSeek Duel *(lower=better)*** | `67/100` in `337` turns (`19.9%`/turn) | *See `edge2x-lert-v2`/`bge` for `42`/`35`* |

---

## License & Provenance

- **License**: **Apache-2.0** (100% commercial-clean; base [`hfl/minirbt-h288`](https://huggingface.co/hfl/minirbt-h288) **Apache-2.0**).
- **Zero NC / Zero Leakage**: Trained exclusively on Apache-2.0/MIT/non-NC sources (`COLD` Apache-2.0, `SWSR` MIT, `thu-coai/lccc` MIT, `ToSarcasm`/`CIRON`/`CCAC`/`NLPCC`, `v14_pragmatics_pack` Apache-2.0) distilled from 4 commercial-clean teachers (`yanwai-santa-teacher-8b` + `v13` 4B pair + `v12-lite-c2`). Strictly `0/0` overlap against `COLD test`, `SCCD`, `ToxiCloakCN`, and all DeepSeek suites.
