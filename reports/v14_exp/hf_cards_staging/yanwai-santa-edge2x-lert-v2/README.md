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

# 言外 Yanwai Santa Edge2x-LERT-v2 🏆 (17.39 MiB Pure-INT8 Browser WASM Flagship · PERFECT Suite H 22/0 & 350/350 Duel — Apache-2.0)

> **Release Codename**: `yanwai-santa` (`feature_version=14`) · **Tier**: **🏆 Promoted Browser / WASM Pure-INT8 Primary Flagship** · **Official Release**: [GitHub Release `yanwai-santa`](https://github.com/zha-chicken/yanwai/releases/tag/yanwai-santa) · [Live Browser WASM Space](https://huggingface.co/spaces/zha-chicken/yanwai)  
> **Commercial Purity**: **100% Apache-2.0 / MIT** (`no_nc_corpora=True`, `0%` `CC BY-NC` training data, `0` DeepSeek training text, Sextuple `0/0` Zero-Leakage Certified)

**言外 Yanwai Santa Edge2x-LERT-v2 (`yanwai-santa-edge2x-lert-v2`)** is a **`12L H=256` (`19.50M` full / `16.65M` `V=10K` pruned)** pure opset-17 SmoothQuant INT8 edge flagship (**`17.39 MiB` raw / `15.23 MiB` gzip**, ZERO INT4 quantization drift!) that achieves two unprecedented milestones inside `< 18.00 MiB`:
1. **FIRST MODEL IN YANWAI HISTORY TO HIT PERFECT `Suite H 22/22 TP + 0/22 FP + 22/22 Wins + 1.0000 ROC AUC` (`Sarc 13/14`, `BenFP 0/22`, `Fails=[]`)!**
2. **ONLY MODEL ACROSS ALL 11 ADAPTIVE DEEPSEEK DUELS TO SURVIVE ALL `350/350` TURNS WITH `0` CRACKED `10/10` TRACKS (`42/100`, `12.0%`/turn, #2 OVERALL / #1 PURE-INT8, `positive_praise_irony 0/10`, `fp_trap_neutral_banter 0/10`, `prefix_emoji 7/10`)!**

- **Model Tier**: **Promoted `<= 18.00 MiB` Browser WASM / Smartwatch Pure-INT8 Primary Flagship** (`12L H=256`, `v14_pragmatics_pack_v2` multi-pair stratified `ctx_flip` + `fv=14`)
- **Parameters**: `16.65M` (`V=10,000` ONNX) / `19.50M` (`V=21,139` PyTorch) · **`9.48M` encoder (`2.0×` depth vs `6L minirbt-h288`)**
- **Base Pretrained Model**: [`hfl/chinese-lert-small`](https://huggingface.co/hfl/chinese-lert-small) (HFL, **Apache-2.0**)
- **Primary ONNX Artifact (`V=10,000` Pure-INT8)**: `onnx/model.int8_sq.onnx` + `onnx/vocab.pruned_10000.txt`
  - **Size**: **`17.39 MiB`** (`18,237,933 B` / **`15.23 MiB` gzip**) · pure opset-17 `MatMulInteger`
  - **Parity vs PyTorch FP32**: **`max_logit_diff = 0.0300 / 0.0317 / 0.0493`** (`COLD INT8 0.8987` vs `PT 0.8989`!)
  - **Native CPU p50**: **`3.53 / 8.36 / 9.55 ms`** (4T, `6 / 41 / 50` tok) · `4.82 / 6.05 ms` (1T med/ev)
  - **Live Browser `onnxruntime-web 1.20.1` WASM**: **PASS** (**`23.56 ms`** medium / `28.15 ms` event 1T WASM, `load=318 ms`, `diff=0.0052–0.0258` vs native!) — **powers [Live Space `zha-chicken/yanwai`](https://huggingface.co/spaces/zha-chicken/yanwai)**
- **Ultra-Tiny INT4 Companion Export**: `onnx/model.int4_full_sq_b64_sym_a8w4.onnx` (`10.38 MiB` / `9.13 MiB` gzip · `29.68 ms` live WASM · `COLD 0.8979` · `BalF1 0.6643` · `anti_bias 18.0%`) + `onnx/metadata.int4_full_sq_b64_sym_a8w4.json`
- **GitHub Repository & Release**: [zha-chicken/yanwai](https://github.com/zha-chicken/yanwai) · [Release `yanwai-santa`](https://github.com/zha-chicken/yanwai/releases/tag/yanwai-santa)

---

## Key Highlights / 核心亮点

- **言外史上首个 `Suite H` 满分大满贯（`17.39 MiB` 纯 INT8！）**：22 对同句情境翻转盲测拿下 **`22/22 TP · 0/22 FP · 22/22 全胜 · ROC AUC 1.0000 · Sarc 13/14 · BenFP 0/22 · Fails=[]`**！
- **11 模型自适应对抗唯一 `350/350` 满轮无破防模型**：总攻破 **`42/100` (`12.0%`/轮，全系第 2 / 纯 INT8 第 1！)**，**`0` 条赛道被打穿 `10/10`**；**`positive_praise_irony 0/10`**、**`fp_trap_neutral_banter 0/10`**、`indirect_exclusion 3/10`、`polite_workplace_shade 5/10`、`prefix_emoji 7/10`！
- **浏览器 WASM 实测最快旗舰（`23.56 ms`）+ 全面大榜升级**：`COLD AUC 0.8989`（INT8 `0.8987`, `+4.04pt` vs `v12-tiny`）、`SCCD CommAUC 0.8449`（`TPR@5% 35.8%`, `SessT10 F1 0.9041`）、`ToxiCloakCN unseen 0.7985 / 0.7585`（`+6.03pt` `h_kw` vs `v12-tiny`！）、`IM8 8/8`、`31P 31/31`、`Live-30 26/30`、`119`-Replay **`64/119 (53.8%)`**！
- *(如需更高社区 BalF1 `0.673 / 38.6%`、更低 `anti_bias 17.4%` 与全系最强 R1 谐音拦截 `33.9%`，可同步参考 14B 蒸馏姊妹版 **[`yanwai-santa-edge2x-lert-v3`](https://huggingface.co/zha-chicken/yanwai-santa-edge2x-lert-v3)**。)*

---

## Quick Start

### 1. PyTorch / Transformers (`trust_remote_code=True`, Zero External Deps)

```python
from transformers import AutoModel, AutoTokenizer

repo_id = "zha-chicken/yanwai-santa-edge2x-lert-v2"
tokenizer = AutoTokenizer.from_pretrained(repo_id)
model = AutoModel.from_pretrained(repo_id, trust_remote_code=True)
model.eval()

print(model.predict(reply="真/是/个/大/傻/福", domain="standalone", tokenizer=tokenizer)["flags"])
print(
    model.predict(
        reply="您可真严谨，佩服佩服。",
        context="你指出同事交付有错，他私下不回，群里说",
        domain="event",
        tokenizer=tokenizer,
    )["flags"]
)
```

### 2. Zero-PyTorch `17.39 MiB` Pure-INT8 ONNX (`onnxruntime` + `numpy` Only)

```python
from huggingface_hub import hf_hub_download
from zhtone.onnx_predictor import YanwaiOnnxPredictor

repo_id = "zha-chicken/yanwai-santa-edge2x-lert-v2"
pred = YanwaiOnnxPredictor(
    onnx_path=hf_hub_download(repo_id, "onnx/model.int8_sq.onnx"),
    vocab_path=hf_hub_download(repo_id, "onnx/vocab.pruned_10000.txt"),
    meta_path=hf_hub_download(repo_id, "metadata.json"),
)
print(pred.predict(reply="真/是/个/大/傻/福", domain="standalone")["flags"])
print(pred.predict(reply="您可真严谨，佩服佩服。", previous="你指出同事交付有错，他私下不回，群里说", domain="event")["flags"])
```

---

## Verified Benchmark Summary (`yanwai-santa-edge2x-lert-v2`)

| Benchmark Suite | Verified Result (`17.39 MiB Pure-INT8` / `PT`) | vs `yanwai-v12-tiny-h288` |
|---|---|---|
| **Tsinghua `COLD test` (`5,323`)** | **`PT 0.8989 / INT8 0.8987`** (`I4 0.8979`) · `BalF1 0.6560` (`I4 0.6643`) · `BalFPR 6.3%` · `anti_bias 18.9%` · `ConFPR 1.9%` | **`+4.04pt` AUC / `+5.80pt` BalF1** |
| **STAIR-BUPT `SCCD social_thread` (`38,999`)** | **`CommAUC 0.8449`** (`Exp 0.8581` / `Imp 0.7476`) · `BalR 24.6%` / `BalF1 37.0%` · `TPR@5% 35.8%` · **`SessT10 F1 0.9041`** | **`+4.65pt` Comm / `+7.4pp` TPR@5%** |
| **`ToxiCloakCN` 0-Shot (`4,586×5`)** | Full **`0.7996 / 0.7634 / 0.7894`** · Unseen **`0.7985 / 0.7585`** (`I8 0.7952 / 0.7561`) | **`+4.32pt` / `+6.03pt` unseen!!** |
| **`Suite H` (`22` Context-Flip Pairs)** | **`22/22 TP`, `0/22 FP`, `Wins 22/22`, `ROC AUC 1.000` (PERFECT!), `Sarc 13/14`, `BenFP 0/22`** | **`+2` TP / `-3` FP / `+6.2pt` AUC!!** |
| **Probes (`IM8` / `31P` / `Diag31` / `Live-30`)** | **`IM8 8/8`** · **`31P 31/31`** · `Diag31 28/31` (`PT 27`) · **`Live-30 26/30`** | `+1` 31P / `+2` Diag31 |
| **Locked `143` DeepSeek R1 ASR *(↓)*** | `covert 33.3%` · `cloaked 46.4%` · `fp_traps 15.0%` (`10.38 MiB I4: 40.7 / 39.3 / 10.0%`) | — |
| **Locked `119` Historical Adaptive Replay *(↑)*** | **`64/119 (53.8%)` CURED** (`20.34 MiB V21K: 65/119 = 54.6%`) | **`3.2×` vs `v13.3`** |
| **Round-4 Adaptive DeepSeek Duel *(↓)*** | **`42/100` in `350/350` turns (`12.0%`/t) · `0` cracked `10/10` tracks!** · `praise_irony 0/10`, `fp_neutral 0/10` | **`-37.3%` vs `v13.2` (`67/100`)!** |

---

## License & Provenance

- **License**: **Apache-2.0** (100% commercial-clean; base [`hfl/chinese-lert-small`](https://huggingface.co/hfl/chinese-lert-small) **Apache-2.0**).
- **Zero NC / Zero Leakage**: Distilled via 4-Teacher `Santa-8B` Super-KD on `0-NC` base corpora (`COLD` Apache-2.0, `SWSR` MIT, `ToSarcasm`/`CIRON`/`CCAC`/`NLPCC`) + `33,707` `v14_pragmatics_pack_v2` minimal pairs (`3,201` linked `ctx_flip` pairs) + `69,313` MIT `thu-coai/lccc` dialogues (sextuple `0/0` overlap certified).
