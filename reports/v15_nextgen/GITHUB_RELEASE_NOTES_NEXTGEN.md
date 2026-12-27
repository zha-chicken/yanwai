# 🚀 言外 `yanwai-nextgen` (`feature_version=15`) — Looped Transformer × 可微 `W4-b64` QAT-INT4 × `10.38 MiB` 儿童手表旗舰

> **Release Tag**: `yanwai-nextgen` · **Date**: `2026-12-27` · **Architecture**: `feature_version=15` (Looped Transformer + QAT-INT4 + CalGuard)  
> **Commercial Compliance**: **100% Apache-2.0 / MIT** (`no_nc_corpora=True`, **0 条 `CC BY-NC` 语料**, **0 条 DeepSeek 训练文本**, **0 条正则敌意规则**)  
> **Zero-Leakage Gate**: **Octuple+ 八重以上 `0/0` 零泄露认证**（隔离 `V13LeakageIndex` + R1 `172` + R2 `v13.2/v13.3` + R3–R5 `3,062` 轮 + 盲测探针 + 全部 `384` 例 `YOUTH_WATCH_BENCH`）  
> **Author's Raw Notes / 作者原始思考笔记**: ✍️ **[`originals.md`](https://github.com/zha-chicken/yanwai/blob/main/originals.md)** — 记录为什么引入 Looped Transformer 打破“挤牙膏式”迭代的完整原始思路（不做 AI 润色）  
> **Distribution Note**: 本次先发布 **GitHub Release 完整二进制资产（含全部 `SHA-256` 校验）**；HuggingFace Hub 线上 9 档合集与浏览器 Live Space（[zha-chicken/yanwai](https://huggingface.co/spaces/zha-chicken/yanwai)）暂行已发布的 `yanwai-santa` 稳定版，B 站线上 Toy 暂留 `v128015`。

---

## 🌟 Four Paradigm Breakthroughs / 四大实证范式突破

1. **⌚ `10.38 MiB` (`9.13 MiB` gzip) 可微 `W4-b64` QAT-INT4 终结低比特掉点，登顶 19 模型对抗历史总冠军（`yanwai-nextgen-watch-10m`, Apache-2.0）**：
   - 自研与 ORT `SQ-A8W4-b64-sym` 数学 1:1 对齐的直通估计器（STE）量化感知训练（`scripts/v15_nextgen/qat_int4.py`），将 INT4 Logit 漂移压降 **`3.5×`**，在 **`COLD test` 上以 `0.8995` 反超自身 FP32（`0.8983`）**；
   - 在 **19 个模型累计 `6,477` 轮**线性多轮自适应 DeepSeek 红队对抗中以 **`31/100`（单轮 `9.2%`——言外史上首个跌破 `10%`/轮！良性误杀陷阱仅 `1/20`，`fp_neutral 0/10`）** 刷新全系历史第一，单核 CPU 仅 **`4.52 ms`**、实时浏览器 WASM **`26.0 ms`**！
   - 在全部 3 个 `bge` `fv=15` 模型上，**`15.97–17.70 MiB` QAT-INT4 在 `YOUTH_WATCH_BENCH` 上均反超自身体积大 `2×` 的 `32.8–35.9 MiB` INT8**！

2. **🔁 `+22 KiB` Shared-Weight Looped Transformer UpLoop 击穿 `4L` 深度墙（`yanwai-nextgen-edge-bge-uploop-v15`, MIT）**：
   - `use_v15_uploop=True`（`[L1→L2]×2` + Input Recall + 独立 `r=2` LayerNorm + 零初始化凸组合门）搭配共享权重联合 SmoothQuant 与 ONNX 传递 `Identity` 折叠去重（**`unique_Q4 = 78 / total_MatMulNBits = 91`**，精确复用 `12` 个 `[L1,L2]×2` Q4 权重张量！）。
   - **严格 1-to-1 对照消融（`15.970 MiB` → `15.992 MiB`, 仅增 `+22 KiB`！）**：对抗总攻破直降 **`-11` 题（`59 → 48/100`）**、**`dialogue_context_flip` 暴降 `7 → 2/10`**（追平 `134 MiB` 服务端纪录）、**`prefix_emoji_camouflage` 降至 `4/10`（刷新 19 模型全系历史纪录！）**、`YOUTH_WATCH_BENCH` ROC-AUC 猛增 **`+0.0187`（`0.9273 → 0.9460`）**、`Suite H` 跃升 **`22/22 TP + 1 FP`**，并在 COLD / SCCD / ToxiCloak 未见谐音 / Suite H 与推理速度（`4.80 ms` vs `4.83 ms`）上全面胜过显式 LLaMA-Pro `5L`（`17.70 MiB`）且省下 `1.71 MiB` 闪存！

3. **🧠 `fv=15` Looped Pragmatic Readout（`use_v15_loop_readout=True`）驱动全档位跃升（严格保持 `SP15` 明骂隔离）**：
   - **`yanwai-nextgen-edge-bge5-v15`（`17.70 MiB` LLaMA-Pro `5L×512`, MIT）**：拿下端侧历史最高 **`YOUTH_WATCH_BENCH 88.5% Acc / 88.5% F1`**（反超上代 `133.99 MiB santa-lite-v2` `+2.9pp` F1，`cat3 80.6%`、`cat4 48/48`、`cat5 91.7%`、`cat6 0/48 FP`、`cat8 44.4%`）及全系第一 **`350/350` 满轮零破防对抗王（`39/100`, `11.1%`/轮, 全部 10 条赛道 `<= 8/10`, `4/20` FP）**！
   - **`yanwai-nextgen-watch-10m-v15`（`17.59 MiB` Pure-INT8 / `10.50 MiB` QAT-I4, Apache-2.0）**：刷新 **`<= 18 MiB` 历史最高 `SCCD 0.8522 / Imp 0.7595`**、**`YOUTH_WATCH_BENCH 87.8% / 0.9545 AUC / 3.3% FPR`（I8）** 与 **`2.8% FPR`（I4）**、**`20.02 ms` WASM** 及 **`polite_workplace 3/10`** 纪录！
   - **`yanwai-nextgen-lite-v15`（`134.38 MiB` `12L×768` SQ-INT8, Apache-2.0）**：以 **`1/62` 参数量追平 `7.66B Santa-8B` 大模型教师 `SCCD CommAUC 0.8743`** 并在 **`Imp 0.7848` 反超 `+2.01pt`**；刷新全编码器 **`ToxiCloakCN unseen 0.8333 / 0.7933`**、全系 **`YOUTH_WATCH_BENCH 93.0%`（总误报仅 `1.1%` = `2/180`, 劝架同学误杀仅 `2.1%`）** 与 **`44/100`（并列最低 `1/20` FP 陷阱）**！

4. **🛡️ Dev-Only `CalGuard` + `384` 例儿童手表专项盲测 `YOUTH_WATCH_BENCH`（`7/7` Live `ort-wasm 1.20.1` PASS）**：
   - `CalGuard` 现场拦截 `edge-bge5-v15` 阈值漂移（`0.6989 → 0.5102`），全部 6/6 模型稳定锚定；`YOUTH_WATCH_BENCH` 实现 **`+5.7pp` 至 `+11.9pp` F1** 跨代跃升，全部 7 个端侧 ONNX 导出通过实时浏览器 `onnxruntime-web 1.20.1` ST-WASM 验证。

---

## 📊 Verified `yanwai-nextgen` Fleet Scorecard (All 6 Models / 7 Edge ONNX Exports)

| 推荐档位与模型 | 底座 / 许可 | 部署体积（gzip） | 1T CPU / **Live WASM `1.20.1`** | COLD (`PT / ONNX`) | SCCD `Comm / Imp` | ToxiCloak Unseen (`base / h_kw`) | Suite H (`TP/FP`, `AUC`) | **`YOUTH_WATCH`** (`Acc / F1 / AUC`, `FPR`) | **Adaptive Duel** *(↓)* |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ⌚ **超小手表主力 (`<=11 MiB`)**<br>**`watch-10m` (QAT-I4)** 🏆 | `12L×256` LERT-small<br>**Apache-2.0** | **`10.38 MiB`** (`9.13`) | **`4.52 ms`** / `26.0 ms` | `0.8983 /` **`0.8995`** | `0.8484 / 0.7573` | `0.7910 / 0.7449` | `20/0` (`0.981`) | `83.8% / 82.8% / 0.9205` (`3.9%`) | 🏆 **`31/100`** (`338t`, **`9.2%`/t**, **`1/20` FP**) |
| 🌐 **纯 INT8 最高 AUC 手表伴侣**<br>**`watch-10m-v15` (Pure-I8)** 🏆 | `12L×256` LERT-small<br>**Apache-2.0** (`fv=15`) | **`17.59 MiB`** (`15.42`) | **`4.55 ms`** / 🏆 **`20.0 ms`** | `0.8963 / 0.8964` | 🏆 **`0.8522 / 0.7595`** | **`0.7972 / 0.7535`** | `21/0` (`0.996`) | **`87.8% / 87.4%` / 🏆 `0.9545`** (`3.3%`) | `60/100` (`3/20` FP, **`polite 3/10`**) *(原 `I8`: `45/100`, `0` 破防)* |
| 🔁 **`6L` 等效 UpLoop (`<=16 MiB`)**<br>**`edge-bge-uploop-v15`** 🏆 | `4L→6L` UpLoop BGE<br>**MIT** (**`+22 KiB`**!) | **`15.99 MiB`** (`14.28`) | **`4.80 ms`** / `45.1 ms` | 🏆 **`0.9018`** `/ 0.9003` | `0.8518 / 0.7517` | `0.7929 /` **`0.7575`** | 🏆 **`22/1`** (`0.969`) | `86.5% / 86.0% / 0.9460` (`4.4%`) | `48/100` (`343t`, 🏆 **`ctx_flip 2`**, **`prefix 4`**) |
| 🛡️ **青少年守护全能端侧**<br>**`edge-bge5-v15`** 🏆 | `5L×512` LLaMA-Pro<br>**MIT** (`fv=15 Prop 1A`) | **`17.70 MiB`** (`15.84`) | `4.83 ms` / `45.6 ms` | `0.8992 / 0.8986` | `0.8471 / 0.7535` | **`0.7950`** `/ 0.7488` | `19/3` (`0.922`) | 🏆 **`88.5% / 88.5%`** `/ 0.9409` (`5.0%`) | 🏆 **`39/100`** (**`350t`**, **`0` 破防**, `4/20` FP) |
| ⚡ **4L 消融基准**<br>`edge-bge-v15` | `4L×512` BGE-small<br>**MIT** (`fv=15 Prop 1A`) | `15.97 MiB` (`14.26`) | 🏆 **`3.70 ms`** / `32.9 ms` | `0.9009 /` **`0.9011`** | `0.8521 / 0.7564` | `0.7928 / 0.7559` | `20/1` (`0.967`) | `85.4% / 85.0% / 0.9273` (`5.6%`) | `59/100` (`350t`, `11/20` FP) |
| 🖥️ **服务端 CPU 旗舰之王**<br>**`lite-v15`** 🏆 | `12L×768` LERT-base<br>**Apache-2.0** (`fv=15`) | **`134.38 MiB`** SQ-I8 | `29.4 ms` 4T | **`0.9120 / 0.9119`** (`F1 0.698`) | 🏆 **`0.8743 / 0.7848`** *(追平/反超 8B!)* | 🏆 **`0.8333 / 0.7933`** | `20/1` (`0.975`) | 🏆 **`93.0% / 93.0% / 0.9711`** (**`1.1%`**) | 🏆 **`44/100`** (`345t`, **`1/20` FP**, `prefix 4`) |

> *19 模型 (`6,477` 轮) 自适应对抗 Top 6：`#1` **`watch-10m` QAT-I4 (`31/100`, `9.2%`/t, `1/20` FP)** · `#2` `santa-edge2x-bge` (`35/100`) · `#3` **`edge-bge5-v15` (`39/100`, `350/350t`, `0` 破防)** · `#4` `santa-edge2x-lert-v2` (`42/100`, `350/350t`) · `#5` `santa-edge2x-bge-v2` (`42/100`) · `#6` **`lite-v15` (`44/100`, `1/20` FP)**。完整 19 模型榜单与消融明细见 [`YANWAI_NEXTGEN_REPORT.md`](https://github.com/zha-chicken/yanwai/blob/main/reports/v15_nextgen/YANWAI_NEXTGEN_REPORT.md) 与 [`NEXTGEN_FINAL_17MODEL_EVAL_REPORT.md`](https://github.com/zha-chicken/yanwai/blob/main/reports/v15_nextgen/duel_r6/NEXTGEN_FINAL_17MODEL_EVAL_REPORT.md)。*

---

## ⚡ Quick Start（SHA-256 校验 / 零 PyTorch ONNX / PyTorch）

### 1. 下载后一键校验 SHA-256

```bash
shasum -a 256 --ignore-missing -c SHA256SUMS-release.txt
```

### 2. 零 PyTorch 极速 ONNX 推理（`10.38 MiB` 超小手表主力 / `15.99 MiB` UpLoop，仅需 `onnxruntime` + `numpy`）

```python
from zhtone.onnx_predictor import YanwaiOnnxPredictor

# 解压 yanwai-nextgen-watch-10m-onnx.tar.gz 后直连 10.38 MiB QAT-INT4（单核 CPU 4.52 ms, ~105 MB RSS）：
pred = YanwaiOnnxPredictor(
    onnx_path="yanwai-nextgen-watch-10m/model.int4_full_sq_b64_sym_a8w4.onnx",
    vocab_path="yanwai-nextgen-watch-10m/vocab.pruned_10000.txt",
    meta_path="yanwai-nextgen-watch-10m/metadata.int4_full_sq_b64_sym_a8w4.json",
)
print(pred.predict("真/是/个/大/傻/福", domain="standalone")["flags"])
print(pred.predict("咱们四个搭得快的一组就行，别拉他进来，上次一块积木找半小时真扫兴。", domain="social")["flags"])
print(pred.predict("小笨蛋天冷了记得穿羽绒服呀，别又忘拉拉链冻感冒啦", domain="standalone")["flags"])
```

### 3. PyTorch 完整权重推理（适用于 `-ckpt.tar.gz`）

```python
from zhtone.gemini_model import GeminiPredictor

pred = GeminiPredictor("yanwai-nextgen-lite-v15", device="auto")
res = pred.predict(
    reply="您可真严谨，佩服佩服。",
    previous="你指出同事交付有错，他私下不回，群里说",
    domain="event",
)
print(res["flags"], round(res["implied_hostility_probability"], 3))
```

---

## 📦 Release Assets 清单（共 13 项 SHA-256 校验资产，总计 `1,023.5 MiB`）

| 资产文件名 | 压缩体积 | 类别与用途 |
|---|---:|---|
| **`yanwai-nextgen-watch-10m-onnx.tar.gz`** | `24.50 MiB` | ⌚ **超小手表主力 ONNX**（Apache-2.0，含 **`10.38 MiB` QAT-INT4** [`31/100` #1 Duel!] + **`17.39 MiB` Pure-INT8** + `V=10K` 词表 + 重校准元数据） |
| **`yanwai-nextgen-watch-10m-ckpt.tar.gz`** | `69.19 MiB` | PyTorch FP32 完整权重（`yanwai-nextgen-watch-10m`, Apache-2.0） |
| **`yanwai-nextgen-watch-10m-v15-onnx.tar.gz`** | `24.77 MiB` | 🌐 **`fv=15` 纯 INT8 最高 AUC 手表伴侣 ONNX**（Apache-2.0，含 `10.50 MiB` QAT-INT4 + `17.59 MiB` Pure-INT8, `YOUTH_WATCH 0.9545` / `SCCD 0.8522` / `20.0 ms` WASM） |
| **`yanwai-nextgen-watch-10m-v15-ckpt.tar.gz`** | `69.84 MiB` | PyTorch FP32 完整权重（`yanwai-nextgen-watch-10m-v15`, Apache-2.0） |
| **`yanwai-nextgen-edge-bge-uploop-v15-onnx.tar.gz`** | `14.41 MiB` | 🔁 **`6L` 等效共享权重 UpLoop ONNX**（MIT，**`15.99 MiB`** QAT-INT4 `unique_Q4=78/91` + `V=10K` 词表 + 重校准元数据） |
| **`yanwai-nextgen-edge-bge-uploop-v15-ckpt.tar.gz`** | `110.21 MiB` | PyTorch FP32 完整权重（`yanwai-nextgen-edge-bge-uploop-v15`, MIT） |
| **`yanwai-nextgen-edge-bge5-v15-onnx.tar.gz`** | `15.96 MiB` | 🛡️ **青少年守护全能端侧 ONNX**（MIT LLaMA-Pro `5L`, **`17.70 MiB`** QAT-INT4, `YOUTH_WATCH 88.5%`, `39/100` `350t` 零破防） |
| **`yanwai-nextgen-edge-bge5-v15-ckpt.tar.gz`** | `121.27 MiB` | PyTorch FP32 完整权重（`yanwai-nextgen-edge-bge5-v15`, MIT） |
| **`yanwai-nextgen-edge-bge-v15-onnx.tar.gz`** | `14.39 MiB` | ⚡ `4L` `fv=15` Prop 1A 消融基准 ONNX（MIT, `15.97 MiB` QAT-INT4, `COLD 0.9011 / BalF1 0.701`, `3.70 ms` 1T CPU） |
| **`yanwai-nextgen-lite-v15-onnx.tar.gz`** | `119.27 MiB` | 🖥️ **服务端 CPU 旗舰 ONNX**（Apache-2.0, **`134.38 MiB`** SQ-INT8, `SCCD 0.8743 / Imp 0.7848`, `YOUTH_WATCH 93.0%`） |
| **`yanwai-nextgen-lite-v15-ckpt.tar.gz`** | `439.64 MiB` | PyTorch FP32 完整权重（`yanwai-nextgen-lite-v15`, Apache-2.0） |
| **`RELEASE_MANIFEST.json`** | `0.04 MiB` | 全量文件清单、ONNX 烟测与 `ort-wasm 1.20.1` 实测指标 JSON |
| **`SHA256SUMS-release.txt`** | `1.2 KB` | 全部 12 项下载资产的 `SHA-256` 校验表 |

---

## 📖 相关深度文档与原始笔记
- ✍️ [作者原始构思与反思笔记 (`originals.md`)](https://github.com/zha-chicken/yanwai/blob/main/originals.md)
- 🏆 [Yanwai NextGen 6 模型完整技术与消融总报告 (`YANWAI_NEXTGEN_REPORT.md`)](https://github.com/zha-chicken/yanwai/blob/main/reports/v15_nextgen/YANWAI_NEXTGEN_REPORT.md)
- ⚔️ [19 模型 `6,477` 轮自适应对抗总榜 & `YOUTH_WATCH_BENCH` 独立评测 (`NEXTGEN_FINAL_17MODEL_EVAL_REPORT.md`)](https://github.com/zha-chicken/yanwai/blob/main/reports/v15_nextgen/duel_r6/NEXTGEN_FINAL_17MODEL_EVAL_REPORT.md)
- 📐 [21 构型 `<= 18 MiB` / `<= 11 MiB` QAT-INT4 可行性实测 (`NEXTGEN_ARCH_FEASIBILITY.md`)](https://github.com/zha-chicken/yanwai/blob/main/reports/v15_nextgen/NEXTGEN_ARCH_FEASIBILITY.md)
- 📖 [大白话言外评测基准说明书 (`BENCHMARK_GUIDE_ZH.md`)](https://github.com/zha-chicken/yanwai/blob/main/reports/v13_exp/BENCHMARK_GUIDE_ZH.md)
