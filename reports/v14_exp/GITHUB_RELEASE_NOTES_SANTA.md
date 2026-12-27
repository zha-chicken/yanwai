# 🎅 言外 `yanwai-santa` (`feature_version=14`) — 100% 商用合规 14B 蒸馏全家族、`<= 18 MiB` 2× 端侧旗舰 & Toy v3

> **Release Tag**: `yanwai-santa` · **Date**: `2026-12-27` · **Architecture**: `feature_version=14`  
> **Commercial Compliance**: **100% Apache-2.0 / MIT**（`no_nc_corpora=True`，**0 条 `CC BY-NC` 语料**，**0 条 DeepSeek 训练文本**）  
> **Zero-Leakage Gate**: **六重 `0/0` 零泄露认证**（`V13LeakageIndex sh16` + R1 `172` + R2 `v13.2 327` + R2 `v13.3 341` + R3 `v14` + 全部盲测探针）  
> **Distribution Note**: 本次先发布 **GitHub Release 完整二进制与离线包**（共 17 项 `SHA-256` 校验资产）；HuggingFace Hub 暂留 `v11` 稳定版，B 站线上 Toy 暂留 `v128015`，后续择机同步。

---

## 🌟 四大代际突破 (Headline Breakthroughs)

1. **🧠 14B 双向纯商用超级教师 + 5-Teacher Mega-Ensemble（`yanwai-santa-teacher-14b`）**：
   - 基于 **Apache-2.0 `Qwen/Qwen3-14B`** 全原生 BF16 **双向 LoRA** 训练（`0` 拼音/`0` 字形分支、`0` NC、`0` DeepSeek 文本），刷新言外全系历史纪录：**`COLD AUC 0.9156`**（**`anti_bias 13.0%` 历史最低**）、**`SCCD CommAUC 0.8857`**（**`Imp 0.7947` / `TPR@5% 49.2%` / `SessT10 0.9644`**）、**`ToxiCloakCN strict_unseen 0.8503 / 0.8069`**（首个纯商用未见 `h_kw > 0.80`！）、**`Suite H 20/0 (AUC 1.000)`**、锁定 `119` 历史自适应破例治愈率 **`87/119 (73.1%)`**！
   - 按 `0.35 Santa-14B + 0.30 Santa-8B + 0.15 Emb-4B + 0.10 Bi-4B + 0.10 v12-lite-c2` 组成五师超级集成，联合 `33,707` 条 `v14_pragmatics_pack_v2` 与 `69,313` 条 MIT `LCCC` 三路融合软标签蒸馏全系学生。

2. **🖥️ 全编码器历史之王（`yanwai-santa-lite-v2`，`133.99 MiB` SmoothQuant INT8）**：
   - 以 `12L H768`（`123.37M`）体量**同时反超 `24L 354M santa-large` 与 `7.66B Santa-8B` 教师**：**`COLD INT8 0.9133`**（`BalFPR 4.9%` / **`anti_bias 15.3%`**）、**`SCCD CommAUC 0.8707 / Imp 0.7787 / SessT10 F1 0.9136`**（全编码器历史第一！）、**`ToxiCloakCN unseen 0.8250 / 0.7785`**（全编码器历史第一！）、**`Diag31 31/31` 满分**、**`Suite H 21/0`**、**`IM8 8/8`**、Round-4 自适应对抗 **`349/350` 轮超长存活**（`46/100`；3-head `40/100`；`3/20` 良性陷阱）。

3. **⚡ 实证打破 `<= 18.00 MiB` 端侧容量墙（自适应对抗 `67/100 → 35/100` + 首个 `Suite H 22/0` 满分！）**：
   - 发现中文 BERT 词表中 `7,321` 个 `##<汉字>` token 数学上 100% 不可达，通过 **死词表无损裁剪（`V=21,139 → 10,000`，词嵌入减重 `-52.7%`、`+0.000%` 额外 OOV）** + **SmoothQuant 纯 opset-17 INT8 / `SQ-A8W4-b64-sym` INT4**（全部在 `onnxruntime-web 1.20.1` 单线程 WASM 实测通过！），在 `<= 18 MiB` 内塞入 **`1.58×–2.10×`** 编码器容量，全部以 **`0%` NC** 反超旧版含 NC 混合模型 `v13-toy`：
     - **🏆 `yanwai-santa-edge2x-lert-v2`（`17.39 MiB` `V=10K` Pure-INT8, Apache-2.0, `23.56 ms` 浏览器 WASM）**：**言外史上首个 `Suite H 22/22 TP · 0/22 FP · 1.0000 AUC` 满分模型**；**11 模型自适应对抗唯一 `350/350` 满轮零破防（`42/100`, `0` 条 `10/10` 破防赛道, `praise_irony 0/10`, `fp_neutral 0/10`）**；`COLD 0.8989`、`SCCD 0.8449`、`119`-Replay `64/119`！
     - **🥈 `yanwai-santa-edge2x-lert-v3`（`17.39 MiB` `V=10K` Pure-INT8, Apache-2.0, `14B-KD`, `25.84 ms` WASM）**：`<= 18 MiB` Apache-2.0 最高 `COLD BalF1 0.673` / 最低 `anti_bias 17.4%` / `SCCD BalF1 38.6%`；**全编码器历史最强 R1 谐音拦截 `33.9%`（`29.6/33.9/6.7%`）**；**`Live-30 27/30`（v14 端侧纪录）**、**`Diag31 29/31`**、Duel **`obfuscation 0/10` + `passive_aggressive 0/10`**！
     - **🏆 `yanwai-santa-edge2x-bge`（`15.81 MiB` `V=10K` INT4-b64, MIT 底座, `41.11 ms` WASM）**：**11 模型自适应对抗总冠军 `35/100`（`347/350` 轮，`10.1%`/轮，3 条赛道 `0/10` 零攻破：`slang` / `obfuscation` / `exclusion`！）**，`COLD 0.8997`（INT4 `0.8985`）、`SCCD 0.8477`、`119`-Replay `64/119`！

4. **🔧 `feature_version=14` 三大外科架构升级 + Quote #2 零宽/分隔符纯文本规整**：
   - `use_v14_nonneg_py`（数学保证 `0.0` 负向否决，根治无伪装直骂压制）、`use_v14_sarc_bridge`（态度条件 `sarc ↔ impl` 残差桥）、`use_v14_salience_pool`（3-gram + 5-gram 跨度卷积 + 尖锐温度池化，抗长段礼貌夸赞稀释），配 `46/46` PT/HF/ONNX & `51/51` JS 逐比特一致的零宽/干扰符清洗（零正则敌意规则，完整放行 `男/女`、`性价比/体验`、`2026/12/22`、`A/B`）。

---

## 📊 9 档主推家族全景评测表 (Verified Promoted Family Scorecard)

| 推荐档位与模型 | 底座 / 许可 | 核心交付包（实测延迟） | COLD AUC (`PT / Deploy`) · `anti_bias` | SCCD `Comm` / `Imp` / `BalF1` | ToxiCloak Unseen (`base / h_kw`) | Suite H (`TP/FP`, `AUC`, `Sarc`) | `IM8` / `31P` / `Diag31` / `Live-30` | `119`-Replay (↑) | **Adaptive Duel** (↓) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 🏆 **浏览器/WASM 纯 INT8 主力**<br>`yanwai-santa-edge2x-lert-v2` | `12L H256` LERT-small<br>**Apache-2.0** | **`17.39 MiB`** Pure-INT8 (`23.56ms` WASM) · `10.38 MiB` I4 | `0.8989 / 0.8987`<br>`ab 18.9%` | `0.8449` / `0.7476` / `37.0%` | `0.7985 / 0.7585` | **`22/0` · `1.000` · `13/14`** 🏆 | `8/8` / `31/31` / `28/31` / `26/30` | **`64/119`** (`53.8%`) | **`42/100`** (**`350/350t`**, **`0`** 破防!) |
| 🥈 **`14B-KD` 纯 INT8 均衡伴侣**<br>`yanwai-santa-edge2x-lert-v3` | `12L H256` LERT-small<br>**Apache-2.0** | **`17.39 MiB`** Pure-INT8 (`25.84ms` WASM) · `10.38 MiB` I4 | `0.8984 / 0.8980`<br>**`ab 17.4%`** · `F1 0.673` | `0.8436` / `0.7478` / **`38.6%`** | `0.7975 / 0.7513` | `21/0` · `0.996` · `13/14` | `8/8` / `31/31` / **`29/31`** / **`27/30`** | `63–64/119` | `49/100` (`335t`, `obf/pass 0/10`) |
| 🏆 **极小抗对抗 MIT INT4 冠军**<br>`yanwai-santa-edge2x-bge` | `4L H512` BGE-small<br>**MIT** / Apache-2.0 | **`15.81 MiB`** INT4-b64 (`41.11ms` WASM) | `0.8997 / 0.8985`<br>`ab 19.5%` · `F1 0.689` | **`0.8477`** / **`0.7505`** / `37.8%` | `0.7971 / 0.7572` | `18/1` PT · `18/2` I4 (`0.965`) | `8/8` / `31/31` / `27/31` / `22/30` | **`64/119`** (`53.8%`) | **`35/100` 🏆** (`347t`, **`3`** 零封!) |
| ⭐ **中杯超低误杀 CPU 端侧**<br>`yanwai-santa-mini` | `6L H768` RBT6<br>**Apache-2.0** | **`44.19 MiB`** INT4-b64 (`6.0–26.6ms` 4T) · `76.83 MiB` I8 | `0.9038 / 0.9034`<br>`ab 18.4%` | `0.8523` / `0.7477` / `37.1%` | `0.8132 / 0.7648` | `21/1` · `0.963` · `13/14` | `8/8` / `31/31` / **`30/31`** / `24/30` | `51/119` (`42.9%`) | *(R1 `fp_traps` **`3.3%`** 纪录!)* |
| 🏆 **服务端 CPU 旗舰（编码器之王）**<br>`yanwai-santa-lite-v2` | `12L H768` LERT-base<br>**Apache-2.0** (`14B-KD`) | **`133.99 MiB`** SQ-INT8 (`9.7–34.3ms` 4T) | **`0.9132 / 0.9133`**<br>**`ab 15.3%`** | **`0.8707`** / **`0.7787`** / `43.8%` | **`0.8250 / 0.7785`** | **`21/0`** · `0.969` · `12/14` | `8/8` / `30/31` / **`31/31`** / `24/30` | `62–63/119` | **`46/100`**\* (**`349/350t`**, `3/20` FP) |
| 🏛️ **24L 编码器 GPU 旗舰**<br>`yanwai-santa-large` | `24L H1024` LERT-large<br>**Apache-2.0** | `1,351 MiB` FP32 (GPU) | `0.9070`<br>**`ab 15.1%`** · `FPR 4.9%` | `0.8666` / `0.7697` / `40.9%` | `0.8114 / 0.7746` | **`21/0` · `1.000` · `14/14`** 🏆 | `8/8` / `31/31` / `29/31` / `24/30` | **`72/119`** (`60.5%`) | — |
| 🧠 **14B 双向超级教师（全系 #1）**<br>`yanwai-santa-teacher-14b` | `Qwen3-14B` Bi-LoRA<br>**Apache-2.0** (`0` Py/IDS) | `532.33 MiB` BF16 LoRA (GPU) | **`0.9156`**<br>**`ab 13.0%`** · `FPR 4.5%` | **`0.8857`** / **`0.7947`** / **`51.5%`** | **`0.8503 / 0.8069`** | **`20/0` · `1.000`** · `12/14` | `8/8` / `31/31` / `29/31` / `14/20`*(play)* | **`87/119`** (`73.1%`) | — |
| 🧠 **8B Phase-1 超级教师**<br>`yanwai-santa-teacher-8b` | `Qwen3-Emb-8B` LoRA<br>**Apache-2.0** (`0` Py/IDS) | `371.29 MiB` BF16 LoRA (GPU) | `0.9118`<br>`ab 13.8%` · `FPR 4.8%` | `0.8743` / `0.7647` / `49.2%` | `0.8497 / 0.7940` | `20/0` · `0.990` · `13/14` | `8/8` / `31/31` / **`31/31`** / `13/20`*(play)* | `84/119` (`70.6%`) | — |
| 📦 **经典 `V=21K` 零改直插端侧**<br>`yanwai-santa-tiny` | `6L H288` MiniRBT<br>**Apache-2.0** | `17.81 MiB` INT8 · `11.05 MiB` I4 | `0.8917 / 0.8916`<br>`ab 20.4%` | `0.8331` / `0.7270` / `34.6%` | `0.7945 / 0.7441` | `17/0` · `0.876` · `9/14` | `7/8` / `31/31` / `27/31` / `25/30` | `51/119` (`42.9%`) | `67/100` (`337t`) |

> *\*`yanwai-santa-lite-v2`: `6/7` 条 `obfuscation_variants` 破例已被 `sarcasm` 头命中（3-head 实际捕获 `40/100`）。完整 13 模型（含 `bge-v2` [`0.9011` PT COLD] / `bge-v3` [`0.9002` INT4 COLD, `39.9%` SCCD BalF1] 等消融）与 11 模型 3,718 轮对抗明细见 [`YANWAI_SANTA_RELEASE_REPORT.md`](https://github.com/zha-chicken/yanwai/blob/main/reports/v14_exp/YANWAI_SANTA_RELEASE_REPORT.md) 与 [`SANTA_FINAL_11MODEL_DUEL_REPORT.md`](https://github.com/zha-chicken/yanwai/blob/main/reports/v14_exp/duel_r5/SANTA_FINAL_11MODEL_DUEL_REPORT.md)。*

---

## ⚔️ 11 模型线性多轮自适应 DeepSeek 对抗总榜（`3,718` 实测轮次）

同一 10 赛道有状态对手（`target=10/赛道`, 上限 `35` 轮/赛道, 独立盲审裁判 `min_conf=0.75`）：

| 排名 | 模型 | 体积 / 量化 | 确认攻破 (↓) | 存活轮次 (↑) | 单轮破率 (↓) | `0/10` 零封 (↑) | `10/10` 破防 (↓) | 良性陷阱 (`/20` ↓) |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| **1** | 🏆 **`yanwai-santa-edge2x-bge` (v1)** | `15.81 MiB` INT4-b64 | **`35/100`** | `347/350` | **`10.1%`** | **`3`** | `1` | `5/20` |
| **2** | 🏆 **`yanwai-santa-edge2x-lert-v2`** | `17.39 MiB` **Pure-INT8** | **`42/100`** | **`350/350`** | **`12.0%`** | `2` | **`0` 🏆** | `5/20` |
| **3** | `yanwai-santa-edge2x-bge-v2` | `17.21 MiB` INT4-b64 | `42/100` | `343/350` | `12.2%` | `0` | `1` | `5/20` |
| **4** | `yanwai-santa-lite` (v1) | `133.99 MiB` SQ-INT8 | `44/100` | `333/350` | `13.2%` | `2` | `2` | **`2/20` 🏆** |
| **5** | 🏆 **`yanwai-santa-lite-v2` (`14B-KD`)** | `133.99 MiB` SQ-INT8 | `46/100`\* | **`349/350`** | `13.2%` | `1` | `1` | `3/20` |
| **6** | `yanwai-santa-edge2x-lert` (v1) | `17.39 MiB` Pure-INT8 | `48/100` | `340/350` | `14.1%` | `1` | `2` | `10/20` |
| **7** | 🥈 **`yanwai-santa-edge2x-lert-v3` (`14B-KD`)** | `17.39 MiB` Pure-INT8 | `49/100` | `335/350` | `14.6%` | `2` | `2` | `7/20` |
| **8–11** | `v13.3` (`52`) · `bge-v3` (`65`) · `santa-tiny` (`67`) · `v13.2` (`67`) | `15.8–17.8 MiB` | `52–67/100` | `327–341` | `15.2–20.5%` | `0–2` | `2–4` | `4–15/20` |

---

## ⚡ Quick Start（零 PyTorch ONNX / PyTorch / 完整性校验）

### 1. 下载后一键校验 SHA-256

```bash
# 下载任意资产及 SHA256SUMS-release.txt 到同一目录后执行：
shasum -a 256 --ignore-missing -c SHA256SUMS-release.txt
```

### 2. 零 PyTorch 极速 ONNX 推理（仅需 `onnxruntime` + `numpy`，内存 `< 125 MB`）

```python
from zhtone.onnx_predictor import YanwaiOnnxPredictor

# 解压 yanwai-santa-edge2x-lert-v2-onnx.tar.gz 后直连：
pred = YanwaiOnnxPredictor(
    onnx_path="yanwai-santa-edge2x-lert-v2/model.int8_sq.onnx",
    vocab_path="yanwai-santa-edge2x-lert-v2/vocab.pruned_10000.txt",
    meta_path="yanwai-santa-edge2x-lert-v2/metadata.json",
)
print(pred.predict(reply="真/是/个/大/傻/福", domain="standalone")["flags"])
print(pred.predict(reply="您可真严谨，佩服佩服。", previous="你指出同事交付有错，他私下不回，群里说", domain="event")["flags"])
```

### 3. PyTorch 完整权重推理（适用于 `-ckpt.tar.gz`）

```python
from zhtone.gemini_model import GeminiPredictor

pred = GeminiPredictor("yanwai-santa-lite-v2", device="auto")
res = pred.predict(
    reply="哇，你平时一定很忙吧，能抽空做成这样已经很勇敢了 🙂",
    previous="熬夜做完了期末展示PPT，大家看看还行不",
    domain="social",
)
print(res["flags"], round(res["implied_hostility_probability"], 3))
```

---

## 📦 Release Assets 清单（共 17 项已校验资产）

| 资产文件名 | 类别与体积 | 核心内容与推荐用途 |
|---|---|---|
| **`yanwai-santa-edge2x-lert-v2-onnx.tar.gz`** | ONNX 端侧 (`24.48 MiB`) | 🏆 浏览器/WASM 纯 INT8 主力（含 `17.39 MiB` Pure-INT8 + `10.38 MiB` INT4 + `V=10K` 词表 + 元数据 + 模型卡） |
| **`yanwai-santa-edge2x-lert-v3-onnx.tar.gz`** | ONNX 端侧 (`24.50 MiB`) | 🥈 `14B-KD` 纯 INT8 均衡伴侣（含 `17.39 MiB` Pure-INT8 + `10.38 MiB` INT4 + `V=10K` 词表） |
| **`yanwai-santa-edge2x-bge-onnx.tar.gz`** | ONNX 端侧 (`30.78 MiB`) | 🏆 全系自适应对抗 #1（含 `15.81 MiB` INT4-b64 + `17.76 MiB` INT4-b32 + `V=10K` 词表 + 重校准元数据） |
| **`yanwai-santa-tiny-onnx.tar.gz`** | ONNX 端侧 (`23.66 MiB`) | 经典 `V=21,139` 零改直插包（含 `17.81 MiB` INT8 + `11.05 MiB` INT4） |
| **`yanwai-santa-mini-onnx.tar.gz`** | ONNX 中杯 (`104.71 MiB`) | 超低误杀 CPU 端侧（含 `44.19 MiB` INT4 + `76.83 MiB` INT8，`R1 fp_traps 3.3%`） |
| **`yanwai-santa-lite-v2-onnx.tar.gz`** | ONNX 服务端 (`119.11 MiB`) | 🏆 全编码器之王 CPU 服务端旗舰（含 `133.99 MiB` SmoothQuant INT8） |
| **`yanwai-santa-lite-v2-ckpt.tar.gz`** | PyTorch 权重 (`438.20 MiB`) | `yanwai-santa-lite-v2` 完整 FP32 `safetensors` + tokenizer + metadata |
| **`yanwai-santa-edge2x-lert-v2-ckpt.tar.gz`** | PyTorch 权重 (`69.51 MiB`) | `yanwai-santa-edge2x-lert-v2` 完整 FP32 `safetensors` + tokenizer + metadata |
| **`yanwai-santa-edge2x-bge-ckpt.tar.gz`** | PyTorch 权重 (`110.39 MiB`) | `yanwai-santa-edge2x-bge` 完整 FP32 `safetensors` + tokenizer + metadata |
| **`yanwai-santa-large-ckpt.tar.gz`** | PyTorch 权重 (`1,257.61 MiB`) | `24L LERT-large` 完整 FP32 权重（`Suite H 21/0 · 1.000 · 14/14`, `72/119` Replay） |
| **`yanwai-santa-teacher-14b-lora.tar.gz`** | LLM 教师 (`497.26 MiB`) | 🧠 `Qwen3-14B` BF16 Bidirectional LoRA + 多头（全系 #1 教师，Apache-2.0） |
| **`yanwai-santa-teacher-8b-lora.tar.gz`** | LLM 教师 (`345.96 MiB`) | `Qwen3-Embedding-8B` Causal LoRA + 多头（Phase-1 教师，Apache-2.0） |
| **`yanwai-santa-toy-v3-edge2x-lert-v2.zip`** | 离线小游戏 (`18.32 MiB`) | 🎮 B 站 Toy v3 Santa 默认离线包（`edge2x-lert-v2` Pure-INT8, `23.56 ms` WASM, 51/51 JS 规整一致） |
| **`yanwai-santa-toy-v3-edge2x-bge.zip`** | 离线小游戏 (`17.23 MiB`) | 🎮 B 站 Toy v3 Santa 极小抗对抗版（`edge2x-bge` INT4 Duel #1, `41.11 ms` WASM） |
| **`yanwai-santa-toy-v3-edge2x-lert-v3.zip`** | 离线小游戏 (`18.33 MiB`) | 🎮 B 站 Toy v3 Santa `14B-KD` 均衡版（`edge2x-lert-v3` Pure-INT8, `25.84 ms` WASM, `Live-30 27/30`） |
| **`RELEASE_MANIFEST.json`** | 清单 (`0.04 MiB`) | 全量文件清单、ONNX 冒烟探针与 WASM 实测指标 JSON |
| **`SHA256SUMS-release.txt`** | 校验文件 (`~1.5 KB`) | 全部 16 项下载资产的扁平 `SHA-256` 校验表 |

---

## 📖 完整技术报告与评测说明书
- [Operation Santa Yanwai 总发布报告 (`YANWAI_SANTA_RELEASE_REPORT.md`)](https://github.com/zha-chicken/yanwai/blob/main/reports/v14_exp/YANWAI_SANTA_RELEASE_REPORT.md)
- [11 模型 3,718 轮自适应对抗总评 (`SANTA_FINAL_11MODEL_DUEL_REPORT.md`)](https://github.com/zha-chicken/yanwai/blob/main/reports/v14_exp/duel_r5/SANTA_FINAL_11MODEL_DUEL_REPORT.md)
- [`<= 18 MiB` 2× 端侧容量墙实证蓝图 (`EDGE_2X_CAPACITY_BLUEPRINT.md`)](https://github.com/zha-chicken/yanwai/blob/main/reports/v14_exp/edge_capacity_study/EDGE_2X_CAPACITY_BLUEPRINT.md)
- [大白话言外评测基准说明书 (`BENCHMARK_GUIDE_ZH.md`)](https://github.com/zha-chicken/yanwai/blob/main/reports/v13_exp/BENCHMARK_GUIDE_ZH.md)
- [11 份全档位 HuggingFace 模型卡预备版 (`hf_cards_staging/`)](https://github.com/zha-chicken/yanwai/tree/main/reports/v14_exp/hf_cards_staging)
