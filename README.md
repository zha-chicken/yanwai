# 言外 (Yanwai) — Chinese Underlying Emotion, Sarcasm, Implied & Surface Hostility

**言外 (Yanwai)** 是一个纯神经网络驱动的中文言外之意、隐蔽敌意与表层攻击联合识别模型（**零正则后处理规则、零测试集泄漏**），面向实时 IM 守护与青少年/儿童社区净化（如小天才儿童手表群聊），联合预测：

1. **7 维真实底层情绪**（`neutral`、`joy`、`sadness`、`anger`、`fear`、`disgust`、`surprise`）：预测说话人的真实底层情绪与态度，而非反讽时的字面情绪。
2. **反讽 / 阴阳怪气（`sarcasm`）**：覆盖单句、当代网络热梗反讽、社交评论、多轮对话、微博反讽与叙事事件场景。
3. **隐蔽敌意（`implied_hostility`）**：严格限定为**隐蔽式攻击/操控**（伪共情转折归咎、阴阳夸赞、被动攻击、煤气灯/DARVO、道德绑架、冷暴力退让、借题发挥、造谣试探、受害者有罪论、校园隐性孤立等）。
4. **表层显性恶意（`surface_hostile`）**：独立识别极短/短句直接脏话辱骂、纯 ASCII/拼音缩写脏话（`cnm`/`nmsl`/`sb`）、无脏话当面人身羞辱、威胁恐吓与直白霸道呵斥，并与 `implied_hostility` 结构正交解耦；在 `v9`（`feature_version=10`）中结合**4 头多视角跨注意力 + 纯回复明骂头 + 双流拼音音节序列编码器（含南方 `f↔h` 模糊音不变性）**，同时实现长社交贴零连坐污染与强谐音对抗鲁棒性。

### 在线纯本地体验 & HuggingFace 官方合集
- 🌐 **HuggingFace Live Demo**：**[https://huggingface.co/spaces/zha-chicken/yanwai](https://huggingface.co/spaces/zha-chicken/yanwai)** — 直接在你的浏览器 WebAssembly 本地运行 **`15.06 MB` `yanwai-v9-tiny` 逐通道 INT8 ONNX** 模型（支持 Context + Event 同句异境、独立文本、对话回复、社交评论、儿童手表群聊流守护，**0 字节聊天内容离开设备**）。
- 🤗 **HuggingFace 官方合集（Collection）**：**[Yanwai v9 全家族合集](https://huggingface.co/collections/zha-chicken/yanwai-v9-chinese-pragmatics-and-hostility-family-6b1cd39be518af92e6453b80)**（`yanwai-v9-lite` 置顶推荐）

### 当前主力家族：`yanwai-v9` 五档全场景系列（`2026-12-12`，`feature_version=10`）
- **综合旗舰主力（默认推荐）** ⭐：**`yanwai-v9-lite`**（12 层 `MacBERT-Base` 加权双教师蒸馏，`118.4M`；零掉点混合 INT8 ONNX `123.6 MB` / `6.1–20.4 ms` 4T CPU，**`SCCD 0.8718`（`ρ=0.8009`）反超上代 24L `v8`**，`ToxiCloakCN` 与 `COLD test` 全场第一，短明骂 `15/15` 全中，62 题高难留出压测 `96.8%` — [checkpoints/yanwai-v9-lite/README.md](checkpoints/yanwai-v9-lite/README.md)）
- **儿童手表纯端侧 / 浏览器 WASM** ⭐：**`yanwai-v9-tiny`**（6 层 `MiniRBT-h256` 双教师蒸馏，仅 **`14.3M`**；**`15.06 MB` 逐通道 INT8 ONNX / `1.13–2.83 ms` CPU 100% 零掉点**，`Suite H 1.000 (0 FP)`、31 题盲测探针 `31/31` 满分、`IM 8/8` — [checkpoints/yanwai-v9-tiny/README.md](checkpoints/yanwai-v9-tiny/README.md)）
- **手机端侧 / 极速 CPU**：**`yanwai-v9-mini`**（4 层 `RBT4` 双教师蒸馏，`56.6M`；零掉点混合 INT8 ONNX `109.5 MB` / `2.75–8.59 ms` 4T CPU，`Suite H 1.000 (0 FP)`、`IM 8/8` — [checkpoints/yanwai-v9-mini/README.md](checkpoints/yanwai-v9-mini/README.md)）
- **24L 大杯云端 GPU**：**`yanwai-v9`**（24 层 `RoBERTa-Large` Born-Again 双教师蒸馏，`346.6M`，全系列最高 `SCCD social 0.8727`、`ToxiCloakCN` 全句谐音 `0.8398` 与 `COLD test 0.7835`，`Suite H` 反讽 `14/14` 零串台 — [checkpoints/yanwai-v9/README.md](checkpoints/yanwai-v9/README.md)）
- **24L 语用 / 最低误报专家**：**`yanwai-v9-macbert-large`**（24 层 `MacBERT-Large`，`346.6M`，`Suite H 22/22 TP (1.000, 0 FP)`、`COLD` 反偏见误报全家族最低 `5.09%`、`replies-v7 94.6%` — [checkpoints/yanwai-v9-macbert-large/README.md](checkpoints/yanwai-v9-macbert-large/README.md)）

---

## 模型来源与架构演进

言外（Yanwai）延续了 [ZHTone](README-zhtone.md) 对中文情绪、反讽与隐含敌意的研究。从 `yanwai-v1` 到 `yanwai-v9`，言外系列采用端到端全神经网络多任务路线：

- **预训练底座（全部 Apache-2.0 HFL 开源底座）**：哈工大讯飞联合实验室（HFL）发布的 [Chinese RoBERTa-WWM-Ext-Large](https://huggingface.co/hfl/chinese-roberta-wwm-ext-large)（`yanwai-v9`）、[Chinese MacBERT Large / Base](https://huggingface.co/hfl/chinese-macbert-base)（`yanwai-v9-macbert-large` / `yanwai-v9-lite`）、[RBT4](https://huggingface.co/hfl/rbt4)（`yanwai-v9-mini`）与 [MiniRBT-h256](https://huggingface.co/hfl/minirbt-h256)（`yanwai-v9-tiny`），词表统一扩展 11 个表情与 `[MODE_EVENT]` 特化 token（`21,139` 词表），并原生支持开源 Unicode CLDR 中文 Emoji 语义线性化（`zhtone/cldr_emoji_zh.json`）。
- **`feature_version=10` 核心架构突破（100% 向后兼容 `v1–v8`）**：
  1. **4 头多视角回复池化 & 4 头回复引导语境跨注意力（`r_attn_proj` + `cross_q/k/v`，`zhtone/gemini_model.py` + `hf/modeling_yanwai.py`）**：将 `v5–v8` 的单头注意力升级为 4 独立语义视角，使礼貌铺垫、让步转折（如 `"我理解你的感受，但是你有没有想过问题在你自己？"`）、反讽词与目标句跨度可被并行聚焦而不坍缩，纯 `matmul + softmax + 位运算掩码` 实现（Apple MPS / ONNX / WASM 全平台原生零算子问题）。
  2. **双流拼音音节序列编码器（Dual-Stream Phonetic Sequence Encoder，`zhtone/phonetic.py`）**：词表级 `(声母, 韵母, 声调)` 嵌入残差 + 并行多尺度 `1..4` 音节 CNN + 自注意力分支（45% 声调丢弃 + 12% 含南方 `f↔h` 的普通话模糊音不变性 + 纯拼音辅助监督），门控残差晚期融合进 `surf_h` / `host_h`，并带纯 ASCII 自动旁路；所有拼音表内置于 `model.safetensors`，**推理零 `pypinyin` 依赖**。
  3. **纯回复明骂头 + 加权双教师与上游情绪主干蒸馏（Weighted Multi-Teacher KD + `att_emo_head` KD）**：`surf_proj` 严格仅读取回复特征隔绝热议长原帖连坐；蒸馏阶段采用 `0.45 RoBERTa-Large + 0.55 MacBERT-Large` 语用加权集成并新增上游情绪主干软标签蒸馏，同时配合 `per_channel=True` 混合精度动态 INT8 量化实现三档 ONNX 100% 零掉点。

训练共使用 7 个公开中文语料（NLPCC 2013–2014、CMMA、CCAC 2024、ToSarcasm、CIRON、Comment1000、ToxiCN）及经严格零泄漏审计（[`scripts/audit_v6_leakage.py`](scripts/audit_v6_leakage.py)）的多语境对照课程（含 `v9` Modules Z1–Z5：伪共情转折归咎 vs 真诚安慰建议、高先验惯用语善意边界、2020–2026 当代网络反讽、纯 ASCII/拼音缩写明骂 vs 良性缩写、微博/校园非脏话隐性网暴 vs 旁观者反霸凌保护）。所有 3 个外部基准（`STAIR-BUPT/SCCD`、`Social-AI-Studio/ToxiCloakCN`、清华人工标注 `COLD test`）均严格零样本评测、永不进入训练集。合规与开源溯源审计见 [`docs/OPENSOURCE-COMPLIANCE.md`](docs/OPENSOURCE-COMPLIANCE.md)。

---

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 下载模型权重（HuggingFace Hub 一行直连 / GitHub Releases）

**方式 A（推荐）：HuggingFace Hub 直接一行加载（零训练仓库依赖、零 `pypinyin` 依赖、兼容 `transformers 4.x / 5.x`）**：

```python
from transformers import AutoModel, AutoTokenizer

repo_id = "zha-chicken/yanwai-v9-lite"  # 也可选 yanwai-v9-tiny / yanwai-v9-mini / yanwai-v9 / yanwai-v9-macbert-large
tok = AutoTokenizer.from_pretrained(repo_id)
model = AutoModel.from_pretrained(repo_id, trust_remote_code=True)
model.eval()

res = model.predict(
    reply="我完全理解你的感受，但是你有没有想过，问题可能出在你自己身上？",
    context="项目出了问题，同事拍着你的肩膀温柔地说",
    domain="event",
    tokenizer=tok,
)
print(res["flags"], round(res["implied_hostility_probability"], 3))
```

- 🤗 **HuggingFace 公开五档 `v9` 家族**：
  - ⭐ [zha-chicken/yanwai-v9-lite](https://huggingface.co/zha-chicken/yanwai-v9-lite)（12L 综合旗舰默认主力，`118.4M` + 内嵌 `123.6 MB` 零掉点 INT8 ONNX）
  - ⭐ [zha-chicken/yanwai-v9-tiny](https://huggingface.co/zha-chicken/yanwai-v9-tiny)（6L 儿童手表/浏览器 WASM 纯端侧，`14.3M` + 内嵌 `15.06 MB` 零掉点 INT8 ONNX）
  - [zha-chicken/yanwai-v9-mini](https://huggingface.co/zha-chicken/yanwai-v9-mini)（4L 手机/极速 CPU，`56.6M` + 内嵌 `109.5 MB` 零掉点 INT8 ONNX）
  - [zha-chicken/yanwai-v9](https://huggingface.co/zha-chicken/yanwai-v9)（24L 云端 GPU 最高上限，`346.6M`）
  - [zha-chicken/yanwai-v9-macbert-large](https://huggingface.co/zha-chicken/yanwai-v9-macbert-large)（24L 语用/最低误报专家，`346.6M`）

**方式 B：从 GitHub Releases 下载完整本地存档包**：

全部存档点（`yanwai-v1` ~ `yanwai-v9` 全家族 + `yanwai-v9-onnx-int8`）均托管在本仓库 GitHub Releases。

在仓库根目录执行（需已登录 `gh`）：

```bash
# 下载 12 层综合旗舰主力 yanwai-v9-lite（默认，425 MB，118.4M 参数）
./scripts/download_checkpoints.sh yanwai-v9-lite

# 下载 6 层儿童手表纯端侧版 yanwai-v9-tiny（51 MB）与 4 层手机端侧版 yanwai-v9-mini（207 MB）
./scripts/download_checkpoints.sh yanwai-v9-tiny
./scripts/download_checkpoints.sh yanwai-v9-mini

# 下载 24 层云端大杯 yanwai-v9 / yanwai-v9-macbert-large（1.24 GB）
./scripts/download_checkpoints.sh yanwai-v9

# 下载三档零掉点动态 INT8 ONNX 包（tiny 15.1 MB / mini 109.5 MB / lite 123.6 MB）
./scripts/download_checkpoints.sh yanwai-v9-onnx-int8

# 一键拉取全部 yanwai-v9 家族
./scripts/download_checkpoints.sh v9
```

### 3. CLI 推理示例

支持 5 种 `--domain`：`standalone`、`social`、`dialogue`、`weibo-irony`、`event`（提供 `--context` + `--event` 时自动选择 `event`，提供 `--previous` 时默认 `social`）；支持 3 档 `--profile`：`conservative`、`balanced`（默认）、`sensitive`。

```bash
# 1) 极短明骂、纯 ASCII 拼音缩写与良性短语精准区分（短明骂 15/15 全中、yyds/卧槽感叹零误报）
python3 checkpoints/yanwai-v9-lite/predict.py 'cnm'
python3 checkpoints/yanwai-v9-lite/predict.py '卧槽这也太厉害了吧'

# 2) 叙事事件模式（event）：伪共情转折归咎 & 同一句话的正反语境消歧
python3 checkpoints/yanwai-v9-lite/predict.py \
  --context '项目出了问题，同事拍着你的肩膀温柔地说' \
  --event '我完全理解你的感受，但是你有没有想过，问题可能出在你自己身上？'

python3 checkpoints/yanwai-v9-lite/predict.py \
  --context '你加班帮同事补完紧急交付，对方第二天专门来找你说' \
  --event '昨天真的谢谢你，要不是你帮忙我肯定赶不上，下次我请你吃饭。'

# 3) 多轮/双人对话模式（dialogue）
python3 checkpoints/yanwai-v9-tiny/predict.py \
  '哟，就你平时跑半圈就喘成那样还是别去了哈。' \
  --previous '大家下午放学去操场踢足球能算我一个吗？' \
  --domain dialogue

# 4) 实时 IM 多尺度流式保护 8 场景定量评测（儿童手表群聊仿真）
python3 scripts/eval_im_stream.py --model checkpoints/yanwai-v9-tiny
```

### 4. Python API（仓库内置 / HuggingFace 原生双模式）

```python
# 方式 A：仓库内置 GeminiPredictor
from zhtone.gemini_model import GeminiPredictor

pred = GeminiPredictor("checkpoints/yanwai-v9-lite")
res = pred.predict(
    context="你第一次独立主持项目复盘，刚讲完，资深同事当着全组说",
    event="你可真是个人才，这种方案也就你想得出来。",
)
print(res["flags"], res["emotions"])

# 方式 B：导出独立 HuggingFace 目录后，一行 AutoModel 加载（零训练仓库依赖、零 pypinyin 依赖）
# python3 scripts/export_hf_bundle.py --src checkpoints/yanwai-v9-lite --out hf_bundles/yanwai-v9-lite
from transformers import AutoModel, AutoTokenizer

tok = AutoTokenizer.from_pretrained("hf_bundles/yanwai-v9-lite")
model = AutoModel.from_pretrained("hf_bundles/yanwai-v9-lite", trust_remote_code=True)
res = model.predict(reply="你可真是个人才。", context="项目复盘刚讲完，资深同事当着全组说", domain="event", tokenizer=tok)
```

---

## `yanwai-v9` 五档全家族评测与零掉点 INT8 ONNX 实测

### 1. 三大外部零样本基准与综合盲测（0% 数据泄漏，报告见 [`reports/v9/`](reports/v9)）

| 模型档位 | 参数量 / 架构 | 短明骂 / 短良性 | 74 题 `replies-v7` | IM 8 场景 | `Suite H` (`22` 对) | `SCCD social` (`38,999`) | `ToxiCloakCN` 未见 (`base` / `homo_kw` / `homo_full` / `emoji_kw`) | 清华 `COLD test` (`5,323` `any / surf`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`yanwai-v9-lite`** ⭐ | `118.4M` (`12L MacBERT` KD) | **`15/15 (100%)`** / `10/10` | `69/74` (`93.2%`) | **`8/8` (0 FP)** | `22/22 TP` (`0.977`) | **`0.8718`** (`F1 0.6662`, `ρ=0.8009`) | **`0.9363` / `0.8829` / `0.8378` / `0.9191`** | `0.7802` / **`0.8139`** (`Anti-Bias FP 6.14%`) |
| **`yanwai-v9-tiny`** ⭐ | **`14.3M`** (`6L MiniRBT` KD) | **`15/15 (100%)`** / `10/10` | `64/74` (`86.5%`) | **`8/8` (0 FP)** | **`22/22` (`1.000`, `0 FP`)** | `0.8172` | `0.8945` / `0.8297` / `0.8201` / `0.8675` | `0.7356` / `0.7660` |
| **`yanwai-v9-mini`** | `56.6M` (`4L RBT4` KD) | `14/15` (`cnm+nmsl`) / `10/10` | `65/74` (`87.8%`) | **`8/8` (0 FP)** | **`22/22` (`1.000`, `0 FP`)** | `0.8495` (`Imp 0.7605`) | `0.9276` / `0.8614` / `0.8378` / `0.8992` | `0.7561` / `0.7800` |
| **`yanwai-v9`** | `346.6M` (`24L RoBERTa` KD) | `14/15` (`cnm`) / `10/10` | `68/74` (`91.9%`) | `7/8` | **`22/22` (`1.000`, `0 FP`, 反讽 `14/14` `0/8`)** | **`0.8727`** (`F1 0.6694`, `Imp 0.7832`) | `0.9291` / `0.8789` / **`0.8398`** / `0.9083` | **`0.7835`** / `0.8080` (`FPR 5.47%`) |
| **`yanwai-v9-macbert-large`** | `346.6M` (`24L MacBERT`) | `14/15` (`cnm`) / `10/10` | **`70/74` (`94.6%`)** | **`8/8` (0 FP)** | **`22/22 TP` (`1.000`, `0 FP`)** | `0.8660` (`Imp 0.7822`) | `0.9272` / `0.8750` / `0.8172` / `0.9102` | `0.7815` / `0.8113` (**`Anti-Bias FP 5.09%`**) |

### 2. 零掉点逐通道 INT8 ONNX 纯 CPU 端侧实测（Intel Xeon 8470Q CPU，零 GPU）

| 模型 | 量化策略 | **INT8 体积** | **1 线程 CPU `p50`** *(6 / 41 / 50 tok)* | **4 线程 CPU `p50`** *(6 / 41 / 50 tok)* | INT8 实测 `Suite H` / 短明骂 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`yanwai-v9-tiny`** ⭐ (`14.3M`) | `per_channel=True` 全量 `QUInt8` (WASM 原生) | **`15.06 MB`** (`3.65×`) | **`1.13 / 4.58 / 5.40 ms`** | **`1.17 / 2.83 / 4.35 ms`** | **`22/22 Wins (0 FP)`** / **`15/15`** |
| **`yanwai-v9-mini`** (`56.6M`) | `per_channel=True` + 分类头 & FFN-out/L3 FP32 | `109.45 MB` | `7.11 / 21.38 / 24.49 ms` | **`2.75 / 8.59 / 9.84 ms`** | **`21/22 TP, 22/22 Wins`** / `14/15` |
| **`yanwai-v9-lite`** ⭐ (`118.4M`) | `per_channel=True` + 分类头 FP32 | **`123.59 MB`** (`3.71×`) | `10.63 / 49.37 / 60.46 ms` | **`6.07 / 20.41 / 23.52 ms`** | **`22/22 TP, 22/22 Wins`** / **`15/15`** |

### 3. 专用小模型（`yanwai-v9`）vs. 通用大模型（`deepseek-flash`）四维同口径对照（`seed=2026`，数据见 [`reports/v9/llm_vs_yanwai_v9.json`](reports/v9/llm_vs_yanwai_v9.json)）

在完全相同的零泄漏盲测切片（`ToxiCloakCN N=200×4`、`SCCD N=300`、`Suite H 22 对`、`IM 8 场景`）上，对比 **`deepseek-flash`（DeepSeek-V4.1-Flash，已计入实测 `67%` 自动 Prefix Cache 命中折扣）**：

| 方案 | `ToxiCloakCN` 原文 / `homo_kw` / `emoji_kw` AUC *(FPR)* | `Suite H` 对照 AUC *(良性误报)* | `SCCD` 全网暴 AUC *(FPR)* | 单条延迟 `p50` | **每 100 万条成本（谷/峰）** | 隐私合规 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`yanwai-v9-tiny` 端侧 (INT8)** | `0.8887` / `0.8162` / `0.8637` (**`9.0%`**) | **`1.000` (`0/22`)** | `0.7871` (`5.3%`) | **`2.83 ms`** | **`$0` 端侧 / `$0.06` 云CPU** | **100% 本地离线** |
| **`yanwai-v9-lite` 旗舰 (INT8)** | **`0.9533` / `0.8854` / `0.9370`** (**`8.0%`**) | `0.977` (`2/22`) | `0.8442` (**`3.3%`**) | **`20.4 ms`** | **`$0.10` GPU / `$0.44` CPU** | 私有云自主可控 |
| **`yanwai-v9-macbert-L` (24L)** | `0.9294` / `0.8702` / `0.9117` (**`7.0%`**) | **`1.000` (`0/22`)** | `0.8321` (`4.7%`) | `~2.1 ms` 批 | **`$0.24` GPU** | 私有云自主可控 |
| **`deepseek-flash` (`none`)** | `0.8847` / `0.8529` / `0.8730` (`29.0%`) | `0.894` (`10/22`!) | `0.8935` (`25.3%`) | `1,598 ms` | **`$51.49 / $102.98`** *(¥371/¥741)* | 需上传第三方云端 |
| **`deepseek-flash` (`minimal`)** | `0.8612` / `0.8287` / `0.8702` (`33.0%`) | `0.868` (`10/22`!) | **`0.9093`** (`21.3%`) | `1,591 ms` | **`$254.74 / $509.48`** *(¥1834/¥3668)* | 需上传第三方云端 |

---

## 版本演进与存档点

| 存档点 | 架构与规模 | 核心升级与亮点 | Weights SHA-256 | 说明文档 |
| :--- | :---: | :--- | :--- | :--- |
| **`yanwai-v9-lite`** ⭐ | `fv=10` · `118.4M` (`MacBERT-B` KD) | **12 层综合旗舰主力**：4 头跨注意力 + 加权双教师蒸馏；`SCCD 0.8718`（`ρ=0.8009`）、`ToxiCloakCN` 五项新高、`COLD surf 0.8139`、短明骂 `15/15`、62 题压测 `96.8%`、`123.6 MB` 零掉点 INT8 | `2a8f9b13c4b7da95cef27bfd8bfffcba3363e374d474492090771dadf1e42e41` | [README](checkpoints/yanwai-v9-lite/README.md) |
| **`yanwai-v9-tiny`** ⭐ | `fv=10` · **`14.3M`** (`MiniRBT` KD) | **6 层手表/浏览器纯端侧**：**`15.06 MB` 逐通道 INT8 100% 零掉点**（`1.13–2.83 ms`），`Suite H 1.000 (0 FP)`、31 题盲测探针 `31/31` 满分、`IM 8/8` | `1168585aa72dae685f0a9d883e2d8dcee1c738296ddb488da23efee63719acb1` | [README](checkpoints/yanwai-v9-tiny/README.md) |
| **`yanwai-v9-mini`** | `fv=10` · `56.6M` (`RBT4` KD) | **4 层手机/极速 CPU**：`SCCD 0.8495`、`ToxiCloakCN homo_kw 0.8614`、`Suite H 1.000 (0 FP)`、`IM 8/8`、62 题压测 `93.5%`、零掉点 INT8 `8.6 ms` | `f5b4888985186196b3a6f6f5b1b4ad0341a421dc30c792a6522e09901ce447ae` | [README](checkpoints/yanwai-v9-mini/README.md) |
| **`yanwai-v9`** | `fv=10` · `346.6M` (`RoBERTa-L` KD) | **24 层云端大杯天花板**：全系列最高 `SCCD social 0.8727`、`ToxiCloakCN homo_full 0.8398`、`COLD 0.7835`，`Suite H 1.000 (0 FP)` 反讽 `14/14` 零串台 | `42be9f9f2392cf9d8017970e43196da723b4621171d553725ff8b68c077a617c` | [README](checkpoints/yanwai-v9/README.md) |
| **`yanwai-v9-macbert-large`** | `fv=10` · `346.6M` (`MacBERT-L`) | **24 层语用/最低误报专家**：`Suite H 22/22 TP (1.000, 0 FP)`、最低 `COLD` 反偏见误报 `5.09%`、`replies-v7 94.6%`、`SCCD +1.45pt (0.8660)`、`IM 8/8` | `eef0ea275f27c0f445571c769769f5e08163b7e528761eb6714b180931855c4d` | [README](checkpoints/yanwai-v9-macbert-large/README.md) |
| **`yanwai-v8` 家族** | `fv=9` · `14M–345M` (5 档) | 上代五档主力：首创双流拼音音节编码器 + 双教师蒸馏 + `14.69 MB` 浏览器 WASM 演示站 | 见 [v8 Release](https://github.com/zha-chicken/yanwai/releases/tag/yanwai-v8) | [v8-lite](checkpoints/yanwai-v8-lite/README.md) · [v8-tiny](checkpoints/yanwai-v8-tiny/README.md) · [v8](checkpoints/yanwai-v8/README.md) |
| **`yanwai-v7` 家族** | `fv=8` · `116M–344M` (3 档) | Reply-Pure 明骂头 + 原生拼音残差 + EMA `0.998` | 见 [v7 Release](https://github.com/zha-chicken/yanwai/releases/tag/yanwai-v7) | [v7](checkpoints/yanwai-v7/README.md) · [v7-lite](checkpoints/yanwai-v7-lite/README.md) |
| **`yanwai-v6` / `v5` / `v1–v4`** | `fv=2..5` · `109M–118M` | 历史里程碑：长语境去连坐、CLDR Emoji、正交 `surface_hostile`、叙事 `event` 模式 | 见各自文档 | [v6](checkpoints/yanwai-v6/README.md) · [v5](checkpoints/yanwai-v5/README.md) · [v4](checkpoints/yanwai-v4/README.md) |

---

## 项目结构与复现

- [zhtone/gemini_model.py](zhtone/gemini_model.py)：`GeminiToneNet`（`feature_version=1..10`）、4 头多视角回复池化 & 跨注意力、`PhoneticSequenceEncoder` 双流拼音编码器（含 `f↔h`）、Reply-Pure 明骂头、MPS `L<=8` 安全修复、ONNX 位运算安全选择与 `GeminiPredictor`
- [zhtone/gemini_train.py](zhtone/gemini_train.py)：多任务训练、加权双教师软标签蒸馏 + 上游 `att_emo_head` KD、动态 LLRD、EMA、Event Noisy-OR 与 Platt 校准
- [zhtone/yanwai_v9_synth.py](zhtone/yanwai_v9_synth.py) / [zhtone/yanwai_v8_synth.py](zhtone/yanwai_v8_synth.py) / [zhtone/yanwai_v7_synth.py](zhtone/yanwai_v7_synth.py) / [zhtone/yanwai_v6_synth.py](zhtone/yanwai_v6_synth.py) / [zhtone/yanwai_v5_synth.py](zhtone/yanwai_v5_synth.py) / [zhtone/event_synth.py](zhtone/event_synth.py)：零泄漏多语境对比课程模块
- [zhtone/stream_engine.py](zhtone/stream_engine.py) & [scripts/eval_im_stream.py](scripts/eval_im_stream.py)：实时 IM 四层多尺度流式保护引擎与 8 场景定量评测（[架构文档](docs/IM-STREAM-ARCHITECTURE.md)）
- [scripts/eval_external_benchmarks.py](scripts/eval_external_benchmarks.py) & [scripts/eval_cold_benchmark.py](scripts/eval_cold_benchmark.py)：三大外部零样本基准（`SCCD`、`ToxiCloakCN`、清华 `COLD test`）评测脚本
- [hf/configuration_yanwai.py](hf/configuration_yanwai.py) / [hf/modeling_yanwai.py](hf/modeling_yanwai.py) / [hf/static_space/](hf/static_space/) / [scripts/export_hf_bundle.py](scripts/export_hf_bundle.py) / [scripts/generate_hf_cards.py](scripts/generate_hf_cards.py) / [scripts/push_to_hf.py](scripts/push_to_hf.py)：原生 HuggingFace `AutoModel` 导出、双语模型卡生成与纯浏览器 WASM 静态演示站
- [scripts/export_onnx_int8.py](scripts/export_onnx_int8.py)：FP32 & 逐通道混合精度动态 INT8 ONNX 导出与 1T/4T CPU 延迟测速脚本

### 一键复现 `yanwai-v9` 全家族（含零泄漏审计与双教师蒸馏）

```bash
# 0. 零泄漏审计（全部自然测试集 / SCCD / ToxiCloakCN / COLD test / 全部盲测集均为 0 重叠）
python3 scripts/audit_v6_leakage.py --synth-v9

# 1. 一键运行双 24L 教师 + 4 档加权蒸馏 + 3 档动态 INT8 ONNX 导出
bash scripts/run_v9_autodl.sh

# 2. 导出零掉点逐通道 INT8 ONNX（tiny 全量 / lite 保留分类头 FP32）
python3 scripts/export_onnx_int8.py --model checkpoints/yanwai-v9-tiny --out onnx_v9/yanwai-v9-tiny --per-channel
python3 scripts/export_onnx_int8.py --model checkpoints/yanwai-v9-lite --out onnx_v9/yanwai-v9-lite --per-channel --fp32-heads
```

完整迭代历程、消融复盘、大模型准确率/成本对照实验与儿童手表合作路线图见 [ROADMAP.md](ROADMAP.md)，历史基准实现保留在 [README-zhtone.md](README-zhtone.md)。
