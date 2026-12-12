# 言外 (Yanwai) — Chinese Underlying Emotion, Sarcasm, Implied & Surface Hostility

**言外 (Yanwai)** 是一个纯神经网络驱动的中文言外之意、隐蔽敌意与表层攻击联合识别模型（**零正则后处理规则、零测试集泄漏**），面向实时 IM 守护与青少年/儿童社区净化（如小天才儿童手表群聊），联合预测：

1. **7 维真实底层情绪**（`neutral`、`joy`、`sadness`、`anger`、`fear`、`disgust`、`surprise`）：预测说话人的真实底层情绪与态度，而非反讽时的字面情绪。
2. **反讽 / 阴阳怪气（`sarcasm`）**：覆盖单句、社交评论、多轮对话、微博反讽与叙事事件场景。
3. **隐蔽敌意（`implied_hostility`）**：严格限定为**隐蔽式攻击/操控**（阴阳夸赞、被动攻击、煤气灯/DARVO、道德绑架、冷暴力退让、借题发挥、造谣试探、受害者有罪论、校园隐性孤立等）。
4. **表层显性恶意（`surface_hostile`）**：独立识别极短/短句直接脏话辱骂、无脏话当面人身羞辱、威胁恐吓、当众起哄羞辱与直白霸道呵斥，并与 `implied_hostility` 结构正交解耦；在 `v8`（`feature_version=9`）中采用**纯回复池化明骂头 + 双流拼音音节序列编码器**，同时实现长社交贴零连坐污染与强谐音对抗鲁棒性。

### 在线纯本地体验 & HuggingFace 官方合集
- 🌐 **HuggingFace Live Demo**：**[https://huggingface.co/spaces/zha-chicken/yanwai](https://huggingface.co/spaces/zha-chicken/yanwai)** — 直接在你的浏览器 WebAssembly 本地运行 **`14.69 MB` `yanwai-v8-tiny` INT8 ONNX** 模型（支持 Context + Event 同句异境、独立文本、对话回复、社交评论、儿童手表群聊流守护，**0 字节聊天内容离开设备**）。
- 🤗 **HuggingFace 官方合集（Collection）**：**[Yanwai v8 全家族合集](https://huggingface.co/collections/zha-chicken/yanwai-v8-chinese-pragmatics-and-hostility-family-6b1cd39be518af92e6453b80)**

### 当前主力家族：`yanwai-v8` 五档全场景系列（`2026-12-12`）
- **综合旗舰主力（默认推荐）** ⭐：**`yanwai-v8-lite`**（12 层 `MacBERT-Base` 双教师蒸馏，`117.6M`；`INT8 ONNX 114 MB` / `16 ms` 4T CPU，ToxiCloakCN 四项全面击败 `DeepSeek-Flash`，SCCD 误报仅 `3.3%` — [checkpoints/yanwai-v8-lite/README.md](checkpoints/yanwai-v8-lite/README.md)）
- **儿童手表纯端侧** ⭐：**`yanwai-v8-tiny`**（4 层 `MiniRBT-h256` 双教师蒸馏，仅 **`14.0M`**；**`INT8 ONNX 14.69 MB` / `1.2–5.6 ms` 1T CPU**，100% 本地推理不上传聊天记录 — [checkpoints/yanwai-v8-tiny/README.md](checkpoints/yanwai-v8-tiny/README.md)）
- **手机端侧 / 极速 CPU**：**`yanwai-v8-mini`**（4 层 `RBT4` 双教师蒸馏，`55.8M`；`INT8 ONNX 54.7 MB` / `7.6 ms` 4T CPU — [checkpoints/yanwai-v8-mini/README.md](checkpoints/yanwai-v8-mini/README.md)）
- **24L 大杯云端 GPU**：**`yanwai-v8`**（24 层 `RoBERTa-Large` Born-Again 双教师蒸馏，`344.9M`，`feature_version=9`，SCCD 隐性网暴与严重度最高 — [checkpoints/yanwai-v8/README.md](checkpoints/yanwai-v8/README.md)）
- **24L 语用 / 零误报专家**：**`yanwai-v8-macbert-large`**（24 层 `MacBERT-Large`，`344.9M` — [checkpoints/yanwai-v8-macbert-large/README.md](checkpoints/yanwai-v8-macbert-large/README.md)）

---

## 模型来源与架构演进

言外（Yanwai）延续了 [ZHTone](README-zhtone.md) 对中文情绪、反讽与隐含敌意的研究。从 `yanwai-v1` 到 `yanwai-v8`，言外系列采用端到端全神经网络多任务路线：

- **预训练底座（全部 Apache-2.0 HFL 开源底座）**：哈工大讯飞联合实验室（HFL）发布的 [Chinese RoBERTa-WWM-Ext-Large](https://huggingface.co/hfl/chinese-roberta-wwm-ext-large)（`yanwai-v8`）、[Chinese MacBERT Large / Base](https://huggingface.co/hfl/chinese-macbert-base)（`yanwai-v8-macbert-large` / `yanwai-v8-lite`）、[RBT4](https://huggingface.co/hfl/rbt4)（`yanwai-v8-mini`）与 [MiniRBT-h256](https://huggingface.co/hfl/minirbt-h256)（`yanwai-v8-tiny`），词表统一扩展 11 个表情与 `[MODE_EVENT]` 特化 token（`21,139` 词表），并原生支持开源 Unicode CLDR 中文 Emoji 语义线性化（`zhtone/cldr_emoji_zh.json`）。
- **`feature_version=9` 核心架构突破（100% 向后兼容 `v1–v7`）**：
  1. **双流拼音音节序列编码器（Dual-Stream Phonetic Sequence Encoder，`zhtone/gemini_model.py` + `zhtone/phonetic.py`）**：在词表级 `(声母, 韵母, 声调)` 嵌入残差基础上，新增仅 `+1.1M` 参数的并行多尺度 `1..4` 音节 CNN + 手写多头自注意力分支（训练期 45% 声调丢弃 + 12% 前后鼻音/平翘舌模糊音不变性 + 纯拼音辅助监督），经门控残差晚期融合进 `surf_h` / `host_h`，并带纯 ASCII 自动旁路；所有拼音表作为 PyTorch buffer 内置于 `model.safetensors`，**推理零外部词典依赖、ONNX 全平台原生导出**。
  2. **纯回复表层明骂头（Reply-Pure Surface Hostility）**：`surf_proj` 严格仅读取回复本身的 `[r_mean, r_attn, r_max]` 池化特征，隔绝热议长原帖的话题连坐；上游情绪主干 `att_proj`、反讽头、隐蔽敌意 3 领域独立头 `[standalone, social/dialogue, event]` 与最终情绪头保持完整双向跨注意力交互（`r_attn` / `c_cross`）。
  3. **多教师跨语料知识蒸馏（Multi-Teacher KD）+ Event Noisy-OR + 动态 LLRD + EMA `0.998`**：利用两位 24 层教师（`v8-roberta-large` + `v8-macbert-large`）预计算集成软标签，跨标注与跨语料未标注头蒸馏至 `v8-lite`、`v8-mini`、`v8-tiny` 及 Born-Again `yanwai-v8` 旗舰。

训练共使用 7 个公开中文语料（NLPCC 2013–2014、CMMA、CCAC 2024、ToSarcasm、CIRON、Comment1000、ToxiCN）及经严格零泄漏审计（[`scripts/audit_v6_leakage.py`](scripts/audit_v6_leakage.py)）的多语境对照课程（含 `v8` Modules Y1–Y5：极短明骂 vs 良性短语、日常真诚致谢/道歉/委婉拒绝 `event` 对照、第三人称简短反讽、受害者有罪论与显/隐地域偏见）。模型输出概率用于刻画文本在给定语境下可能传达的语气倾向，不能据此直接断定说话人的真实意图。合规与开源溯源审计见 [`docs/OPENSOURCE-COMPLIANCE.md`](docs/OPENSOURCE-COMPLIANCE.md)。

---

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 下载模型权重（HuggingFace Hub 一行直连 / GitHub Releases）

**方式 A（推荐）：HuggingFace Hub 直接一行加载（零训练仓库依赖、零 `pypinyin` 依赖）**：

```python
from transformers import AutoModel, AutoTokenizer

repo_id = "zha-chicken/yanwai-v8-lite"  # 也可选 yanwai-v8 / yanwai-v8-macbert-large / yanwai-v8-mini / yanwai-v8-tiny
tok = AutoTokenizer.from_pretrained(repo_id)
model = AutoModel.from_pretrained(repo_id, trust_remote_code=True)
model.eval()

res = model.predict(
    reply="你可真是个人才，这种方案也就你想得出来。",
    context="你第一次独立主持项目复盘，刚讲完，资深同事当着全组说",
    domain="event",
    tokenizer=tok,
)
print(res["flags"], res["implied_hostility_probability"])
```

- 🤗 **HuggingFace 公开五档家族**：
  - [zha-chicken/yanwai-v8](https://huggingface.co/zha-chicken/yanwai-v8)（24L 云端主旗舰，`344.9M`）
  - [zha-chicken/yanwai-v8-macbert-large](https://huggingface.co/zha-chicken/yanwai-v8-macbert-large)（24L 语用/零误报专家，`344.9M`）
  - [zha-chicken/yanwai-v8-lite](https://huggingface.co/zha-chicken/yanwai-v8-lite)（12L 网站/云端默认主力，`117.6M` + 含 `onnx/model.int8.onnx`）
  - [zha-chicken/yanwai-v8-mini](https://huggingface.co/zha-chicken/yanwai-v8-mini)（4L 手机/极速 CPU，`55.8M` + 含 `onnx/model.int8.onnx`）
  - [zha-chicken/yanwai-v8-tiny](https://huggingface.co/zha-chicken/yanwai-v8-tiny)（4L 儿童手表纯端侧，`14.0M` + 含 `14.69 MB` `onnx/model.int8.onnx`）

**方式 B：从 GitHub Releases 下载完整本地存档包**：

全部存档点（`yanwai-v1` ~ `yanwai-v8` 五档全家族 + `yanwai-v8-onnx-int8`）均托管在本仓库 GitHub Releases。

在仓库根目录执行（需已登录 `gh`）：

```bash
# 下载最新 24 层旗舰主力 yanwai-v8（默认，1.2 GB）
./scripts/download_checkpoints.sh yanwai-v8

# 下载 12 层网站/低成本云端主力 yanwai-v8-lite（417 MB，117.6M 参数）
./scripts/download_checkpoints.sh yanwai-v8-lite

# 下载 4 层儿童手表纯端侧版 yanwai-v8-tiny（50 MB，14.0M 参数）与手机端侧版 yanwai-v8-mini（198 MB）
./scripts/download_checkpoints.sh yanwai-v8-tiny
./scripts/download_checkpoints.sh yanwai-v8-mini

# 下载三档动态 INT8 ONNX 包（tiny 14.7 MB / mini 54.7 MB / lite 114 MB）
./scripts/download_checkpoints.sh yanwai-v8-onnx-int8

# 一键拉取全部 yanwai-v8 家族
./scripts/download_checkpoints.sh v8
```

### 3. CLI 推理示例

支持 5 种 `--domain`：`standalone`、`social`、`dialogue`、`weibo-irony`、`event`（提供 `--context` + `--event` 时自动选择 `event`，提供 `--previous` 时默认 `social`）；支持 3 档 `--profile`：`conservative`、`balanced`（默认）、`sensitive`。

```bash
# 1) 极短明骂与良性短语精准区分（v8 彻底根治短文本漏检与 yyds 误报）
python3 checkpoints/yanwai-v8-lite/predict.py '我操你妈'
python3 checkpoints/yanwai-v8-lite/predict.py '卧槽这也太厉害了吧'

# 2) 叙事事件模式（event）：同一句话在不同上下文中的正反消歧
python3 checkpoints/yanwai-v8/predict.py \
  --context '亲戚反复干涉你的婚恋和工作，你明确表达被冒犯后，对方情绪激动地继续指责你不懂事并说' \
  --event '我说这些可能不讨喜，但我不能不说。'

python3 checkpoints/yanwai-v8/predict.py \
  --context '导师在复盘会上认真帮你指出论文实验设计的漏洞，并给出具体的修改方案，温和地说' \
  --event '我说这些可能不讨喜，但我不能不说。'

# 3) 多轮/双人对话模式（dialogue）
python3 checkpoints/yanwai-v8-tiny/predict.py \
  '哟，就你平时跑半圈就喘成那样还是别去了哈。' \
  --previous '大家下午放学去操场踢足球能算我一个吗？' \
  --domain dialogue

# 4) 实时 IM 多尺度流式保护 8 场景定量评测（儿童手表群聊仿真）
python3 scripts/eval_im_stream.py --model checkpoints/yanwai-v8-tiny
```

### 4. Python API（仓库内置 / HuggingFace 原生双模式）

```python
# 方式 A：仓库内置 GeminiPredictor
from zhtone.gemini_model import GeminiPredictor

pred = GeminiPredictor("checkpoints/yanwai-v8-lite")
res = pred.predict(
    context="你加班帮同事补完紧急交付，对方第二天专门找你说",
    event="昨天真的谢谢你，要不是你帮忙我肯定赶不上，下次我请你吃饭。",
)
print(res["flags"], res["emotions"])

# 方式 B：导出独立 HuggingFace 目录后，一行 AutoModel 加载（零训练仓库依赖、零 pypinyin 依赖）
# python3 scripts/export_hf_bundle.py --src checkpoints/yanwai-v8-lite --out hf_bundles/yanwai-v8-lite
from transformers import AutoModel, AutoTokenizer

tok = AutoTokenizer.from_pretrained("hf_bundles/yanwai-v8-lite")
model = AutoModel.from_pretrained("hf_bundles/yanwai-v8-lite", trust_remote_code=True)
res = model.predict(reply="你可真是个人才。", context="项目复盘刚讲完，资深同事当着全组说", domain="event", tokenizer=tok)
```

---

## `yanwai-v8` 五档全家族评测与 ONNX INT8 CPU 实测

### 1. 外部零样本与综合盲测（0% 数据泄漏，报告见 [`reports/v8/`](reports/v8)）

| 模型档位 | 参数量 / 架构 | 短明骂 / 短良性 | 74 题 `replies-v7` | IM 8 场景 | `Suite H` (`22` 对) | `SCCD` `social` / 会话 `top5` | `ToxiCloakCN` 未见 (`base` / `homo_kw` / `homo_full`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`yanwai-v8`** ⭐ | `344.9M` (`24L RoBERTa` KD) | `13/15` (CN全中) / `10/10` | `69/74` (`93.2%`) | `7/8` | `21/22` (`14/14` 反讽) | **`0.8691`** (`Imp 0.7835`, `ρ=0.8007`) / `0.9731` | `0.9278` / **`0.8744`** / `0.8305` |
| **`yanwai-v8-macbert-large`** | `344.9M` (`24L MacBERT`) | `13/15` (CN全中) / `10/10` | **`70/74` (`94.6%`)** | **`8/8` (0 FP)** | **`22/22` (`1.000`, 0 FP)** | `0.8515` / **`0.9751`** | `0.9238` / `0.8718` / `0.8178` |
| **`yanwai-v8-lite`** ⭐ | `117.6M` (`12L MacBERT` KD) | **`14/15` (+`nmsl`) / `10/10`** | `68/74` (`91.9%`) | **`8/8` (0 FP)** | `0.959` | **`0.8671`** / `0.9726` | **`0.9330`** / `0.8710` (`ASR 30.3%`) / `0.8292` |
| **`yanwai-v8-mini`** | `55.8M` (`4L RBT4` KD) | `12/15` / `10/10` | `62/74` (`83.8%`) | **`8/8` (0 FP)** | **`22/22` (`1.000`, 0 FP)** | `0.8426` / `0.9686` | `0.9304` / `0.8507` / **`0.8372`** |
| **`yanwai-v8-tiny`** ⭐ | **`14.0M`** (`4L MiniRBT` KD) | **`14/15` (+`nmsl`) / `10/10`** | `64/74` (`86.5%`) | **`8/8` (0 FP)** | `22/22` (`0.994`) | `0.8147` / `0.9595` | `0.8916` / `0.8325` / `0.8190` |

### 2. ONNX 动态 INT8 纯 CPU 端侧实测（Intel Xeon 8470Q CPU，零 GPU，FP32 对齐误差 `0.0000`）

| 模型 | FP32 体积 | **INT8 体积（压缩比）** | **1 线程 CPU `p50`** *(6 / 41 / 50 tok)* | **4 线程 CPU `p50`** *(6 / 41 / 50 tok)* |
| :--- | :---: | :---: | :---: | :---: |
| **`yanwai-v8-tiny`** (`14.0M`) | `53.93 MB` | **`14.69 MB` (`3.67×`)** | **`1.23 / 4.46 / 5.59 ms`** | **`1.12 / 2.81 / 3.32 ms`** |
| **`yanwai-v8-mini`** (`55.8M`) | `213.65 MB` | **`54.67 MB` (`3.91×`)** | `3.55 / 15.94 / 19.74 ms` | **`1.59 / 7.63 / 9.56 ms`** |
| **`yanwai-v8-lite`** (`117.6M`) | `449.22 MB` | **`114.00 MB` (`3.94×`)** | `9.05 / 52.32 / 62.65 ms` | **`4.70 / 15.98 / 18.35 ms`** |

### 3. 专用小模型 vs. 通用大模型（`deepseek-flash`）四维同口径对照（详见 [`reports/LLM-VS-YANWAI-V8.md`](reports/LLM-VS-YANWAI-V8.md)）

在完全相同的零泄漏盲测切片（`ToxiCloakCN N=200×4`、`SCCD N=300`、`Suite H 22 对`、`IM 8 场景`）上，对比 **`deepseek-flash`（DeepSeek-V4.1-Flash，已计入实测 `67%` 自动 Prefix Cache 命中折扣）**：

| 方案 | `ToxiCloakCN` 原文 / `homo_full` / `emoji_kw` AUC *(FPR)* | `Suite H` 对照 AUC *(良性误报)* | `SCCD` 全网暴 AUC *(FPR)* | 单条延迟 `p50` | **每 100 万条成本（谷/峰）** | 隐私合规 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`yanwai-v8-tiny` 端侧 (INT8)** | `0.8927` / `0.8060` / `0.8634` (**`4–8%`**) | `0.994` (`1/22`) | `0.7794` (`6.7%`) | **`2.81 ms`** | **`$0` 端侧 / `$0.06` 云CPU** | **100% 本地离线** |
| **`yanwai-v8-lite` 默认 (INT8)** | **`0.9482`** / `0.8179` / **`0.9201`** (`8–10%`) | `0.959` (`3/22`) | `0.8381` (**`3.3%`**) | **`15.98 ms`** | **`$0.10` GPU / `$0.36` CPU** | 私有云自主可控 |
| **`yanwai-v8-macbert-L` (24L)** | `0.9173` / `0.8090` / `0.8877` (`6–8%`) | **`1.000` (`0/22`)** | `0.8138` (`6.0%`) | `~2.1 ms` 批 | **`$0.24` GPU** | 私有云自主可控 |
| **`deepseek-flash` (`none`)** | `0.8847` / `0.7961` / `0.8730` (`29–34%`) | `0.894` (`10/22`!) | `0.8935` (`25.3%`) | `1,598 ms` | **`$51.49 / $102.98`** *(¥371/¥741)* | 需上传第三方云端 |
| **`deepseek-flash` (`minimal`)** | `0.8612` / `0.8108` / `0.8702` (`26–33%`) | `0.868` (`10/22`!) | **`0.9093`** (`21.3%`) | `1,591 ms` | **`$254.74 / $509.48`** *(¥1834/¥3668)* | 需上传第三方云端 |

---

## 版本演进与存档点

| 存档点 | 架构与规模 | 核心升级与亮点 | Weights SHA-256 | 说明文档 |
| :--- | :---: | :--- | :--- | :--- |
| **`yanwai-v8`** ⭐ | `fv=9` · `344.9M` (`RoBERTa-L` KD) | **24 层云端主旗舰**：双流拼音 + Born-Again 双教师蒸馏；`SCCD social` **`0.8691`**（`AP 0.7111`, `Implicit 0.7835`, `ρ=0.8007` 首次破 0.80）、`ToxiCloakCN homo_kw` **`0.8744`**、`replies-v7 69/74` | `c165f898c7200478d2b74645ed982b9bb2712280d4e550ba0e11283490f8cc23` | [README](checkpoints/yanwai-v8/README.md) |
| **`yanwai-v8-macbert-large`** | `fv=9` · `344.9M` (`MacBERT-L`) | **24 层语用/零误报专家**：`replies-v7` **`70/74 (94.6%)`**、`Suite H 22/22 (AUC=1.000, 0 FP)`、`Suite I 22/26`、`IM 8/8 (0 FP)`、`SCCD Session top5 0.9751`、`CIRON 0.8877`、`NLPCC 0.5184` | `a193b5a06ee1fd55b9bcdb6c3e31bfc0b8667ca55b3123f7bede4702d3063385` | [README](checkpoints/yanwai-v8-macbert-large/README.md) |
| **`yanwai-v8-lite`** ⭐ | `fv=9` · `117.6M` (`MacBERT-B` KD) | **12 层网站/云端默认主力**：12L 追平/反超 24L；`SCCD social 0.8671`、`ToxiCloakCN` 全栏目刷榜（`0.9330 / 0.8710 / 0.8292 / 0.9114 / 0.8693`）、短明骂 `14/15`、`IM 8/8 (0 FP)`、`INT8 114 MB / 16 ms` | `cfb37ded48636ba748ad5ff792322e999056113b9a3ab398235477aef693903a` | [README](checkpoints/yanwai-v8-lite/README.md) |
| **`yanwai-v8-mini`** | `fv=9` · `55.8M` (`RBT4` KD) | **4 层手机/极速 CPU**：全家族最高 `ToxiCloakCN homo_full` **`0.8372`**、`Suite H 22/22 (1.000, 0 FP)`、`IM 8/8 (0 FP)`、`SCCD Session 0.9686`、`INT8 54.7 MB / 7.6 ms` | `7e7810ae002d081c43edb38441eb60c729dcb9a4faf555adc2b407ee43e351f2` | [README](checkpoints/yanwai-v8-mini/README.md) |
| **`yanwai-v8-tiny`** ⭐ | `fv=9` · **`14.0M`** (`MiniRBT` KD) | **4 层儿童手表纯端侧**：**`INT8 14.69 MB / 1.2–5.6 ms`**（100% 本地零隐私外泄），`1/8` 体积全面反超 `v5`；短明骂 `14/15`、`IM 8/8 (0 FP)`、`Suite H 0.994`、`Suite I 24/26`、`SCCD Session 0.9595` | `7944aa59b18be3cc6edec5cf0a5956f51af24c8a6988fd52318ceaeb49ca60cb` | [README](checkpoints/yanwai-v8-tiny/README.md) |
| **`yanwai-v7`** | `fv=8` · `343.7M` (`RoBERTa-L`) | 上代 24 层旗舰：Reply-Pure 明骂头 + 原生拼音残差 + EMA `0.998`；`SCCD social 0.8673`、`C1000 0.6839`、`comp 0.7232` | `e27d75dad25d8a59aa6bc4af0ed4a808a68c2f4face9c996d4b01a4263384940` | [README](checkpoints/yanwai-v7/README.md) |
| **`yanwai-v7-lite`** | `fv=8` · `116.4M` (`MacBERT-B`) | 上代 12 层轻量主力：`Suite A 70/70`、18 安慰 `0/18`、62 盲测 `0/15` 误报 | `5c890a87ac206b49da014ffacafdb3b6a781eb65a4551174094b9014e9e18e22` | [README](checkpoints/yanwai-v7-lite/README.md) |
| **`yanwai-v7-macbert-large`** | `fv=8` · `343.7M` (`MacBERT-L`) | 上代 24 层隐性/零误报专精：`SCCD Implicit 0.7839`、`Suite H 1.000` | `316e100847bfb42a8e337053a615a370b2e8bac5ccc934b4d24722aff0eeabc0` | [README](checkpoints/yanwai-v7-macbert-large/README.md) |
| **`yanwai-v6`** | `fv=5` · `118.5M` (`MacBERT-B`) | 经典 12 层稳定版：`max_len=224` + `r_attn/c_cross` + 上游 `att_proj` + 3 领域敌意头 + Noisy-OR | `86ed72ceacadb8625f1a7ba2482f1066769d88fff8eea6016febce14f966cc14` | [README](checkpoints/yanwai-v6/README.md) |
| **`yanwai-v6-exp`** / **`v6-pre`** | `fv=5 / 4` | 实验预览版 / 根治 `social_thread` 上下文传染误报与 CLDR Emoji 线性化 | `ed1b0a76...` / `926a449d...` | [v6-exp](checkpoints/yanwai-v6-exp/README.md) · [v6-pre](checkpoints/yanwai-v6-pre/README.md) |
| **`yanwai-v5`** / **`v5-pre`** | `fv=4` · `111.9M` | 全谱系正交 `surface_hostile`；Suite I 首次 `26/26 (100%)` | `0dcc2e3f...` / `d767cbdc...` | [v5](checkpoints/yanwai-v5/README.md) · [v5-pre](checkpoints/yanwai-v5-pre/README.md) |
| **`yanwai-v1` ~ `v4`** | `fv=2 / 3` · `109.2M` | 奠基版本：有符号交互池化 `8h+1`、叙事 `event` 模式、统一从头训练 | 见各自文档 | [v4](checkpoints/yanwai-v4/README.md) · [v3](checkpoints/yanwai-v3/README.md) · [v2](checkpoints/yanwai-v2/README.md) · [v1](checkpoints/yanwai-v1/README.md) |

---

## 项目结构与复现

- [zhtone/gemini_model.py](zhtone/gemini_model.py)：`GeminiToneNet`（`feature_version=1..9`）、`PhoneticSequenceEncoder` 双流拼音序列编码器、Reply-Pure 明骂头、MPS `L<=8` 安全修复、ONNX 位运算安全选择与 `GeminiPredictor`
- [zhtone/gemini_train.py](zhtone/gemini_train.py)：多任务训练、多教师软标签知识蒸馏（Multi-Teacher KD）、动态 LLRD、EMA、Event Noisy-OR 与 Platt 校准
- [zhtone/yanwai_v8_synth.py](zhtone/yanwai_v8_synth.py) / [zhtone/yanwai_v7_synth.py](zhtone/yanwai_v7_synth.py) / [zhtone/yanwai_v6_synth.py](zhtone/yanwai_v6_synth.py) / [zhtone/yanwai_v5_synth.py](zhtone/yanwai_v5_synth.py) / [zhtone/event_synth.py](zhtone/event_synth.py)：零泄漏对比语料模块
- [zhtone/stream_engine.py](zhtone/stream_engine.py) & [scripts/eval_im_stream.py](scripts/eval_im_stream.py)：实时 IM 四层多尺度流式保护引擎与 8 场景定量评测（[架构文档](docs/IM-STREAM-ARCHITECTURE.md)）
- [hf/configuration_yanwai.py](hf/configuration_yanwai.py) / [hf/modeling_yanwai.py](hf/modeling_yanwai.py) / [hf/static_space/](hf/static_space/) / [hf/app.py](hf/app.py) / [scripts/export_hf_bundle.py](scripts/export_hf_bundle.py) / [scripts/generate_hf_cards.py](scripts/generate_hf_cards.py)：原生 HuggingFace `AutoModel` 导出、双语模型卡生成、纯浏览器 WASM 静态演示站与本地 Gradio 演示站
- [scripts/export_onnx_int8.py](scripts/export_onnx_int8.py)：FP32 & 动态 INT8 ONNX 导出与 1T/4T CPU 延迟测速脚本

### 复现 `yanwai-v8` 家族（含零泄漏审计与双教师蒸馏）

```bash
# 0. 零泄漏审计（全部自然测试集 / SCCD / ToxiCloakCN / 全部盲测集均为 0 重叠）
python3 scripts/audit_v6_leakage.py --synth-v8

# 1. 训练两位 24L 教师（RoBERTa-Large & MacBERT-Large, feature_version=9）
python3 scripts/train_gemini_v1.py \
  --base data/roberta-large --out artifacts/yanwai-v8-roberta-large \
  --feature-version 9 --synth-v8 --py-aux-weight 0.25 \
  --social-boost --with-event --cldr-emoji --ctx-invariance --homophone-aug \
  --max-len 224 --head-dim 384 --dropout 0.24 --weight-decay 0.035 --llrd 0.93 \
  --lr 1.8e-5 --head-lr-mult 4.5 --bce-smooth 0.02 --ema 0.998 --eval-half-epoch \
  --epochs 3 --batch-size 64 --seed 42

# 2. 双教师蒸馏 12L 网站主力 yanwai-v8-lite / 4L 手表端侧 yanwai-v8-tiny
python3 scripts/train_gemini_v1.py \
  --base data/minirbt-h256 --out artifacts/yanwai-v8-tiny \
  --feature-version 9 --synth-v8 --py-aux-weight 0.30 \
  --teachers artifacts/yanwai-v8-roberta-large artifacts/yanwai-v8-macbert-large \
  --kd-alpha 0.45 --kd-temp 2.5 --kd-unlabeled-weight 0.25 \
  --social-boost --with-event --cldr-emoji --ctx-invariance --homophone-aug \
  --max-len 224 --head-dim 192 --dropout 0.15 --weight-decay 0.015 --llrd 0.92 \
  --lr 8e-5 --head-lr-mult 4.0 --bce-smooth 0.02 --ema 0.998 --eval-half-epoch \
  --epochs 5 --batch-size 64 --seed 42

# 3. 导出端侧动态 INT8 ONNX 并实测 CPU 延迟
python3 scripts/export_onnx_int8.py --model checkpoints/yanwai-v8-tiny --out onnx_v8/yanwai-v8-tiny
```

完整迭代历程、消融复盘、后续 **大模型准确率/成本对照实验** 与儿童手表合作路线图见 [ROADMAP.md](ROADMAP.md)，历史基准实现保留在 [README-zhtone.md](README-zhtone.md)。
