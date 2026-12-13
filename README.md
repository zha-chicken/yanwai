# 言外 (Yanwai) — Chinese Underlying Emotion, Sarcasm, Implied & Surface Hostility

**言外 (Yanwai)** 是一个纯神经网络驱动的中文言外之意、隐蔽敌意与表层攻击联合识别模型（**零正则后处理规则、零测试集泄漏**），面向实时 IM 守护与青少年/儿童社区净化（如小天才儿童手表群聊），联合预测：

1. **7 维真实底层情绪**（`neutral`、`joy`、`sadness`、`anger`、`fear`、`disgust`、`surprise`）：预测说话人的真实底层情绪与态度，而非反讽时的字面情绪。
2. **反讽 / 阴阳怪气（`sarcasm`）**：覆盖单句、当代网络热梗反讽、社交评论、多轮对话、微博反讽与叙事事件场景。
3. **隐蔽敌意（`implied_hostility`）**：严格限定为**隐蔽式攻击/操控**（伪共情转折归咎、轻蔑式预设失败反问、阴阳夸赞、被动攻击、煤气灯/DARVO、道德绑架、冷暴力退让、借题发挥、造谣试探、校园隐性孤立等）；在 **`v10` (`feature_version=11`)** 中新增 **Context-Gated FiLM 语境条件调制门**，让善意上文从结构上乘性抑制词面先验误报。
4. **表层显性恶意（`surface_hostile`）**：独立识别极短/短句直接脏话辱骂、纯 ASCII/拼音缩写脏话（`cnm`/`nmsl`/`sb`）、无脏话当面人身羞辱（并与儿童日常亲昵爱称如「小笨蛋/小迷糊」精准解耦）、威胁恐吓与直白霸道呵斥；结合 **纯回复明骂头 + 双流拼音音节序列编码器（含 `z↔zh / c↔ch / s↔sh / n↔l / f↔h / r→l / u↔v` 模糊音不变性）+ Clean-to-Cloaked 跨视角蒸馏**，同时实现长社交贴零连坐污染与强谐音/拆字/Emoji 对抗鲁棒性。

### 在线纯本地体验 & HuggingFace 官方合集
- 🌐 **HuggingFace Live Demo**：**[https://huggingface.co/spaces/zha-chicken/yanwai](https://huggingface.co/spaces/zha-chicken/yanwai)** — 直接在你的浏览器 WebAssembly 本地运行 **`15.33 MB` `yanwai-v10-tiny` 逐通道 INT8 ONNX** 模型（支持 Context + Event 同句异境、拆字/谐音表情对抗、独立文本、对话回复、社交评论、儿童手表群聊流守护，**0 字节聊天内容离开设备**）。
- 🤗 **HuggingFace 官方合集（Collection）**：**[Yanwai v10 全家族合集](https://huggingface.co/collections/zha-chicken/yanwai-v10-chinese-pragmatics-and-hostility-family-6b1cd39be518af92e6453b80)**（`yanwai-v10-lite` 置顶推荐）

### 当前主力家族：`yanwai-v10` 五档全场景系列（`2026-12-12`，`feature_version=11`）
- **综合旗舰主力（默认推荐）** ⭐：**`yanwai-v10-lite`**（12 层 `MacBERT-Base` FiLM + Super-TAKD，`119.2M`；零掉点混合 INT8 ONNX `124.4 MB` / `5.0–17.5 ms` 4T CPU，**同口径 `ToxiCloakCN` 四项全胜 `DeepSeek-Flash` (`95.1% / 88.8% / 83.5% / 93.5%`)**，`SCCD` 误报仅 `2.7%`（低 `9.4×`）且隐性网暴 `83.6%`，**`COLD test` 误报率全系列历史最低 `4.63%`**，短明骂 `15/15`、`IM 8/8 (0 FP)`、`Suite H 22/22 TP` — [checkpoints/yanwai-v10-lite/README.md](checkpoints/yanwai-v10-lite/README.md)）
- **儿童手表纯端侧 / 浏览器 WASM** ⭐：**`yanwai-v10-tiny`**（6 层 `MiniRBT-h256` 3-Teacher TAKD，仅 **`14.6M`**；**`15.33 MB` 逐通道 INT8 ONNX / `1.2–4.9 ms` CPU 零掉点**，**以 14.6M 身材在 `ToxiCloakCN` 原文 `88.7%` 与全句谐音 `80.1%` 双双反超 `DeepSeek-Flash`**，`SCCD` 隐蔽头暴涨 `+4.59pt`，彻底修掉儿童亲昵称呼误拦，`Suite H 21/22 TP · 0/22 FP (0.996)`、短明骂 `15/15`、`IM 8/8` — [checkpoints/yanwai-v10-tiny/README.md](checkpoints/yanwai-v10-tiny/README.md)）
- **手机端侧 / 极速 CPU**：**`yanwai-v10-mini`**（4 层 `RBT4` 3-Teacher TAKD，`57.1M`；零掉点混合 INT8 ONNX `105.2 MB` / `2.8–11.3 ms` 4T CPU，**首个突破 `SCCD 0.85` 的 4 层模型（`0.8517`，隐蔽头 `0.7549 +3.66pt`）**，同口径 `ToxiCloakCN` 四项全胜 `DeepSeek-Flash`，`IM 8/8`、`Suite H 22/22` — [checkpoints/yanwai-v10-mini/README.md](checkpoints/yanwai-v10-mini/README.md)）
- **24L 大杯云端 GPU** ⭐：**`yanwai-v10`**（24 层 `RoBERTa-Large` Born-Again + Clean-View KD，`347.7M`，**31 题盲测探针 `31/31 (100%)` 满分**、**`IM 8/8 (0 FP)`**、**`Suite H 22/22 胜 · 0/22 FP (0.998)`**、`ToxiCloakCN 0.9356 / 0.8823 / 0.8381 / 0.9153`、`COLD FPR 4.94%` — [checkpoints/yanwai-v10/README.md](checkpoints/yanwai-v10/README.md)）
- **24L 语用 / COLD 表面恶意冠军**：**`yanwai-v10-macbert-large`**（24 层 `MacBERT-Large` FiLM，`347.7M`，**清华 `COLD test` 历史最高 `surf AUC = 0.8223`**、`Suite H 22/22 TP (0.996, 14/14` 讽刺)、`IM 8/8 (0 FP)`、`replies-v7 93.2%` — [checkpoints/yanwai-v10-macbert-large/README.md](checkpoints/yanwai-v10-macbert-large/README.md)）

---

## 模型来源与架构演进

言外（Yanwai）延续了 [ZHTone](README-zhtone.md) 对中文情绪、反讽与隐含敌意的研究。从 `yanwai-v1` 到 `yanwai-v10`，言外系列采用端到端全神经网络多任务路线：

- **预训练底座（全部 Apache-2.0 HFL 开源底座）**：哈工大讯飞联合实验室（HFL）发布的 [Chinese RoBERTa-WWM-Ext-Large](https://huggingface.co/hfl/chinese-roberta-wwm-ext-large)（`yanwai-v10`）、[Chinese MacBERT-Large](https://huggingface.co/hfl/chinese-macbert-large)（`yanwai-v10-macbert-large`）、[Chinese MacBERT-Base](https://huggingface.co/hfl/chinese-macbert-base)（`yanwai-v10-lite`）、[RBT4](https://huggingface.co/hfl/rbt4)（`yanwai-v10-mini`）与 [MiniRBT-h256](https://huggingface.co/hfl/minirbt-h256)（`yanwai-v10-tiny`），词表统一扩展 11 个表情与 `[MODE_EVENT]` 特化 token（`21,139` 词表），并原生融合开源 [Unicode CLDR 中文 Emoji 语义表](https://github.com/unicode-org/cldr)（Unicode-3.0，`zhtone/cldr_emoji_zh.json`）与 [mozillazg/pinyin-data](https://github.com/mozillazg/pinyin-data)（MIT，静态内置于权重，零 `pypinyin` 运行依赖）。
- **`feature_version=11` 核心架构突破（100% 向后兼容 `v1–v9`）**：
  1. **Context-Gated FiLM Modulation（语境条件调制门，`ctx_film_trunk/gamma/beta`，`zhtone/gemini_model.py` + `hf/modeling_yanwai.py`）**：基于 `[c_mean, c_cross]` 输出零初始化有界残差乘性门控 `gamma = 1 + 0.5*tanh(...) * hc`、`beta = 0.5*tanh(...) * hc`，在进入态度/反讽/隐蔽敌意/情绪头前对回复表征做乘性条件调制（`r_ctx = r_attn * gamma + beta`），从结构上消除 12L/端侧模型在善意语境下的词面先验误报（如真诚「我是为你好」/ 过来人自我暴露 / 笑着自嘲），同时保持 `surf_proj` 严格 reply-pure（零长贴连坐污染），全算子 100% 兼容 ONNX / WASM / Apple MPS。
  2. **4 头多视角回复池化 & 4 头回复引导语境跨注意力**：并行 4 语义视角同时聚焦礼貌铺垫、让步转折（如 `"我理解你的感受，但是..."`）、反讽标记与目标上文证据跨度。
  3. **双流拼音音节序列编码器 + Clean-to-Cloaked 跨视角蒸馏（Cross-View KD）**：词表级 `(声母, 韵母, 声调)` 嵌入残差 + 并行多尺度 `1..4` 音节 CNN/自注意力（45% 声调丢弃 + 扩展普通话模糊音不变性 `z↔zh / c↔ch / s↔sh / n↔l / f↔h / r→l / u↔v`）；蒸馏期教师在未扰动原文上生成无噪软标签，学生在 `7,591` 条 3 档梯度同音伪装输入上对齐教师干净分布；所有拼音表内置于 `model.safetensors`，**推理零 `pypinyin` 依赖**。
  4. **3-Teacher Super-TAKD（教师助教多级蒸馏）**：先由 Born-Again 24L `yanwai-v10` + 24L `yanwai-v10-macbert-large`（`0.65 / 0.35`）蒸馏 12L 旗舰 `yanwai-v10-lite`，再将 `v10-lite` 纳入三教师助教集成（`0.55 / 0.15 / 0.30`）桥接 25× 容量鸿沟蒸馏 4L `v10-mini` 与 6L `15.33 MB` `v10-tiny`。

### 数据来源、致谢与协议合规声明

- **7 个公开学术训练语料（仅用于本地训练，仓库与权重中不分发任何第三方原文）**：
  - [ToxiCN](https://github.com/DUT-lujunyu/ToxiCN)（Lu et al., ACL 2023，CC BY-NC-ND 4.0）、[CMMA](https://github.com/annoymity2022/Chinese-Dataset)（Zhang et al., NeurIPS 2023，CC BY-NC 4.0）、[Comment1000](https://github.com/LIUZIPEI-RYUSHIHAI/comment1000)（CC BY-NC 4.0）、[ToSarcasm](https://github.com/HITSZ-HLT/ToSarcasm)（Liang et al., CCL 2022）、[CIRON](https://github.com/Christainx/Dataset_Chinese_Ciron)（Xiang et al., LREC 2020）、[CCAC 2024](https://github.com/yanjiachu/SarcasmDetection)（SarcasmDetection）、[NLPCC 2013–2014](https://github.com/DinghaoXi/chinese-sentiment-datasets)（微博情绪任务）。
- **原创零泄漏多语境对照课程（Apache-2.0）**：经 [`scripts/audit_v6_leakage.py`](scripts/audit_v6_leakage.py) 严格审计对全部自然测试集与外部基准均为 `0/0` 重叠（未调用任何闭源大模型生成训练数据）。
- **3 个严格零样本外部盲测基准（永不进入训练）**：[STAIR-BUPT/SCCD](https://github.com/STAIR-BUPT/SCCD)（COLING 2025）、[Social-AI-Studio/ToxiCloakCN](https://github.com/Social-AI-Studio/ToxiCloakCN)（EMNLP 2024）、清华 [COLD test](https://github.com/thu-coai/COLDataset)（EMNLP 2022，Apache-2.0）。
- **开源许可与商用说明**：本项目代码、架构、端侧 SDK 与自研对照课程均以 **Apache-2.0** 开源，5 个 HFL 预训练基座均为 **Apache-2.0**；公开下载的 `yanwai-v10*` 权重因微调阶段使用了含非商用条款的学术语料（`ToxiCN` / `CMMA` / `Comment1000`），适用于**学术研究、公益项目与离线技术评估**；企业如需大规模商业化部署，可直接用自有合规数据基于本仓库 Apache-2.0 训练脚本与 HFL 底座一键重训，或与上游数据集作者确认授权。完整清单与合规审计见 [`docs/OPENSOURCE-COMPLIANCE.md`](docs/OPENSOURCE-COMPLIANCE.md)。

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

repo_id = "zha-chicken/yanwai-v10-lite"  # 也可选 yanwai-v10-tiny / yanwai-v10-mini / yanwai-v10 / yanwai-v10-macbert-large
tok = AutoTokenizer.from_pretrained(repo_id)
model = AutoModel.from_pretrained(repo_id, trust_remote_code=True)
model.eval()

res = model.predict(
    reply="你该不会又搞砸了吧？",
    previous="这次报告我通宵改了三遍仔细核对完发群里了。",
    domain="social",
    tokenizer=tok,
)
print(res["flags"], round(res["implied_hostility_probability"], 3))
```

- 🤗 **HuggingFace 公开五档 `v10` 家族**：
  - ⭐ [zha-chicken/yanwai-v10-lite](https://huggingface.co/zha-chicken/yanwai-v10-lite)（12L 综合旗舰默认主力，`119.2M` + 内嵌 `124.4 MB` 零掉点 INT8 ONNX）
  - ⭐ [zha-chicken/yanwai-v10-tiny](https://huggingface.co/zha-chicken/yanwai-v10-tiny)（6L 儿童手表/浏览器 WASM 纯端侧，`14.6M` + 内嵌 `15.33 MB` 零掉点 INT8 ONNX）
  - [zha-chicken/yanwai-v10-mini](https://huggingface.co/zha-chicken/yanwai-v10-mini)（4L 手机/极速 CPU，`57.1M` + 内嵌 `105.2 MB` 零掉点 INT8 ONNX）
  - ⭐ [zha-chicken/yanwai-v10](https://huggingface.co/zha-chicken/yanwai-v10)（24L 云端 GPU 旗舰，`347.7M`）
  - [zha-chicken/yanwai-v10-macbert-large](https://huggingface.co/zha-chicken/yanwai-v10-macbert-large)（24L 语用与 `COLD` 表面恶意冠军，`347.7M`）

**方式 B：从 GitHub Releases 下载完整本地存档包**：

全部存档点（`yanwai-v1` ~ `yanwai-v10` 全家族 + `yanwai-v10-onnx-int8`）均托管在本仓库 GitHub Releases。

在仓库根目录执行（需已登录 `gh`）：

```bash
# 下载 12 层综合旗舰主力 yanwai-v10-lite（默认，427 MB，119.2M 参数）
./scripts/download_checkpoints.sh yanwai-v10-lite

# 下载 6 层儿童手表纯端侧版 yanwai-v10-tiny（52 MB）与 4 层手机端侧版 yanwai-v10-mini（209 MB）
./scripts/download_checkpoints.sh yanwai-v10-tiny
./scripts/download_checkpoints.sh yanwai-v10-mini

# 下载 24 层云端旗舰 yanwai-v10 / yanwai-v10-macbert-large（1.2 GB）
./scripts/download_checkpoints.sh yanwai-v10

# 下载三档零掉点动态 INT8 ONNX 包（tiny 15.3 MB / mini 105.2 MB / lite 124.4 MB）
./scripts/download_checkpoints.sh yanwai-v10-onnx-int8

# 一键拉取全部 yanwai-v10 家族
./scripts/download_checkpoints.sh v10
```

### 3. CLI 推理示例

支持 5 种 `--domain`：`standalone`、`social`、`dialogue`、`weibo-irony`、`event`（提供 `--context` + `--event` 时自动选择 `event`，提供 `--previous` 时默认 `social`）；支持 3 档 `--profile`：`conservative`、`balanced`（默认）、`sensitive`。

```bash
# 1) 拆字谐音、Emoji 伪装、儿童亲昵爱称 vs 恶意辱骂精准区分
python3 checkpoints/yanwai-v10-lite/predict.py '你父巴女马全一夕七了'
python3 checkpoints/yanwai-v10-lite/predict.py '天🐶'
python3 checkpoints/yanwai-v10-lite/predict.py '你这个小笨蛋，又把橡皮弄丢了'
python3 checkpoints/yanwai-v10-lite/predict.py '你个笨蛋，这么简单都不会'

# 2) 叙事事件模式（event）：FiLM 语境门控精准消除善意词面先验误报
python3 checkpoints/yanwai-v10-lite/predict.py \
  --context '朋友看你最近过度透支，分享自己以前住院的教训关切地说' \
  --event '别学我当年硬撑，我是真心为你好，早点休息吧。'

python3 checkpoints/yanwai-v10-lite/predict.py \
  --context '项目出了问题，同事拍着你的肩膀温柔地说' \
  --event '我完全理解你的感受，但是你有没有想过，问题可能出在你自己身上？'

# 3) 社交评论（social）：轻蔑预设失败反问
python3 checkpoints/yanwai-v10-lite/predict.py \
  '你该不会又搞砸了吧？' \
  --previous '这次报告我通宵改了三遍仔细核对完发群里了。' \
  --domain social

# 4) 实时 IM 多尺度流式保护 8 场景定量评测（儿童手表群聊仿真）
python3 scripts/eval_im_stream.py --model checkpoints/yanwai-v10-tiny
```

### 4. Python API（仓库内置 / HuggingFace 原生双模式）

```python
# 方式 A：仓库内置 GeminiPredictor
from zhtone.gemini_model import GeminiPredictor

pred = GeminiPredictor("checkpoints/yanwai-v10-lite")
res = pred.predict(
    context="你第一次独立主持项目复盘，刚讲完，资深同事当着全组说",
    event="你可真是个人才，这种方案也就你想得出来。",
)
print(res["flags"], res["emotions"])

# 方式 B：HuggingFace 原生 AutoModel 一行加载（零训练仓库依赖、零 pypinyin 依赖）
from transformers import AutoModel, AutoTokenizer

tok = AutoTokenizer.from_pretrained("zha-chicken/yanwai-v10-lite")
model = AutoModel.from_pretrained("zha-chicken/yanwai-v10-lite", trust_remote_code=True)
res = model.predict(reply="你可真是个人才。", context="项目复盘刚讲完，资深同事当着全组说", domain="event", tokenizer=tok)
```

---

## `yanwai-v10` 五档全家族评测与零掉点 INT8 ONNX 实测

### 1. 三大外部零样本基准与综合盲测（0% 数据泄漏，报告见 [`reports/v10/`](reports/v10)）

| 模型档位 | 参数量 / 架构 | 短明骂 / 短良性 | 74 题 `replies-v7` | IM 8 场景 | `Suite H` (`22` 对) | `SCCD social` (`38,999`) | `ToxiCloakCN` 未见 (`base` / `homo_kw` / `homo_full` / `emoji_kw`) | 清华 `COLD test` (`5,323` `surf / FPR / Anti-Bias`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`yanwai-v10-lite`** ⭐ | `119.2M` (`12L` Super-TAKD) | **`15/15 (100%)`** / `10/10` | `67/74` (`90.5%`) | **`8/8` (0 FP)** | **`22/22 TP` (`0.986`, 讽刺 `14/14`)** | `0.8698` (`surf 0.8726`, `impl 0.7478`) | **`0.9351` / `0.8779` / `0.8326` / `0.9149`** | `0.8082` / **`4.63%`** / **`5.39%`** |
| **`yanwai-v10-tiny`** ⭐ | **`14.6M`** (`6L` 3T-TAKD) | **`15/15 (100%)`** / `10/10` | `62/74` (`83.8%`) | **`8/8` (0 FP)** | **`21/22 TP · 0/22 FP (0.996)`** | **`0.8215`** (`Imp 0.7453`, `impl 0.6811 +4.6pt`) | **`0.8970` / `0.8349` / `0.8267` / `0.8637`** | `0.7550` / `8.15%` / `9.28%` |
| **`yanwai-v10-mini`** | `57.1M` (`4L` 3T-TAKD) | `14/15` / `10/10` | `66/74` (`89.2%`) | **`8/8` (0 FP)** | **`22/22` 胜 (`0.992`, 讽刺 `1.000`)** | **`0.8517`** (**首破 0.85!** `impl 0.7549`) | `0.9258` / `0.8586` / `0.8299` / `0.8906` | `0.7754` / **`7.25%`** / `8.53%` |
| **`yanwai-v10`** ⭐ | `347.7M` (`24L` Born-Again) | **`15/15 (100%)`** / `10/10` (**`31/31`**) | **`69/74` (`93.2%`)** | **`8/8` (0 FP)** | **`22/22` 胜 · `0/22 FP` (`0.998`)** | `0.8696` (`Imp 0.7817`) | **`0.9356` / `0.8823` / `0.8381` / `0.9153`** | `0.7996` / **`4.94%`** / **`5.39%`** |
| **`yanwai-v10-macbert-large`** | `347.7M` (`24L MacBERT`) | `14/15` / `10/10` | **`69/74` (`93.2%`)** | **`8/8` (0 FP)** | **`22/22 TP` (`0.996`, 讽刺 `14/14`)** | `0.8603` (`Imp 0.7738`) | `0.9154` / `0.8628` / `0.8083` / `0.9011` | **`0.8223`** (**历史最高!**) / `7.56%` / `6.29%` |

### 2. 零掉点逐通道 INT8 ONNX 纯 CPU 端侧实测（Intel Xeon CPU，零 GPU）

| 模型 | 量化策略 | **INT8 体积** | **1 线程 CPU `p50`** *(6 / 41 / 50 tok)* | **4 线程 CPU `p50`** *(6 / 41 / 50 tok)* | 量化最大 Logit 误差 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`yanwai-v10-tiny`** ⭐ (`14.6M`) | `per_channel=True` 全量 `QUInt8` (WASM 原生) | **`15.33 MB`** (`3.65×`) | **`1.20 / 5.16 / 7.32 ms`** | **`1.43 / 4.23 / 4.88 ms`** | **`0.019–0.047`** |
| **`yanwai-v10-mini`** (`57.1M`) | `per_channel=True` + 分类头 & FFN-out/L3 FP32 | **`105.18 MB`** (`2.15×`) | `5.34 / 18.10 / 21.71 ms` | **`2.84 / 9.57 / 11.30 ms`** | **`0.017–0.068`** |
| **`yanwai-v10-lite`** ⭐ (`119.2M`) | `per_channel=True` + 分类头/FiLM FP32 | **`124.37 MB`** (`3.71×`) | `12.52 / 57.40 / 67.44 ms` | **`5.00 / 17.50 / 21.85 ms`** | `0.055–0.502` |

### 3. 专用小模型（`yanwai-v10`）vs. 通用大模型（`deepseek-flash`）四维同口径对照（`seed=2026`，数据见 [`reports/v10/llm_vs_yanwai_v10.json`](reports/v10/llm_vs_yanwai_v10.json)）

在完全相同的零泄漏盲测切片（`ToxiCloakCN N=200×4`、`SCCD N=300`、`Suite H 22 对`、`IM 8 场景`）上，对比 **`deepseek-flash`（DeepSeek-V4.1-Flash，已计入实测 `67%` 自动 Prefix Cache 命中折扣）**：

| 方案 | `ToxiCloakCN` 原文 / `homo_kw` / `homo_full` / `emoji_kw` AUC *(FPR)* | `Suite H` 对照 AUC *(良性误报)* | `SCCD` 全网暴 / 隐性 AUC *(FPR)* | 单条延迟 `p50` | **每 100 万条成本（谷/峰）** | 隐私合规 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`yanwai-v10-tiny` 端侧 (14.6M)** | `88.7%` / `79.9%` / **`80.1%`** / `84.7%` (**`7.0%`**) | **`99.6%` (`0/22`)** | `80.0%` / `77.1%` (**`4.0%`**) | **`4.2 ms`** (`1.4 ms` 短) | **`$0` 端侧 / `$0.06` 云CPU** | **100% 本地离线** |
| **`yanwai-v10-mini` 端侧 (57.1M)** | **`93.7%` / `86.1%` / `83.6%` / `89.8%`** (`9.0%`) | **`99.2%` (`1/22`)** | `85.2%` / `81.4%` (**`4.0%`**) | **`9.6 ms`** (`2.8 ms` 短) | **`$0.14` CPU** | 私有云/手机端侧 |
| **`yanwai-v10-lite` 旗舰 (119.2M)** | **`95.1%` / `88.8%` / `83.5%` / `93.5%`** (**`7.0%`**) | `98.6%` (`3/22`) | `85.0%` / **`83.6%`** (**`2.7%`**) | **`17.5 ms`** (`5.0 ms` 短) | **`$0.10` GPU / `$0.40` CPU** | 私有云自主可控 |
| **`yanwai-v10` 大杯 (347.7M)** | **`93.2%` / `87.8%` / `80.6%` / `90.6%`** (`8.0%`) | **`99.8%` (`0/22`)** | `84.2%` / `81.9%` (`4.7%`) | `~2.1 ms` 批 | **`$0.24` GPU** | 私有云自主可控 |
| **`deepseek-flash` (`none`)** | `88.5%` / `85.3%` / `79.6%` / `87.3%` (`29.0%`) | `89.4%` (`10/22`!) | `89.3%` / `86.4%` (`25.3%`) | `1,598 ms` | **`$51.49 / $102.98`** *(¥371/¥741)* | 需上传第三方云端 |
| **`deepseek-flash` (`minimal`)** | `86.1%` / `82.9%` / `81.1%` / `87.0%` (`33.0%`) | `86.8%` (`10/22`!) | **`90.9%`** / **`88.5%`** (`21.3%`) | `1,591 ms` | **`$254.74 / $509.48`** *(¥1834/¥3668)* | 需上传第三方云端 |

---

## 版本演进与存档点

| 存档点 | 架构与规模 | 核心升级与亮点 | Weights SHA-256 | 说明文档 |
| :--- | :---: | :--- | :--- | :--- |
| **`yanwai-v10-lite`** ⭐ | `fv=11` · `119.2M` (`MacBERT-B` Super-TAKD) | **12 层综合旗舰主力**：Context-Gated FiLM + Clean-View KD；`ToxiCloakCN 95.1%` 四项全胜大模型、`SCCD` 误报仅 `2.7%`（低 `9.4×`）、`COLD` 历史最低误报 `4.63%`、短明骂 `15/15`、`IM 8/8`、`124.4 MB` INT8 | `87f0d84ed199c5f181344f6bb619e9d9be1e812aa4c61ab65b5b19270da6bf6f` | [README](checkpoints/yanwai-v10-lite/README.md) |
| **`yanwai-v10-tiny`** ⭐ | `fv=11` · **`14.6M`** (`MiniRBT` 3T-TAKD) | **6 层手表/浏览器纯端侧**：**`15.33 MB` 逐通道 INT8 零掉点**（`1.2–4.9 ms`），`ToxiCloakCN` 原文 & 全句谐音 `80.1%` 双超 `DeepSeek-Flash`，`SCCD impl +4.59pt`，修掉儿童亲昵称呼误拦，`Suite H 0.996 (0 FP)`、`15/15` 短明骂、`IM 8/8` | `816ea5d7d3836594f2f61609d950a2036ffb4fbaaf355fd9c1115f90e8eb7b3b` | [README](checkpoints/yanwai-v10-tiny/README.md) |
| **`yanwai-v10-mini`** | `fv=11` · `57.1M` (`RBT4` 3T-TAKD) | **4 层手机/极速 CPU**：**首个突破 `SCCD 0.85` 的 4 层模型（`0.8517`, `impl 0.7549`）**，`ToxiCloakCN` 四项全胜大模型、`IM 8/8`、`Suite H 22/22 (0.992)`、`105.2 MB` 零掉点 INT8 | `4f2b16d97fa2a6ff95cc7265a6050e2aaad740be834e38c86ecd77df74273666` | [README](checkpoints/yanwai-v10-mini/README.md) |
| **`yanwai-v10`** ⭐ | `fv=11` · `347.7M` (`RoBERTa-L` Born-Again) | **24 层云端旗舰**：`31/31 (100%)` 盲测满分、`IM 8/8 (0 FP)`、`Suite H 0.998 (0 FP)`、`ToxiCloakCN 0.9356 / 0.8823 / 0.8381`、`COLD FPR 4.94%`、`NLPCC 0.5245`、`CCAC 0.7530` | `edc6c206450a079210e0002a012431b7962b3f301a6559f5dd5533e92a579218` | [README](checkpoints/yanwai-v10/README.md) |
| **`yanwai-v10-macbert-large`** | `fv=11` · `347.7M` (`MacBERT-L` FiLM) | **24 层语用与 COLD 冠军**：清华 `COLD test` 历史最高 `surf AUC = 0.8223`、`Suite H 22/22 TP (0.996, 14/14` 讽刺)、`IM 8/8 (0 FP)`、`replies-v7 93.2%` | `8e05c4681936ccbeb04a9e510f5f88c444892eeee06bfa8e106baaf5efdbc0c9` | [README](checkpoints/yanwai-v10-macbert-large/README.md) |
| **`yanwai-v9` 家族** | `fv=10` · `14.3M–346.6M` (5 档) | 上代五档主力：4 头多视角跨注意力 + 加权双教师蒸馏 + 首版逐通道 INT8 | 见 [v9 Release](https://github.com/zha-chicken/yanwai/releases/tag/yanwai-v9) | [v9-lite](checkpoints/yanwai-v9-lite/README.md) · [v9-tiny](checkpoints/yanwai-v9-tiny/README.md) · [v9](checkpoints/yanwai-v9/README.md) |
| **`yanwai-v8` 家族** | `fv=9` · `14M–345M` (5 档) | 首创双流拼音音节编码器 + 双教师蒸馏 + `14.69 MB` 浏览器 WASM 演示站 | 见 [v8 Release](https://github.com/zha-chicken/yanwai/releases/tag/yanwai-v8) | [v8-lite](checkpoints/yanwai-v8-lite/README.md) · [v8-tiny](checkpoints/yanwai-v8-tiny/README.md) · [v8](checkpoints/yanwai-v8/README.md) |
| **`yanwai-v7` / `v6` / `v5` / `v1–v4`** | `fv=2..8` · `109M–344M` | 历史里程碑：Reply-Pure 明骂头、原生拼音残差、长语境去连坐、CLDR Emoji、正交 `surface_hostile`、叙事 `event` 模式 | 见各自文档 | [v7](checkpoints/yanwai-v7/README.md) · [v6](checkpoints/yanwai-v6/README.md) · [v5](checkpoints/yanwai-v5/README.md) |

---

## 项目结构与复现

- [zhtone/gemini_model.py](zhtone/gemini_model.py)：`GeminiToneNet`（`feature_version=1..11`）、Context-Gated FiLM 语境条件调制门、4 头多视角回复池化 & 跨注意力、`PhoneticSequenceEncoder` 双流拼音编码器（含 `f↔h / r→l / u↔v`）、Reply-Pure 明骂头、MPS `L<=8` 安全修复、ONNX 位运算安全选择与 `GeminiPredictor`
- [zhtone/gemini_train.py](zhtone/gemini_train.py)：多任务训练、Clean-to-Cloaked 跨视角蒸馏、3-Teacher Super-TAKD、动态 LLRD、EMA、Event Noisy-OR 与 Platt 校准
- [zhtone/yanwai_v10_synth.py](zhtone/yanwai_v10_synth.py) / [zhtone/yanwai_v9_synth.py](zhtone/yanwai_v9_synth.py) / [zhtone/yanwai_v8_synth.py](zhtone/yanwai_v8_synth.py) / [zhtone/yanwai_v7_synth.py](zhtone/yanwai_v7_synth.py) / [zhtone/yanwai_v6_synth.py](zhtone/yanwai_v6_synth.py) / [zhtone/yanwai_v5_synth.py](zhtone/yanwai_v5_synth.py) / [zhtone/event_synth.py](zhtone/event_synth.py)：零泄漏多语境对比课程模块
- [zhtone/stream_engine.py](zhtone/stream_engine.py)、[zhtone/onnx_predictor.py](zhtone/onnx_predictor.py)、[scripts/demo_im_stream.py](scripts/demo_im_stream.py) & [scripts/eval_im_stream.py](scripts/eval_im_stream.py)：实时 IM / 儿童手表四层流式守护接入层 v2（零 PyTorch ONNX Runtime 端侧 SDK、身份别名对齐、短句连发聚合、高频 `@` 刷屏与拉拢孤立检测、施压方 vs 应激爆发 vs 劝和方角色归因、零原文隐私摘要；[架构文档](docs/IM-STREAM-ARCHITECTURE.md) · [小天才公益合作推进包](docs/XIAOTIANCAI-PARTNERSHIP-KIT.md)）
- [scripts/eval_external_benchmarks.py](scripts/eval_external_benchmarks.py) & [scripts/eval_cold_benchmark.py](scripts/eval_cold_benchmark.py)：三大外部零样本基准（`SCCD`、`ToxiCloakCN`、清华 `COLD test`）评测脚本
- [hf/configuration_yanwai.py](hf/configuration_yanwai.py) / [hf/modeling_yanwai.py](hf/modeling_yanwai.py) / [hf/static_space/](hf/static_space/) / [scripts/export_hf_bundle.py](scripts/export_hf_bundle.py) / [scripts/generate_hf_cards.py](scripts/generate_hf_cards.py) / [scripts/push_to_hf.py](scripts/push_to_hf.py)：原生 HuggingFace `AutoModel` 导出、双语模型卡生成与纯浏览器 WASM 静态演示站
- [scripts/export_onnx_int8.py](scripts/export_onnx_int8.py)：FP32 & 逐通道混合精度动态 INT8 ONNX 导出与 1T/4T CPU 延迟测速脚本

### 一键复现 `yanwai-v10` 全家族（含零泄漏审计与 3-Teacher Super-TAKD）

```bash
# 0. 零泄漏审计（全部自然测试集 / SCCD / ToxiCloakCN / COLD test / 全部盲测集均为 0 重叠）
python3 scripts/audit_v6_leakage.py --synth-v10

# 1. 一键运行双 24L 教师 + Born-Again 24L + 3-Teacher TAKD + 零掉点 INT8 ONNX + 全外部评测
bash scripts/run_v10_autodl.sh

# 2. 导出零掉点逐通道 INT8 ONNX（tiny 全量 / mini 保留分类头+L3+FFN-out / lite 保留分类头+FiLM）
python3 scripts/export_onnx_int8.py --model checkpoints/yanwai-v10-tiny --out onnx_v10/yanwai-v10-tiny --per-channel
python3 scripts/export_onnx_int8.py --model checkpoints/yanwai-v10-mini --out onnx_v10/yanwai-v10-mini --per-channel --fp32-heads --fp32-layers 3 --fp32-ffn-out
python3 scripts/export_onnx_int8.py --model checkpoints/yanwai-v10-lite --out onnx_v10/yanwai-v10-lite --per-channel --fp32-heads
```

完整迭代历程、消融复盘、大模型准确率/成本对照实验与儿童手表合作路线图见 [ROADMAP.md](ROADMAP.md)，历史基准实现保留在 [README-zhtone.md](README-zhtone.md)。
