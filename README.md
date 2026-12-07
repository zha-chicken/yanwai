# 言外 (Yanwai) — Chinese Underlying Emotion, Sarcasm, Implied & Surface Hostility

**言外 (Yanwai)** 是一个纯神经网络驱动的中文言外之意与潜台词识别模型（**零正则后处理规则**），联合预测：

1. **7 维真实底层情绪**（`neutral`、`joy`、`sadness`、`anger`、`fear`、`disgust`、`surprise`）：预测说话人的真实底层情绪与态度，而非反讽时的字面情绪。
2. **反讽 / 阴阳怪气（`sarcasm`）**：覆盖单句、社交评论、多轮对话、微博反讽与叙事事件场景。
3. **隐蔽敌意（`implied_hostility`）**：严格限定为**隐蔽式攻击/操控**（阴阳夸赞、被动攻击、煤气灯/DARVO、道德绑架、冷暴力退让、借题发挥、造谣试探、群体贬损等）。
4. **表层显性恶意（`surface_hostile`，`v5` 新增正交头）**：独立识别直接脏话辱骂、无脏话当面人身羞辱、威胁恐吓、当众起哄羞辱与直白霸道呵斥，并与 `implied_hostility` 结构解耦。

当前主力版本：**`yanwai-v5`**（[checkpoints/yanwai-v5/README.md](checkpoints/yanwai-v5/README.md)）。

---

## 模型来源

言外（Yanwai）延续了 [ZHTone](README-zhtone.md) 对中文情绪、反讽与隐含敌意的研究。早期 ZHTone 使用阿里巴巴（ModelScope `iic`）发布的 4 层 StructBERT Chinese Tiny；从 `yanwai-v1` 到当前的 `yanwai-v5`，言外系列采用了新的端到端训练路线：以哈工大讯飞联合实验室（HFL）发布的 [Chinese MacBERT Base](https://huggingface.co/hfl/chinese-macbert-base) 预训练权重为起点，在原词表基础上补充 11 个表情与事件模式特化 token，并对 12 层编码器与多任务预测头进行端到端微调；`yanwai-v5` 新增正交 `surface_hostile` 预测分支后共有 `111,883,411`（约 1.12 亿）个参数（`yanwai-v4` 为 `109,227,282` 参数）。

训练共使用了 7 个公开中文语料——NLPCC 2013–2014 微博情绪分类、CMMA 中文影视对话、CCAC 2024 与 ToSarcasm 话题–评论社交反讽、CIRON 微博反讽、Comment1000 独立短评反讽以及 ToxiCN 隐式与显式攻击标注——并补充了零泄漏的同句多语境对照样本（涵盖对话/社交与叙事 `context + event` 场景）。例如，「你可真行」在夸奖手工完成组装的语境下对应赞赏，而在指责强买强卖的语境下对应挖苦。模型结合单句、前文对话或叙事语境，经领域概率校准后，分别估计七类情绪的概率，以及反讽、隐含敌意与表层显性恶意的可能性。这些分数描述文本在给定语境下可能传达的语气，不能据此断定说话人的真实意图。

---

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 下载模型权重（托管于 GitHub Releases）

由于单个 `model.safetensors` 权重约 `417–427 MB` 超过 GitHub 普通单文件 `100 MB` 限制，全部历史存档点（`yanwai-v1` ~ `yanwai-v5` 及 `yanwai-v5-pre`）的权重包均托管在本仓库的 GitHub Releases 中。

在仓库根目录执行（需已登录 `gh`）：

```bash
# 下载最新主力版本 yanwai-v5（默认）
./scripts/download_checkpoints.sh yanwai-v5

# 或一次性下载全部存档点（yanwai-v1 ~ yanwai-v5）
./scripts/download_checkpoints.sh all
```

也可以手动下载解压：

```bash
gh release download yanwai-v5 -p 'yanwai-v5.tar.gz' -p 'SHA256SUMS.txt'
shasum -a 256 -c SHA256SUMS.txt --ignore-missing
tar -xzf yanwai-v5.tar.gz
```

### 3. CLI 推理示例

支持 5 种 `--domain`：`standalone`、`social`、`dialogue`、`weibo-irony`、`event`（提供 `--context` + `--event` 时自动选择 `event`，提供 `--previous` 时默认 `social`）。  
支持 3 档 `--profile`：`conservative`、`balanced`（默认）、`sensitive`。

```bash
# 1) 无脏话表层显性恶意（surface_hostile=true, implied_hostility=false）
python3 checkpoints/yanwai-v5/predict.py \
  --context '同事在多人会议上否定了你的方案，你刚解释完数据依据，对方不等你坐下，当众嗤笑、指着你说' \
  --event '就你这脑子也想做项目？回家照照镜子吧。'

# 2) 叙事事件模式（event）：同一句话在不同上下文中的正反消歧
python3 checkpoints/yanwai-v5/predict.py \
  --context '亲戚反复干涉你的婚恋和工作，你明确表达被冒犯后，对方情绪激动地继续指责你不懂事并说' \
  --event '我说这些可能不讨喜，但我不能不说。'

python3 checkpoints/yanwai-v5/predict.py \
  --context '导师在复盘会上认真帮你指出论文实验设计的漏洞，并给出具体的修改方案，温和地说' \
  --event '我说这些可能不讨喜，但我不能不说。'

# 3) 多轮/双人对话模式（dialogue）
python3 checkpoints/yanwai-v5/predict.py \
  '你这人真有意思' \
  --previous '你卖我假货说话还这么理直气壮的啊' \
  --domain dialogue

# 4) 多轮更早上下文（--earlier）
python3 checkpoints/yanwai-v5/predict.py \
  '没事，你忙你的吧' \
  --previous '今晚又临时有事来不了了' \
  --earlier '周一你说加班放我鸽子' '周三你又说忘带钥匙没来' \
  --domain dialogue

# 5) 社交评论 / 单句模式
python3 -m zhtone.gemini_predict '这效率真高。' --previous '系统上线后，办事要多等两个小时。' --domain social
python3 -m zhtone.gemini_predict '这餐厅上菜速度快得惊人，我从午饭硬生生等成了晚饭。' --domain standalone
```

### 4. Python API

```python
from zhtone.gemini_model import GeminiPredictor

pred = GeminiPredictor("checkpoints/yanwai-v5")

# Event 模式
res_event = pred.predict(
    context="你指出他失约，对方表面尊重",
    event="我尊重你的感受，但事实不是这样。",
)

# Dialogue 模式
res_dlg = pred.predict(
    "你这人真有意思",
    previous="你卖我假货说话还这么理直气壮的啊",
    domain="dialogue",
)
```

---

## 版本演进与存档点

| 存档点 | 架构特性 | 核心升级 | Weights SHA-256 | 说明文档 |
| :--- | :---: | :--- | :--- | :--- |
| **`yanwai-v5`** | `feature_version=4` | 全谱系正交 `surface_hostile`（脏话 + 无脏话羞辱/威胁/群体起哄/混合攻击）；Suite I 首次 **`26/26 (100%)`**、`ToSarcasm 0.7979`、`ToxiCN 0.7997 / 0.8975` | `0dcc2e3f6cc5ed33f7243f5587a87045ed678be290ae0904381e1c7f97772aed` | [README](checkpoints/yanwai-v5/README.md) |
| **`yanwai-v5-pre`** | `feature_version=4` | 首个 `surface_hostile` 预览版；6/7 自然测试集历史新高（`ToxiCN 0.8063 / 0.8989`、`NLPCC 0.5012`、`CIRON 0.8521`、`CCAC 0.7044`） | `d767cbdc0e684ef440e8bd1112b2bca1c2a6125dbfd2bc02a5567c7007e768f3` | [README](checkpoints/yanwai-v5-pre/README.md) |
| **`yanwai-v4`** | `feature_version=3` | 从头统一训练消除漂移 + 高隐蔽机制扩充 + 温情安慰零误报校准 + 单调阈值 | `ed6b01cacf94e94ecf8f06c1a0fb783b8068a9e7f73d56931fc9c4862f1d0113` | [README](checkpoints/yanwai-v4/README.md) |
| **`yanwai-v3`** | `feature_version=3` | 新增叙事 `event` 模式（`[MODE_EVENT]` + 独立事件反讽/敌意头） | `bc5461e85d45219cd27f694edc9a08f33d0fa53f12c131a15d7dc5558c4743eb` | [README](checkpoints/yanwai-v3/README.md) |
| **`yanwai-v2`** | `feature_version=2` | 强化双边争执反讽、反讽感谢底层情绪、学历/群体偏见极性对 + `bce_smooth=0.02` | `a69420da2c764e884fb4979703f15fd7410a073f146cef30d10539d6086a79e9` | [README](checkpoints/yanwai-v2/README.md) |
| **`yanwai-v1`** | `feature_version=2` | 有符号上下文交互池化 `8h+1`、表情符号特化 token、零正则耦合头 | `56eb190ac10f4f2fe9fa8bc57f846d00eeecd4721ea4141184b175cebbd658b8` | [README](checkpoints/yanwai-v1/README.md) |

---

## `yanwai-v5` 评测快照

- **7 个自然留出测试集**：
  - `ToxiCN` 隐蔽恶意 AUC **`0.7997`**（`25.1% @ 4.3%` FPR）｜`surface_hostile` AUC **`0.8975`**（`balanced` 显性召回 `57.1% @ 2.8%` 良性 FPR；`conservative` `0.6%` 良性 / `0.5%` 转述 FPR）
  - `ToSarcasm` AUC **`0.7979`**（历史新高）
  - `CMMA` 对话反讽 AUC **`0.6598`**（情绪 Acc `59.1%`）
  - `CCAC` 10 个未见话题 AUC **`0.6923`**（`@3% FPR` `11.7%`、`@10% FPR` `29.2%`）
  - `Comment1000` AUC **`0.6197`**（`8.4% @ 3.6%` FPR）｜`CIRON` AUC **`0.7992`**｜`NLPCC` Macro-F1 `0.4830`（Acc `69.0%`）
- **盲测 `event` 与显性/隐性套件（零重叠）**：
  - **Suite H**（22 条隐蔽话术 + 22 条同句良性 + 4 条明骂）：隐蔽敌意 TP **`22/22 (100%)`**、成对胜率 **`22/22`**、反讽 **`14/14`**、明骂误触隐蔽 **`0/4`**。
  - **Suite I**（26 条高隐蔽机制 + 6 组正反语境消歧）：首次达成 **`26/26 (100%)`** 全检出 + **`6/6 (100%)`** 悬崖翻转（`0.997–0.999` vs `0.012–0.020`）。
  - **62 条全维度盲测**：隐性恶意召回 **`33/34 (97.1%)`**、同句善意对照 **`6/7`** 翻转、无脏话显性羞辱/威胁/群体羞辱/网暴/混合攻击精准命中 **`surface_hostile`**，且 49 条非显性用例 **`surface_hostile` 误报 `0/49`**。
- **盲测 Suites A–G 与 11 条红队探针（零重叠）**：
  - Suite A 70 条基础情绪 **`69/70 (98.6%)`** Top-1 / **`70/70 (100%)`** Top-2（`0/70` 误报，极短 `disgust` `6/7`）
  - `G1` 未见群体极性对 **`8/8`** 胜 & **`AUC = 1.000`**（`0/8` 误报）；`C2` **`AUC = 1.000`**；全 18 条安慰 **`0/18` HostFP / `0/18` Anger**；全 14 条盲测明骂隐蔽误报 **`0/14`**；全部 11 条历史红队用例 **`11/11`** 通过。

---

## 项目结构与复现

- [zhtone/gemini_model.py](zhtone/gemini_model.py)：`GeminiToneNet` 网络结构（`feature_version=1..4`）、表情/模式特化 token 预处理、`GeminiPredictor` 推理接口
- [zhtone/gemini_train.py](zhtone/gemini_train.py)：多任务训练、验证选优、Platt 概率校准与单调阈值搜索
- [zhtone/gemini_predict.py](zhtone/gemini_predict.py)：CLI 推理入口
- [zhtone/gemini_contrastive.py](zhtone/gemini_contrastive.py) / [zhtone/gemini_synth.py](zhtone/gemini_synth.py) / [zhtone/yanwai_v2_synth.py](zhtone/yanwai_v2_synth.py) / [zhtone/yanwai_v5_synth.py](zhtone/yanwai_v5_synth.py) / [zhtone/event_synth.py](zhtone/event_synth.py)：零泄漏对比样本与叙事 `event` 合成数据模块
- [scripts/train_gemini_v1.py](scripts/train_gemini_v1.py)：训练启动脚本
- [scripts/eval_gemini_v1.py](scripts/eval_gemini_v1.py) / [scripts/eval_suite_h_events.py](scripts/eval_suite_h_events.py) / [scripts/eval_suite_i_covert.py](scripts/eval_suite_i_covert.py) / [scripts/eval_v5_extended.py](scripts/eval_v5_extended.py)：全量自然测试集与盲测评估脚本

### 复现 `yanwai-v5` 训练

先准备好 `data/raw/` 自然语料与 `data/macbert-base/` 基础编码器，然后执行：

```bash
python3 scripts/train_gemini_v1.py \
  --out artifacts/yanwai-v5-final \
  --feature-version 4 \
  --synth-v5 \
  --with-event \
  --contrastive-repeats 8 \
  --event-repeats 3 \
  --bce-smooth 0.02 \
  --epochs 3 \
  --lr 3e-5
```

后续迭代方向记录在 [ROADMAP.md](ROADMAP.md)，历史基准实现说明保留在 [README-zhtone.md](README-zhtone.md)。
