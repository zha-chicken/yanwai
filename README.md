# 言外 (Yanwai) — Chinese Underlying Emotion, Sarcasm, Implied & Surface Hostility

**言外 (Yanwai)** 是一个纯神经网络驱动的中文言外之意、隐蔽敌意与表层攻击联合识别模型（**零正则后处理规则、零测试集泄漏**），联合预测：

1. **7 维真实底层情绪**（`neutral`、`joy`、`sadness`、`anger`、`fear`、`disgust`、`surprise`）：预测说话人的真实底层情绪与态度，而非反讽时的字面情绪。
2. **反讽 / 阴阳怪气（`sarcasm`）**：覆盖单句、社交评论、多轮对话、微博反讽与叙事事件场景。
3. **隐蔽敌意（`implied_hostility`）**：严格限定为**隐蔽式攻击/操控**（阴阳夸赞、被动攻击、煤气灯/DARVO、道德绑架、冷暴力退让、借题发挥、造谣试探、校园隐性孤立等）。
4. **表层显性恶意（`surface_hostile`）**：独立识别直接脏话辱骂、无脏话当面人身羞辱、威胁恐吓、当众起哄羞辱与直白霸道呵斥，并与 `implied_hostility` 结构正交解耦；在 `v7`（`feature_version=8`）中升级为**纯回复池化明骂头（Reply-Pure Surface Hostility）**，彻底消除长社交原帖的话题连坐污染。

### 当前主力版本（`2026-12-10`）
- **云端旗舰主力**：**`yanwai-v7`**（24 层 `chinese-roberta-wwm-ext-large`，`343.7M`，`feature_version=8` — [checkpoints/yanwai-v7/README.md](checkpoints/yanwai-v7/README.md)）
- **端侧 / 轻量主力**：**`yanwai-v7-lite`**（12 层 `chinese-macbert-base`，`116.4M`，比 `v6` 更轻 — [checkpoints/yanwai-v7-lite/README.md](checkpoints/yanwai-v7-lite/README.md)）
- **隐性网暴 / 零误报专精备选**：**`yanwai-v7-macbert-large`**（24 层 `chinese-macbert-large`，`343.7M` — [checkpoints/yanwai-v7-macbert-large/README.md](checkpoints/yanwai-v7-macbert-large/README.md)）
- **上代经典稳定版**：**`yanwai-v6`**（12 层 `chinese-macbert-base`，`118.5M`，`feature_version=5` — [checkpoints/yanwai-v6/README.md](checkpoints/yanwai-v6/README.md)）

---

## 模型来源与架构演进

言外（Yanwai）延续了 [ZHTone](README-zhtone.md) 对中文情绪、反讽与隐含敌意的研究。早期 ZHTone 使用阿里巴巴（ModelScope `iic`）发布的 4 层 StructBERT Chinese Tiny；从 `yanwai-v1` 到 `yanwai-v7`，言外系列采用端到端全神经网络多任务路线：

- **预训练底座**：基于哈工大讯飞联合实验室（HFL）发布的 [Chinese RoBERTa-WWM-Ext-Large](https://huggingface.co/hfl/chinese-roberta-wwm-ext-large)（`yanwai-v7`，24 层 `343.7M`）与 [Chinese MacBERT Base / Large](https://huggingface.co/hfl/chinese-macbert-base)（`yanwai-v7-lite` 12 层 `116.4M` / `yanwai-v7-macbert-large` 24 层 `343.7M` / `yanwai-v6` 12 层 `118.5M`），在词表基础上补充 11 个表情与 `[MODE_EVENT]` 特化 token，并原生支持开源 Unicode CLDR 中文 Emoji 语义线性化（`zhtone/cldr_emoji_zh.json`）。
- **`feature_version=8` 核心架构突破（100% 向后兼容 `v1–v6`）**：
  1. **原生神经网络拼音嵌入（`zhtone/phonetic.py`）**：将词表中 `14,644` 个汉字拆解为 `(声母, 韵母, 声调)` 查找表，作为 PyTorch buffer 内置于 `model.safetensors`（**推理零外部词典依赖、O(1) 查表**），通过可学习门控残差与 25% 训练期声调 Dropout 注入词向量层，原生增强未见跨声调谐音抗绕过能力。
  2. **纯回复表层明骂头（Reply-Pure Surface Hostility）**：`surf_proj` 严格仅读取回复本身的 `[r_mean, r_attn, r_max]` 池化特征，隔绝热议长原帖的话题污染；而上游情绪主干 `att_proj`、反讽头、隐蔽敌意 3 领域独立头 `[standalone, social/dialogue, event]` 与最终情绪头继续保留完整的双向回复-上下文跨注意力交互（`r_attn` / `c_cross`）。
  3. **多样本 Dropout（5-mask MSD）+ 动态 12/24 层 LLRD + 权重空间 EMA（`0.998`）+ 半轮验证**。

训练共使用 7 个公开中文语料——NLPCC 2013–2014 微博情绪分类、CMMA 中文影视对话、CCAC 2024 与 ToSarcasm 话题–评论社交反讽、CIRON 微博反讽、Comment1000 独立短评反讽以及 ToxiCN 隐式/显式/通用攻击标注——并补充经严格零泄漏审计（[`scripts/audit_v6_leakage.py`](scripts/audit_v6_leakage.py)）的多语境同句对照语料（含 `event` 叙事、校园群聊隐蔽排挤、非脏话个人攻击、好友善意互损与真诚自嘲）。模型输出的概率用于刻画文本在给定语境下可能传达的语气倾向，不能据此直接断定说话人的真实意图。

---

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 下载模型权重（托管于 GitHub Releases）

全部历史与最新存档点（`yanwai-v1` ~ `yanwai-v7`、`yanwai-v7-lite`、`yanwai-v7-macbert-large`）的权重包均托管在本仓库的 GitHub Releases 中。

在仓库根目录执行（需已登录 `gh`）：

```bash
# 下载最新 24 层旗舰主力版本 yanwai-v7（默认，1.2 GB）
./scripts/download_checkpoints.sh yanwai-v7

# 或下载 12 层端侧轻量主力版本 yanwai-v7-lite（412 MB，116.4M 参数）
./scripts/download_checkpoints.sh yanwai-v7-lite

# 或下载上代 12 层经典稳定版 yanwai-v6 / 24 层隐性专精版 yanwai-v7-macbert-large
./scripts/download_checkpoints.sh yanwai-v6
./scripts/download_checkpoints.sh yanwai-v7-macbert-large
```

也可以手动下载校验并解压：

```bash
gh release download yanwai-v7 -p 'yanwai-v7.tar.gz' -p 'SHA256SUMS.txt'
shasum -a 256 -c SHA256SUMS.txt --ignore-missing
tar -xzf yanwai-v7.tar.gz
```

### 3. CLI 推理示例

支持 5 种 `--domain`：`standalone`、`social`、`dialogue`、`weibo-irony`、`event`（提供 `--context` + `--event` 时自动选择 `event`，提供 `--previous` 时默认 `social`）。  
支持 3 档 `--profile`：`conservative`、`balanced`（默认）、`sensitive`。

```bash
# 1) 无脏话表层显性恶意（surface_hostile=true, implied_hostility=false）
python3 checkpoints/yanwai-v7/predict.py \
  --context '同事在多人会议上否定了你的方案，你刚解释完数据依据，对方不等你坐下，当众嗤笑、指着你说' \
  --event '就你这脑子也想做项目？回家照照镜子吧。'

# 2) 叙事事件模式（event）：同一句话在不同上下文中的正反消歧
python3 checkpoints/yanwai-v7/predict.py \
  --context '亲戚反复干涉你的婚恋和工作，你明确表达被冒犯后，对方情绪激动地继续指责你不懂事并说' \
  --event '我说这些可能不讨喜，但我不能不说。'

python3 checkpoints/yanwai-v7/predict.py \
  --context '导师在复盘会上认真帮你指出论文实验设计的漏洞，并给出具体的修改方案，温和地说' \
  --event '我说这些可能不讨喜，但我不能不说。'

# 3) 多轮/双人对话模式（dialogue）
python3 checkpoints/yanwai-v7/predict.py \
  '你这人真有意思' \
  --previous '你卖我假货说话还这么理直气壮的啊' \
  --domain dialogue

# 4) 端侧轻量版推理（yanwai-v7-lite）
python3 checkpoints/yanwai-v7-lite/predict.py \
  --context '你刚和你的女朋友分手' \
  --event '你和她感情真好啊'

# 5) 实时 IM 多尺度流式保护演示（小天才儿童手表 5 场景流）
python3 scripts/demo_im_stream.py --model checkpoints/yanwai-v7
```

### 4. Python API

```python
from zhtone.gemini_model import GeminiPredictor

pred = GeminiPredictor("checkpoints/yanwai-v7")  # 或 "checkpoints/yanwai-v7-lite"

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

| 存档点 | 架构与规模 | 核心升级与亮点 | Weights SHA-256 | 说明文档 |
| :--- | :---: | :--- | :--- | :--- |
| **`yanwai-v7`** ⭐ | `fv=8` · `343.7M` (`RoBERTa-L`) | **24 层云端旗舰**：Reply-Pure 明骂头 + 原生拼音残差 + EMA `0.998`；`SCCD social` **`0.8673` (`AP 0.7055`, `BalF1 58.3%`, `Implicit 0.7786`, `Session 0.9725`)**、`C1000 0.6839`、`CIRON 0.8673`、`CCAC 0.7116`、`Suite J 14/14`、`comp 0.7232` | `e27d75dad25d8a59aa6bc4af0ed4a808a68c2f4face9c996d4b01a4263384940` | [README](checkpoints/yanwai-v7/README.md) |
| **`yanwai-v7-lite`** ⭐ | `fv=8` · `116.4M` (`MacBERT-B`) | **12 层端侧/手表主力**（比 `v6` 轻 2.1M）：`ToxiCloakCN` 净文本/谐音 `BalF1` **`76.6% / 59.6% / 55.1%`**（+3.6~4.5pt）、`SCCD Implicit 0.7675`、`Suite A 70/70`、18 安慰 **`0/18`**、62 盲测 **`0/15` 良性误报** | `5c890a87ac206b49da014ffacafdb3b6a781eb65a4551174094b9014e9e18e22` | [README](checkpoints/yanwai-v7-lite/README.md) |
| **`yanwai-v7-macbert-large`** | `fv=8` · `343.7M` (`MacBERT-L`) | **24 层隐性/零误报专精**：单模型历史最高 `SCCD Implicit` **`0.7839`**、`Suite H 22/22 (AUC=1.000, 0 FP)`、`Suite J 14/14`、62 盲测 `0/15` 误报、单句最低 `FPR 3.49%`、`NLPCC 0.5082`、`CMMA Sarc 0.6738` | `316e100847bfb42a8e337053a615a370b2e8bac5ccc934b4d24722aff0eeabc0` | [README](checkpoints/yanwai-v7-macbert-large/README.md) |
| **`yanwai-v6`** | `fv=5` · `118.5M` (`MacBERT-B`) | 上代 12 层经典稳定版：`max_len=224` + `r_attn/c_cross` + 上游 `att_proj` + 3 领域敌意头 + Noisy-OR；`SCCD social 0.8643`、`ToxiCloakCN emoji 0.9097`、62 盲测 `34/34 & 0/15 FP` | `86ed72ceacadb8625f1a7ba2482f1066769d88fff8eea6016febce14f966cc14` | [README](checkpoints/yanwai-v6/README.md) |
| **`yanwai-v6-exp`** | `fv=5` · `118.5M` | 实验预览版：首次将零样本 `SCCD social_thread` 推上 `0.8646`（`Implicit 0.7731`） | `ed1b0a76d647ea1d0c6d00e98e9d6e72006f88a1cf05927622f192c8bb968ab3` | [README](checkpoints/yanwai-v6-exp/README.md) |
| **`yanwai-v6-pre`** | `fv=4` · `111.9M` | 根治 `social_thread` 上下文传染误报（FPR `33.0% -> 4.7%`）、引入 CLDR 中文 Emoji 线性化与 62 例盲测良性误报清零 | `926a449dbe4ad386160fde7fdd5b53c9bdc1b7de38333aa175f8fdd03fbfc0e1` | [README](checkpoints/yanwai-v6-pre/README.md) |
| **`yanwai-v5`** | `fv=4` · `111.9M` | 全谱系正交 `surface_hostile`（脏话 + 无脏话羞辱/威胁/群体起哄）；Suite I 首次 **`26/26 (100%)`**、`ToSarcasm 0.7979` | `0dcc2e3f6cc5ed33f7243f5587a87045ed678be290ae0904381e1c7f97772aed` | [README](checkpoints/yanwai-v5/README.md) |
| **`yanwai-v5-pre`** | `fv=4` · `111.9M` | 首个 `surface_hostile` 预览版；`ToxiCN 0.8063 / 0.8989`、`CIRON 0.8521` | `d767cbdc0e684ef440e8bd1112b2bca1c2a6125dbfd2bc02a5567c7007e768f3` | [README](checkpoints/yanwai-v5-pre/README.md) |
| **`yanwai-v4`** | `fv=3` · `109.2M` | 从头统一训练消除漂移 + 高隐蔽机制扩充 + 温情安慰零误报校准 | `ed6b01cacf94e94ecf8f06c1a0fb783b8068a9e7f73d56931fc9c4862f1d0113` | [README](checkpoints/yanwai-v4/README.md) |
| **`yanwai-v3`** | `fv=3` · `109.2M` | 新增叙事 `event` 模式（`[MODE_EVENT]` + 独立事件反讽/敌意头） | `bc5461e85d45219cd27f694edc9a08f33d0fa53f12c131a15d7dc5558c4743eb` | [README](checkpoints/yanwai-v3/README.md) |
| **`yanwai-v2`** | `fv=2` · `109.2M` | 强化双边争执反讽、反讽感谢底层情绪、群体偏见极性对 + `bce_smooth=0.02` | `a69420da2c764e884fb4979703f15fd7410a073f146cef30d10539d6086a79e9` | [README](checkpoints/yanwai-v2/README.md) |
| **`yanwai-v1`** | `fv=2` · `109.2M` | 有符号上下文交互池化 `8h+1`、表情符号特化 token、零正则耦合头 | `56eb190ac10f4f2fe9fa8bc57f846d00eeecd4721ea4141184b175cebbd658b8` | [README](checkpoints/yanwai-v1/README.md) |

---

## `yanwai-v7` 与 `yanwai-v7-lite` 评测快照（对比 `yanwai-v6`）

- **外部零样本网暴基准 `STAIR-BUPT/SCCD`（COLING 2025，`38,999` 条真实微博评论 / `677` 串讨论，0% 泄漏）**：
  - `yanwai-v7`（24L）：`social_thread` 全网暴 AUC **`0.8673`**（`AP 0.7055`, `Best F1 0.6652`）、显性 `0.8794`（`surf 0.8637`）、隐性网暴 **`0.7786`**（`Best F1 0.2242`）、平衡档 F1 **`58.3%`**（`+4.5pt` vs `v6`）、个人/群体攻击平衡召回 **`43.6% / 55.2%`**（`+4.0 / +9.1pt`）、整串讨论判别 **`0.9725` AUC / `0.9246` F1**；单句 `standalone` AUC **`0.8601`**（`AP 0.7001`, `FPR 4.2%`）。
  - `yanwai-v7-macbert-large`（24L）：隐性网暴单模型历史最高 **`0.7839`**（`+2.32pt`），单句最低误报 **`3.49%`**。
- **外部对抗绕过基准 `ToxiCloakCN`（EMNLP 2024，严格梯度未见切片 `N=1,149`）**：
  - `yanwai-v7`：`base_clean` **`0.9268`**（`Best F1 89.4%`）、`homo_keyword` `0.8639`（`BalF1 57.0%`, `ASR 36.2%`）、`homo_full` **`0.8220`**（`select+cal 0.8333`）。
  - `yanwai-v7-lite`（12L 轻量）：`base_clean` 平衡 F1 **`76.6%`（+3.6pt）**、`homo_keyword` 平衡 F1 **`59.6%`（+4.1pt）**、`homo_full` **`0.8221` AUC / `55.1%` F1（+4.5pt）**。
- **7 个自然留出测试集 & 盲测套件（0 重叠）**：
  - `yanwai-v7`：验证综合分 **`0.7232`**、`CCAC 0.7116`、`Comment1000 0.6839`（+3.87pt）、`CIRON 0.8673`（+2.84pt）、`CMMA Sarc 0.6641`（Acc `64.8%`）、`Suite G1 AUC=1.000`、`Suite J 14/14`、62 例盲测 `surf 9/13 | cov 34/34 | non-surf FP 0/49`、小天才 IM 5 场景流全场最佳。
  - `yanwai-v7-lite`：`Suite A 70/70 (100%, 0 FP)`、全 18 条安慰 **`0/18`**、`Suite H 22/22`、`Suite I 24/26 (92.3%)`、62 例盲测 **`cov 34/34 | ben_fp 0/15 (0%) | non-surf FP 0/49`**。

---

## 项目结构与复现

- [zhtone/gemini_model.py](zhtone/gemini_model.py)：`GeminiToneNet` 网络结构（`feature_version=1..8`）、Reply-Pure 明骂头、原生拼音残差、CLDR Emoji 线性化与 `GeminiPredictor` 推理接口
- [zhtone/phonetic.py](zhtone/phonetic.py)：MIT `data/pinyin.txt` 声母/韵母/声调词表映射器（内嵌为模型 buffer，零运行时依赖）
- [zhtone/gemini_train.py](zhtone/gemini_train.py)：多任务训练、12/24 层动态 LLRD、权重 EMA、半轮验证、Noisy-OR 联合损失、Platt 校准与单调阈值搜索
- [zhtone/stream_engine.py](zhtone/stream_engine.py) & [scripts/demo_im_stream.py](scripts/demo_im_stream.py)：实时 IM 四层多尺度流式保护引擎与 5 场景演示（[架构文档](docs/IM-STREAM-ARCHITECTURE.md)）
- [zhtone/yanwai_v7_synth.py](zhtone/yanwai_v7_synth.py) / [zhtone/yanwai_v6_synth.py](zhtone/yanwai_v6_synth.py) / [zhtone/yanwai_v5_synth.py](zhtone/yanwai_v5_synth.py) / [zhtone/event_synth.py](zhtone/event_synth.py)：零泄漏对比语料与叙事 `event` 合成模块
- [scripts/train_gemini_v1.py](scripts/train_gemini_v1.py) / [scripts/audit_v6_leakage.py](scripts/audit_v6_leakage.py)：训练启动与零泄漏审计脚本
- [scripts/eval_external_benchmarks.py](scripts/eval_external_benchmarks.py) / [scripts/eval_gemini_v1.py](scripts/eval_gemini_v1.py) / [scripts/eval_suite_h_events.py](scripts/eval_suite_h_events.py) / [scripts/eval_suite_i_covert.py](scripts/eval_suite_i_covert.py) / [scripts/eval_v5_extended.py](scripts/eval_v5_extended.py)：外部零样本与全量内部盲测评估套件

### 复现 `yanwai-v7` / `yanwai-v7-lite` 训练

准备好 `data/raw/`、`data/pinyin.txt` 及预训练底座（`data/roberta-large` 或 `data/macbert-base`），先通过零泄漏审计，再执行训练：

```bash
# 0. 零泄漏审计（全部自然测试集 / SCCD / ToxiCloakCN / 盲测套件均为 0 重叠）
python3 scripts/audit_v6_leakage.py --synth-v7

# 1. 复现 24 层旗舰主力 yanwai-v7 (RoBERTa-Large, feature_version=8)
python3 scripts/train_gemini_v1.py \
  --base data/roberta-large \
  --out artifacts/yanwai-v7 \
  --feature-version 8 --ema 0.998 --eval-half-epoch \
  --head-dim 384 --dropout 0.24 --weight-decay 0.035 --head-lr-mult 4.5 \
  --max-len 224 --synth-v7 --social-boost --with-event --cldr-emoji \
  --ctx-invariance --homophone-aug --llrd 0.93 \
  --contrastive-repeats 10 --event-repeats 16 --bce-smooth 0.02 \
  --epochs 3 --batch-size 64 --lr 1.8e-5 --seed 42

# 2. 复现 12 层端侧轻量主力 yanwai-v7-lite (MacBERT-Base, feature_version=8)
python3 scripts/train_gemini_v1.py \
  --base data/macbert-base \
  --out artifacts/yanwai-v7-lite \
  --feature-version 8 --ema 0.998 --eval-half-epoch \
  --head-dim 384 --dropout 0.20 --weight-decay 0.02 --head-lr-mult 5.0 \
  --max-len 224 --synth-v7 --social-boost --with-event --cldr-emoji \
  --ctx-invariance --homophone-aug --llrd 0.92 \
  --contrastive-repeats 10 --event-repeats 16 --bce-smooth 0.02 \
  --epochs 3 --batch-size 64 --lr 3e-5 --seed 42
```

完整迭代历程、消融复盘与后续小天才手表端侧蒸馏规划见 [ROADMAP.md](ROADMAP.md)，历史基准实现保留在 [README-zhtone.md](README-zhtone.md)。
