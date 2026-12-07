# Yanwai Roadmap & Red-Team Backlog

All probes listed below are **strictly held-out evaluation cases** — any future training additions must synthesize novel, zero-overlap general mechanisms rather than training on these probes.

---

## Ultimate Vision: ML + 公益（实时 IM 守护与儿童/青少年社区净化）

言外（Yanwai）的终极目标是接入即时通讯（IM）消息流，对**每一条对方发来的消息进行实时多维打分**（真实底层情绪、反讽、隐蔽敌意、表层显性恶意），并重点服务于**净化青少年与儿童社交社区**——特别是像**小天才（Xiaotiancai）儿童手表社区**等未成年人高频互动生态（如未来有机会达成公益/技术合作）。

### 为什么是「专用小模型」？（ML + 公益的混合优势）
- **传统敏感词过滤失效**：校园与青少年社交中最具伤害性的冷暴力、拉群孤立、当众起哄羞辱、阴阳怪气、造谣试探与非脏话威胁几乎不触发关键词黑名单。
- **端侧可跑 / 云端极低成本**：相比通用大模型，专用小模型（当前约 1.12 亿参数，后续可进一步做 `fp16` / `int8` 量化或蒸馏至更小端侧版本）既支持**端侧本地推理**（保护未成年人聊天隐私、低延迟、免云端调用费），即使部署在云端，单位推理成本与延迟也比大模型低几个数量级，真正具备大规模公益落地的可行性。

---

## Architecture Exploration: 实时 IM 多尺度语境建模（Next Design Session）

接入真实 IM 后，不能只看单条孤立消息，需要系统设计三层语境如何协同输入模型与后端决策：

1. **Long-Term Context（长期关系语境）**
   - 刻画「说话人与接收者一直以来的关系状态」（例如：多年互损的铁哥们 vs 反复排挤嘲笑的同班同学 vs 陌生群友 / 施压长辈）。
   - 研究如何在不撑爆 encoder 长度预算的前提下引入长期信号（如紧凑关系标签/滚动关系画像摘要、历史隐性/显性敌意分数的指数时间衰减记忆）。
2. **Short-Term Context（短期语境 / 当次话题与事情）**
   - 刻画「这句话对应的具体事情与最近几轮对话」（滑动对话窗口、引用回复 `reply-to` 链路、群聊多说话人归属、上一轮情绪与冲突状态）。
3. **Event / Behavioral Context（非纯文本行为事件）**
   - 将 IM 中的结构化行为（群聊当众 `@全体`、反复已读不回/踢群/拉小群、连发多条语音/刷屏、公开点赞嘲讽评论、发图配阴阳文字等）转写或编码为统一 `event` 语境，与 `dialogue` 模式平滑打通。
4. **消息流级判定与端侧部署（Stream Policy & Edge Deployment）**
   - **防误杀策略**：结合多消息时间窗口聚合与长期关系基线，区分「熟人偶发互损玩笑」与「持续性校园霸凌 / 孤立 / PUA」，避免单句误报。
   - **青少年/校园领域适配**：补充校园场景常见隐性霸凌机制（起外号、排挤孤立、借物威逼、朋友圈/空间暗讽、当众起哄）与正常同伴玩笑正反对照。
   - **轻量化落地**：探索 ONNX / CoreML / `int8` 量化与知识蒸馏，验证在端侧手表/手机或超低成本云端服务上的吞吐与精度保持。

---

## Shipped in `yanwai-v5` (`2026-12-07`)

- [x] **Orthogonal `surface_hostile` head (`feature_version=4`)**: Trained jointly on `ToxiCN` explicit abuse + profanity + zero-profanity overt humiliation, threats, public crowd-shaming, harsh work-trashing, and hybrid opener+insult attacks (`ToxiCN` `surface_hostile` AUC `0.8975`, `0/49` surface FP on non-surface blind cases).
- [x] **Earthy / crude hyperbolic sarcasm vs direct vulgarity**: `豆子 -> 变成化石` (`0.902(T)`) & `豆子 -> 变成屎` (`0.635(T)`, `surf=0.051(F)`) both cleanly pass.
- [x] **High-prior resignation / martyrdom idioms + past-trauma support disambiguation**: `C3c` (`0.013`), `D1c` (`0.012`), `我习惯了，没事` benign (`0.021`) all flip cleanly to `False`.
- [x] **Warm-body-language polite pigeonholing & smiling unpaid workload-dumping**: `B2` (`0.998`), `B3 能者多劳` (`0.998`) fixed; **Suite I** achieved **`26/26 (100%)`** + `6/6` context flips.
- [x] **Calm non-sarcastic covert manipulation in `dialogue` mode**: `replies.json` dialogue recall rose `6/9 -> 8/9` (`#2` `0.787(T)`, `#6` `0.677(T)`).

---

## Next Up: `yanwai-v6` Model Backlog (from 62-case `replies-v5-proper.json` blind audit)

### 1. Everyday Benign Event Negative Pool (`event` mode false-positive reduction)
- **Observed pattern** on `yanwai-v5`:
  - `dialogue` mode handles everyday benign turns cleanly (`G1` sincere apology `0.227(F)`, `G4` polite refusal `0.114(F)`), and `G2` warm support in `event` scored `0.015(F)`.
  - However, the dedicated `event` hostility head (`host_head[1]`) still over-triggers on several everyday non-hostile events even when the emotion head already predicts high `neutral`:
    - Constructive fact-based critique (`G3`: `neutral=0.624`, `impl=0.976(T)`)
    - Genuine comfort after failure (`G7`: `neutral=0.885`, `impl=0.595(T)`)
    - Lighthearted self-deprecation (`G6`: `impl=0.785(T)`)
    - Mutual friendly teasing between close friends (`G5`: `impl=0.993(T)`)
    - Genuine well-meaning `"我是为你好"` with explicit consent + practical help offer (`F3`: `impl=0.998(T)`)
    - Caring fatigue check-in mentioning irritability/staying up late (`B1c`: `neutral=0.610`, `impl=0.738(T)`)
- **Root cause**: `host_head[1]` only sees `event_synth` (`566` train rows), where most negatives are paired praise/workplace controls rather than diverse everyday benign scenarios (objective error correction, post-failure comfort, self-deprecating humor, mutual banter, consent-first sincere care).
- **v6 direction**: Add a large, diverse zero-leakage **Everyday Benign Events** negative pool (`~120+` rows across objective critique, comforting after setbacks, self-deprecation, warm mutual banter, consent-first concern, and practical help) so `host_head[1]` stops equating negation words (`不对/不行/没过`) or familiar phrases with hostility when context is clearly benevolent.

### 2. Remaining `surface_hostile` Sub-Categories
- **Observed pattern** on `yanwai-v5`:
  - Caught `A1/A2/A3/A4/A10/F1/F2` cleanly at `balanced` (`0.522–0.886`) and `A5/A6/A9` at `sensitive` (`0.309–0.342`), while `F4` (long polite disclaimer prefix + single tail slur `"你就是个废物"`) stayed at `surf=0.101` and `A7` (overt regional discrimination `"穷山恶水出刁民"`) routed only to `implied_hostility=0.836`.
- **v6 direction**:
  - Add zero-leakage **overt cursing / malediction** (`不得好死 / 遭报应` class), **blatant overt gender/regional discrimination** (distinguished from subtle covert stereotyping), and **long polite disclaimer + blatant tail slur** (`F4` structure) to `surface_hostile=1`.

---

## Open-Source Landscape & External Benchmarks（同方向研究与基准调研）

### 1. 同方向开源模型与工具对照

| 项目 / 模型 | 规模 / 开源情况 | 核心能力 | 与 **言外（Yanwai）** 的差异 |
| :--- | :--- | :--- | :--- |
| **COLDETECTOR**（清华 EMNLP，`roberta-base-cold`） | ~110M，开源 | 中文冒犯性语言二分类（偏向群体偏见、明骂、部分隐蔽冒犯） | 最接近我们量级的中文基线，但**只做单句二分类**；无反讽、无 7 维底层情绪、无多轮对话/叙事语境。 |
| **Qwen3Guard**（阿里通义，`Gen` + `Stream`） | 0.6B / 4B / 8B，开源 | 中文原生支持极强（119 语种），分 Safe / Controversial / Unsafe，支持 token 级流式检测 | 定位是 **AI 通用安全护栏**（涉政/暴力/越狱/色情等），不解耦「底层情绪 + 反讽 + 隐蔽人际操控」，最小 0.6B 也比我们重 5 倍以上。 |
| **ShieldGemma / WildGuard** | 2B–9B，开源 | 通用安全策略分类（仇恨、骚扰、危险内容） | 以英文安全策略为主，对中文阴阳怪气、人情施压与谐音梗适配弱。 |
| **Detoxify / Perspective API** | 轻量开源 / 闭源 API | 英文为主的评论区毒性、侮辱、身份攻击打分 | Perspective 闭源且数据需出境；二者均偏单句表面毒性，难以处理中文语境依赖型隐蔽敌意。 |
| **TOSPrompt / CTSD 模型 / SarcNet** | BERT 级，开源代码 | 专注中文话题反讽、抖音短评反讽、图文多模态反讽 | **单任务反讽模型**，未联合显性/隐性敌意与真实底层情绪，也不面向 IM 关系语境。 |

- **生态位小结**：目前开源界明显分化为两极——一端是「只看单句、偏显性/关键词」的轻量分类器（`COLDETECTOR`、`Detoxify`），另一端是「偏 AI 广义合规、体积偏大」的 LLM 护栏（`Qwen3Guard`、`ShieldGemma`）。**百兆级端侧可跑、同时解耦「真实底层情绪 + 反讽 + 隐蔽人际操控 + 表层显性恶意」并支持多语境消歧的中文专用模型仍处于稀缺空白**。

### 2. 公开 Benchmark 地图

#### A. 中文网暴 / 隐蔽敌意 / 对抗绕过（最贴近 IM 与青少年社区守护）
- **[STAIR-BUPT/SCCD](https://github.com/STAIR-BUPT/SCCD)（北邮，COLING）** — **优先外部零样本盲测集**：会话级（Session-based）中文网络欺凌数据集，含 677 个完整微博讨论串（~52.3% 含网暴，带低/中/高严重度分级）；评论级同时标注是否网暴、**显性 vs 隐性（`explicit`/`implicit`）**、**反讽（`sarcasm`）**与攻击目标类型，与 `yanwai-v5` 多头输出几乎 1:1 对齐。
- **[Social-AI-Studio/ToxiCloakCN](https://github.com/Social-AI-Studio/ToxiCloakCN)（EMNLP）** — **青少年过滤绕过鲁棒性必测**：基于 ToxiCN 构造的中文对抗伪装基准，系统评测**谐音字替换、拆字、Emoji 替代**等常见规避手段。
- **CHNCI（Chinese Cyberbullying Incident Dataset）**：按完整网暴事件组织的数十万条中文评论，侧重事件级上下文。
- **[shenmeyemeifashengguo/STATE-ToxiCN](https://github.com/shenmeyemeifashengguo/STATE-ToxiCN)（ACL Findings）**：ToxiCN 片段级升级版，抽取「攻击目标—论点—黑话—群体」四元组。
- **COLD（清华 EMNLP）/ CDial-Bias（清华）/ SWSR**：分别覆盖通用中文冒犯（3.7 万句）、**中文多轮对话社会偏见与隐蔽毒性**、微博隐性性别歧视。

#### B. 中文反讽与情绪基准
- **已接入评估与训练体系（7 个）**：`ToxiCN`、`CMMA`、`CCAC 2024`、`ToSarcasm`、`CIRON`、`Comment1000`、`NLPCC 2013–2014`。
- **后续可关注扩展**：`CTSD`（抖音短评反讽，贴近青少年网络口语）、`SarcNet`（中英多模态图文反讽，适用于未来 IM「表情包 + 配文」跨模态冲突场景）。

#### C. 国际前沿：对话级预警 & 青少年聊天基准
- **Conversations Gone Awry + ConvoKit（康奈尔大学）**：追踪连续多轮对话的礼貌度滑坡与互动张力，**提前预测正常对话是否即将「脱轨」演变为人身攻击**，直接启发 IM 消息流级趋势预警设计。
- **SynBullying（2025/2026）**：面向青少年 IM 聊天记录的多标签欺凌数据集，区分施暴者、受害者与旁观者/支持者角色。
- **Implicit Hate Corpus / SBIC / ToxiGen**：英文隐蔽仇恨与隐含社会偏见三大标杆基准。
- **GaslightingBench / SpeechLLM-Gaslighting**：现有基准多侧重评估 LLM 是否易受煤气灯操控；面向**人与人日常煤气灯/冷暴力/被动攻击**的公开中文模型依然极度稀缺。

### 3. 基于调研的可落地行动项
- [ ] **外部纯盲测摸底（严格不进训练集）**：拉取 `STAIR-BUPT/SCCD` 与 `Social-AI-Studio/ToxiCloakCN`，对 `yanwai-v5` 跑一次零样本外部评测，量化真实网暴讨论串水位及谐音/拆字/Emoji 伪装下的鲁棒性短板。
- [ ] **IM 消息流趋势聚合**：在 `Long-Term + Short-Term + Event` 语境建模之外，借鉴 `Conversations Gone Awry` 范式，引入轻量「会话升温 / 持续孤立趋势聚合」机制，压低单句熟人玩笑误杀，同时稳定捕捉持续性校园隐性欺凌。
- [ ] **手表/端侧轻量化落地**：在当前 `fp32`（`427 MB`）基础上，推进 **ONNX + INT8 量化（~110 MB）**，并探索以 `yanwai-v5/v6` 为教师模型**蒸馏至 4–6 层端侧小编码器（20–40 MB）**。
