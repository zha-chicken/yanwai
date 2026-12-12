# Yanwai Real-Time IM Multi-Scale Context Architecture（实时 IM 多尺度语境守护架构）

> **Ultimate Vision（ML + 公益）**：以百兆级（及后续端侧蒸馏至 20–40 MB）专用中文语用小模型为核心，接入即时通讯（IM）消息流，对**每一条对方发来的消息进行实时多维打分**，重点服务于净化儿童与青少年社交社区（如**小天才儿童手表社区**等未成年人高频互动生态），实现**低成本、低延迟、高隐私、抗绕过、少误杀**的校园/网络隐性欺凌守护。

---

## 1. 核心设计原则（由外部盲测硬数据反推）

本架构并非纸上谈兵，而是直接建立在 `2026-12-08` 对 `yanwai-v5` 的纯外部零样本盲测（`SCCD` + `ToxiCloakCN`）与机理诊断之上：

1. **小模型逐条打分 + 会话级聚合 = 极高性价比**
   - `yanwai-v5`（未量化 `fp32`）在消费级 Apple MPS 上吞吐 **`669 msg/s`（`~1.5 ms/条`）**；
   - 在完全未见过的 `SCCD`（677 个真实微博讨论串）上，仅靠零样本会话级聚合即达 **ROC-AUC `0.9485` / Best F1 `0.8980`**。
2. **铁律：严防「上文情绪传染」（Context Bleeding）**
   - 诊断证明：将长篇/高火药味上文直接拼给当前 `v5` 的 `implied_hostility` 头，会让正常路人短回复（如 `"当然啦"`）的误报率从 `2.7%` 飙升至 `30.0%`（与原帖隐蔽敌意分正相关 `r = +0.347`）。
   - **架构解法**：
     - **模型外**：短上下文严格裁剪、优先挂载直接 `reply-to` 对象而非整屏无关长文，并引入**独立锚点对照（Standalone Anchor）**与长期关系/互惠对称性调节；
     - **模型内（`v6` 必做）**：在训练期补齐「高火药味/长篇上文 + 无辜简短正常回复 → `host=0`」反传染负样本与 `social/dialogue` 独立校准。
3. **青少年抗绕过：消灭 Emoji 盲区与谐音漏洞**
   - `v5` 原 `normalize_text()` 粗暴删除 10 个固定表情之外的所有 Emoji，且把 `🐶` 误归为玩笑向 `[EMO_DOGE]`；
   - 仅改用标准 Unicode CLDR 简体中文 Emoji 语义转写（**零重训、零脏话规则**），即可在 `ToxiCloakCN` 未见切片上直接追回 **64% 的 AUC 掉点与 59.4% 的逃逸样本**；剩余 ~40% 谐音谜语与文字同音替换通过 `v6` 训练期通用随机同音增强统一治理。
4. **绝不靠单句误杀熟人玩笑，靠「多尺度 + 不对称性 + 受害者情绪」区分互损与霸凌**
   - 言外不仅输出敌意，还输出 **7 维真实底层情绪**（`neutral/joy/sadness/anger/fear/disgust/surprise`）。
   - **铁哥们互损** = 双向对称（$u \leftrightarrow v$ 都有玩笑）+ 积极情绪高 + 受害者无退缩/悲伤/恐惧 + 无排挤行为事件；
   - **校园霸凌/孤立** = 单向不对称（$u \to v \gg v \to u$）或**多人围攻同一目标**（$\sum_u H_{u \to v}$）+ 受害者负面情绪/沉默 + 持续多轮/多天累积或排挤事件。
5. **零正则硬编码规则 & 端侧隐私最小化**
   - 每条消息的语义/情绪/反讽/敌意全部由神经网络产出，外层流式引擎仅负责**语境组装、时间衰减状态机与数学趋势聚合**；
   - 长期关系记忆只存**紧凑数值摘要（每对联系人 ~64 字节浮点数）**，**不长期留存儿童原始聊天原文**。

---

## 2. 端到端系统总览（4 层实时消息流架构）

```mermaid
flowchart LR
    subgraph Ingress["IM 消息与事件流入"]
        M["文本消息<br/>sender u, channel c, reply_to, @mentions, ts"]
        E["非文本行为事件<br/>踢群 / @全体 / 拉小群 / 刷屏 / 已读不回"]
    end

    subgraph L0["Layer 0: 标准输入归一化"]
        N["NFKC Enclosed CJK +<br/>Unicode CLDR 中文 Emoji 转写<br/>(保留核心情绪 token, 拆离 🐶)"]
    end

    subgraph State["双尺度记忆库（端侧隐私安全）"]
        ST["Layer 2: Short-Term 通道滑窗<br/>近 K=12 条 / 15min + reply_to 关系图"]
        LT["Layer 3: Long-Term 关系画像<br/>每对 (u -> v) 仅存 ~64B 衰减统计量"]
    end

    subgraph L1["Layer 1: 言外神经网络打分器 (Yanwai)"]
        Y["Yanwai Compact Encoder (112M -> 20-40M)<br/>7 维底层情绪 | 反讽 | 隐蔽敌意 | 表层显性恶意"]
    end

    subgraph L4["Layer 4: 流式趋势与守护决策引擎"]
        P["4 维风险融合:<br/>1. Acute 显性直击<br/>2. Episode 会话升温/Top-K 聚合<br/>3. Asymmetry 单向不对称 & 多人围攻<br/>4. Chronic 跨天慢炖累积"]
        A["4 级非侵入守护动作<br/>L0 CLEAR / L1 WATCH /<br/>L2 GENTLE_NUDGE / L3 PROTECT_ALERT"]
    end

    M --> N
    E --> ST
    N --> ST
    ST -->|"紧凑目标句 + 直接 reply-to / Event 语境"| Y
    Y -->|"每条消息多维概率 + 受害者情绪更新"| ST
    Y -->|"指数衰减更新 H_uv, W_uv, 互惠度"| LT
    ST --> P
    LT --> P
    Y --> P
    P --> A
```

---

## 3. 四大核心层详细设计

### Layer 0：抗绕过标准输入归一化（Input Normalization）
1. **Enclosed CJK 优先归一化**：在字符过滤前先对 `U+1F200–U+1F2FF`（如 `🈵→満`、`🈶→有`、`🈚→無`）执行 `unicodedata.normalize("NFKC", ...)`，避免被当作高位字符误删。
2. **Unicode CLDR 开源中文 Emoji 转写**：
   - 保留强语用表情特殊 token（`🙂/[微笑]` → `[EMO_IRONIC_SMILE]`、`🙄/[白眼]` → `[EMO_ROLL_EYE]`、`[狗头]/[doge]/🙃` → `[EMO_DOGE]` 等）；
   - 将 **`🐶` 从 `[EMO_DOGE]` 剥离**，与其余所有未映射 Emoji 一同按标准开源 **Unicode CLDR `zh` 短名**线性化（如 `🐶→狗`、`🔪→刀`、`🐔→鸡`、`👩👊→女人握拳`），彻底消除 `[UNK]` 与删字符盲区。
3. **无状态、零词表规则**：完全基于 Unicode 国际标准字符名，不包含任何自定义敏感词/黑名单词典。

---

### Layer 1：单消息神经网络打分与紧凑语境装配（Per-Message Neural Scorer）

#### A. `MAX_LEN = 160` 紧凑 Token 预算分配
绝不把整段群聊历史裸拼进 `previous`，严格按优先级切分：
- **Segment A（`types=0`，目标消息）**：保留 `48–80` tokens（头尾保留 `clip_head_tail`，防长客套前缀 + 尾部辱骂截断）。
- **Segment B（`types=1`，语境槽）**：
  - **情况 1 — 伴随结构化行为事件**：自动路由到 `domain="event"`，由标准行为模板生成紧凑背景描述（如 `"在班级群里当众@对方并连续起哄后说"`，≤ 45 tokens）。
  - **情况 2 — 存在明确 `reply_to` 或私聊上一轮**：路由到 `domain="dialogue"`，`previous` 仅放**直接被回复的那 1 条消息**（裁剪 ≤ 45 tokens），`earlier` 最多放 1 条同一对话对更早一轮（≤ 25 tokens）。
  - **情况 3 — 群聊无明确指向的新发言**：优先走 `domain="standalone"`，避免把群里无关的上一条吵架贴直接污染当前发言。

#### B. 针对 `yanwai-v5` 的 Context-Bleeding 安全过渡机制（`v6` 修复后可退场）
在 `v6` 完成 `has_ctx=1` 反传染重训前，流式引擎对带上下文的 `dialogue/social` 消息可采用轻量 **双锚点归因（Standalone Anchor Attribution）**（MPS 仅额外增加 `1.5 ms`）：
- 同时获取单句锚点分数 $p_{\text{stand}}$ 与语境分数 $p_{\text{ctx}}$；
- **`surface_hostile` 与 `sarcasm`**：直接使用 $p_{\text{ctx}}$（经 `SCCD` 验证二者在语境下均稳定涨点）；
- **`implied_hostility`**：当目标句本身极短且单句呈高度中性无害（$p_{\text{stand}}(\text{neutral}) > 0.70$ 且无反讽/显性倾向），同时上文本身处于高敌意/长文本状态时，按上文自身敌意度对 `implied_hostility` 施加平滑衰减（阻断“别人吵架，我回一句‘当然啦’被连坐”）。
- *注：该机制为针对 `v5` 已知分布漂移的显式数学阻尼；`v6` 补齐自然长上文负样本后将完全交由神经网络端到端学习。*

---

### Layer 2：Short-Term Context（短期对话窗口与行为事件缓冲）

每个频道（私聊或群聊 `channel_id`）维护一个轻量的**滑动窗口缓冲**（默认保留最近 `K = 12` 条消息或 `15 分钟` 窗口）：

1. **说话人-接收者指向解析（Target Resolution）**：
   - 私聊：目标固定为对方 `peer_id`；
   - 群聊：按优先级解析攻击指向 `target_id`：
     1. 显式 `reply_to` 的原消息发送者；
     2. 显式 `@user` 提及对象（支持 `@全体` 广播标记）；
     3. 若 60 秒内刚有人直接回复/提及本发送者，指向该最近互动对象；
     4. 否则记为 `channel_broadcast`（频道公共发言）。
2. **结构化非文本行为事件（Behavioral Events）**：
   IM 客户端上报的结构化事件统一映射为标准 `EventRecord`：

| 事件类型 `event_type` | 青少年/校园常见场景 | 在架构中的作用 |
| :--- | :--- | :--- |
| `GROUP_KICK` | 把某位同学踢出班级/兴趣小群 | 直接贡献排挤分 $E_{\text{excl}}$，并作为 `event` 语境触发高敏关注 |
| `MENTION_ALL_MOCK` | 群里 `@全体` 晒出丑照/成绩单并附文字 | 将紧随其后的文字路由至 `event` 模式（当众羞辱语境） |
| `MESSAGE_BURST` | 短时间（<90s）对同一人连发 ≥4 条高敌意消息 | 触发急性骚扰/刷屏放大系数 |
| `PILE_ON_CLUSTER` | 5 分钟内 ≥2 位不同成员对同一目标发敌意/起哄消息 | **校园群聊霸凌核心指纹**：触发多人围攻放大器 |
| `VICTIM_WITHDRAWAL` | 遭攻击后目标发出高 `sadness/fear` 回复，或反常停止互动 | 证实伤害感知，区分“无伤玩笑”与“真实受伤” |

3. **会话升温趋势（`Conversations Gone Awry` 风格）**：
   - **Top-K 窗口强度**（直接复用 `SCCD` 验证最优的 `top-k mean` 与 `count_bal` 指标）：追踪窗口内针对同一目标的最高 $k$ 条消息综合敌意均值，避免被正常水群消息稀释；
   - **升级斜率（Escalation Slope）**：比较窗口前半段与后半段敌意均值差 $\Delta_{\text{slope}} = \bar{h}_{\text{recent}} - \bar{h}_{\text{earlier}}$，提前捕捉对话“礼貌滑坡 → 公开攻击”的脱轨拐点。

---

### Layer 3：Long-Term Context（长期关系画像——端侧隐私优先）

对每一对有向互动关系 `(sender u -> target v)`，系统**不保存原始聊天记录**，仅维护一个约 **64 字节** 的指数时间衰减状态结构体 `PairRelationshipState`：

| 状态字段 | 数学更新（半衰期时间衰减） | 语义含义 |
| :--- | :--- | :--- |
| `fast_host_ema` | $\alpha = 1 - 2^{-\Delta t / \tau_{\text{fast}}}$（$\tau_{\text{fast}} = 30\text{ min}$） | 当次冲突/爆发期的瞬时敌意累积 |
| `slow_host_ema` | $\tau_{\text{slow}} = 14\text{ days}$ | 长期慢炖型霸凌/冷暴力/隐性贬低的持续基线 |
| `slow_surf_ema` | $\tau_{\text{slow}} = 14\text{ days}$ | 长期表层显性辱骂/威胁历史 |
| `warmth_ema` | $\tau_{\text{warm}} = 30\text{ days}$ | 友好互动基线（非反讽 `joy` + 正常 `neutral` 支持） |
| `distress_from_v_ema` | $\tau_{\text{dist}} = 7\text{ days}$ | 目标 $v$ 在收到 $u$ 消息后的底层 `sadness`/`fear` 均值 |
| `hostile_days_count` | 过去 14 天内发生敌意事件的独立活跃天数（衰减计数） | 区分“偶发吵一架”与“天天欺负” |
| `msg_count` | 历史总互动条数 | 区分陌生人 / 熟人 |

#### 关键派生指标：互惠对称性指数（Reciprocity / Symmetry Index）
对于 $(u, v)$ 这对关系，直接对比有向累积敌意 $H_{u \to v}$ 与 $H_{v \to u}$：

$$A_{u \to v} = \frac{H_{u \to v} - H_{v \to u}}{H_{u \to v} + H_{v \to u} + \epsilon} \in [-1, 1]$$

- **铁哥们双向互损**：$H_{u \to v} \approx H_{v \to u} \implies A_{u \to v} \approx 0$，同时 `warmth_ema` 高、`distress_from_v_ema` 低、`slow_surf_ema` 低 → **对中低强度玩笑/反讽执行温和阻尼（大幅降误报！）**；
- **单向校园霸凌 / 孤立**：$H_{u \to v} \gg H_{v \to u} \implies A_{u \to v} \to +1$，或群聊中多位发送者同时指向 $v$（`distinct_attackers >= 2`）→ **零阻尼甚至放大预警权重**；
- **绝对红线**：无论关系多熟，**高置信度显性威胁/恶毒羞辱（`surface_hostile` 越过 `conservative` 阈值）永不因熟人关系被豁免**。

---

### Layer 4：Stream Policy（4 维融合与儿童友好型分级干预）

对每条新到达的消息 $m_t(u \to v)$，计算 4 个正交、可解释的风险分（均归一化到 $[0, 1]$）：

1. **$S_{\text{acute}}$（急性显性直击）**：当前消息的 `surface_hostile` 与高置信度事件攻击分；
2. **$S_{\text{episode}}$（短期会话升温与聚合）**：目标 $v$ 在短期窗口内的 Top-3 综合敌意均值 + 达标条数密度 + 升温斜率 + 行为事件加权；
3. **$S_{\text{pileon}}$（多人围攻与单向不对称）**：针对同一受害者 $v$ 的不同攻击者人数（`≥2` 触发显著跃升）× 单向不对称因子 × 受害者痛苦情绪信号；
4. **$S_{\text{chronic}}$（长期慢炖累积）**：14 天衰减的 `slow_host_ema` × 跨天持续频次 × 单向不对称度（专门捕捉每天只阴阳 1 句的隐性孤立/PUA）。

最终综合守护风险 $R_t = \max(S_{\text{acute}}, S_{\text{episode}}, S_{\text{pileon}}, S_{\text{chronic}})$，映射为 **4 级非侵入动作**（面向儿童手表与青少年社区）：

| 级别 | 触发条件（可按场景调优） | 产品侧建议动作（ML + 公益平衡体验与保护） |
| :--- | :--- | :--- |
| **`L0: CLEAR`** | $R_t < 0.38$ | 完全静默，零打扰。 |
| **`L1: WATCH`** | $0.38 \le R_t < 0.62$ | 仅端侧本地记录热度，不弹窗、不打断聊天；保持短期窗口追踪。 |
| **`L2: GENTLE_NUDGE`** | $0.62 \le R_t < 0.80$ | 温和引导：发送端提示“对方听起来可能会不开心，要换个说法吗？”；接收端展示轻量“不舒服可折叠/静音”入口。 |
| **`L3: PROTECT_ALERT`** | $R_t \ge 0.80$（或高置信显性威胁 / 多人围攻 + 排挤事件） | 强守护：自动折叠/屏蔽恶意消息、提供一键拉黑/求助入口；向监护人或社区安全侧推送**隐私脱敏的风险摘要**（如“今日班级群出现多人针对性嘲讽与移群行为”，不暴露孩子全部正常聊天隐私）。 |

---

## 4. 端侧与低成本云端部署路线（面向小天才手表 / 手机 / 公益云端）

| 部署档位 | 目标载体 | 模型形态与体积 | 预估延迟 / 成本 | 隐私与适用场景 |
| :--- | :--- | :--- | :--- | :--- |
| **Tier 1：超低成本公益云端（当前可用）** | 社区后端 / 微服务 | `yanwai-v5/v6` (`fp16/INT8`, `110–215 MB`) | 单卡/MPS `~1.5 ms/条`（`669 msg/s`），CPU INT8 `~10–15 ms/条`，比大模型 API 便宜 **100–1000×** | 现成可接入平台内容审核后端 |
| **Tier 2：手机伴侣 App 端侧** | 家长端 / 青少年手机 App | `ONNX / CoreML INT8`（`~110 MB`） | 手机 NPU/CPU `< 20 ms/条` | 聊天内容不出本地设备，零云端推理费 |
| **Tier 3：儿童手表纯端侧（终极形态）** | 小天才 Z9/Z10 等现代智能手表（1–2 GB RAM） | 以 `yanwai-v6` 为教师**蒸馏 4 层 Tiny 编码器 + INT8**（`20–35 MB`） | 手表端 `< 40 ms/条`；可配合“两级门控”（轻模型常驻监控，仅 `L1+` 时唤起强校验） | 100% 本地闭环守护未成年人隐私 |

---

## 5. 本架构反哺 `yanwai-v6` 的明确技术需求清单

1. **根治 `host_head[0]` 的 `has_ctx=1` 上文传染（Context Bleeding）**：
   - 将 `CMMA`/`CCAC`/`ToSarcasm` 非敌意样本 + 专门构造的「长篇/高火药味上文 + 无辜简短回复 → `host=0`」纳入 `host_head[0]` 负样本；
   - 对 `ToxiCN` 加入随机上下文扰动不变性训练，并为 `social`/`dialogue` 做独立留出校准。
2. **原生内置开源 Unicode CLDR 中文 Emoji 语义转写**：
   - 替换 `normalize_text()` 的删字符逻辑，拆离 `🐶` 与 `[EMO_DOGE]`，并内置 Apache/Unicode 许可的精简 CLDR `zh` 映射表。
3. **训练期通用同音字鲁棒增强（零泄露 ToxiCloakCN）**：
   - 对通用中文训练样本按小概率引入随机同音字替换，提升模型对青少年谐音规避的原生抗性。
4. **校园与日常良性事件补强**：
   - 补齐 `Everyday Benign Events` 负样本池（客观纠错、安慰、自嘲、好友互损、真心关心）+ 个人日常非脏话人身攻击/咒骂 + 校园同伴排挤语境对照。
5. **（`v7` 远期）原生关系槽编码**：
   - 在编码器中引入结构化关系 token（如 `[REL_CLOSE_FRIEND]`、`[REL_FRICTION]`、`[REL_STRANGER]`），使 Long-Term 画像不仅参与外层决策，也能直接指导底层语用消歧。

---

## 6. v2 实战升级（`2026-12-12`，面向 `yanwai-v10` 纯端侧与真实群聊接入）

基于已发布的 **`15.33 MB` `yanwai-v10-tiny`**（`1.2–4.9 ms` INT8 ONNX）与真实高压力多人小组群聊的流式压测，`zhtone/stream_engine.py`（v2）与新增的 **`zhtone/onnx_predictor.py`** 补齐了真实 IM / 儿童手表落地中最关键的 6 项工程能力（依旧坚持**零敏感词正则规则、零原始聊天上传**）：

1. **零 PyTorch 纯端侧 ONNX Runtime 推理器（`zhtone/onnx_predictor.py`）**：
   - 仅依赖 `onnxruntime` + `numpy`，内置纯 Python BERT 中文 WordPiece 分词器（经核验与 `HuggingFace AutoTokenizer` **100% token ID 一致**）、开源 Unicode CLDR Emoji 线性化与 Platt 温度校准，与 `GeminiPredictor` 保持 1:1 API 兼容，可直接驱动 `YanwaiStreamEngine` 运行 `15.33 MB` `yanwai-v10-tiny` 与 `124.4 MB` `yanwai-v10-lite`。
2. **实名 / 群昵称别名实体对齐（`register_alias`）与第三方拉拢孤立检测（`COALITION_EXCLUSION`）**：
   - 将成员的群昵称与真名映射到统一实体 ID；当说话人在群里向旁观者 `B` 发话同时点名指责/提议孤立 `C`（如「`B` 咱们别等了，我对 `C` 真是火大了，直接把他踢出分工吧」）时，自动识别出真正目标为 `C`、`bystander_recruited = B` 并触发 `COALITION_EXCLUSION` 预警。
3. **纯结构化行为高压信号（零词表正则）**：
   - **`MENTION_SPAM`**：3 分钟内对同一目标连续 `@` 刷屏 `≥ 3` 次自动累积施压分（避免纯 `@某人` 轰炸绕过语义模型）；
   - **`KEYBOARD_SMASH` / `ALL_CAPS_PRESSURE`**：纯字符几何/大小写统计检测乱敲键盘发泄与全大写催促爆发。
4. **同发送者短时连发碎片聚合（Burst Coalescing）与引用/自引用消歧**：
   - 自动将同一发送者 `≤ 45s` 内连发的碎片短句聚合评分，并按 `burst_id` 归一化计数（防止一句拆 5 条重复计为 5 次攻击）；正确区分**引用他人挑刺**与**自引用重申分工**（不会误把 `target` 设为自己）。
5. **群聊角色归因：`PERSISTENT_AGGRESSOR` vs `REACTIVE_SPIKE` vs `DEESCALATOR`**：
   - 持续追踪频道内各成员的衰减**主动施压分**（`outbound_pressure`）与**承受压力分**（`inbound_pressure`）。
   - **反误杀保护**：若受害成员在长期承受高频刷屏/持续攻击后偶发一次应激爆发（`inbound >= 0.55` 且历史主动敌意极低），引擎将其归类为 **`REACTIVE_SPIKE`（偶发应激爆发）**——手表端输出温柔降温安抚（`COOLDOWN_SUPPORT`：“检测到你刚承受了不少催促，先深呼吸休息 10 秒”），**绝不将其误报为“霸凌者”推送给家长或社区风控**；同时精准识别劝和旁观者为 **`DEESCALATOR`**。
6. **儿童手表 UI 动作载荷（`guardian_action`）与零原文隐私脱敏摘要（`summarize_channel`）**：
   - 每条消息返回适配手表小屏的动作建议（`SILENT` / `PASSIVE_TRACK` / `GENTLE_NUDGE` / `COOLDOWN_SUPPORT` / `PROTECT_SHIELD`）；
   - `summarize_channel(channel_id)` 输出完全不含聊天原文的趋势摘要（时长、峰值风险、高频 `@` 刷屏与拉拢孤立次数、主要施压方/受压方/劝和方），兼顾**未成年人保护与聊天隐私边界**。

> 配合小天才 / 儿童手表社区的合作推进包与多渠道触达模板见 [`docs/XIAOTIANCAI-PARTNERSHIP-KIT.md`](XIAOTIANCAI-PARTNERSHIP-KIT.md)；运行完整 6 场景本地演示可执行 `python3 scripts/demo_im_stream.py --model checkpoints/yanwai-v10-lite`（或加 `--onnx onnx_v10/yanwai-v10-tiny/model.int8.onnx`）。
