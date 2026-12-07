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
