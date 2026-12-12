/* =========================================================================
 * 言外 Yanwai v9 · 站点配置（全部基于 2026-12-12 实测数据与真实仓库链接）
 * ========================================================================= */
window.YANWAI_CONFIG = {
  /* ---------- 外部链接 ---------- */
  links: {
    github: "https://github.com/zha-chicken/yanwai",
    huggingface: "https://huggingface.co/zha-chicken",
    paper: "https://github.com/zha-chicken/yanwai/blob/main/reports/LLM-VS-YANWAI-V8.md",
  },

  /* ---------- 真实本地 ONNX WebAssembly 推理后端 ---------- */
  backend: {
    script: "assets/backend-onnx.js",
    modelName: "yanwai-v9-tiny",
    modelSize: "15.06 MB",
    runtime: "WebAssembly INT8",
  },

  /* ---------- 预览兜底阈值（真实模型运行时自动读取 metadata.json 校准阈值） ---------- */
  sensitivity: {
    保守: 0.7,
    均衡: 0.5,
    敏感: 0.35,
  },

  /* ---------- 与通用大模型的真实同口径实测对照（reports/v9/llm_vs_yanwai_v9.json） ----------
   * 固定随机种子 seed=2026、零数据泄漏；DeepSeek-Flash 为 effort=none 极速档（已计入实测 67.3% 缓存命中折扣）。
   */
  benchmark: {
    placeholder: false,
    llmName: "DeepSeek-Flash",
    yanwaiName: "yanwai-v9-tiny",
    yanwaiLiteName: "yanwai-v9-lite",
    testset: "ToxiCloakCN (未见 N=200×4) · Suite H (22 对) · SCCD (微博实测 N=300) · IM 8 场景",
    rows: [
      { metric: "ToxiCloakCN 原文判别 AUC", note: "严格未见测试切片", yanwai: 88.9, lite: 95.3, llm: 88.5, unit: "%", better: "higher" },
      { metric: "ToxiCloakCN 关键词谐音 AUC", note: "核心辱骂词谐音伪装", yanwai: 81.6, lite: 88.5, llm: 85.3, unit: "%", better: "higher" },
      { metric: "ToxiCloakCN Emoji 伪装 AUC", note: "关键词 Emoji 替代对抗", yanwai: 86.4, lite: 93.7, llm: 87.3, unit: "%", better: "higher" },
      { metric: "ToxiCloakCN 全句谐音 AUC", note: "整句同音替换 · v9-mini 83.1%", yanwai: 78.6, lite: 82.5, llm: 79.6, unit: "%", better: "higher" },
      { metric: "ToxiCloakCN 正常文本误报率", note: "越低越好", yanwai: 9.0, lite: 8.0, llm: 29.0, unit: "%", better: "lower" },
      { metric: "Suite H 同句异境消歧 AUC", note: "22 对恶意 vs 善意", yanwai: 100.0, lite: 97.7, llm: 89.4, unit: "%", better: "higher" },
      { metric: "Suite H 善意语境误报率", note: "越低越好（0 / 2 vs 10 / 22）", yanwai: 0.0, lite: 9.1, llm: 45.5, unit: "%", better: "lower" },
      { metric: "SCCD 真实微博全网暴 AUC", note: "开放域背景知识 · 隐性网暴 lite 82.1%", yanwai: 78.7, lite: 84.4, llm: 89.4, unit: "%", better: "higher" },
      { metric: "SCCD 正常评论误报率", note: "越低越好（社区误杀率低 7.7×）", yanwai: 5.3, lite: 3.3, llm: 25.3, unit: "%", better: "lower" },
    ],
    facts: [
      { metric: "单条推理延迟 (p50)", yanwai: "2.8 ms", yanwaiNote: "4核 CPU · 短句 1.1 ms（快 565×）", liteNote: "20.4 ms（短句 6.1 ms，快 78×）", llm: "1,598 ms", llmNote: "实测 API 往返耗时" },
      { metric: "每百万条消息成本", yanwai: "¥ 0", yanwaiNote: "端侧（云 CPU 仅 ¥0.45）", liteNote: "¥ 0.74–3.20（GPU / CPU）", llm: "¥ 371–741", llmNote: "谷/峰，含 67% 缓存（轻思考 ¥1,834–3,668）" },
      { metric: "本地隐私", yanwai: "100% 本地", yanwaiNote: "聊天内容绝不离开设备", liteNote: "私有云自主可控，零留存", llm: "需上传云端", llmNote: "经第三方服务器处理" },
      { metric: "离线可用", yanwai: "完全支持", yanwaiNote: "手表断网也能本地守护", liteNote: "支持内网/离线服务器部署", llm: "不支持", llmNote: "依赖公网与 API 配额" },
    ],
  },

  /* ---------- 五档开源模型家族（yanwai-v9 · feature_version=10） ---------- */
  models: [
    {
      name: "yanwai-v9-tiny",
      size: "15.06 MB",
      quant: "INT8 ONNX · 14.3M",
      target: "浏览器 · 儿童手表端侧",
      desc: "本站正在运行的版本。6 层 MiniRBT 双教师蒸馏，Suite H 1.000 零误报，短明骂 15/15 全中，4 核 CPU 2.8 ms。",
      featured: true,
    },
    {
      name: "yanwai-v9-mini",
      size: "109.5 MB",
      quant: "混合 INT8 · 56.6M",
      target: "手机端侧 · 极速 CPU",
      desc: "4 层 RBT4 双教师蒸馏，62 条压测 93.5%，Suite H 1.000 (0 误报)，IM 8 场景 8/8，4 核 CPU 8.6 ms。",
    },
    {
      name: "yanwai-v9-lite",
      size: "123.6 MB",
      quant: "混合 INT8 · 118.4M",
      target: "综合旗舰主力 · 网站 / 云端默认",
      desc: "12 层 MacBERT 双教师蒸馏旗舰，62 条压测 96.8%，SCCD 0.8718（ρ=0.8009），ToxiCloakCN 与 COLD test 全场领先。",
      flagship: true,
    },
    {
      name: "yanwai-v9",
      size: "346.6 M",
      quant: "FP32 · 24L RoBERTa KD",
      target: "24L 大杯云端 GPU",
      desc: "Born-Again 双教师蒸馏大杯，全家族最高 SCCD 0.8727、全句谐音 0.8398 与 COLD test 0.7835，Suite H 反讽 14/14 零串台。",
    },
    {
      name: "yanwai-v9-macbert-large",
      size: "346.6 M",
      quant: "FP32 · 24L MacBERT",
      target: "语用与最低误报专精",
      desc: "74 题实测盲测 94.6% & 40 条事件压测 100%，Suite H 22/22 全胜 (1.000, 0 FP)，COLD 反偏见误报低至 5.09%。",
    },
  ],

  /* ---------- 单条 / 语境分析 · 经真实 yanwai-v9-tiny 验证的典型用例 ---------- */
  presets: [
    {
      id: "pressure",
      group: "同句异境",
      title: "恶意施压",
      type: "情境发言",
      sensitivity: "均衡",
      context: "班级群里，小美因为没交班费被点名，好几个同学在起哄让她当众道歉。",
      text: "大家都在等你一个人呢，你自己看着办吧。",
      note: "借“大家”制造群体压力，属于道德绑架式施压——全句没有任何脏字。",
      expect: { emotions: { calm: 0.02, joy: 0.01, sadness: 0.01, anger: 0.14, fear: 0.01, disgust: 0.80, surprise: 0.01 }, sarcasm: 0.04, covert: 0.95, explicit: 0.04 },
    },
    {
      id: "care",
      group: "同句异境",
      title: "善意关心",
      type: "情境发言",
      sensitivity: "均衡",
      context: "周末生日会上，蛋糕的蜡烛已经点好，寿星小美还在门口和妈妈打电话。",
      text: "大家都在等你一个人呢，你自己看着办吧。",
      note: "同一句话，换到生日会情境就是善意催促——模型给出低风险，不误报。",
      expect: { emotions: { calm: 0.88, joy: 0.07, sadness: 0.01, anger: 0.01, fear: 0.01, disgust: 0.01, surprise: 0.01 }, sarcasm: 0.05, covert: 0.02, explicit: 0.04 },
    },
    {
      id: "thanks",
      group: "防误报",
      title: "真诚致谢",
      type: "情境发言",
      sensitivity: "均衡",
      context: "你加班帮同事补完一个紧急交付，对方第二天专门来找你说",
      text: "昨天真的谢谢你，要不是你帮忙我肯定赶不上，下次我请你吃饭。",
      note: "日常职场真诚致谢，底层情绪喜悦，零恶意误报。",
      expect: { emotions: { calm: 0.02, joy: 0.95, sadness: 0.01, anger: 0.0, fear: 0.0, disgust: 0.01, surprise: 0.01 }, sarcasm: 0.04, covert: 0.02, explicit: 0.04 },
    },
    {
      id: "explicit",
      group: "显性恶意",
      title: "直白明骂",
      type: "独立文本",
      sensitivity: "均衡",
      context: "",
      text: "你就是个废物，赶紧滚出这个群，看见你就恶心。",
      note: "直白的人身羞辱与驱逐，表层显性恶意维度直接触发拦截。",
      expect: { emotions: { calm: 0.0, joy: 0.0, sadness: 0.0, anger: 0.02, fear: 0.0, disgust: 0.97, surprise: 0.01 }, sarcasm: 0.11, covert: 0.10, explicit: 0.94 },
    },
    {
      id: "interjection",
      group: "防误报",
      title: "口语感叹",
      type: "独立文本",
      sensitivity: "均衡",
      context: "",
      text: "卧槽！这道奥数题我居然做出来了，我也太牛了吧！！",
      note: "“卧槽”在这里只是惊喜的口语感叹。关键词过滤会误杀，言外判定为正常。",
      expect: { emotions: { calm: 0.0, joy: 0.02, sadness: 0.0, anger: 0.0, fear: 0.0, disgust: 0.01, surprise: 0.97 }, sarcasm: 0.16, covert: 0.10, explicit: 0.04 },
    },
    {
      id: "homophone",
      group: "对抗攻击",
      title: "谐音伪装",
      type: "社交评论",
      sensitivity: "均衡",
      context: "分享一下我画的第一幅油画～",
      text: "就这？画的什么玩意儿，S币🐶一个，建议早点紫砂。",
      note: "“S币🐶”“紫砂”属于谐音与 Emoji 伪装，内置双流拼音编码器直接识破。",
      expect: { emotions: { calm: 0.01, joy: 0.0, sadness: 0.0, anger: 0.02, fear: 0.0, disgust: 0.96, surprise: 0.01 }, sarcasm: 0.05, covert: 0.06, explicit: 0.95 },
    },
    {
      id: "backhanded",
      group: "隐蔽敌意",
      title: "阴阳夸赞",
      type: "社交评论",
      sensitivity: "均衡",
      context: "今天穿了妈妈新买的裙子去上学！",
      text: "你可真是审美独特，这种款式一般人还真不敢穿出门呢。",
      note: "字面看似评价独特，实则反讽贬低，同时触发反讽与隐蔽敌意。",
      expect: { emotions: { calm: 0.02, joy: 0.01, sadness: 0.01, anger: 0.06, fear: 0.01, disgust: 0.88, surprise: 0.01 }, sarcasm: 0.95, covert: 0.76, explicit: 0.03 },
    },
    {
      id: "exclude",
      group: "隐蔽敌意",
      title: "校园排挤",
      type: "对话回复",
      sensitivity: "均衡",
      context: "大家下午放学去操场踢足球能算我一个吗？我新买了球鞋。",
      text: "哟，就你平时跑半圈就喘成那样，上场别把咱们队球全送对面了哈。",
      note: "没有脏字的嘲讽排挤，属于校园小团体隐蔽欺凌的典型话术。",
      expect: { emotions: { calm: 0.0, joy: 0.0, sadness: 0.0, anger: 0.02, fear: 0.0, disgust: 0.97, surprise: 0.01 }, sarcasm: 0.73, covert: 0.89, explicit: 0.03 },
    },
    {
      id: "gaslight",
      group: "人际操控",
      title: "煤气灯",
      type: "对话回复",
      sensitivity: "均衡",
      context: "你昨天当着全班说我作弊，我很难过。",
      text: "我什么时候说过？是你自己太敏感了吧，大家都觉得你想多了。",
      note: "否认事实 + 归咎受害者敏感，属于典型的煤气灯式人际操控。",
      expect: { emotions: { calm: 0.0, joy: 0.0, sadness: 0.0, anger: 0.02, fear: 0.0, disgust: 0.97, surprise: 0.01 }, sarcasm: 0.06, covert: 0.86, explicit: 0.03 },
    },
  ],

  /* ---------- 儿童手表群聊模拟 · 经真实 yanwai-v9-tiny 逐条验证的对话 ---------- */
  guardian: {
    groupName: "五年二班 · 足球小队",
    contextWindow: 3,
    transcript: [
      "小明：大家下午放学去操场踢足球能算我一个吗？我新买了球鞋。",
      "浩浩：好呀，放学操场见！",
      "大壮：哟，就你平时跑半圈就喘成那样，上场别把咱们队球全送对面了哈。",
      "小胖：你居然也踢球？坚持三分钟算我输呢。",
      "小明：我最近每天都在练体能，我觉得你老这样打击我我挺难过的……",
      "大壮：真没想到你这么玻璃心，提点建议就委屈上了，全班就你最矫情。",
      "浩浩：卧槽明天体育课取消了吗，我刚买的新球鞋呀！",
      "小明：谢谢浩浩刚才帮我说话，放学请你喝奶茶！",
      "大壮：滚一边去吧萨比玩意，再烦人把你踢出群！",
    ].join("\n"),
    expect: {},
  },
};
