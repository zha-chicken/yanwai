---
title: 言外 Yanwai v11 — 16.1MB 商用合规浏览器本地实时演示
emoji: 🛡️
colorFrom: blue
colorTo: indigo
sdk: static
app_file: index.html
pinned: false
license: apache-2.0
models:
  - zha-chicken/yanwai-v11-lite
  - zha-chicken/yanwai-v11-tiny
  - zha-chicken/yanwai-v11-mini
  - zha-chicken/yanwai-v11
  - zha-chicken/yanwai-v11-macbert-large
short_description: 16.1MB Apache-2.0 in-browser WASM demo of Yanwai v11 Tiny (0 upload)
---

# 🛡️ 言外 (Yanwai v11) — 100% 商用合规浏览器本地实时演示

本演示站采用 HuggingFace **Static Space + `onnxruntime-web` (WASM)**，直接在你的浏览器本地加载 **`16.09 MB` 的 `yanwai-v11-tiny` 逐通道 INT8 ONNX 模型**（**100% Apache-2.0 商用合规、零 `CC BY-NC` 训练语料**；基于 HFL Apache-2.0 [`hfl/minirbt-h256`](https://huggingface.co/hfl/minirbt-h256) 6 层底座 + `feature_version=12` 静态 BabelStone IDS 汉字部件编码器 + 双流拼音编码器 + Context-Gated FiLM + 3-Teacher TAKD，零正则后处理规则）：

- 🔒 **100% 隐私本地推理**：打开浏览器 `F12 -> Network` 可验证，**没有任何聊天文字被发送到任何服务器**；
- ⚡ **纯端侧毫秒级响应**：与小天才等儿童手表/手机端侧部署完全一致的 `16.09 MB` INT8 权重（`IM 8/8` 零误报、`Suite H 22/22 TP`、`SCCD` 误报率低至 `2.0%`、零正则直破形近字/拆字/谐音/Emoji 对抗）；
- 📦 **开源五档全家族（Apache-2.0）**：[GitHub](https://github.com/zha-chicken/yanwai) · [yanwai-v11-lite（旗舰）](https://huggingface.co/zha-chicken/yanwai-v11-lite) · [yanwai-v11-tiny](https://huggingface.co/zha-chicken/yanwai-v11-tiny) · [yanwai-v11-mini](https://huggingface.co/zha-chicken/yanwai-v11-mini) · [yanwai-v11](https://huggingface.co/zha-chicken/yanwai-v11) · [合规与数据溯源](https://github.com/zha-chicken/yanwai/blob/main/docs/OPENSOURCE-COMPLIANCE.md)
