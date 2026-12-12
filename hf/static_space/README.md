---
title: 言外 Yanwai v9 — 15MB 浏览器本地端侧实时演示
emoji: 🛡️
colorFrom: blue
colorTo: indigo
sdk: static
app_file: index.html
pinned: false
license: apache-2.0
models:
  - zha-chicken/yanwai-v9-lite
  - zha-chicken/yanwai-v9-tiny
  - zha-chicken/yanwai-v9-mini
  - zha-chicken/yanwai-v9
  - zha-chicken/yanwai-v9-macbert-large
short_description: 15.1MB in-browser WASM demo of Yanwai v9 Tiny (0 upload)
---

# 🛡️ 言外 (Yanwai v9) — 100% 浏览器本地端侧实时演示

本演示站采用 HuggingFace **Static Space + `onnxruntime-web` (WASM)**，直接在你的浏览器本地加载 **`15.06 MB` 的 `yanwai-v9-tiny` 逐通道 INT8 ONNX 模型**（6 层 MiniRBT-h256 + `feature_version=10` 四头多视角跨注意力 & 双流拼音编码器，零正则后处理规则）：

- 🔒 **100% 隐私本地推理**：打开浏览器 `F12 -> Network` 可验证，**没有任何聊天文字被发送到任何服务器**；
- ⚡ **纯端侧毫秒级响应**：与小天才等儿童手表/手机端侧部署完全一致的 INT8 模型权重（`Suite H 1.000` 零误报、短明骂 `15/15` 全中、`IM 8/8` 零误报）；
- 📦 **开源五档全家族**：[GitHub](https://github.com/zha-chicken/yanwai) · [yanwai-v9-lite（旗舰）](https://huggingface.co/zha-chicken/yanwai-v9-lite) · [yanwai-v9-tiny](https://huggingface.co/zha-chicken/yanwai-v9-tiny) · [yanwai-v9](https://huggingface.co/zha-chicken/yanwai-v9)
