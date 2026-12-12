---
title: 言外 Yanwai v8 — 14MB 浏览器本地端侧实时演示
emoji: 🛡️
colorFrom: blue
colorTo: indigo
sdk: static
app_file: index.html
pinned: false
license: apache-2.0
models:
  - zha-chicken/yanwai-v8-tiny
  - zha-chicken/yanwai-v8-mini
  - zha-chicken/yanwai-v8-lite
  - zha-chicken/yanwai-v8
  - zha-chicken/yanwai-v8-macbert-large
short_description: 14.7MB in-browser WASM demo of Yanwai v8 Tiny (0 upload)
---

# 🛡️ 言外 (Yanwai v8) — 100% 浏览器本地端侧实时演示

本演示站采用 HuggingFace **Static Space + `onnxruntime-web` (WASM)**，直接在你的浏览器本地加载 **`14.69 MB` 的 `yanwai-v8-tiny` INT8 ONNX 模型**（4 层 MiniRBT + `fv=9` 双流拼音编码器，零正则后处理规则）：

- 🔒 **100% 隐私本地推理**：打开浏览器 `F12 -> Network` 可验证，**没有任何聊天文字被发送到任何服务器**；
- ⚡ **纯端侧毫秒级响应**：与小天才等儿童手表/手机端侧部署完全一致的 INT8 模型权重；
- 📦 **开源五档全家族**：[GitHub](https://github.com/zha-chicken/yanwai) · [yanwai-v8](https://huggingface.co/zha-chicken/yanwai-v8) · [yanwai-v8-lite](https://huggingface.co/zha-chicken/yanwai-v8-lite) · [yanwai-v8-tiny](https://huggingface.co/zha-chicken/yanwai-v8-tiny)
