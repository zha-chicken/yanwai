---
title: 言外 Yanwai v10 — 15.3MB 浏览器本地端侧实时演示
emoji: 🛡️
colorFrom: blue
colorTo: indigo
sdk: static
app_file: index.html
pinned: false
license: apache-2.0
models:
  - zha-chicken/yanwai-v10-lite
  - zha-chicken/yanwai-v10-tiny
  - zha-chicken/yanwai-v10-mini
  - zha-chicken/yanwai-v10
  - zha-chicken/yanwai-v10-macbert-large
short_description: 15.3MB in-browser WASM demo of Yanwai v10 Tiny (0 upload)
---

# 🛡️ 言外 (Yanwai v10) — 100% 浏览器本地端侧实时演示

本演示站采用 HuggingFace **Static Space + `onnxruntime-web` (WASM)**，直接在你的浏览器本地加载 **`15.33 MB` 的 `yanwai-v10-tiny` 逐通道 INT8 ONNX 模型**（基于 HFL Apache-2.0 [`hfl/minirbt-h256`](https://huggingface.co/hfl/minirbt-h256) 6 层底座 + `feature_version=11` Context-Gated FiLM 语境调制门 + 双流拼音音节编码器 + 3-Teacher Super-TAKD，零正则后处理规则）：

- 🔒 **100% 隐私本地推理**：打开浏览器 `F12 -> Network` 可验证，**没有任何聊天文字被发送到任何服务器**；
- ⚡ **纯端侧毫秒级响应**：与小天才等儿童手表/手机端侧部署完全一致的 `15.33 MB` INT8 权重（`ToxiCloakCN` 原文 `88.7%` 与全句谐音 `80.1%` 反超 `DeepSeek-Flash`、`Suite H 0.996` 零误报、短明骂 `15/15` 全中、`IM 8/8` 零误报）；
- 📦 **开源五档全家族**：[GitHub](https://github.com/zha-chicken/yanwai) · [yanwai-v10-lite（旗舰）](https://huggingface.co/zha-chicken/yanwai-v10-lite) · [yanwai-v10-tiny](https://huggingface.co/zha-chicken/yanwai-v10-tiny) · [yanwai-v10-mini](https://huggingface.co/zha-chicken/yanwai-v10-mini) · [yanwai-v10](https://huggingface.co/zha-chicken/yanwai-v10) · [合规与数据溯源](https://github.com/zha-chicken/yanwai/blob/main/docs/OPENSOURCE-COMPLIANCE.md)
