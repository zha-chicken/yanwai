---
title: 言外 Yanwai Santa — 17.4MB 纯本地浏览器实时演示
emoji: 🎅
colorFrom: blue
colorTo: indigo
sdk: static
app_file: index.html
pinned: false
license: apache-2.0
models:
  - zha-chicken/yanwai-santa-edge2x-lert-v2
  - zha-chicken/yanwai-santa-edge2x-lert-v3
  - zha-chicken/yanwai-santa-edge2x-bge
  - zha-chicken/yanwai-santa-lite-v2
  - zha-chicken/yanwai-santa-mini
  - zha-chicken/yanwai-santa-large
  - zha-chicken/yanwai-santa-tiny
  - zha-chicken/yanwai-santa-teacher-14b
  - zha-chicken/yanwai-santa-teacher-8b
short_description: 17.4MB Apache-2.0 in-browser WASM demo of Yanwai Santa
---

# 🎅 言外 (Yanwai Santa) — 100% 商用合规浏览器本地实时演示

本演示站采用 HuggingFace **Static Space + `onnxruntime-web 1.20.1` (WASM)**，直接在你的浏览器本地加载 **`17.39 MiB` 的 [`yanwai-santa-edge2x-lert-v2`](https://huggingface.co/zha-chicken/yanwai-santa-edge2x-lert-v2) 纯 opset-17 SmoothQuant INT8 ONNX 模型**（**100% Apache-2.0 商用合规、零 `CC BY-NC` 语料、零 DeepSeek 训练文本、六重 `0/0` 零泄露认证**；基于 HFL Apache-2.0 [`hfl/chinese-lert-small`](https://huggingface.co/hfl/chinese-lert-small) `12L H=256` 底座 + `V=21,139 → 10,000` 死词表无损裁剪 + `feature_version=14` 非负拼音融合 / 态度条件反讽桥 / 抗稀释凸显池化 / 静态 BabelStone IDS 汉字部件编码器 + Quote #2 零宽/分隔符纯文本规整，**零正则敌意规则**）：

- 🔒 **100% 隐私本地推理**：打开浏览器 `F12 -> Network` 可验证，**没有任何聊天文字被发送到任何服务器**；内置 `V=10K` `vocab.has` 防护与 `51/51` 逐比特一致的 Quote #2 JS 规整器；
- ⚡ **实证打破 `<= 18 MiB` 端侧容量墙**：实测 **`23.56 ms`** 浏览器单线程 WASM 推理，**言外史上首个 `Suite H 22/22 TP · 0/22 FP · 1.0000 AUC` 满分模型**、**11 模型自适应对抗唯一 `350/350` 满轮零破防（`42/100`, `0` 条赛道被击穿）**、`IM8 8/8`、`31P 31/31`、`COLD 0.8989`、`SCCD 0.8449`、`119`-Replay `64/119`；
- 📦 **开源 `yanwai-santa` 9 档全家族（100% Apache-2.0 / MIT）**：
  - [GitHub 仓库](https://github.com/zha-chicken/yanwai) · [GitHub Release `yanwai-santa`](https://github.com/zha-chicken/yanwai/releases/tag/yanwai-santa) · [合规与数据溯源](https://github.com/zha-chicken/yanwai/blob/main/docs/OPENSOURCE-COMPLIANCE.md)
  - 端侧 `<= 18 MiB`：[edge2x-lert-v2（Pure-INT8 主力）](https://huggingface.co/zha-chicken/yanwai-santa-edge2x-lert-v2) · [edge2x-lert-v3（14B-KD 均衡）](https://huggingface.co/zha-chicken/yanwai-santa-edge2x-lert-v3) · [edge2x-bge（MIT INT4 对抗 #1）](https://huggingface.co/zha-chicken/yanwai-santa-edge2x-bge) · [tiny（经典 V21K）](https://huggingface.co/zha-chicken/yanwai-santa-tiny)
  - 中杯 / 服务端 / 超级教师：[mini（44.19 MiB）](https://huggingface.co/zha-chicken/yanwai-santa-mini) · [lite-v2（133.99 MiB 编码器之王）](https://huggingface.co/zha-chicken/yanwai-santa-lite-v2) · [large（24L）](https://huggingface.co/zha-chicken/yanwai-santa-large) · [teacher-14b（全系 #1）](https://huggingface.co/zha-chicken/yanwai-santa-teacher-14b) · [teacher-8b](https://huggingface.co/zha-chicken/yanwai-santa-teacher-8b)
