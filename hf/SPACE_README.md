---
title: 言外 Yanwai — 中文言外之意与潜台词识别
emoji: 🛡️
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 5.9.1
app_file: app.py
pinned: false
license: apache-2.0
models:
  - zha-chicken/yanwai-v8-lite
  - zha-chicken/yanwai-v8-tiny
  - zha-chicken/yanwai-v8-mini
  - zha-chicken/yanwai-v8
  - zha-chicken/yanwai-v8-macbert-large
short_description: Pure neural Chinese emotion, sarcasm, covert & overt hostility + youth IM guard
---

# 言外 (Yanwai) — Live Interactive Demo

Interactive demo for **[言外 Yanwai v8](https://github.com/zha-chicken/yanwai)** — a pure end-to-end neural Chinese pragmatics & hostility model (zero regex hostility rules) built for real-time IM protection and children/youth community safety.

- **Tab 1 — 单条 / 语境分析**: Compare how the exact same Chinese sentence flips between hostile and benign across `standalone`, `dialogue`, `event`, and `social` contexts.
- **Tab 2 — 儿童手表 / 群聊消息流模拟**: Multi-turn group-chat simulator showing per-turn 4-dimensional pragmatic scoring and tiered protection levels (`L0`–`L3`).
