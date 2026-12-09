# 言外 (`yanwai-v7-macbert-large` — 24-Layer Implicit & Zero-FP Specialist)

- **Model**: `GeminiToneNet` (`feature_version=8`, `max_length=224`, `343,706,205` parameters, `hfl/chinese-macbert-large` + native Mandarin Pinyin phonetic decomposition residual buffers `[14,644 Hanzi]` + Reply-Pure Surface Hostility + 5-mask Multi-Sample Dropout + Weight-Space EMA `0.998`)
- **Weights SHA-256**: `316e100847bfb42a8e337053a615a370b2e8bac5ccc934b4d24722aff0eeabc0`
- **Status**: Stable Specialist Variant (`2026-12-10`) — all-time single-model leader on `SCCD Implicit CB`, `Suite H` (`1.000` ROC AUC, `0/22` FP), `NLPCC`, `CMMA Sarcasm`, `CIRON`, and lowest standalone false-positive rate.

## Key Achievements
- **External Zero-Shot `SCCD`**:
  - `social_thread` Implicit CB `any_host` AUC: **`0.7839`** (`+2.32pt` vs `v6`, all-time single-model record!), `impl` AUC **`0.7456`**, All CB `0.8626` (`surf 0.8624`, `FPR 5.1%`), Session `top10` `0.9683`.
  - `standalone` lowest balanced FPR: **`3.49%`**.
- **Natural Splits & Zero-FP Blind Suites**:
  - `NLPCC`: **`0.5082`** | `CMMA Sarc`: **`0.6738`** | `CIRON`: **`0.8724`** | `Comment1000`: **`0.6618`**
  - `Suite H` (Events): **`22/22` pair wins, `ROC AUC = 1.000`, `Ironic AUC = 1.000`, `0/22` Benign FP**
  - `Suite G1`: **`8/8 (100%, 0 FP, AUC = 1.000)`** | `Suite J`: **`14/14 (100%)`** | All 18 Comforting Replies: **`0/18` HostFP / `0/18` Anger**
  - 62-case blind audit: **`surf 7/13 | cov 34/34 (100%) | ben_fp 0/15 (0%) | non-surf FP 0/49 (0%)`**
  - Real-Time IM Stream: Scenario 1 all 4 turns `L0 CLEAR`, Scenario 3 campus pile-on `L2 + L3 (0.938) + L3 (1.000)`.

## Quick Usage
```bash
python3 checkpoints/yanwai-v7-macbert-large/predict.py "你最近是不是压力大？" --previous "你连续三次放我鸽子了" --domain dialogue
```
