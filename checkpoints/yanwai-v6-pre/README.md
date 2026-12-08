# 言外 (`yanwai-v6-pre`)

- **Model**: `GeminiToneNet` (`feature_version=4`, `111,883,411` parameters, `hfl/chinese-macbert-base` + 11 special tokens + native open-source Unicode CLDR `zh` Emoji linearization)
- **Weights SHA-256**: `926a449dbe4ad386160fde7fdd5b53c9bdc1b7de38333aa175f8fdd03fbfc0e1`
- **Status**: Pre-release (`2026-12-08`) — validated across all 7 natural held-out test splits, Suites A–J, 62-case user blind stress test, and external zero-shot benchmarks (`STAIR-BUPT/SCCD`, `Social-AI-Studio/ToxiCloakCN`).

## Key Improvements over `yanwai-v5`
- **Cured `social_thread` Context Bleeding (`host_head[0]`)**:
  - `SCCD social_thread` Overall AUC: `0.7383 -> 0.8351` (`+9.68pt`), Best F1 `0.5107 -> 0.6328`
  - `SCCD social_thread` `implied_hostility` AUC: `0.4512 -> 0.6738` (`+22.26pt`), Balanced FPR `33.0% -> 4.7%`
  - `SCCD` Zero-Shot Session-Level Aggregation (`676` threads): **`0.9670` ROC-AUC / `0.9132` Best F1** (`Spearman ρ = 0.7815`)
- **Zero Benign False Positives on 62-Case User Blind Audit**:
  - Benign Controls FP: `6/15 (40.0%) -> 0/15 (0.0%)` (`B1c/F3/G3/G5/G6/G7` all cleared), `7/7` same-utterance benign flips, `33/34` covert recall, `0/49` surface FP
- **Native Open-Source Unicode CLDR `zh` Emoji Linearization**:
  - `ToxiCloakCN` unseen `emoji_keyword`: AUC `0.8267 -> 0.8494`, Bal ASR `27.9% -> 19.3%` (`select+cal` AUC `0.8985`, ASR `15.9%`)
  - `ToxiCloakCN` unseen `homo_full` Benign FPR: `15.0% -> 5.4%` (`3×` reduction)
- **Natural Splits & Blind Emotion Suites**:
  - Composite Val Score: `0.7036 -> 0.7142` (all-time high)
  - `Suite A` 70 Emotions: **`70/70 (100.0%)` Top-1**, `0/70` FP
  - `CCAC` `0.6997` (`@3% FPR 17.3%`), `CIRON` `0.8526`, `Comment1000` `0.6454`, `Suite H` `22/22`, `Suite J` `14/14`

## Quick Usage
```bash
python3 checkpoints/yanwai-v6-pre/predict.py "你最近是不是压力大？" --previous "你连续三次放我鸽子了" --domain dialogue
python3 checkpoints/yanwai-v6-pre/predict.py --context "代码评审会上架构师温和地指着接口逻辑说" --event "这里并发锁粒度不对，按文档拆开就能过压测。"
```
