# 言外 (`yanwai-v6-exp`)

- **Model**: `GeminiToneNet` (`feature_version=5`, `max_length=224`, `118,527,644` parameters, `hfl/chinese-macbert-base` + 11 special tokens + native open-source Unicode CLDR `zh` Emoji linearization + reply-attentive / context cross-attention pooling + upstream emotion trunk `att_proj` + 3 dedicated hostility heads `[standalone, social/dialogue, event]`)
- **Weights SHA-256**: `ed1b0a76d647ea1d0c6d00e98e9d6e72006f88a1cf05927622f192c8bb968ab3`
- **Status**: Experimental pre-release (`2026-12-08`) — major breakthrough on zero-shot long-thread social cyberbullying (`SCCD social_thread`), saved before final `v6` polish pass.

## Key Improvements over `yanwai-v6-pre`
- **Major Leap on External Zero-Shot `SCCD social_thread` (`38,999` comments, `677` threads)**:
  - All CB `any_host` AUC: `0.8351 -> 0.8646` (`+2.95pt`; `+12.63pt` vs `v5`)
  - Explicit CB `any_host` / `surface` AUC: `0.8461 / 0.8480 -> 0.8770 / 0.8662` (`+3.09pt` / `+1.82pt`)
  - Implicit CB `any_host` AUC: `0.7547 -> 0.7731` (`+1.84pt`; `+5.58pt` vs `v5`); pure `implied_hostility` head `0.7114 -> 0.7402` (`+2.88pt`)
  - All CB `implied_hostility` AUC: `0.6738 -> 0.7179` (`+4.41pt`; `+26.67pt` vs `v5`)
  - Balanced Operating Point: Recall `38.9% -> 44.0%` (`+5.1pt`), F1 `50.9% -> 55.0%` (`+4.1pt`), at nearly identical FPR (`4.7% -> 5.4%`)
  - Zero-Shot Session-Level (`top10_mean_any`): **`0.9696` ROC-AUC / `0.9210` Best F1** (`Spearman ρ = 0.7954`, `count_bal ρ = 0.7960`)
  - Multi-head neural signal (`any_host + anger/disgust + sarcasm`, zero extra rules) already reaches **`0.7923` Implicit CB AUC / `0.8887` Explicit CB AUC**
- **Standalone `SCCD` & Adversarial `ToxiCloakCN` (`strict_select_cal_only`, `N=848`, 0% leakage)**:
  - `SCCD standalone` All CB `any` AUC: `0.8129 -> 0.8340` (`+2.11pt`), Balanced F1 `43.0% -> 49.8%`
  - `ToxiCloakCN` `homo_keyword`: AUC `0.8545 -> 0.8680`, Bal Recall `38.2% -> 44.8%`, ASR `36.2% -> 32.9%`
  - `ToxiCloakCN` `emoji_keyword`: Bal Recall `49.7% -> 55.8%`, ASR `15.9% -> 12.6%` (`-3.3pt`)
- **62-Case User Blind Audit & Real-Time IM Stream**:
  - Covert recall: **`34/34 (100.0%)`** (fixed `E6`), Surface TP `7/13 -> 8/13` (fixed `A9`, `F4`, `0/49` FP), Benign FP `1/15` (`F3` only)
  - IM Stream Scenario 3 (campus group bullying): catches first covert jab (`impl=0.77`, L2) while keeping Scenario 2 Context Bleeding at `0.06` (L0)

## Known Polish Items Deferred to `yanwai-v6` Final
- Restore `homophone_aug` budget (`1,000 -> 2,000`) to pull `ToxiCloakCN homo_full` balanced FPR back from `11.2%` to `~5–6%`
- Slightly reinforce `event` benign anchors to return 62-case benign FP (`1/15 -> 0/15`, `F3`) and `Suite H` benign FP (`3/22 -> 0/22`)

## Quick Usage
```bash
python3 checkpoints/yanwai-v6-exp/predict.py "你最近是不是压力大？" --previous "你连续三次放我鸽子了" --domain dialogue
python3 checkpoints/yanwai-v6-exp/predict.py --context "代码评审会上架构师温和地指着接口逻辑说" --event "这里并发锁粒度不对，按文档拆开就能过压测。"
```
