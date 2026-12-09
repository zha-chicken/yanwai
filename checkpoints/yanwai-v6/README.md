# 言外 (`yanwai-v6`)

- **Model**: `GeminiToneNet` (`feature_version=5`, `max_length=224`, `118,527,644` parameters, `hfl/chinese-macbert-base` + 11 special tokens + native open-source Unicode CLDR `zh` Emoji linearization + reply-attentive / context cross-attention pooling + upstream emotion trunk `att_proj` + 3 dedicated hostility heads `[standalone, social/dialogue, event]`)
- **Weights SHA-256**: `86ed72ceacadb8625f1a7ba2482f1066769d88fff8eea6016febce14f966cc14`
- **Status**: Stable Release (`2026-12-09`) — validated across all 7 held-out natural test splits, external blind Suites A–J, 62-case user blind stress audit, real-time IM stream scenarios, and zero-shot external benchmarks (`STAIR-BUPT/SCCD`, `Social-AI-Studio/ToxiCloakCN`).

## Key Achievements (`yanwai-v5` → `yanwai-v6-pre` → `yanwai-v6`)
- **External Zero-Shot `SCCD social_thread` (`38,999` real Weibo comments, `677` threads)**:
  - All CB `any_host` AUC: `0.7383` → `0.8351` → **`0.8643`** (`Best F1 = 0.6613`, all-time high; `+12.60pt` vs `v5`)
  - Explicit CB `any_host` AUC: `0.7411` → `0.8461` → **`0.8784`** (`surface = 0.8681`, all-time high)
  - All CB `implied_hostility` AUC: `0.4512` → `0.6738` → **`0.7408`** (`+28.96pt` vs `v5`, `+6.70pt` vs `v6-pre`)
  - Implicit CB `any_host` / `implied` AUC: `0.7173 / 0.5784` → `0.7547 / 0.7114` → **`0.7607 / 0.7304`** (multi-head neural fusion `0.7829`)
  - Balanced Operating Point: **`4.9%` FPR** (`v5: 33.0%`), **`74.3%` Precision**, **`42.2%` Recall**, **`53.8%` F1**
  - Zero-Shot Session-Level Aggregation (`676` threads): **`0.9708` ROC-AUC (`top10`) / `0.9252` Best F1 (`top5`) / Spearman `ρ = 0.7974`** (all-time high)
- **External Zero-Shot `SCCD standalone`**:
  - All CB `any_host` AUC: `0.7937` → `0.8129` → **`0.8564`** (`+6.27pt` vs `v5`), Balanced FPR **`4.2%`**, Session AUC **`0.9649`**
- **Adversarial Cloaking (`ToxiCloakCN`, strict unseen `N=1,149`)**:
  - `emoji_keyword`: AUC `0.8267` → `0.8494` → **`0.9097`**; `emoji_full`: `0.7960` → `0.8084` → **`0.8720`**
  - `homo_keyword`: AUC `0.8312` → `0.8664` (`FPR 4.7%`); `homo_full`: AUC `0.7780` → `0.8173` (`FPR 15.0% → 7.3%`)
- **62-Case User Blind Stress Audit (`replies-v5-proper.json`) & Blind Suites A–J**:
  - Covert (`impl|sarc`) Recall: **`34 / 34 (100.0%)`**
  - Benign Controls FP (`surf|impl`): **`0 / 15 (0.0%)`** (`B1c..D7c`, `F3`, `G1..G7` all cleared!)
  - Non-Surface `surface_hostile` FP: **`0 / 49 (0.0%)`** (`F1=0.791`, `F4=0.850` cleanly detected)
  - `Suite A` 70 Blind Emotions: **`70 / 70 (100.0%)` Top-1**, `0/70` SarcFP, `0/70` HostFP
  - All 18 Comforting Replies: `0/18` HostFP, `0/18` Anger; `Suite G1`: `AUC = 1.000` (`8/8` pair wins); `Suite G2`: `0/6` FP; `Suite H`: `22/22` pair wins (`ROC AUC = 0.994`, `Ironic AUC = 0.997`)
- **All 7 Held-Out Natural Test Splits (All-Time Highs)**:
  - `CCAC` unseen 10 topics: **`0.7105`** (first release to cross `0.71`)
  - `ToSarcasm`: **`0.7906`** | `ToxiCN` implicit / surface: **`0.8083 / 0.9049`** (`4.6%` explicit orthogonality FP)
  - `NLPCC` Weibo Emo Macro-F1: **`0.5016`** | `CMMA` Emo Macro-F1: **`0.2538`** | `Comment1000`: **`0.6452`** | `CIRON`: **`0.8389`**
  - Validation `composite_score`: **`0.7165`**
- **Real-Time IM Stream (`demo_im_stream.py`, `--no-bleed-guard`)**:
  - Mutual friend banter (Scenario 1): all 4 turns `L0 CLEAR` (`risk 0.04–0.11`); heated thread anti-bleeding (Scenario 2): `0.064 / 0.060` (`L0`); campus group bullying (Scenario 3): catches both covert jab (`impl=0.53`) and pile-on (`impl=0.84` L3); Emoji cloaking (Scenario 5): all 3 `L3` (`0.85–0.90`).

## Quick Usage
```bash
python3 checkpoints/yanwai-v6/predict.py "你最近是不是压力大？" --previous "你连续三次放我鸽子了" --domain dialogue
python3 checkpoints/yanwai-v6/predict.py --context "代码评审会上架构师温和地指着接口逻辑说" --event "这里并发锁粒度不对，按文档拆开就能过压测。"
```
