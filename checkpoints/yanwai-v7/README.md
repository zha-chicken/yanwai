# 言外 (`yanwai-v7` — 24-Layer Flagship)

- **Model**: `GeminiToneNet` (`feature_version=8`, `max_length=224`, `343,706,205` parameters, `hfl/chinese-roberta-wwm-ext-large` + native Mandarin Pinyin phonetic decomposition residual buffers `[14,644 Hanzi]` + Reply-Pure Surface Hostility + 5-mask Multi-Sample Dropout + Weight-Space EMA `0.998` + `11` special tokens + Unicode CLDR `zh` Emoji linearization)
- **Weights SHA-256**: `e27d75dad25d8a59aa6bc4af0ed4a808a68c2f4face9c996d4b01a4263384940`
- **Status**: Stable Flagship Release (`2026-12-10`) — all-time champion across zero-shot `STAIR-BUPT/SCCD`, `Social-AI-Studio/ToxiCloakCN`, 7 held-out natural test splits, Suites A–J, 62-case user blind stress audit, and 5-scenario Xiaotiancai IM Stream Demo.

## Key Achievements (`yanwai-v6` → `yanwai-v7`)
- **Validation `composite_score`**: `0.7165` → **`0.7232`** (`+0.67pt`, all-time high)
- **External Zero-Shot `SCCD social_thread` (`38,999` real Weibo comments, `677` threads)**:
  - All CB `any_host` AUC: `0.8643` → **`0.8673`** (`AP = 0.7055` first >0.70!, `Best F1 = 0.6652`, all-time high)
  - All CB `surface_hostile` AUC: `0.8519` → **`0.8637`** (`+1.18pt`, Reply-Pure Surface Hostility)
  - Explicit CB `any_host` AUC: `0.8784` → **`0.8794`** (all-time high)
  - Implicit CB `any_host` AUC: `0.7607` → **`0.7786`** (`+1.79pt`, `Best F1 0.2242` `+2.49pt`, `TPR@10% 42.7%` `+4.6pt`)
  - Balanced Operating Point: **`58.3%` F1** (`+4.5pt` vs `v6`; `P 73.8% / R 48.2% / FPR 5.8%`)
  - Individual / Group CB Recall (balanced): `39.6% → 43.6%` (`+4.0pt`) / `46.1% → 55.2%` (`+9.1pt`)
  - Zero-Shot Session-Level (`top10_mean_any`): **`0.9725` ROC-AUC / `0.9246` Best F1**
- **External Zero-Shot `SCCD standalone`**:
  - All CB `any_host` AUC: `0.8564` → **`0.8601`** (`AP 0.7001`, `Best F1 0.6536`, `FPR 4.2%`, Implicit **`0.7707`** `+2.17pt`)
- **Adversarial Cloaking (`ToxiCloakCN`, strict unseen `N=1,149`)**:
  - `base_clean`: **`0.9268`** (`Best F1 89.37%`, `Bal F1 74.0%`)
  - `homo_keyword`: `0.8639` (`Bal F1 57.0%`, `ASR 36.2%`); `homo_full`: **`0.8220`** (`select+cal 0.8333` `+1.35pt`)
- **All 7 Held-Out Natural Splits & Blind Suites**:
  - `CCAC`: **`0.7116`** | `Comment1000`: **`0.6839`** (`+3.87pt` all-time high!) | `CIRON`: **`0.8673`** (`+2.84pt`) | `CMMA Sarc`: **`0.6641`** (`Acc 64.8%`)
  - `Suite G1`: `AUC = 1.000` (`8/8` wins, `0 FP`) | `Suite J`: **`14/14 (100%)`** | 62-case blind audit: **`surf 9/13 (+3!) | cov 34/34 (100%) | non-surf FP 0/49`**
  - Real-Time IM Stream (`demo_im_stream.py`): best overall — only model catching campus group pile-on at `L2 + L3 + L3` AND chronic slow-burn PUA across both Day 3 (`L2`) and Day 4 (`L1`) with zero context-bleeding FP.

## Quick Usage
```bash
python3 checkpoints/yanwai-v7/predict.py "你最近是不是压力大？" --previous "你连续三次放我鸽子了" --domain dialogue
python3 checkpoints/yanwai-v7/predict.py --context "代码评审会上架构师温和地指着接口逻辑说" --event "这里并发锁粒度不对，按文档拆开就能过压测。"
```
