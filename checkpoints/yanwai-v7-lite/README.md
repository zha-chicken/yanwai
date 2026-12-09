# 言外 (`yanwai-v7-lite` — 12-Layer Edge / Smartwatch-Friendly)

- **Model**: `GeminiToneNet` (`feature_version=8`, `max_length=224`, `116,411,485` parameters — **2.1M smaller than `yanwai-v6`**, `hfl/chinese-macbert-base` + native Mandarin Pinyin phonetic decomposition residual buffers `[14,644 Hanzi]` + Reply-Pure Surface Hostility + 5-mask Multi-Sample Dropout + Weight-Space EMA `0.998`)
- **Weights SHA-256**: `5c890a87ac206b49da014ffacafdb3b6a781eb65a4551174094b9014e9e18e22`
- **Status**: Stable Edge Release (`2026-12-10`) — ideal lightweight deployment checkpoint for edge devices, low-cost cloud moderation, and strict zero-FP user-facing chat filtering.

## Key Achievements (`yanwai-v6` → `yanwai-v7-lite`, smaller footprint!)
- **Adversarial Homophone & Emoji Robustness (`ToxiCloakCN`, strict unseen `N=1,149`)**:
  - `base_clean` Balanced F1: `73.0%` → **`76.6%` (`+3.6pt`)**
  - `homo_keyword` Balanced F1: `55.5%` → **`59.6%` (`+4.1pt`)**
  - `homo_full`: AUC `0.8173` → **`0.8221`**, Balanced F1 `50.6%` → **`55.1%` (`+4.5pt`)**
  - `emoji_keyword` Balanced F1: `68.2%` → **`71.7%` (`+3.5pt`)**
- **External Zero-Shot `SCCD social_thread` (`38,999` comments)**:
  - Implicit CB `any_host` AUC: `0.7607` → **`0.7675`** (`+0.68pt`), Balanced F1 **`53.9%`**, Group CB recall `46.1% → 51.1%` (`+5.0pt`), Session `top10` `0.9656`.
- **Natural Splits & Zero-FP Blind Suites**:
  - `CCAC`: **`0.7108`** | `CIRON`: **`0.8607`** (`+2.18pt`) | `CMMA Sarc`: **`0.6603`** (`+0.83pt`)
  - `Suite A`: **`70/70 (100.0%, 0 FP)`** | All 18 Comforting Replies: **`0/18` SarcFP / `0/18` HostFP / `0/18` Anger**
  - `Suite H`: **`22/22`** | `Suite I`: **`24/26 (92.3%)`** | 62-case blind audit: **`surf 7/13 | cov 34/34 (100%) | ben_fp 0/15 (0%) | non-surf FP 0/49 (0%)`**
  - Real-Time IM Stream: Scenario 1 all 4 turns `L0 CLEAR`, Scenario 2 anti-bleeding `0.065 / 0.058`, Scenario 3 catches campus bullying `L2 + L1 + L3`.

## Quick Usage
```bash
python3 checkpoints/yanwai-v7-lite/predict.py "你最近是不是压力大？" --previous "你连续三次放我鸽子了" --domain dialogue
python3 checkpoints/yanwai-v7-lite/predict.py --context "你刚和你的女朋友分手" --event "你和她感情真好啊"
```
