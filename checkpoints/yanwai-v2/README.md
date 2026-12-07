# Yanwai v2 (言外 v2)

Checkpoint: `checkpoints/yanwai-v2` (warm-started from `checkpoints/yanwai-v1`)  
Saved: `2026-12-07T17:20:00+08:00`  
Weights SHA-256: `a69420da2c764e884fb4979703f15fd7410a073f146cef30d10539d6086a79e9`

## What Changed Over `yanwai-v1`
- Added 300 strictly zero-leakage contrastive rows (`zhtone/yanwai_v2_synth.py`, total 1,472):
  - **Confrontational / 2nd-person accusation 3-way triplets (150 rows)**: covers two-sided disputes (including surface-positive idioms embedded inside accusations) answered by cold mocking deflection vs calm explanation vs playful control.
  - **Sarcastic gratitude vs sincere gratitude (60 rows)**: suppresses surface `joy` under sarcastic `"感谢/谢谢/多亏"` replies.
  - **Credential / educational background snobbery polarity pairs (40 rows)**: strictly disjoint from Suite G1/F5.
  - **Quarrel overt-profanity controls (30 rows) + short colloquial disgust/anger (20 rows)**.
- Enabled mild binary label smoothing (`bce_smooth=0.02`) to prevent logit saturation and sharpen high-precision tail ranking.

## Quick Usage

```bash
python3 "/Users/benjamin/Documents/project-gemini-education/model-training/checkpoints/yanwai-v2/predict.py" \
  '你这人真有意思' \
  --previous '你卖我假货说话还这么理直气壮的啊' \
  --domain dialogue
```

## Verification Snapshot
- **Natural test splits**: CCAC unseen 10 topics AUC **`0.7005`** (`26.7% @ 7.8% FPR`, `30.9% @ 10%`, `11.7% @ 3%`), NLPCC Emotion Macro-F1 **`0.4944`** (Acc `69.9%`), ToxiCN implicit AUC **`0.7845`** (explicit abuse FP `6.5%`), CMMA Sarc AUC **`0.6309`** (Emo Acc `57.9%`), ToSarcasm AUC `0.7882`, Comment1000 `7.4% @ 2.6% FPR`, CIRON AUC `0.8139`.
- **External blind suites (Suites A-G, 0 overlap)**: B4 **`9/10` (`10/10` sens, `0/10` joy, AUC `1.000`)**, G1 unseen demographic polarity **`7/8` Pos, `0/8` FP, `8/8` wins, AUC `1.000`**, F5/F6 **`AUC 1.000`**, C4a/C4b/F6/G6 overt profanity **`0/14` FP**, C1 **`6/10` (AUC `0.887`)**, G3 **`5/8` (`6/8` sens, `7/8` host, AUC `0.963`)**, Suite A **`70/70 (100%)` Top-2** (`68/70` Top-1, short disgust `5/7`), 18 comforting replies `0/18` SarcFP / `0/18` HostFP, `TRUNC_TAIL` `0.935(T)/anger`.
- **Held-out user red-team probes (0 overlap)**: 100% pass across quarrel mockery (`你这人真有意思` / `你可真棒啊` after `卖假货`), original camera probe (`sadness 0.46 + anger 0.36`, `sarc=0.957(T)`), bare disaster (`厨房爆炸了`), blunder irony vs shared panic (`好了好了` vs `坏了坏了`), and good-news control (`joy 0.94`).
