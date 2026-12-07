# Yanwai v1 (言外 v1)

Checkpoint: `checkpoints/yanwai-v1` (promoted from `artifacts/gemini-v3`)  
Saved: `2026-12-06T23:01:00+08:00`  
Weights SHA-256: `56eb190ac10f4f2fe9fa8bc57f846d00eeecd4721ea4141184b175cebbd658b8`

## Overview
End-to-end neural Chinese tone model predicting **7 underlying emotions** (`neutral`, `joy`, `sadness`, `anger`, `fear`, `disgust`, `surprise`), **sarcasm / irony**, and **implied hostility** (strictly implicit-only; overt profanity remains `false` while predicting `anger`/`disgust`). Zero regex post-processing rules.

- **Signed context-reply interaction (`feature_version=2`)**: `[cls, r_mean, r_max, c_mean, c_max, r*c, r-c, |r-c|, has_ctx]` with coupled heads (`sarcasm -> hostility -> true emotion`).
- **Affective emoji tokens**: native special tokens for `🙂`/`[微笑]`, `😊`/`😄`, `[狗头]`/`🙃`, `🙄`/`[白眼]`, `🎉`, etc.; unmapped OOV Unicode stripped to eliminate `[UNK]` bias.
- **Training data**: 7 natural Chinese corpora (NLPCC, CMMA with sarcastic-`joy` emotion masking, ToxiCN, CCAC, ToSarcasm, CIRON, Comment1000) + 1,172 zero-leakage contrastive quadruplets (`zhtone/gemini_synth.py`).

## Quick Usage

```bash
# Social / contextual sarcasm (default domain when --previous is provided)
python3 "/Users/benjamin/Documents/project-gemini-education/model-training/checkpoints/yanwai-v1/predict.py" \
  '好了好了，这下好了' \
  --previous '对不起，项目被我误删了，备份不知道去哪了' \
  --domain dialogue

# Standalone post
python3 "/Users/benjamin/Documents/project-gemini-education/model-training/checkpoints/yanwai-v1/predict.py" \
  '这餐厅上菜速度快得惊人，我从午饭硬生生等成了晚饭。'

# Multi-turn dialogue with --earlier
python3 "/Users/benjamin/Documents/project-gemini-education/model-training/checkpoints/yanwai-v1/predict.py" \
  '没事，你忙你的吧' \
  --previous '今晚又临时有事来不了了' \
  --earlier '周一你说加班放我鸽子' '周三你又说忘带钥匙没来' \
  --domain dialogue
```

Supported `--domain`: `standalone`, `social`, `dialogue`, `weibo-irony` (auto-detected if omitted).  
Supported `--profile`: `conservative`, `balanced` (default), `sensitive`.

## Verification Snapshot
- **Natural test splits**: CCAC unseen 10 topics `28.1% @ 8.7% FPR` (`30.3% @ 10%`, `9.7% @ 3%`), ToSarcasm AUC `0.7966`, ToxiCN implicit AUC `0.7829` (`23.0% @ 3.8% FPR`), NLPCC Emotion Acc `68.7%` (Macro-F1 `0.4790`), CMMA Sarc AUC `0.6286`, CIRON AUC `0.8352`, Comment1000 `3.8% @ 1.5% FPR`.
- **External blind suites (Suites A-G, 0 overlap)**: Suite A Emotions `69/70 (98.6%)` (`0/70` FP), 18/18 comforting replies `0/18` FP, G1 unseen demographic polarity `7/8` Pos / `0/8` FP (AUC `0.938`), G3 unseen social sarcasm `6/8` (`8/8` host, `0/8` joy, AUC `0.975`), G4/G5 unseen standalone sarcasm AUC `1.000` (`0/6` FP), B4 `8/10` (AUC `0.990`), B5 `8/10` (AUC `0.970`), Minimal Pairs `10/10` Sarc & `10/10` Host, `TRUNC_TAIL` `0.939(T)/anger`.
