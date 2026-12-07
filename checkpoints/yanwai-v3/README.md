# Yanwai v3 (言外 v3 — Narrative Event Mode)

Checkpoint: `checkpoints/yanwai-v3` (warm-started from `checkpoints/yanwai-v2`, `feature_version=3`)  
Saved: `2026-12-07T18:14:00+08:00`  
Weights SHA-256: `bc5461e85d45219cd27f694edc9a08f33d0fa53f12c131a15d7dc5558c4743eb`

## What's New in `yanwai-v3`
- **Dedicated `event` mode (`domain="event"`, `--context` + `--event`)**:
  - Adds `[MODE_EVENT]` special token + dedicated event sarcasm (`sarc_head[2]`) & event implicit-hostility (`host_head[1]`) heads with separate held-out Platt calibration & thresholds.
  - Strictly unified definitions: `emotions` = speaker/actor's true underlying emotion; `implied_hostility` = implicit-only (including passive-aggression, backhanded praise, gaslighting/DARVO, moral kidnapping, stonewalling, disguised negging, subtweeting; overt profanity stays `False` and maps to `anger`/`disgust`).
  - Trained on 244 zero-leakage narrative `context + event` rows + 60 disjoint calibration rows (`zhtone/event_synth.py`) across Workplace, Family, Friends, Intimate, Group Chat, Mixed Action+Speech, and Event Profanity controls.

## Quick Usage

```bash
# New narrative event mode (--context + --event auto-selects domain="event")
python3 "/Users/benjamin/Documents/project-gemini-education/model-training/checkpoints/yanwai-v3/predict.py" \
  --context '你刚在会上提方案，同事此前已否过你两次，这次当众说' \
  --event '你这个想法挺有创意的，不过我们还是要考虑落地哈。'

# Non-sarcastic implicit hostility / stonewalling
python3 "/Users/benjamin/Documents/project-gemini-education/model-training/checkpoints/yanwai-v3/predict.py" \
  --context '你指出他失约，他回' \
  --event '你要这么想我也没办法。'

# Dialogue / social / standalone modes remain 100% compatible
python3 "/Users/benjamin/Documents/project-gemini-education/model-training/checkpoints/yanwai-v3/predict.py" \
  '你这人真有意思' --previous '你卖我假货说话还这么理直气壮的啊' --domain dialogue
```

## Verification Snapshot
- **Suite H Blind Event Benchmark (User's 22-row CSV + 22 same-utterance benign controls + 4 profanity, 0 overlap)**:
  - Hostility TP: **`19/22 (86.4%)`** (vs `yanwai-v2` `7/22`) | Benign FP: **`1/22 (4.5%)`** | Pair Wins: **`22/22 (100%)`** | ROC AUC: **`0.979`**
  - Either (`host | sarc`) TP/FP: **`20/22 (90.9%)` vs `1/22 (4.5%)`**
  - Ironic Sarcasm TP: **`12/14`** | Benign Sarc FP: **`0/22`** | Ironic-vs-Benign AUC: **`1.000`**
  - Overt Profanity Host FP: **`0/4`** (`0.014–0.016`)
- **Suite I Blind Covert Mechanisms Benchmark (User's 26-row high-subtlety table + 6 concrete context disambiguation pairs, 0 overlap)**:
  - Balanced Hostility TP: **`20/26 (76.9%)`** (`sensitive`: **`24/26 (92.3%)`**) — Workplace `7/9`, Family `3/4`, Friends `4/6`, Intimate `4/5`, Group Chat `2/2`
  - Concrete Context Disambiguation (same phrase in toxic/emotional vs genuinely helpful context): **`5/6` cliff-edge flips** (`0.96–0.98 True` vs `0.015–0.020 False`, including `我说这些可能不讨喜，但我不能不说。` `0.983(T)` vs `0.018(F)`)
- **Suites A-G & All 9 Red-Team Probes**: B4 **`10/10` (`AUC 1.000`, `0/10` joy)**, Suite A **`69/70 (98.6%)` (`0/70` FP)**, 18 comforting replies **`0/18`**, ALL 14 overt profanity controls **`0/14`**, G4/G5 **`AUC 1.000`**, C1 **`7/10`**, ALL 9 prior red-team probes pass.
- **Natural Test Splits (Note on cumulative warm-start drift)**: NLPCC Acc **`70.3%`**, ToSarcasm AUC **`0.7939`**, CCAC `@3% FPR` **`12.0%`** (AUC `0.6715`), ToxiCN explicit abuse FP **`5.4%`** (implicit AUC `0.7320`), CMMA Sarc AUC `0.5986`, CIRON AUC `0.7892`. (A single-pass from-scratch retrain is recommended if maximum natural ToxiCN/CCAC AUC is needed alongside event mode.)
