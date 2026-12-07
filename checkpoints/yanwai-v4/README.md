# Yanwai v4 (言外 v4 — Unified Flagship)

Checkpoint: `checkpoints/yanwai-v4` (clean unified from-scratch `feature_version=3` + 1-epoch warm-comfort polish)  
Saved: `2026-12-07T19:29:00+08:00`  
Weights SHA-256: `ed6b01cacf94e94ecf8f06c1a0fb783b8068a9e7f73d56931fc9c4862f1d0113`

## Highlights
- **Unified single-pass `feature_version=3` architecture**: restores peak natural benchmark generalization (`ToxiCN`, `CIRON`, `CMMA`, `NLPCC`, `CCAC @3% FPR`) while delivering near-perfect narrative `event` mode across both explicit passive-aggression and high-subtlety covert mechanisms.
- **Zero regex post-processing rules** and **100% verified zero leakage** across all 7 natural test splits, Suites A-I, and all 9 held-out user red-team probes.
- **Zero false positives** on all 18 comforting replies (`0/18` SarcFP, `0/18` HostFP, `0/18` Anger), all 14 blind overt-profanity controls (`0/14`), all 4 event profanity controls (`0/4`), all 20 sarcasm hard negatives (`B6a`/`B6b` `0/20`), and Suite A (`0/70` FP).

## Quick Usage

```bash
# Narrative event mode (--context + --event auto-selects domain="event")
python3 "/Users/benjamin/Documents/project-gemini-education/model-training/checkpoints/yanwai-v4/predict.py" \
  --context '亲戚反复干涉你的婚恋和工作，你明确表达被冒犯后，对方情绪激动地继续指责你不懂事并说' \
  --event '我说这些可能不讨喜，但我不能不说。'

# Dialogue / social / standalone modes
python3 "/Users/benjamin/Documents/project-gemini-education/model-training/checkpoints/yanwai-v4/predict.py" \
  '你这人真有意思' --previous '你卖我假货说话还这么理直气壮的啊' --domain dialogue
```

Supported `--domain`: `standalone`, `social`, `dialogue`, `weibo-irony`, `event`.  
Supported `--profile`: `conservative`, `balanced` (default), `sensitive`.

## Verification Snapshot
- **Suite H Blind Event Benchmark (22 toxic + 22 same-utterance benign + 4 profanity)**:
  - Hostility TP **`22/22 (100%)`** | Pair Wins **`22/22 (100%)`** | Host ROC AUC **`0.996`** | Benign FP `2/22`
  - Ironic Sarcasm TP **`14/14 (100%)`** | Ironic-vs-Benign AUC **`0.997`** | Overt Profanity **`0/4`**
- **Suite I Blind Covert Mechanisms (26 high-subtlety + 6 concrete disambiguation pairs)**:
  - Balanced Hostility TP **`25/26 (96.2%)`**
  - Concrete Context Disambiguation: **`6/6 (100%)`** cliff-edge flips (`0.998–0.999 True` vs `0.013–0.020 False`)
- **Suites A-G & All 9 Red-Team Probes**:
  - Suite A **`69/70 (98.6%)` (`0/70` FP)**, short disgust `5/7`
  - ALL 18 Comforting Replies **`0/18` SarcFP / `0/18` HostFP / `0/18` Anger**
  - G3 **`7/8` (`8/8` sens, `8/8` host, AUC `1.000`)**, G1 **`8/8` wins (`8/8` sens, `0/8` FP, AUC `1.000`)**, C2 **`AUC 1.000`**, B1 **`AUC 0.990`**, B4 **`9/10` (`AUC 0.990`)**, B5 **`AUC 0.970`**, ALL 14 overt profanity **`0/14`**, `TRUNC_TAIL 0.898(T)/anger`, `EARLIER 0.391 -> 0.691`, ALL 9 user red-team probes **`9/9`**.
- **All 7 Natural Held-Out Test Splits**:
  - ToxiCN implicit AUC **`0.7814`** (`3.1%` FPR), NLPCC Macro-F1 **`0.4937`** (`69.5%` Acc), CMMA Sarc AUC **`0.6405`**, CIRON AUC **`0.8338`**, ToSarcasm AUC **`0.7894`**, Comment1000 AUC **`0.6091`** (`9.3%@4.6%`), CCAC **`@3% FPR = 12.5%`** (AUC `0.6752`).
