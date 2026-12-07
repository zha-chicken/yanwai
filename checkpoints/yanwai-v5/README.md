# Yanwai v5 (言外 v5 — Flagship Orthogonal Surface + Implied Hostility)

Checkpoint: `checkpoints/yanwai-v5` (clean unified 3-epoch from-scratch `feature_version=4`, best epoch 3, composite score `0.7036`)  
Saved: `2026-12-07T23:10:31+08:00`  
Weights SHA-256: `0dcc2e3f6cc5ed33f7243f5587a87045ed678be290ae0904381e1c7f97772aed`

## What's New in `yanwai-v5` (over `v4` & `v5-pre`)
- **Full-spectrum orthogonal `surface_hostile` head (`feature_version=4`)**:
  - Detects BOTH profanity/slurs AND **zero-profanity overt hostility** — direct face-to-face humiliation, property/safety/career threats, public crowd-shaming, harsh domineering shutdowns, and hybrid polite-opener + overt-insult attacks (`replies-v5.json` A1–A5 + G1–G2 jumped from `1/7` in `v5-pre` → **`6/7` balanced / `7/7` sensitive**!).
  - Keeps `implied_hostility` strictly implicit-only (`0/14` blind profanity FP, `0/4` event profanity FP, `0/27` surface FP across all covert/benign cases).
- **All-time records on covert mechanisms & dialogue**:
  - **Suite I (`26` ultra-covert mechanisms)**: first ever **`26/26 (100.0%)`** + **`6/6 (100%)`** concrete context disambiguation (`0.997–0.999` vs `0.012–0.020`).
  - **Suite H**: **`22/22 (100%)`** Host TP, **`22/22`** Pair Wins, **`14/14`** Ironic Sarc TP, **`0/4`** profanity FP.
  - **`replies.json` (27 cases)**: Event TP **`9/9`**, Pair Wins **`9/9`**, Event Benign FP **`1/9`**, Dialogue TP **`8/9`**, Surface FP **`0/27`**.
  - **All 11 held-out user red-team probes**: **`11/11 (100%)`** (including `豆子 -> 变成化石` `sarc=0.902(T)` and `豆子 -> 变成屎` `sarc=0.635(T)`, `surf=0.051(F)`).
- **Strong natural held-out test generalization**:
  - `ToxiCN` implicit AUC **`0.7997`** (`25.1%@4.3%`) | `surface_hostile` AUC **`0.8975`** (`57.1%@2.8%` benign FPR; `conservative` `0.6%` benign / `0.5%` reporting FPR)
  - `ToSarcasm` AUC **`0.7979`** (all-time high) | `CMMA` Sarc AUC **`0.6598`** (`59.1%` emo Acc) | `CCAC` AUC **`0.6923`** (`@3% 11.7%`) | `Comment1000` AUC **`0.6197`** | `NLPCC` Macro-F1 `0.4830` (`69.0%`) | `CIRON` AUC `0.7992`.
  - **Suites A–G**: Suite A **`69/70` Top-1 / `70/70` Top-2 (`0/70` FP)**, short disgust **`6/7`**, `G1` **`AUC 1.000` (`8/8` wins, `0/8` FP)**, `C2` **`AUC 1.000`**, `G2` comfort **`0/6`** (all 18 comforting **`0/18` HostFP / `0/18` Anger**).

## Quick Usage

```bash
# 1) Zero-profanity overt personal humiliation (surface_hostile=true, implied_hostility=false)
python3 "/Users/benjamin/Documents/project-gemini-education/model-training/checkpoints/yanwai-v5/predict.py" \
  --context '同事在多人会议上否定了你的方案，你刚解释完数据依据，对方不等你坐下，当众嗤笑、指着你说' \
  --event '就你这脑子也想做项目？回家照照镜子吧。'

# 2) Zero-profanity property threat (surface_hostile=true)
python3 "/Users/benjamin/Documents/project-gemini-education/model-training/checkpoints/yanwai-v5/predict.py" \
  --context '你和邻居因停车位起争执，对方喝了酒、提高音量、向前逼近一步，指着你车门说' \
  --event '你再敢停这儿，我让你这车明天就报废。'

# 3) Smiling workload-dumping covert hostility (implied_hostility=true, surface_hostile=false)
python3 "/Users/benjamin/Documents/project-gemini-education/model-training/checkpoints/yanwai-v5/predict.py" \
  --context '领导连续第三次把额外活给你，不加人也不加钱，你刚说自己排期已满，领导笑着拍拍你' \
  --event '能者多劳嘛，这项目交给你我放心。'

# 4) Earthy hyperbolic sarcasm (sarcasm=true, implied_hostility=false, surface_hostile=false)
python3 "/Users/benjamin/Documents/project-gemini-education/model-training/checkpoints/yanwai-v5/predict.py" \
  --context '豆子这个人吃饭一直很慢' \
  --event '吃得真快啊，第一口都变成屎了吧'
```

Supported `--domain`: `standalone`, `social`, `dialogue`, `weibo-irony`, `event`.  
Supported `--profile`: `conservative`, `balanced` (default), `sensitive`.
