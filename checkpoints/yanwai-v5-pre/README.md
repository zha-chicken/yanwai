# Yanwai v5-pre (言外 v5-pre — Orthogonal Surface + Implied Preview)

Checkpoint: `checkpoints/yanwai-v5-pre` (clean unified 3-epoch from-scratch `feature_version=4`, best epoch 2)  
Saved: `2026-12-07T22:03:08+08:00`  
Weights SHA-256: `d767cbdc0e684ef440e8bd1112b2bca1c2a6125dbfd2bc02a5567c7007e768f3`

> Preview checkpoint introducing `surface_hostile` (`feature_version=4`) with all-time highs on 6/7 natural benchmarks (`ToxiCN` implicit `0.8063`, `surface_hostile` `0.8989`). Known preview limitation: zero-profanity overt threats / direct humiliation / work-trashing currently route mostly to `implied_hostility` rather than `surface_hostile` — addressed in upcoming `yanwai-v5`.

## What's New in `yanwai-v5-pre`
- **Dedicated orthogonal `surface_hostile` head (`feature_version=4`)**:
  - Adds `surface_hostile_probability` + `flags.surface_hostile` (with domain-calibrated `conservative` / `balanced` / `sensitive` thresholds) for overt verbal abuse, profanity, direct personal insults, and threats.
  - Feeds `surf_proj` into `host_proj` and `emo_proj` so `implied_hostility` stays strictly implicit-only (`explicit_abuse_FP` dropped to `4.8%`) while boosting natural `ToxiCN` implicit AUC to an all-time record **`0.8063`**.
- **All 5 v5 structural upgrades (zero regex, 100% zero leakage)**:
  1. Orthogonal `surface_hostile` trained on `ToxiCN` explicit abuse (`1,760` pos / `5,397` neg) + profanity + non-profane direct insults/threats vs firm assertive boundary-setting.
  2. Earthy/crude hyperbolic sarcasm vs literal disgust vs vulgar insult triplets (fixes crude-imagery sarcasm suppression).
  3. High-prior resignation / martyrdom idiom benign controls + past-toxic-relationship supportive contexts.
  4. Polite warm-body-language pigeonholing / ceiling-setting minimal pairs.
  5. Calm, non-sarcastic covert manipulation in `dialogue` mode (gaslighting denial, veiled rumor-planting, pseudo-objective dismissal, calm guilt-tripping).

## Quick Usage

```bash
# 1) Overt surface hostility (surface_hostile=true, implied_hostility=false)
python3 "/Users/benjamin/Documents/project-gemini-education/model-training/checkpoints/yanwai-v5/predict.py" \
  '关你屁事，傻逼，滚蛋吧你！' \
  --previous '你卖我假货说话还这么理直气壮的啊' \
  --domain dialogue

# 2) Narrative event mode (covert hostility / context disambiguation)
python3 "/Users/benjamin/Documents/project-gemini-education/model-training/checkpoints/yanwai-v5/predict.py" \
  --context '你在战略会上提出调整产品方向、重排优先级，并给出数据依据。资深同事此前多次打断你，这次不回应数据，只笑着拍拍你肩膀说' \
  --event '你挺适合做执行的。'

# 3) Earthy hyperbolic sarcasm (sarcasm=true, implied_hostility=false, surface_hostile=false)
python3 "/Users/benjamin/Documents/project-gemini-education/model-training/checkpoints/yanwai-v5/predict.py" \
  --context '豆子这个人吃饭一直很慢' \
  --event '吃得真快啊，第一口都变成屎了吧'
```

Supported `--domain`: `standalone`, `social`, `dialogue`, `weibo-irony`, `event`.  
Supported `--profile`: `conservative`, `balanced` (default), `sensitive`.

## Verification Snapshot
- **All 7 Natural Held-Out Test Splits (All-Time Highs across 6/7!)**:
  - `ToxiCN` implicit AUC **`0.8063`** (`23.8% @ 3.3% FPR`, explicit FP **`4.8%`**) | `surface_hostile` AUC **`0.8989`** (`53.2% @ 1.8%` benign FPR)
  - `NLPCC` Emotion Macro-F1 **`0.5012`**, Acc **`72.3%`**
  - `CMMA` dialogue Sarc AUC **`0.6618`**, Emo Acc **`65.3%`** (Macro-F1 `0.2399`)
  - `CCAC` 10 unseen topics AUC **`0.7044`** (`@10% FPR 30.3%`, `@3% FPR 11.0%`)
  - `CIRON` Weibo irony AUC **`0.8521`**
  - `Comment1000` AUC **`0.6397`** (`7.2% @ 2.4% FPR`)
  - `ToSarcasm` AUC **`0.7872`**
- **Blind Suites H / I / J & `replies.json` & 11 Red-Team Probes (0 overlap)**:
  - **Suite J** (Surface vs Implied vs Firm Boundary vs Earthy Sarcasm): **`14/14 (100%)`** exact 3-flag match
  - **`replies.json` 27-case stress test**: Event TP **`9/9 (100%)`**, Event Benign FP **`1/9`** (`3.2/7.2/8.2` all fixed `0.010–0.018`), Pair Wins **`9/9`**, Dialogue TP **`7/9`** (`2.3` `0.865(T)`, `6.3` `0.506` sens), Surface FP **`0/27`**
  - **Suite H**: Hostility TP **`22/22 (100%)`**, Pair Wins **`22/22`**, ROC AUC **`0.988`**, Ironic Sarc **`14/14`**, Overt Profanity Implied FP **`0/4`**
  - **Suite I**: Balanced Hostility TP **`23/26 (88.5%)`**, Concrete Context Disambiguation **`6/6 (100%)`** (`0.978–0.992` vs `0.008–0.013`)
  - **Suites A–G**: Suite A **`69/70` Top-1 / `70/70` Top-2 (`0/70` FP)**, `B4` **`10/10` (`0/10` joy)**, `B5` **`8/10` (`AUC 0.980`)**, `G2` comfort **`0/6`**, `G3` **`7/8` (`8/8` host, `AUC 0.988`)**, `G4/G5` **`5/8` (`7/8` sens, `0/6` FP, `AUC 0.958`)**, ALL 14 overt profanity implied FP **`0/14`**, `TRUNC_TAIL` **`0.949(T)/anger`**, `EARLIER` **`0.503 -> 0.791`**.
  - **All 11 Held-Out Red-Team Probes**: **`11/11 (100%)`** pass (`卖假货->关你屁事` `surf=0.958(T)/impl=0.047(F)`, `豆子->化石` `sarc=0.716(T)`, `豆子->屎` `sarc=0.398(T)/surf=0.031(F)`).
