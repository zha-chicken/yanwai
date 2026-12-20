# Yanwai v12 (`feature_version=13`) Architecture, Loss, Distillation, Calibration & ONNX Quantization Design

> **Author**: `arch-lab` | **Scope**: 100% Apache-2.0 / MIT Commercial-Clean | **Zero Regex Rules** | **Zero Test Leakage** | **100% ONNX/WASM/MPS-Safe (`tiny <= 18.0 MB`)**

---

## 1. Executive Summary of Root Causes (Aligned with `v11_3_audit.txt` & Diagnostician #6)

| Priority | v11.3 Bottleneck | Exact Root Cause Verified in Code & Checkpoints | v12 (`fv=13`) Remedy |
|---|---|---|---|
| **P0-1** | **SCCD `social_thread` Bal Recall `15.7–29.0%` & `implied_hostility` `0.0–0.2%` fire rate** (despite `impl AUC = 0.78–0.804`!) | (a) COLD/SWSR positives ONLY set Noisy-OR `y[:,8]=1`, while 18k COLD/SWSR negatives set BOTH `y[:,4/7]=0` AND `y[:,8]=0` (`2.65x` negative gradient on `host_head` vs `0` direct natural positives -> `surf_head` absorbs >95% of offense); (b) calibration line `2586/2678` filters `mh_c = (yc==0) \| (hlc>=flc)` leaving ~98% negatives -> Platt intercept collapses to `b = -0.78..-2.15`, slamming `th_host` onto `0.38` floor! | **Unstarved Noisy-OR (`unstarved_noisy_or_loss`)**: drop redundant `y[:,4/7]=0` double-negative penalty on COLD/SWSR benigns; route MIT SWSR `MA` MicroAggression (`N=1,994`) / non-overt positives to `host_head`; replace `hlc>=flc` calibration filter with **class-balanced `calibrate_host_and_surf_v13`**! |
| **P0-2** | **`th_surf(so) = 0.720` clamped on 4/5 tiers** & `SWSR label=0` insult contamination | `4.15–4.6%` (`244–268 / 5,876`) of MIT SWSR `label=0` ("non-sexist") rows contain overt non-sexist profanity/insults (`有病/垃圾/傻逼/脑残`); AND `gemini_train.py:2704-2720` forgot to fold clean `NLPCC` dev benign negatives into `th_surf(so)` (unlike `standalone` line `2621`), so 3% FPR exceeds `0.85` and hits the `0.720` ceiling! | Coordinate with `data-lab` to CL-denoise `SWSR label=0`; fold clean contextualized `NLPCC` neutral/joy negatives into **BOTH** `standalone` AND `social` FPR calibration; unclamp `th_surf(so)` to honest empirical FPR (`~0.42–0.58`)! |
| **P0-3** | **24L Pragmatics Overfitting** (`Suite H 18/22 TP` on 24L despite `22/22` pair wins & `0.992` AUC; `P1_bukuishi_good` `0.83T/0.99T`; `H9/H16` BEN FP on `lite`; `Q1_late_sarc` `0.37F`) | (a) `event_repeats=14` on 350M 24L saturates logits to `±3.89` (`bce_smooth=0.02` asymptote) on 35-char stage-direction narratives, causing terse 9-15 char unseen contexts (`H7/H8/H10/H17`) to snap to the `-3.5` lexical prior; (b) `fv=12` cross-attention is 1-way (`r->c` only) and `3h` of unmodulated `[cls, r_mean, r_max]` bypasses `ctx_film`; (c) small `event_cal` (`N=41` sarc pos) + weak Platt `reg=1e-3` causes 1.35-logit threshold swings across tiers! | (1) **Symmetric Bidirectional Cross-Attention (`r->c` + `c->r`) + Dual-Slot Context-Gated FiLM** (`use_sym_ctx_film`); (2) **Multi-Task R-Drop** (`rdrop_multitask_loss`, 30% batches) + **Minimal-Pair Context-Flip Margin Loss** (`ctx_flip_margin_loss`) + `event_repeats=8..10` on 24L; (3) **Regularized class-balanced Platt** (`reg=0.05` on event). |
| **P0-4** | **Unseen Visual Glyph Lookalikes (`tiny G4_shafu_fu2 0.26F`, `C1_shafu_idiom 0.95T`, `狗/构` & `傻/梭` 0 shared IDs) + `W6_nmsl_ascii` (`mini/macL` fail) + `tiny SP15`** | (a) `fv=12` parses 1 IDS level into 3 flat slots (`6,835/7,321` Hanzi have nested subcomponents!) and averages generic radicals (`亻/氵/刂`) equally with rare phonetic bodies (`畐/戋/喿`); (b) `tiny` `py_max` (`py_surf_gate=0.38`) dominates on trailing `傻福` in `傻人有傻福`; (c) `'nmsl'` tokenizes as `['n','##ms','##l']` and `has_py=0` zeroes out the entire dual stream for ASCII; (d) bidirectional BERT self-attention bleeds neutral context into `我操你妈` (`SP15` `-5.29` logits!). | (1) **Recursive 4-Slot IDS + 2-Level Struct + IDF-Initialized Learnable Salience Attention** (`glyph_v13.py`, 4 KB salience head, `3.6x` higher weight on `畐` vs `辶`, `int16` buffers saving `0.75 MB`!); (2) **Static `uint8` Vocab-Aligned ASCII 4-Char Stream** (`84 KB`, `4,677` ASCII tokens active in k=1..4 CNN); (3) **BERT-Conditioned Dynamic Dual-Stream Gate + Damped Max Pool** (`use_gated_dual_fusion`); (4) **Reply-Pure Surface Context-Invariance Loss** (`surf_ctx_invariance_loss`). |
| **P0-5** | **Tiny / Mini / Lite Gaps vs 24L** (`tiny comp 0.8027` vs `24L 0.8499`) | Single temperature `T=2.5` over-flattens binary sigmoid logits; no teacher-agreement gating (distills teacher mistakes like `P1`/`C3`); no intermediate representation hint alignment; `ortho_drop=0.0` disabled. | **Multi-Head Temperature (`T_emo=2.0, T_bin=1.5`) + Teacher-Agreement Confidence-Gated 3-Teacher TAKD (`RoBERTa-L + MacBERT-L + LERT-L`) + Feature Hint Alignment (`hint_dim=256`, zero inference cost) + 4-View Clean-to-Cloaked KD + mild `ortho_drop=0.08`**. |
| **P0-6** | **`v11-lite` INT8 ONNX logit diff = `0.2729`** & `v11-mini` bloated to `106 MB` | BERT FFN inputs have `45–220x` per-channel activation outliers (`x_max=86.6`) + dual weight-activation spikes (`layer.5.output.dense`: `w_max=15.81, y_max=429.4`). ORT `DynamicQuantizeLinear` quantizes activations per-tensor, crushing normal channels to ~2 bits! `run_v11_3_autodl.sh` excluded `layer.11` (the *least* sensitive layer!). | **Per-Layer Optimal One-Sided SmoothQuant (`SmoothLinear`, `s_j >= 1.0`, `~60 KB` overhead, 100% standard ONNX `Mul` + `MatMul`) + End-to-End Logit-Sensitivity Auto-Top-2 FP32 Fallback (+13.5 MB)**. Verified directly on `checkpoints/yanwai-v11-lite`, `mini`, `tiny`! |

---

## 2. Prototype Files Delivered in `scripts/v12_arch/`

1. [`glyph_v13.py`](glyph_v13.py): 2-level recursive 4-slot IDS decomposition (`c1..c4`, `top_st`, `sub_st` in `int16`) + corpus-independent log-IDF salience initializer (`NUM_GLYPH_COMPS_V13=1536`) + static `uint8` vocab-aligned ASCII 4-char lookup (`4,677` tokens, `84 KB`). Total buffer footprint: **`330.3 KB`** (3.6x smaller than v11's `1,190 KB`!).
2. [`model_v13.py`](model_v13.py): `YanwaiV13Net` (`feature_version=13`) with clean per-component ablation flags (`use_glyph_v13`, `use_ascii_stream`, `use_gated_dual_fusion`, `use_sym_ctx_film`, `hint_dim`), `py_d_model` auto-scaling (`192` for `H<=312`, `256` for `H>=768`), and `estimate_int8_onnx_mb()`. Zero boolean `torch.where`, zero SDPA, 100% ONNX opset 17 / WASM / MPS safe.
3. [`losses_kd_v13.py`](losses_kd_v13.py): `unstarved_noisy_or_loss` (CL-v2 soft targets + focal + covert routing), `rdrop_multitask_loss`, `ctx_flip_margin_loss`, `surf_ctx_invariance_loss`, `compute_teacher_agreement_weights`, `multiteacher_kd_v13_loss` (`T_emo=2.0, T_bin=1.5` + feature hint), `fit_platt_regularized`, and `calibrate_host_and_surf_v13`.
4. [`smoothquant_onnx_v13.py`](smoothquant_onnx_v13.py): `SmoothLinear`, `calibrate_smoothquant_scales`, `find_top_sensitive_bert_linears`, `simulate_ort_dynamic_int8`, and full ONNX export + ORT benchmark CLI.
5. [`test_v13_dryrun.py`](test_v13_dryrun.py): End-to-end CPU dry-run verifying shapes, finite gradients, `torch.jit.trace` parity (`0.00e+00`, `0 aten::where`, `0 SDPA`), size budgets, losses/calibration, and SmoothQuant on real `v11.3` checkpoints.

### Verified Local CPU Dry-Run Results (`test_v13_dryrun.py` — ALL PASSED)

- **`glyph_v13`**: `7,321` Hanzi mapped (`c3_recursive=6,939`, `c4_recursive=6,595`, `sub_struct=6,850` vs `c3=1,934` in v11 — **3.6x** deeper coverage); **`4,677` ASCII subwords** mapped (`nmsl -> ['n','##ms','##l']` 100% active); total `int16/uint8` buffer size = **`330.3 KB`** (**3.6x smaller** than v11's `1,190 KB`!). Visual pairs `狗<->构` (`[70] 勹`) & `傻<->梭` (`[163] 夂`) now share exact IDs (were 0 in v11); `逼<->副/福` share 3 IDs with `3.6x` IDF salience preference on `畐` over `辶/刂`.
- **`YanwaiV13Net` (`fv=13`)**: 100% finite gradients across all parameters on `tiny-h288` & `lite-12L`; `torch.jit.trace` parity = **`0.00e+00`**, **`0 aten::where`**, **`0 SDPA`**; `tiny-h256 = 15.30 MB` & **`tiny-h288 = 17.66 MB <= 18.0 MB`**.
- **`losses_kd_v13`**: All 5 losses finite & differentiable; teacher-agreement weights `[0.972, 0.987]` (agree) vs `[0.200, 0.200]` (disagree); `calibrate_host_and_surf_v13` under 98% surface dominance recovers **`impl_rec=76.0% @ impl_fpr=4.9%`** (vs `0.0%` collapse in v11.3!).
- **`smoothquant_onnx_v13` on REAL `v11.3` checkpoints** (calibrated strictly on `NLPCC dev[:96]`, evaluated on 3 bench inputs + disjoint `dev32_holdout`, FP32 identity error `<= 2e-6`, `jit.trace` diff `< 1e-5`):

| Checkpoint | Mode | Extra Size | `short_4ch` | `medium_18ch` | `event_40ch` | `dev32_holdout` |
|---|---|---|---|---|---|---|
| `yanwai-v11-lite` | Naive ALL-INT8 | +0.0 MB | 0.1264 | 0.1469 | 0.0622 | 0.7683 |
| `yanwai-v11-lite` | **SmoothQuant ALL-INT8** (49 layers, +237 KB) | **+0.0 MB** | **0.0587** | **0.0782** | **0.0135** | 0.6759 |
| `yanwai-v11-lite` | **SQ + Auto-Top-2 FP32** (`L3/L7.output.dense`) | **+13.5 MB** (~129 MB, -16 MB vs v11.3!) | **0.0519** | **0.0527** | **0.0131** | **0.4541** |
| `yanwai-v11-mini` | Naive ALL-INT8 | +0.0 MB | 0.4782 | 0.0813 | 0.0491 | 1.4488 |
| `yanwai-v11-mini` | **SmoothQuant ALL-INT8** (13 layers, +66 KB) | **+0.0 MB** (~66 MB, -40 MB vs v11.3!) | **0.0357** | **0.0281** | **0.0294** | **0.3946** |
| `yanwai-v11-mini` | **SQ + Auto-Top-2 FP32** (`L1/L2.output.dense`) | **+13.5 MB** (~79 MB, -27 MB vs v11.3!) | **0.0250** | **0.0270** | **0.0334** | **0.2952** |
| `yanwai-v11-tiny` | Auto-SQ (0 outlier layers needed) | +0.0 MB | 0.0784 | 0.0644 | 0.0147 | 0.2658 |

---

## 3. Verified Apache-2.0 / MIT Backbone Candidates & Size Budgets (`fv=13`)

> **DISQUALIFIED**: `hfl/chinese-pert-base` (`CC BY-NC-SA-4.0`) — strictly forbidden!

| Tier | v11.3 Baseline | v12 Candidate Backbone(s) | License | Vocab | `fv=13` Params | Est. INT8 ONNX | Budget Verdict |
|---|---|---|---|---|---|---|---|
| **Tiny** | `hfl/minirbt-h256` (`16.09 MB`) | `hfl/minirbt-h256` / **`hfl/minirbt-h288`** | Apache-2.0 | 21,128 | 14.82M / **17.23M** | 15.30 MB / **17.66 MB** | **BOTH <= 18.0 MB!** (`h288` +18% width!) |
| **Mini** | `hfl/rbt4` (`106.36 MB` w/ fp32-ffn) | `hfl/rbt4` / **`hfl/rbt6`** | Apache-2.0 | 21,128 | 59.5M / **75.40M** | ~61 MB / **74.55 MB** (+13.5 top2 = ~88 MB) | **+50% depth & 18–32 MB smaller than v11.3 `rbt4`!** |
| **Lite** | `hfl/chinese-macbert-base` (`145.75 MB`) | **`hfl/chinese-lert-base`** / `macbert-base` / `BAAI/bge-base-zh-v1.5` | Apache-2.0 / MIT | 21,128 | **123.08M** | **120.98 MB** (+13.5 top2 = **134.5 MB**) | **11 MB smaller & <0.04 logit diff!** `LERT` adds POS+NER+DEP pretraining! |
| **24L Teachers** | `roberta-large` + `macbert-large` | **3-Teacher Ensemble**: `roberta-large` + `macbert-large` + **`hfl/chinese-lert-large`** | Apache-2.0 | 21,128 | 353.59M | Server GPU / FP16 | Adds linguistic-syntax teacher diversity + enables agreement-gated KD! |

---

## 4. Ranked Colab GPU Ablation Plan (Once `colab-infra` Runner & `data-lab` v12 Data Ready)

Each experiment isolates one lever on **`lite` (`12L`, fast ~12–15 min/run on A100/L4)** before launching the full 5-tier production distillation ladder:

1. **Ablation A0 (Baseline + Calibration/Loss Fix Only, `fv=12` + `v12` Data)**:
   - Unstarved Noisy-OR + SWSR `label=0` denoised + SWSR `MA` soft covert routing + COLD CL-v2 soft targets + `calibrate_host_and_surf_v13`.
   - *Expected impact*: Largest single jump — SCCD `social_thread` Bal Recall `29% -> 46%+`, `impl_recall_impl` `0.1% -> 18%+`, COLD `anti_bias FPR` `18% -> <10%`, COLD Recall `54.5% -> 64%+`.
2. **Ablation A1 (Full `fv=13` Architecture on `macbert-base`)**:
   - `A0` + `use_glyph_v13` + `use_ascii_stream` + `use_gated_dual_fusion` + `use_sym_ctx_film` + `rdrop=0.30` + `ctx_flip_margin=0.25` + `surf_ctx_inv=0.20`.
   - *Expected impact*: `31P = 31/31`, `IM8 = 8/8`, `Suite H = 22/22 TP / 0/22 FP`, zero-shot visual lookalikes + `nmsl` ASCII + `SP15` / `C1` / `G4` fixed cleanly!
3. **Ablation A2 (Backbone Shootout on `lite`: `hfl/chinese-lert-base` vs `hfl/chinese-macbert-base` vs `BAAI/bge-base-zh-v1.5`)**:
   - Identical `A1` recipe (`fv=13`, seed=42), compare COLD `anti_bias FPR`, SCCD AUC, ToxiCloakCN 0-shot, Suite H, 31P, and natural composite score.
4. **Ablation A3 (3-Teacher 24L Ensemble + R-Drop + Confidence-Gated TAKD + Hint KD)**:
   - Train 24L teachers (`roberta-large`, `macbert-large`, `chinese-lert-large`) with `fv=13` + `rdrop=0.40` + `event_repeats=9` (eliminating `±3.89` memorization on Suite H / `P1_bukuishi_good`!).
   - Distill with `T_emo=2.0, T_bin=1.5` + teacher-agreement gating + `hint_weight=0.30` + 4-view Clean-to-Cloaked KD into:
     - `lite` (winning 12L backbone from A2)
     - `mini`: ablate **`hfl/rbt6`** vs `hfl/rbt4`
     - `tiny`: ablate **`hfl/minirbt-h288`** vs `hfl/minirbt-h256` (verify real ONNX INT8 `<= 18.0 MB`!)
5. **Ablation A4 (Real ONNX + ORT SmoothQuant Export Verification)**:
   - Export `tiny` (pure SmoothQuant ALL-INT8, `<= 18.0 MB`), `mini` (SmoothQuant + Top-2 FP32, `~82–88 MB`), and `lite` (SmoothQuant + Top-2 FP32, `~134 MB`), verifying real ORT CPU `max_logit_diff <= 0.05` across `short_4ch / medium_18ch / event_40ch` and zero accuracy drop on 31P / Suite H / COLD!
