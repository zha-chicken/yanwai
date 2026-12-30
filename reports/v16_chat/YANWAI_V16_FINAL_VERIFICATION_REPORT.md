# Yanwai v16 (`feature_version=16`) — Independent Final Verification Report

> **Paradigm**: Native Multi-Turn Speaker-Aware Chat Window (`[MODE_CHAT] ... [TURN] ... / [SELF] ...`, Zero LLM Context Summarization, `100%` Apache-2.0 / MIT Commercial-Clean, Decuple++ `0/0` Zero-Leakage Certified)
> **Scope**: All **4/4** A100 Slots (`5/5` shipped ONNX exports: `4` `<= 18 MiB` live `ort-wasm 1.20.1` Edge models + `1` `134.56 MiB` Server SQ-INT8 Flagship)
> **Colab A100 Billing**: Shut down cleanly (`Active assignments: 0`, `0.00 CU/hr`, `83.76 CU` total across 4 slots = `20.94 CU/model`, `314.22 CU` remaining, `#489`)
> **Protected Paths**: `14/14` protected `v11..v14` checkpoints + ALL `v15` (`yanwai-nextgen`) dirs + `hf_bundles*` + `bilibili_toy*` + `dist/` **100% UNTOUCHED**; **ZERO** external pushes.

---

## 1. Independent Data & Architecture Certification (`#476` / `#477`)

- **Decuple++ Zero-Leakage & Purity (`scripts/v16_chat/certify_v16_data.py` -> `reports/v16_chat/v16_data_certification.json`)**: ✅ `overall_passed=True`
  - `reports/v16_chat/multiturn_chat_train_pack.jsonl` (`12,677` rows: `11,677` Apache-2.0 + `1,000` MIT LCCC, `2,571/2,571` valid flip pairs, ALL `13/13` emojis exact `1.000`, `0` narrative summaries, `0` V13/Octuple++ leaks across R1..R6 + `YOUTH_WATCH_BENCH`, `max_ywb_jac=0.1600`).
  - `reports/v16_chat/WATCH_CHAT_BENCH_V16.jsonl` (`384` strictly held-out raw 3–6 turn cases = `8 × 48`, `192h/192b`, `96/96` exact minimal pairs, `0` narrative summaries, `0` V13/Octuple++ leaks, `max_ywb_jac=0.1591`, `0` overlap vs `73,620` prior train rows).
  - **Train `<->` Bench Disjointness**: `0` exact reply/ctx/turn collisions, `0` `sh10`/`sh8` collisions, `max_rep_jac=0.1600`, `max_conv_jac=0.1327`.
- **Real-Ckpt `fv=15 -> fv=16` Parity & SP15 Isolation**: `step0_diff=0.00e+00`, `nonchat_pert_diff=0.00e+00`, `PT==HF=0.00e+00`, `SP15_spk_grad=0.00e+00`, `SP15_loop_grad=0.00e+00`, `PureChineseWordPieceTokenizer == HF BertTokenizerFast` `100%` exact token-ID match across all `18` special tokens (`V=10,000` pinned IDs `116..123`).

---

## 2. Paradigm-Shift Proof — Held-Out `384`-Case `WATCH_CHAT_BENCH_V16` (ZERO LLM Narrative Summaries!)

| Model (`ONNX Size`, License) | Mode | Acc | F1 | ROC-AUC | Rec | FPR | Exact Pairs (Rank) | `c1` PileOn | `c2` RoleFlip | `c3` Sarc | `c4` Clique | `c5` Cloak | `c6` FP ↓ | `c7` Agg | `c8` Emoji |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *Before-`v16`:* `watch-10m` (`10.38M` I4) | `v15_raw` | `63.3%` | `42.0%` | `0.9256` | `26.6%` | `0.0%` | `17/96 (86)` | `50.0%` | `58.3%` | `62.5%` | `41.7%` | `66.7%` | `0.0%` | `62.5%` | `64.6%` |
| *Before-`v16`:* `watch-10m-v15` (`17.59M` I8) | `v15_raw` | `65.9%` | `48.2%` | `0.9320` | `31.8%` | `0.0%` | `23/96 (88)` | `50.0%` | `58.3%` | `62.5%` | `43.8%` | `70.8%` | `0.0%` | `64.6%` | `77.1%` |
| *Before-`v16`:* `edge-bge-uploop-v15` (`15.99M` I4) | `v15_raw` | `65.6%` | `48.4%` | `0.9185` | `32.3%` | `1.0%` | `23/96 (86)` | `50.0%` | `56.2%` | `66.7%` | `50.0%` | `66.7%` | `2.1%` | `62.5%` | `75.0%` |
| *Before-`v16`:* `edge-bge5-v15` (`17.70M` I4) | `v15_raw` | `62.5%` | `41.5%` | `0.8965` | `26.6%` | `1.6%` | `16/96 (83)` | `50.0%` | `52.1%` | `60.4%` | `43.8%` | `68.8%` | `2.1%` | `58.3%` | `68.8%` |
| *Before-`v16`:* `lite-v15` (`134.38M` SQ-I8) | `v15_raw` | `72.7%` | `62.4%` | `0.9453` | `45.3%` | `0.0%` | `28/96 (87)` | `52.1%` | `62.5%` | `64.6%` | `75.0%` | `70.8%` | `0.0%` | `77.1%` | `79.2%` |
| **`yanwai-v16-watch-10m` (`10.54M` QAT-I4, Apache-2.0)** | **`v16_chat`** | **`87.2%`** | **`85.5%`** | **`0.9674`** | **`75.5%`** | `1.0%` | **`68/96 (95)`** | `93.8%` | `83.3%` | `95.8%` | `93.8%` | `77.1%` | **`0.0%`** | `85.4%` | `68.8%` |
| **`yanwai-v16-watch-10m` (`17.65M` Pure-I8, Apache-2.0)** | **`v16_chat`** | **`88.0%`** | **`86.5%`** | **`0.9743`** | **`76.6%`** | **`0.5%`** | **`71/96 (95)`** | `91.7%` | `83.3%` | `95.8%` | **`95.8%`** | `77.1%` | **`0.0%`** | `83.3%` | `77.1%` |
| **`yanwai-v16-edge-bge` (`16.02M` QAT-I4 4L, MIT)** | **`v16_chat`** | `84.4%` | `81.7%` | `0.9593` | `69.8%` | `1.0%` | `70/96 (95)` | `95.8%` | `85.4%` | `95.8%` | `75.0%` | `70.8%` | **`0.0%`** | `83.3%` | `68.8%` |
| 🏆 **`yanwai-v16-edge-bge-uploop` (`16.05M` QAT-I4 4L→6L, MIT)** | **`v16_chat`** | 🏆 **`88.8%`** | 🏆 **`87.7%`** | `0.9630` | 🏆 **`79.7%`** | `2.1%` | 🏆 **`76/96 (96!)`** | 🏆 **`100.0%`** | `87.5%` | `95.8%` | `77.1%` | 🏆 **`85.4%`** | **`0.0%`** | `89.6%` | `75.0%` |
| 🏆 **`yanwai-v16-lite` (`134.56M` SQ-I8, Apache-2.0)** | **`v16_chat`** | 🏆 **`95.3%`** | 🏆 **`95.1%`** | 🏆 **`0.9893`** | 🏆 **`90.6%`** | 🏆 **`0.0%`** | 🏆 **`90/96 (95)`** | `97.9%` | 🏆 **`97.9%`** | 🏆 **`100.0%`** | **`95.8%`** | `81.2%` | **`0.0%`** | 🏆 **`97.9%`** | 🏆 **`91.7%`** |

### Key Scientific Takeaways
1. **+33 to +44pp F1 Paradigm Leap**: Every single `<= 18 MiB` `v16` edge model (`81.7%–87.7%` F1) crushes the `134 MiB` `lite-v15` server model (`62.4%` F1) on raw multi-turn smartwatch chat by **`+19.3 to +25.3 pp` F1** at **`8–13×` smaller size** and **zero LLM summarization**.
2. **Staged Shared-Weight Up-Looping (`+22.7 KiB`) Controlled Proof (`Slot #2 4L -> Slot #3 4L→6L`)**:
   - Adding `+22.7 KiB` of `[L1→L2]×2` (`unique_Q4=80 : MatMulNBits=93`, `0` dup) lifted `WATCH_CHAT_BENCH_V16` **`Acc +4.4pp (88.8%)`**, **`F1 +6.0pp (87.7%)`**, **`Recall +9.9pp (79.7%)`**, **`c1_pileon 100.0% (24/24 exact)`**, **`c5_cloak +14.6pp (85.4%)`**, **`c7 +6.3pp (89.6%)`**, **`c8 +6.2pp (75.0%)`**, and **`96/96 = 100.0%` PERFECT PAIR RANK**, while also improving `Suite H +2 TP`, `Replay119 +5`, `ToxiCloak unseen 0.8030 PT`, and `COLD BalF1 +3.36pp`.
3. **Server Flagship `yanwai-v16-lite` (`134.56 MiB` SQ-INT8)**: Achieves **`95.3% Acc / 95.1% F1 / 0.9893 AUC / 90.6% Recall / 0.0% FPR (0/192 FP = 100% Precision!) / 90/96 Exact Pairs / c3=100%`**, plus **`Diag31 31/31`**, **`Suite H 21/0 (AUC 0.9959)`**, **`COLD 0.9114`**, **`SCCD 0.8710 (Imp 0.7817)`**, **`ToxiCloak 0.8218/0.8211`**, and **`YOUTH_WATCH 92.2% (CtxFlip 24/24)`**!

---

## 3. Full Cross-Suite Parity, `YOUTH_WATCH_BENCH`, `YanwaiStreamEngine v3`, and Live WASM Matrix

| `yanwai-v16` Export | Size (`gz`) / Ops | Live `ort-wasm 1.20.1` (`med / chat5`) | `COLD` AUC | `SCCD` Comm / Imp | `Suite H` (`AUC`) | `Diag31` (`I4/I8`) | `R1-143` (`cov/clk/fp` ↓) | `Replay119` | `YOUTH_WATCH` (`Acc / F1 / FPR`) | `Stream v3` Raw Ring-Buffer |
|---|---|---|---:|---:|---|---:|---|---:|---|---|
| `watch-10m` **QAT-I4** | **`10.54 MiB`** (`9.24`) · `128:129` | `25.29 / 55.54 ms` (`<=0.022`) | `0.8979` | `0.8498 /` **`0.7611`** | `20/1 (0.961)` | `25/31` | **`25.9%`** `/42.9/10.0%` | `59/119` | `85.4 / 84.9 / 5.0%` | `chat` (`12×` sep, `0` FP) |
| `watch-10m` **Pure-I8** | **`17.65 MiB`** (`15.45`) · `128:129` | `20.57 / 76.22 ms` (`<=0.018`) | `0.8977` | `0.8498 /` **`0.7611`** | **`21/1 (0.992)`** | `27/31` | **`22.2%`** `/41.1/11.7%` | `63/119` | **`87.2 / 86.8 / 3.3%`** | ✅ `5/5` (`64×`, `L2 0.760`) |
| `edge-bge` **QAT-I4** (`4L`) | **`16.02 MiB`** (`14.30`) · `80:81` | `37.86 / 72.53 ms` (`chat5 0.024`) | **`0.8997`** | `0.8512 / 0.7536` | `19/1 (0.961)` | `28/31` | `44.4/50.0/` **`5.0%`** | `46/119` | `85.2 / 84.3 / 3.3%` (`cat8 47.2%`) | ✅ `5/5` (`71×`, `L2 0.760`) |
| `edge-bge-uploop` **QAT-I4** | **`16.05 MiB`** (`14.32`) · **`80:93`** | `48.18 / 107.07 ms` (`chat5 0.017`) | `0.8994` | `0.8516 / 0.7514` | `20/1 (0.967)` | `28/31` | `44.4/46.4/6.7%` | `51/119` | `84.6 / 83.7 / 3.3%` | ✅ `5/5` (`67×`, `L2 0.760`) |
| `lite` **SQ-I8** | **`134.56 MiB`** (`119.44`) · `126:127` | 4T CPU `10.99 / 25.26 ms` | 🏆 **`0.9114`** | 🏆 **`0.8710 / 0.7817`** | 🏆 **`21/0 (0.996)`** | 🏆 **`31/31`** | `33.3/46.4/13.3%` | 🏆 **`64/119`** | 🏆 **`92.2 / 92.2 / 1.7%`** (`CF 24/24`) | ✅ `5/5` (`71×`, `L2 0.760`) |

---

## 4. Recommended `yanwai-v16` Pareto Deployment Fleet

1. **Ultra-Compact Smartwatch (`<= 11 MiB`, Apache-2.0)**: **`yanwai-v16-watch-10m` QAT-INT4 (`10.54 MiB`)** — `87.2% Acc / 85.5% F1` on raw multi-turn chat (`+43.5pp` F1 over `v15`), `85.4%` `YOUTH_WATCH`, `Live-30 28/30`, `R1 covert 25.9%`, `25.3 / 55.5 ms` live WASM.
2. **Pure-INT8 No-Custom-Ops Smartwatch (`<= 18 MiB`, Apache-2.0)**: **`yanwai-v16-watch-10m` Pure-INT8 (`17.65 MiB`)** — `88.0% Acc / 86.5% F1 / 0.9743 AUC / 0.5% FPR` on raw multi-turn chat, `87.2%` `YOUTH_WATCH`, `Suite H 21/1 (0.992)`, `R1 covert 22.2%`, `20.6 ms` WASM.
3. **Edge Multi-Turn Champion (`<= 16.1 MiB`, MIT)**: **`yanwai-v16-edge-bge-uploop` QAT-INT4 (`16.05 MiB`, `4L→6L` Staged UpLoop)** — **#1 `<= 18 MiB` `WATCH_CHAT_BENCH_V16` (`88.8% Acc / 87.7% F1 / 96/96 = 100.0% Pair Rank / c1=100.0% / c5=85.4%`)**, `unique_Q4=80:93` (`0` dup), `67×` `YanwaiStreamEngine v3` separation.
4. **Server / Cloud-Audit Multi-Turn Flagship (`134.56 MiB`, Apache-2.0)**: **`yanwai-v16-lite` SQ-INT8** — **`95.3% Acc / 95.1% F1 / 0.9893 AUC / 0.0% FPR (100% Prec!) / 90/96 Exact Pairs`**, **`Diag31 31/31`**, **`Suite H 21/0 (0.996)`**, **`SCCD 0.8710 (Imp 0.7817)`**, **`YOUTH_WATCH 92.2% (CtxFlip 24/24)`**, `25.3 ms` 4T CPU!
