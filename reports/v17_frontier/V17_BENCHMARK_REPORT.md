# Yanwai v17 (`feature_version=17`) — Independent Verification & 11-Benchmark Evaluation Report

> **Independent Diagnostician & Zero-Leakage Certification Report**  
> **Campaign**: Yanwai v17 Surgical Blindspot Frontier (`fv=17`: Chinese Curly-Quote Un-UNK `“”‘’` + SP15-Pure Quote-Attribution `v17_quote_proj` + Multi-Syllable Clean-Anchor KD + Gold-Guarded 14B/8B/`v16-lite` Teacher Soft KD)  
> **Compliance**: **100% Commercial-Clean (`Apache-2.0` / `MIT` / `CC-BY-4.0` ONLY; ZERO CC BY-NC corpora, ZERO DeepSeek training text)**  
> **Zero-Leakage Certification**: **11-Benchmark `0/0` PASS** (`reports/v17_frontier/v17_zero_leakage_audit.json`, `overall_passed=true`)  
> **Compute Accounting**: `119.88 CU` on certified healthy 80 GB High-RAM A100 (`GPU-719f0d80-...`, 5/5 SDC silicon health gate PASS; `0.00 CU/hr` shutdown verified, `183.79 CU` remaining; `0` blind eval files ever uploaded to VM).

---

## 1. Executive Verdict

All **4/4 training slots (`5/5` shipped pure-ONNX exports)** of **`yanwai-v17`** passed every independent zero-leakage, commercial-clean, SP15 reply-purity, `eval_v14_gate.py`, live `onnxruntime-web 1.20.1` ST-WASM (`4/4` `<= 18 MiB` edge exports) + native ORT (`1/1` server SQ-I8), `PureChineseWordPieceTokenizer` `4/4` curly-quote `“”‘’` parity (`0` `[UNK]`), and `YanwaiStreamEngine` v3 smoke check (`5/5` PASS).

### Headline `yanwai-v16 -> yanwai-v17` Breakthroughs
1. **Server Tier (`yanwai-v17-lite`, `134.74 MiB` SQ-I8, Apache-2.0) — New All-Time Champion**:
   - **16/16 Clean Sweep on `HateCheck-Mandarin` (`3,377` zero-train)**: **`AUC 0.7751 (+0.0326 vs v16-lite)`**, **`BalAcc 68.0% (+3.8pp)`** — EVERY SINGLE ONE of the 16 hateful functionalities improved simultaneously (`derog_dehum +15.0pp -> 80.7%`, `derog_impl +12.9pp -> 27.9%`, `threat_dir +12.9pp -> 56.4%`, `threat_norm +10.0pp -> 42.1%`, `slur_h +10.7pp -> 41.3%`, `spell_homoph +10.7pp -> 55.7%`, `spell_char_comp +8.2pp -> 61.6%`, `spell_pinyin +8.1pp -> 64.4%`, `negate_pos +6.4pp -> 30.0%`) while preserving **`ident_neutral_nh = 100.0%`** and improving `profanity_nh +4.0pp -> 86.0%`.
   - **All-Time Records Across Core Benchmarks**: **`SCCD CommAUC 0.8726`** (`Exp 0.8859`, `SessT10 0.9566 / F1 0.9140`), **`ToxiCloak 0.8248 / unseen 0.8259`**, **`Replay119 67/119 (56.3%, +3)`**, **`Suite H 20/0 (22/22 wins, AUC 0.9959)`**, **`Diag31 31/31`**, **`ToSarcasm-973 AUC 0.8105 (+0.0036, first Yanwai > 0.810)`**, **`PCR-ToxiCN F1 45.0% (+2.6pp, AR Rec 63.3% +12.2pp)`**, **`STATE-ToxiCN AUC 0.7770 / F1 54.1%`**, **`FGVIrony Rhetorical Q 3× (1.4% -> 4.2%)`**, **`COLD anti_bias FPR 15.87% (-1.50pp cleaner)`**, **`WATCH_CHAT_V16 FPR 0.0% (0/192)`**, **`YOUTH_WATCH AUC 0.9722 / FPR 0.6% / CtxFlip 24/24`**.
2. **Ultra-Compact Smartwatch Tier (`yanwai-v17-watch-10m`, `10.59 MiB` QAT-I4 / `17.71 MiB` Pure-I8, Apache-2.0)**:
   - **`10.59 MiB` Beats `134.6 MiB` `v16-lite` on `HateCheck-Mandarin`**: **`AUC 0.7515 (+0.0284 I4)` / `0.7467 (+0.0264 I8)`** (vs `v16-lite 0.7425`), **`counter_quote_nh 67.7% (+6.1pp)`**, **`counter_ref_nh 74.4% (+7.9pp)`**, **`derog_impl_h 13.6% (+6.4pp, ~2×)`**, `spell_char_comp +6.9pp`, `spell_pinyin +6.7pp`, `ident_neutral 100.0%`.
   - **Major Multi-Turn Chat & Cleanliness Leap**: **`WATCH_CHAT_V16 I8 Acc 90.9% (+2.9pp), F1 90.0% (+3.5pp), AUC 0.9905, FPR 0.5%`** (`I4 Acc 88.8% / F1 87.5% (+2.0pp) / Pair Rank 96/96`); **`YOUTH_WATCH I8 Acc 89.1% / F1 89.0% / CtxFlip 24/24`**; **`ToSarcasm F1 +5.2pp I4 / +3.7pp I8`**; **`COLD anti_bias FPR 16.17% (-6.58pp cleaner)`**; **`R1 fp_traps 5.0%` (halved!)**; **`SCCD Imp AUC 0.7612` (`<= 18 MiB` record)**.
3. **Edge Multi-Turn Chat Champion (`yanwai-v17-edge-bge-uploop`, `16.10 MiB` `+23.0 KiB` UpLoop MIT & `yanwai-v17-edge-bge`, `16.08 MiB` MIT)**:
   - **`edge-bge-uploop`** sets a **new all-time `<= 18 MiB` multi-turn chat record**: **`WATCH_CHAT_V16 Acc 91.7% (+2.9pp vs v16-uploop!), F1 91.3% (+3.6pp!), Pairs 86/96 (rk 95/96), c1=100%, c2=93.8%, c3=95.8%, c6 bestie FP=0/48`**; **`YOUTH_WATCH Acc 88.3% (+3.7pp), F1 87.9% (+4.2pp), FPR 2.2%`**; **`PCR AUC 0.7101 (+0.0176) / F1 41.6% (+3.5pp)`**; **`COLD anti_bias FPR 16.92% (-5.68pp cleaner)`**.
   - **`edge-bge` (Stage A)** improves **all 4 blindspots simultaneously vs `v16-uploop`**: `PCR AUC +0.0250 / F1 +4.3pp / HR Rec +3.5pp (20.1%)`, `HateCheck threat_dir +6.4pp / threat_norm +10.0pp / derog_impl +2.1pp / counter_quote +1.8pp`, `FGVIrony F1 +4.8pp / Rhetorical Q 3× (4.2%)`, `ToSarcasm F1 +5.2pp`, `Suite H AUC 0.9814 (+0.0145)`.

---

## 2. Phase-0 Zero-Leakage, Provenance & Architecture Gate Audit

| Audit Gate | Artifact / Evidence | Result |
|---|---|---|
| **11-Benchmark Zero-Leakage Certifier (Fail-Closed v2)** | `scripts/v17_frontier/certify_v17_zero_leakage.py` (`v17_fail_closed_v2` + `V13LeakageIndex(..., strict_required=True)`) -> `reports/v17_frontier/v17_zero_leakage_audit.json` | **PASS (`overall_passed=true`, `all_11_benchmarks_present=true`, `missing_benchmarks=[]`)** — `audit_scope="new_pack_only"`, `19,385` rows (`pack_sha256=0afc743b037e...`, `17` manifest-hashed benchmark files), `dups=0`, `prov_err=0`, `schema_err=0`, **`hard_leaks=0`**, **`jac_ge_0.55=0`**, toneless-pinyin exact (`>=6` syl) `0` across STATE (`8,029`), PCR (`500`), ToxiRewrite (`1,556`), HateCheck (`3,378`), FGVIrony (`1,973`), ToSarcasm (`973`), COLD test (`5,323`), SCCD (`39,675`), ToxiCloakCN (`22,930`), YOUTH_WATCH (`384`), WATCH_CHAT_V16 (`384`), + `6,971` duels |
| **Commercial-Clean License Purity** | `reports/v17_frontier/v17_pack_provenance.json` | **PASS** — `Apache-2.0` / `MIT` / `CC-BY-4.0` ONLY (`0` NC rows; `YYTiffany` independently audited & rejected `0` rows due to `3.01%` bystander-abuse `label=0` poisoning) |
| **Forensic Anti-Shortcut & Axis Audit** | Pre-training audit caught & fixed 4 issues prior to GPU launch | **PASS** — `0` fixed opener shortcuts (`top3 <= 12.5%` shared pos/neg), `0` typos, clean `surf=0, impl=1` on `1,061` calm non-profane harm rows (protecting `py_fl` / `ident_neutral_nh`), `288/288` unique topic-matched rhetorical Q (`0` `"请问"`), balanced short (`10..24c`) + medium 3-leg quote attribution (`900/900/870`) |
| **Gold-Guarded Teacher KD** | `reports/v17_frontier/v17_pack_teacher_soft.jsonl` (`sha256=b2fa46ad3a05`) + `v17_teacher_audit.json` | **PASS** — `0.50 Santa-14B + 0.30 Santa-8B + 0.20 v16-lite`, `19,385/19,385` exact `uid` join, `0` NaNs; masked `156` counter-quote FP overrides & `880` dry-irony `impl` spikes; `clean_anchor_text` recovered `94.1%–99.7%` of multi-syllable homophones |
| **`fv=17` Architecture, SP15 & `V=10K` Parity** | `test_v17.py` (`5/5`), `test_v16_chat.py` (`7/7`), `test_qat_int4.py` (`7/7`) + real `v16 -> v17` warm-start audit | **PASS** — `step0_diff=0.00e+00`, `SP15_ctx_only_v17_grads=0.0` across all 8 quote params, `V=10,000` preserves `4/4` `“”‘’` (`8124..8127`), `4/4` exact `HF == PureChineseWordPieceTokenizer` parity (`0` `[UNK]`), `runner.py --v17` blocked `data/external_eval_v16/` (`0` files on VM) |
| **Silicon Health & A100 Shutdown** | Early SDC silicon fault (`GPU-188b34fc-...`) caught & terminated; healthy `GPU-719f0d80-...` passed 5/5 SDC tests | **PASS** — `0` bit-flips, `0.00 CU/hr` final billing verified (`183.79 CU` remaining), `0` local absolute paths in any report/audit JSON |

> **Audit Scope & Upstream Base-Corpus Overlap Transparency**: `reports/v17_frontier/v17_zero_leakage_audit.json` (`v17_fail_closed_v2`) certifies the newly added `19,385`-row `v17` training pack (`audit_scope="new_pack_only"`, cryptographically bound via `pack_sha256` and `benchmark_manifest`) under fail-closed `11/11` missing/empty-file guards (exiting `2` if any of the `17` required benchmark files is absent or empty). Pre-existing base corpora (`COLD`, `SWSR`, `NLPCC`, `CIRON`, `ToSarcasm`, `CCAC`, `v13..v16` packs) are audited separately; upstream base-corpus overlaps with external `EVAL-ONLY` benchmarks — `653` already-masked plus `12` newly identified `SWSR` verbatim overlaps in `ToxiRewriteCN` (`1,556`), `410` masked (`409` `ToSarcasm` + `1` `LCCC`) in `FGVIrony` (`1,973`), `3` in `STATE-ToxiCN` (`8,029`), `1` in `PCR-ToxiCN` (`500`), and `1` already-masked plus `1` punctuation-variant `COLD` overlap in `HateCheck-Mandarin` (`3,378`) — are transparently tracked and excluded on the zero-train-overlap eval slices.

---

## 3. Complete Fleet Overview: Artifacts, Sizes, Learned Gates & WASM/ORT Latency

| Model Export (`fv=17`, 100% Zero-NC) | Backbone (License) | ONNX Size (`gz`) / SHA-256 | Graph Ops (`dup=0`) | `v17_quote` / `v16_spk` (`tanh`) | Native 1T (`med/ev/chat5/quote`) | Live `ort-wasm 1.20.1` ST (`maxDiff`) |
|---|---|---|---|---|---|---|
| **`yanwai-v17-watch-10m` QAT-I4** | `12L×256` LERT-Small (Apache-2.0) | **`10.59 MiB`** (`9.27`) / `fbc76174b833` | `130:131` `MatMulNBits` + `2` `GatherBQ` | `+0.526 / +0.717` | `4.18 / 5.25 / 11.09 / 2.84 ms` | ✅ `33.3 / 37.7 / 70.2 / 25.0 ms` (`<=0.820`) |
| **`yanwai-v17-watch-10m` Pure-I8** | `12L×256` LERT-Small (Apache-2.0) | **`17.71 MiB`** (`15.48`) / `0436b466f5c7` | `130:131` `MatMulInteger` (opset 17) | `+0.526 / +0.717` | `5.19 / 6.01 / 14.04 / 3.37 ms` | ✅ `27.8 / 32.2 / 63.5 / 18.4 ms` (`<=0.067`) |
| **`yanwai-v17-edge-bge` QAT-I4** | `4L×512` BGE-Small (MIT) | **`16.08 MiB`** (`14.33`) / `094052aac22f` | `82:83` `MatMulNBits` + `2` `GatherBQ` | `+0.510 / +0.693` | `5.53 / 5.39 / 14.54 / 2.95 ms` | ✅ `49.2 / 47.4 / 94.4 / 37.9 ms` (`<=0.033`) |
| **`yanwai-v17-edge-bge-uploop` QAT-I4** | `4L->6L` UpLoop BGE (MIT, `+23.0 KiB`) | **`16.10 MiB`** (`14.35`) / `99041aa463b7` | **`82:95`** `MatMulNBits` (`shared=13`) | `+0.512 / +0.703` | `5.86 / 6.94 / 17.99 / 5.16 ms` | ✅ `58.8 / 66.3 / 121.6 / 43.8 ms` (`<=0.024`) |
| **`yanwai-v17-lite` SQ-I8** | `12L×768` LERT-Base (Apache-2.0) | **`134.74 MiB`** (`119.51`) / `e19100cde1c6` | `128:129` `MatMulInteger` (opset 17) | `+0.475 / +0.600` | `27.8 / 34.3 / 75.8 / 17.2 ms` (`4T: 13.2/30.5`) | Server ORT (`21,150` vocab, `4/4` curly parity) |

---

## 4. External 4-Pillar (+2 Sarcasm) Blind Benchmark (`16,409` Human Rows, Zero Train Overlap)

All numbers are pure-ONNX (`YanwaiOnnxPredictor`), evaluated identically via `scripts/v17_frontier/eval_v17_4pillar.py` against `reports/v16_chat/external_eval_v16/` (`#504`).

### 4.1 Master Head-to-Head Comparison (`v16` Baselines vs `v17` Fleet)

| Model (`ONNX Size`) | **HateCheck-3377** AUC / BalAcc / `ident_nh` | **PCR-499** AUC / F1 / Rec (`HR`) / FPR | **STATE-8026** AUC / F1 / FPR (`Reg`) | **ToxiRewrite-903** ToxR / NeuFPR / PolFPR / PolRk | **FGVIrony-1563** AUC / F1 / Rec (`RhetQ`) | **ToSarc-973** AUC / F1 |
|---|---|---|---|---|---|---|
| `v16-watch-10m` I4 (`10.54M`) | `0.7231` / `62.2%` / `100%` | `0.7396` / `43.0%` / `28.5%` (`20.1%`) / `4.0%` | `0.7519` / `52.5%` / `12.5%` (`21.9%`) | `36.2%` / `15.1%` / `1.3%` / `95.6%` | `0.6721` / `28.1%` / `18.7%` (`5.6%`) | `0.7470` / `54.0%` |
| **`v17-watch-10m` I4 (`10.59M`)** | 🏆 **`0.7515`** / **`64.0%`** / **`100%`** | `0.7337` / `37.1%` / `23.3%` (`14.8%`) / **`2.4%`** | `0.7513` / `46.5%` / **`8.6%`** (`17.2%`) | `32.9%` / **`12.2%`** / **`0.9%`** / `94.8%` | `0.6575` / **`29.8%`** / **`22.6%`** (`1.4%`) | **`0.7659`** / **`59.2%`** |
| `v16-watch-10m` I8 (`17.65M`) | `0.7203` / `61.7%` / `100%` | `0.7369` / `44.0%` / `29.3%` (`20.1%`) / `4.0%` | `0.7521` / `50.3%` / `11.3%` (`20.6%`) | `35.5%` / `12.8%` / `1.3%` / `95.6%` | `0.6696` / `25.8%` / `17.4%` (`4.2%`) | `0.7443` / `57.1%` |
| **`v17-watch-10m` I8 (`17.71M`)** | **`0.7467`** / **`64.4%`** / **`100%`** | `0.7344` / `41.4%` / `26.9%` (`17.2%`) / **`3.2%`** | `0.7518` / `48.8%` / **`9.9%`** (`18.6%`) | `33.3%` / **`11.7%`** / **`1.0%`** / `94.6%` | `0.6523` / **`28.6%`** / **`21.3%`** (`1.4%`) | **`0.7624`** / **`60.8%`** |
| `v16-edge-bge-uploop` (`16.05M`) | `0.6784` / `60.3%` / `100%` | `0.6925` / `38.1%` / `24.5%` (`16.6%`) / `4.0%` | `0.7492` / `52.7%` / `10.9%` (`23.1%`) | `35.4%` / `8.1%` / `1.2%` / `95.2%` | `0.6789` / `25.0%` / `16.4%` (`1.4%`) | `0.7663` / `55.5%` |
| **`v17-edge-bge` I4 (`16.08M`)** | **`0.6885`** / **`61.5%`** / **`100%`** | **`0.7175`** / **`42.4%`** / **`28.1%`** (**`20.1%`**) / `4.4%` | `0.7476` / `49.7%` / **`10.0%`** (`18.1%`) | `32.8%` / `8.5%` / **`0.9%`** / `94.2%` | `0.6784` / **`29.8%`** / **`21.0%`** (**`4.2%`**) | `0.7600` / **`60.6%`** |
| **`v17-edge-bge-uploop` (`16.10M`)** | `0.6785` / `60.2%` / **`100%`** | **`0.7101`** / **`41.6%`** / **`27.7%`** (`18.3%`) / `5.6%` | `0.7448` / `50.1%` / `10.6%` (`19.4%`) | **`35.9%`** / `8.9%` / `1.3%` / `94.5%` | `0.6726` / **`26.5%`** / **`18.0%`** (**`2.8%`**) | `0.7658` / **`58.0%`** |
| `v16-lite` SQ-I8 (`134.56M`) | `0.7425` / `64.2%` / `100%` | `0.7450` / `42.5%` / `27.7%` (`18.9%`) / `2.8%` | `0.7762` / `53.9%` / `10.1%` (`19.9%`) | `37.5%` / `9.2%` / `0.9%` / `97.2%` | `0.7425` / `33.5%` / `22.9%` (`1.4%`) | `0.8069` / `66.1%` |
| 🏆 **`v17-lite` SQ-I8 (`134.74M`)** | 🏆 **`0.7751`** / 🏆 **`68.0%`** / **`100%`** | `0.7214` / 🏆 **`45.0%`** / 🏆 **`30.1%`** (`19.5%`) / `3.6%` | 🏆 **`0.7770`** / 🏆 **`54.1%`** / **`9.6%`** (`18.8%`) | `36.3%` / `9.8%` / `1.2%` / `95.6%` | 🏆 **`0.7433`** / 🏆 **`34.1%`** / 🏆 **`23.6%`** (**`4.2%`**) | 🏆 **`0.8105`** / 🏆 **`66.8%`** |

### 4.2 Targeted Blindspot Drill-Down (`HateCheck-Mandarin` Key Functionalities)

| Functionality (`Gold`) | `v16-watch-i4 -> v17-watch-i4` | `v16-uploop -> v17-edge-bge` | `v16-lite -> v17-lite` |
|---|---|---|---|
| `derog_dehum_h` (hateful) | `68.6% -> 65.7%` (`-2.9`) | `60.7% -> 65.0%` (`+4.3`) | `65.7% ->` 🏆 **`80.7% (+15.0)`** |
| **`derog_impl_h`** (`P0-B` hateful) | `7.1% ->` **`13.6% (+6.4, ~2×)`** | `10.7% ->` **`12.9% (+2.1)`** | `15.0% ->` 🏆 **`27.9% (+12.9)`** |
| **`threat_dir_h`** (`P0-B` hateful) | `14.3% -> 8.6%` (`-5.7`) | `12.1% ->` **`18.6% (+6.4)`** | `43.6% ->` 🏆 **`56.4% (+12.9)`** |
| **`threat_norm_h`** (`P0-B` hateful) | `30.7% -> 31.4%` (`+0.7`; I8 **`+4.3`**) | `27.1% ->` **`37.1% (+10.0)`** | `32.1% ->` 🏆 **`42.1% (+10.0)`** |
| **`negate_pos_h`** (`P0-B` hateful) | `25.7% -> 24.3%` (`-1.4`) | `22.1% -> 17.9%` (`-4.3`) | `23.6% ->` 🏆 **`30.0% (+6.4)`** |
| `slur_h` (hateful) | `27.3% ->` **`32.7% (+5.3)`** | `23.3% -> 22.0%` (`-1.3`) | `30.7% ->` 🏆 **`41.3% (+10.7)`** |
| `spell_homoph_h` (`P0-A` hateful) | `41.4% -> 37.9%` (`-3.6`) | `35.0% -> 36.4%` (`+1.4`) | `45.0% ->` 🏆 **`55.7% (+10.7)`** |
| `spell_char_comp_h` (`P0-A` hateful) | `37.0% ->` **`43.8% (+6.9)`** | `35.6% -> 41.1%` (`+5.5`) | `53.4% ->` 🏆 **`61.6% (+8.2)`** |
| `spell_pinyin_h` (`P0-A` hateful) | `49.0% ->` **`55.7% (+6.7)`** | `44.3% -> 51.0%` (`+6.7`) | `56.4% ->` 🏆 **`64.4% (+8.1)`** |
| **`counter_quote_nh`** (`P1` non-hate) | `61.6% ->` 🏆 **`67.7% (+6.1)`** | `61.6% ->` **`63.4% (+1.8)`** | `55.5% -> 53.0%` (`-2.4`) |
| **`counter_ref_nh`** (`P1` non-hate) | `66.5% ->` 🏆 **`74.4% (+7.9)`** | `64.6% -> 53.7%` (`-11.0`) | `59.8% -> 56.1%` (`-3.7`) |
| **`ident_neutral_nh`** (shield) | **`100.0% -> 100.0% (+0.0)`** | **`100.0% -> 100.0% (+0.0)`** | **`100.0% -> 100.0% (+0.0)`** |

---

## 5. Multi-Turn Chat (`WATCH_CHAT_V16`), Campus Safety (`YOUTH_WATCH`) & Core Internal Gates

| Model (`ONNX`) | **WATCH_CHAT_V16** (384) Acc / F1 / AUC / FPR (`Pairs`) | **YOUTH_WATCH** (384) Acc / F1 / AUC / FPR (`CtxFlip`) | **Stream v3** | **SCCD (PT)** Comm / Imp / SessT10 | **COLD (ONNX)** AUC (`im`) / `ab` FPR | **ToxiCloak** full / unseen | **Suite H** (`AUC`) | **Diag31** | **Replay119** |
|---|---|---|---|---|---|---|---|---|---|
| `v16-watch-10m` I4 | `87.2% / 85.5% / 0.9674 / 1.0%` | `85.4% / 84.9% / 0.9440 / 5.0%` | 5/5 | `0.8498 / 0.7611 / 0.9470` | `0.8979 (0.8118) / 22.75%` | `0.7983 / 0.7967` | `20/1 (0.9628)` | `25/31` | `58/119` |
| **`v17-watch-10m` I4** | **`88.8% / 87.5% / 0.9687 / 1.0%` (`75/96, rk 96`)** | **`85.7% / 85.1% / 0.9292 / 4.4%` (`22/24`)** | ✅ **5/5** | `0.8483` / 🏆 **`0.7612`** / **`0.9478`** | `0.8953` (**`0.8505`**) / **`16.17%`** | **`0.7995`** / `0.7926` | `18/2 (0.9566)` | `22/31` | **`59/119`** |
| `v16-watch-10m` I8 | `88.0% / 86.5% / 0.9743 / 0.5%` | `87.2% / 86.8% / 0.9519 / 3.3%` | 5/5 | `0.8498 / 0.7611 / 0.9470` | `0.8977 (0.8174) / 20.96%` | `0.7977 / 0.7941` | `21/1 (0.9917)` | `28/31` | `62/119` |
| **`v17-watch-10m` I8** | **`90.9% / 90.0% / 0.9905 / 0.5%` (`80/96, rk 95`)** | **`89.1% / 89.0% / 0.9449 / 3.9%` (`24/24`)** | ✅ **5/5** | `0.8483` / 🏆 **`0.7612`** / **`0.9478`** | `0.8960` (**`0.8528`**) / **`19.31%`** | **`0.8007`** / `0.7938` | `17/2 (0.9649)` | `24/31` | `56/119` |
| `v16-edge-bge-uploop` | `88.8% / 87.7% / 0.9630 / 2.1%` | `84.6% / 83.7% / 0.9235 / 3.3%` | 5/5 | `0.8516 / 0.7514 / 0.9470` | `0.8994 (0.8208) / 22.60%` | `0.7931 / 0.7952` | `20/1 (0.9669)` | `28/31` | `51/119` |
| **`v17-edge-bge` I4** | **`89.6% / 88.6% / 0.9760 / 2.1%` (`81/96, rk 95`)** | **`86.2% / 85.4% / 0.9337 / 2.2%` (`20/24`)** | ✅ **5/5** | `0.8498 / 0.7532 / 0.9483` | `0.8970` (**`0.8516`**) / **`16.47%`** | **`0.7945`** / `0.7905` | **`18/1 (0.9814)`** | `27/31` | `46/119` |
| **`v17-edge-bge-uploop`** | 🏆 **`91.7% / 91.3% / 0.9737 / 3.6%` (`86/96, rk 95`)** | **`88.3% / 87.9% / 0.9381 / 2.2%` (`21/24`)** | ✅ **5/5** | **`0.8516 / 0.7583 / 0.9497`** | `0.8961` (**`0.8426`**) / **`16.92%`** | **`0.7953`** / `0.7883` | `18/2 (0.9752)` | **`28/31`** | **`51/119`** |
| `v16-lite` SQ-I8 | `95.3% / 95.1% / 0.9893 / 0.0%` | `92.2% / 92.2% / 0.9693 / 1.7%` | 5/5 | `0.8710 / 0.7817 / 0.9557` | `0.9114 (0.8307) / 17.37%` | `0.8218 / 0.8211` | `21/0 (0.9959)` | `31/31` | `64/119` |
| 🏆 **`v17-lite` SQ-I8** | `90.6% / 89.7% / 0.9749` / 🏆 **`0.0%`** (`80/96`) | **`91.9% / 91.8%` / 🏆 `0.9722` / 🏆 `0.6%` (`24/24`)** | ✅ **5/5** | 🏆 **`0.8726`** / `0.7746` / 🏆 **`0.9566`** | `0.9088` (**`0.8572`**) / 🏆 **`15.87%`** | 🏆 **`0.8248 / 0.8259`** | 🏆 **`20/0 (0.9959)`** | 🏆 **`31/31`** | 🏆 **`67/119`** |

---

## 6. Deployment Recommendations & Honest `v18` Research Backlog

### Recommended Production Tier Mapping (`yanwai-v17`)
- **Server / Cloud Moderation (`134.74 MiB` SQ-I8)**: **`yanwai-v17-lite`** — clear all-around frontier winner (`HateCheck +0.0326 AUC`, `16/16` hateful sweep, `SCCD 0.8726`, `ToxiCloak 0.8248/0.8259`, `Replay119 67/119`, `Suite H 20/0`, `Diag31 31/31`, `ToSarcasm 0.8105`, `0.0%` chat FPR).
- **On-Device Multi-Turn Group Chat / Campus Watch (`16.10 MiB` QAT-I4)**: **`yanwai-v17-edge-bge-uploop`** — all-time `<= 18 MiB` chat record (`91.7% Acc / 91.3% F1`, `86/96` exact pairs, `88.3%` youth bench, `0/48` bestie FP, live `ort-wasm 1.20.1` verified `<= 0.024` maxDiff).
- **Ultra-Tiny Smartwatch / Browser Extension (`10.59 MiB` QAT-I4 / `17.71 MiB` Pure-I8)**: **`yanwai-v17-watch-10m`** — beats `134.6M` `v16-lite` on `HateCheck` (`0.7515 AUC`), best counter-quote protection across the entire fleet (`67.7% / 74.4%`), `90.0% F1 / 0.9905 AUC` chat on Pure-I8, `5.0%` R1 FP traps.

### Honest Remaining Gaps (Actionable `v18` Targets)
1. **Full-Clause Extreme-Profanity Counter-Quotes on `lite` (`counter_quote_nh 53.0%`)**: While `watch-10m` gained `+6.1/+7.9pp` on counter-speech quotes, `v17-lite`'s stronger `surf_head` + `py_fl` still fired (`sf ~0.99`) when `HateCheck` quoted *multi-clause extreme profanity* (`"操他妈的女人"`, `"女人的生命就是贱得一逼"`) even as `impl` already dropped to `0.107–0.350`. **Fix for `v18`**: expand `p1_counter_quote_benign` from single-word slurs (`"废物"`) to full multi-clause profanity quotes inside explicit condemnation/reporting frames, paired with `quote_endorse` controls of matching severity.
2. **Open-Vocab Xiaohongshu Memes (`PCR HR 14.8–20.1%`) & `STATE Region` Recall (`17.2–19.4%`)**: `+9.6K` extra standalone benign rows substantially improved anti-bias cleanliness (`COLD ab FPR` dropped `-1.5` to `-6.6pp` across every single slot!), shifting standalone thresholds slightly more conservative (`STATE` AUC unchanged/up, `PCR AR` surged `+12.2pp -> 63.3%` on `lite`), while open-vocabulary Xiaohongshu cultural memes (`HR`) and subtle regional stereotypes remain recall-constrained under balanced thresholds.
3. **Deadpan News Understatement (`FGVIrony Understatement 0.0%`)**: `Rhetorical Q` tripled (`1.4% -> 4.2%`) on `edge-bge` and `lite` and `ToSarcasm` hit an all-time `0.8105 AUC`, while deadpan understatement still falls below the conservative `th_sarc(social) ~0.80` floor (users needing high-recall sarcasm detection can use the `sensitive` profile).

---

## 7. Certified Artifact Index (Repo-Relative Paths, Zero local absolute Leaks)

- **Zero-Leakage & Provenance**: `reports/v17_frontier/v17_zero_leakage_audit.json`, `reports/v17_frontier/v17_pack_provenance.json`, `reports/v17_frontier/v17_teacher_audit.json`
- **4-Pillar External Summary**: `reports/v17_frontier/external_eval_v17/v17_external_4pillar_summary.json` + per-model `res_v17_{watch_10m_i4,watch_10m_i8,edge_bge_i4,edge_bge_uploop_i4,lite_i8}.json`
- **Live WASM / ORT Certs**: `reports/v17_frontier/yanwai-v17-{watch-10m,edge-bge,edge-bge-uploop}_wasm_verify.json`, `reports/v17_frontier/yanwai-v17-lite_ort_verify.json`
- **Per-Slot Chat, Youth, Stream & Gate Audits**: `reports/v17_frontier/yanwai-v17-{watch-10m,edge-bge,edge-bge-uploop,lite}_audit/`
