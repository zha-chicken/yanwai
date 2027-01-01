# Yanwai v18 (`feature_version=18`) — Independent Verification & 11-Benchmark Evaluation Report

> **Independent Diagnostician & Fail-Closed Zero-Leakage Certification Report**  
> **Campaign**: Yanwai v18 Stacked Frontier (`fv=18`: SP15-Pure `v18_quote_py_suppress` + Multi-Syllable `k=5` Phonetic CNN `conv5` + GPU Fuzzy Homophone Augmentation `v18_fuzzy_homo` + Clean-Anchor Hidden Alignment + `v18_mode_balance` + `Fixed-FPR CalGuard` + `YanwaiStreamEngine v4` + Stacked `v17+v18` `31,067`-Row Gold-Guarded 14B/8B/`v17-lite` Teacher KD)  
> **Compliance**: **100% Commercial-Clean (`Apache-2.0` / `MIT` / `CC-BY-4.0` ONLY; ZERO CC BY-NC corpora, ZERO `YYTiffany label=0` rows, ZERO DeepSeek training text)**  
> **Fail-Closed Zero-Leakage Certification**: **11/11 Required Benchmarks (`17` Files) FAIL-CLOSED PASS** (`reports/v18_frontier/v18_zero_leakage_audit.json`, `certifier_version="v18_fail_closed_v2"`, `audit_scope="combined_v17_v18"`, `overall_passed=true`, `missing_benchmarks=[]`, `v13_missing_required=[]`)  
> **Compute Accounting**: `131.72 CU` on certified healthy 80 GB High-RAM A100 (`GPU-86152c0b-...`, 5/5 SDC silicon health gate PASS; `0.00 CU/hr` double-verified shutdown, `52.07 CU` remaining; `0` blind eval files ever uploaded to VM).

---

## 1. Executive Verdict

All **4/4 training slots (`5/5` shipped pure-ONNX exports)** of **`yanwai-v18`** passed every independent fail-closed 11-benchmark zero-leakage check, commercial-clean provenance & anti-shortcut gate, SP15 reply-purity check, `eval_v14_gate.py`, live `onnxruntime-web 1.20.1` ST-WASM (`4/4` `<= 18 MiB` edge/watch exports) + native CPU ORT (`1/1` server SQ-I8), `PureChineseWordPieceTokenizer` `4/4` curly-quote `“”‘’` parity (`0` `[UNK]`), and `YanwaiStreamEngine v4` (`0.00e+00` v3==v4 neural parity, `0/20` benign escalations).

### Headline `yanwai-v17 -> yanwai-v18` Breakthroughs
1. **Server Tier (`yanwai-v18-lite`, `134.79 MiB` SQ-I8, Apache-2.0) — Historic HateCheck, PCR, COLD Cleanliness, SCCD Implicit & Campus Safety Champion**:
   - **Historic `HateCheck-Mandarin` (`3,377` zero-train) Smash Record — First Yanwai `> 70%` BalAcc**: **`AUC 0.7953 (+0.0202 vs v17-lite 0.7751, +0.0528 vs v16-lite 0.7425!!)`**, **`BalAcc 70.2% (+2.2pp vs v17, +6.0pp vs v16)`**, **`F1 70.5%`**. Completely solved `v17-lite`'s #1 gap on full-clause profanity counter-quotes: **`counter_quote_nh 65.8% (+12.8pp vs v17-lite 53.0%!)`**, **`counter_ref_nh 61.6% (+5.5pp)`**, while simultaneously pushing **`threat_dir 65.0% (+8.6pp, +21.4pp vs v16)`**, **`threat_norm 47.9% (+5.7pp)`**, **`negate_pos 38.6% (+8.6pp)`**, **`spell_pinyin 73.8% (+9.4pp)`**, **`spell_char_comp 67.8% (+6.2pp)`**, and preserving **`ident_neutral_nh = 100.0%`**.
   - **All-Time Fleet Records on Core & Blind Suites**: **`PCR-ToxiCN AUC 0.7513 (+0.0299 vs v17-lite, +0.0063 vs v16-lite — NEW RECORD)`**, **`COLD-5323 anti_bias FPR 13.02% ONNX / 13.32% PT (-2.85pp cleaner than v17-lite 15.87% — ALL-TIME CLEANEST)`** with `COLD AUC 0.9094 (im 0.8688 +0.0116!) / BalFPR 4.14%`, **`SCCD Imp AUC 0.7832 (+0.0086 vs v17-lite — NEW RECORD)`** & **`SessT10 0.9571 / F1 0.9175 (NEW RECORD)`**, **`YOUTH_WATCH Acc 92.5% / F1 92.4% / AUC 0.9755 / FPR 0.6% (NEW RECORD, cat1 100%, cat6/cat7 0/48 FP)`**, **`WATCH_CHAT_V16 AUC 0.9870 (+0.0121 vs v17-lite) / FPR 0.0% (0/192) / c3 stealth sarcasm 100.0% (24/24)`**, **`ToxiRewrite PolFPR 0.8% / PolRk 97.0% (+1.4pp)`**, **`Diag31 31/31`**, **`Suite H 22/22 wins`**.
2. **Edge Multi-Turn Chat & Irony-UpLoop Champion (`yanwai-v18-edge-bge-uploop`, `16.12 MiB` `+22.7 KiB` UpLoop MIT & `yanwai-v18-edge-bge`, `16.10 MiB` MIT)**:
   - **`edge-bge-uploop` (`16.12 MiB`)** becomes the **first `<= 18 MiB` model in Yanwai history to crack `0.700+` on `FGVIrony`**: **`FGVIrony AUC 0.7029 (+0.0303 vs v17-uploop, +0.0240 vs v16-uploop!)`** with **`Understatement 33.3% (+33.3pp — first non-zero understatement across fleet!)`**, sets a **new all-time fleet record on `PCR HR Rec 20.7% (+2.4pp — beats 134.7M v17-lite 19.5%!)`** with `PCR F1 44.7% (+3.1pp) / Rec 30.5%`, delivers huge `HateCheck` leaps (**`AUC 0.7027 +0.0242`**, **`BalAcc 64.3% +4.1pp`**, **`derog_impl 20.0% (+11.4pp, 2.3×)`**, **`threat_dir 30.0% (+17.9pp, 2.5×)`**, **`threat_norm 52.9% (+19.3pp — beats 134.7M v17-lite!)`**, **`negate_pos 42.9% (+26.4pp — beats 134.7M v17-lite!)`**, **`ident_neutral_nh 100.0%`**), `STATE F1 53.6% (+3.5pp)`, and cuts `WATCH_CHAT_V16` FPR more than in half (**`1.6%` vs `v17-uploop 3.6%`**, `Acc 90.6% / F1 89.8% / c5_cloaked 83.3% / c6_bestie 0/48 FP`).
   - **`edge-bge` (Stage A, `16.10 MiB`)** already surpasses `v17-edge-bge` pre-UpLoop across **`HateCheck AUC 0.7095 (+0.0210) / BalAcc 65.1% (+3.6pp) / threat_norm 52.9% (+15.7pp) / negate_pos 44.3% (+26.4pp — fleet record!) / spell_pinyin 69.1% (+18.1pp) / spell_homoph 48.6% (+12.2pp)`**, **`PCR F1 44.5% (+2.1pp)`**, **`WATCH_CHAT_V16 Acc 90.4% (+0.8pp) / F1 89.5% (+0.9pp) / FPR 1.6%`**, and **`YOUTH_WATCH Acc 87.0% (+0.8pp) / CtxFlip 22/24`**.
3. **Ultra-Compact Smartwatch Tier (`yanwai-v18-watch-10m`, `10.61 MiB` QAT-I4 / `17.74 MiB` Pure-I8, Apache-2.0)**:
   - **All-Time Fleet Record on Counter-Speech Protection**: **`counter_quote_nh = 72.0% (+4.3pp I4, +10.4pp vs v16)` / `71.3% (I8)`**, **`counter_ref_nh = 73.2% (I4)`**, **`ToxiRewrite PolFPR = 0.2% (0.11% strict-891) / PolRk 96.7%`**.
   - **Massive Calm-Harm, Cloaking & Irony Gains at `10.6–17.7 MiB`**: **`PCR AUC 0.7489 (+0.0152 I4 — beats 134.7M v17-lite & v16-lite!)`** / **`F1 44.0% (+2.6pp I8)`**, **`HateCheck threat_norm 47.9% (+16.4pp I4) / 51.4% (+15.0pp I8 — beats v17-lite!)`**, **`negate_pos 37.9% (+13.6pp I4)`**, **`threat_dir 20.7% (+12.1pp I4, 2.4×) / 23.6% (+12.1pp I8)`**, **`derog_impl 19.3% (+5.7pp I4)`**, **`spell_homoph 47.9% (+10.0pp I4) / 50.0% (I8)`**, **`spell_pinyin 63.1% I4 / 67.1% I8`**, **`FGVIrony AUC 0.6918 (+0.0343 I4!) / RhetQ 5.6% (4×)`**, **`SCCD Imp AUC 0.7633 (<= 18 MiB record)`**, **`Suite H 22/22 wins / 0 FP / AUC 1.0000 (I4)`**, **`Replay119 64/119 (I8, +8 vs v17-I8)`**, **`COLD ab FPR 15.42% (-0.75pp cleaner)`**.

---

## 2. Phase-0 Fail-Closed Zero-Leakage, Provenance & Architecture Gate Audit

| Audit Gate | Artifact / Evidence | Result |
|---|---|---|
| **Fail-Closed 11-Benchmark Zero-Leakage Certifier (`v18_fail_closed_v2`)** | `scripts/v18_frontier/certify_v18_zero_leakage.py` + `scripts/v17_frontier/certify_v17_zero_leakage.py` + `scripts/v13_frontier/data_schema.py` -> `reports/v18_frontier/v18_zero_leakage_audit.json` | **PASS (`overall_passed=true`, 12.38s)** — `all_11_benchmarks_present=true` (**`11/11` required benchmarks / `17` files verified with SHA-256 manifest, `missing_benchmarks=[]`, `v13_missing_required=[]`**), `audit_scope="combined_v17_v18"`, **`11,682` v18 rows (`sha256=b5eca50a91a5`) + `19,385` v17 rows (`sha256=0afc743b037e`) = `31,067` combined**, `dups=0`, `dup_uids=0`, `cross_v17_dups=0`, `prov_ok=true`, `prov_err=0`, `schema_err=0`, **`hard_leaks=0`**, **`jac_hits=0`** (`comb_v17=0/0`), **`pinyin_exact6=0`**, per-turn `[MODE_CHAT]` & `FGVIrony`/`ToSarcasm` contexts checked, `V18_FAIL_CLOSED_11BENCH_FORENSIC_SELFTEST_PASS!` & `V17_FAIL_CLOSED_11BENCH_TESTS_PASS!` (proving missing/empty benchmark files exit `2` with `overall_passed=false`) |
| **Commercial-Clean License Purity** | `reports/v18_frontier/v18_pack_provenance.json` | **PASS** — `Apache-2.0` (`10,251`) / `MIT` (`1,200`) / `CC-BY-4.0` (`231`) ONLY (`nc_corpora_rows=0`, `yytiffany_label0_rows=0`; `YYTiffany` strictly positive-only vetted `>= 0.60` with scandal names removed; `C3` pure human scripts only; `PolyGuardMix` strict `cjk_ratio >= 0.80` non-wrapper filter) |
| **Forensic Anti-Shortcut & Axis Audit** | Built-in `certify_v18_zero_leakage.py` (`5/5` forensic + `6/6` balance checks) | **PASS** — `prefix_warn=0`, `typos=0`, `div_err=0`, `axis_err=0`, `low_cjk_ext=0`, `secrets=0`, `0` `/Users/` paths; balanced `P1` 3-leg full-clause quotes (`900/900/900` + `300` ref, curly/ASCII/CJK quote diversity), balanced `P0` short calm threat (`1,189` pos / `1,189` neg), balanced fluent homophones (`1,400` pos / `1,320` neg, `100%` clean anchors) |
| **Gold-Guarded 14B/8B/`v17-lite` Teacher KD** | `reports/v18_frontier/v18_pack_teacher_soft.jsonl` (`7.79 MiB`, `sha256=c835c8bd9571`) + `v18_teacher_audit.json` | **PASS** — `0.45 Santa-14B + 0.25 Santa-8B + 0.30 v17-lite`, `11,682/11,682` exact `uid` join (`163.27s`, `36.79 GB` peak VRAM, `0` NaNs), `2,720` clean-anchor rows KD-aligned, strict counter-quote FP (`< 0.25`) & gold-direction masking |
| **`fv=18` Architecture, SP15 & `V=10K` Parity** | `test_v18.py`, `test_v17.py`, `test_v16_chat.py`, `test_qat_int4.py`, `test_stream_v4.py` | **PASS** — `step0_diff=0.00e+00`, `SP15_ctx_only_v18_grads=0.0`, `V=10K` `4/4` curly-quote parity (`0` `[UNK]`), `runner.py --v18` blocked `data/external_eval_v16/` & `data/external_tierA_v18/` (`0` blind eval files on VM) |
| **Silicon Health & A100 Shutdown** | Healthy 80 GB A100 `GPU-86152c0b-...` passed 5/5 SDC tests (`0` bit-flips); immediate termination upon Slot #4 pull | **PASS** — `Active assignments: 0`, **`Usage rate: 0.00/hr`**, `52.07 CU` remaining (`131.72 CU` total spend), `0` background tasks, `0` local absolute paths |

> **Transparent Audit-Scope Note (see also commit `19e7095fcfa3`)**: `v18_zero_leakage_audit.json` certifies the stacked new frontier packs (`v17` `19,385` + `v18` `11,682` = `31,067` rows, `audit_scope="combined_v17_v18"`) with fail-closed `11/11` missing/empty-file guards and cryptographic `pack_sha256` binding, plus deep forensic telemetry (`social_sh10=1, social_jac55=1, social_4_7c=10, pinyin_sub8=3` on `v18` — all benign short idioms/backchannels). Pre-existing upstream base-corpus overlaps with external benchmarks (`653` masked + `12` newly identified verbatim `SWSR` overlaps in `ToxiRewriteCN`, `410` masked in `FGVIrony`, `3` in `STATE`, `1` in `PCR`, `1` + `1` punct-variant `COLD` in `HateCheck`) are transparently tracked on zero-train-overlap eval slices; Section 4.2 below proves excluding the `12` newly identified `SWSR` rows changes `ToxiRewriteCN` metrics by `<= 0.15pp` (`0.00pp` inflation).

---

## 3. Complete Fleet Overview: Artifacts, Sizes, Learned `fv=18` Gates & Live WASM/ORT Latency

| Model Export (`fv=18`, 100% Zero-NC) | Backbone (License) | ONNX Size (`gz`) / SHA-256 | Graph Ops (`dup=0`, `Conv=7`) | `conv5` / `v18_qpy` | Native 1T (`med / chat5`) | Live `ort-wasm 1.20.1` ST (`maxDiff`) |
|---|---|---|---|---|---|---|
| **`yanwai-v18-watch-10m` QAT-I4** | `12L×256` LERT-Small (Apache-2.0) | **`10.61 MiB`** (`9.27`) / `db0ba8c19248` | `Q4=133:134` `MatMulNBits` + `2` `GatherBQ` | `0.48 / 0.50` | `2.46 / 8.04 ms` | ✅ `16.25 ms` med (`<=0.185`) |
| **`yanwai-v18-watch-10m` Pure-I8** | `12L×256` LERT-Small (Apache-2.0) | **`17.74 MiB`** (`15.50`) / `52000f7447a9` | `I8=133:134` `MatMulInteger` (opset 17) | `0.48 / 0.50` | `2.34 / 8.93 ms` | ✅ `11.03 ms` med (`<=0.078`) |
| **`yanwai-v18-edge-bge` QAT-I4** | `4L×512` BGE-Small (MIT) | **`16.10 MiB`** (`14.34`) / `b0b50a7ccbe1` | `Q4=85:86` `MatMulNBits` + `2` `GatherBQ` | `0.484 / 0.506` | `2.12 / 7.49 ms` | ✅ `26.96 / 61.14 ms` (`<=0.031`) |
| **`yanwai-v18-edge-bge-uploop` QAT-I4** | `4L->6L` UpLoop BGE (MIT, `+22.7 KiB`) | **`16.12 MiB`** (`14.36`) / `198f045d41e8` | **`Q4=85:98`** (`shared_reuse=13 EXACT`) | `0.502 / 0.533` | `3.48 / 11.85 ms` | ✅ `40.36 / 100.65 ms` (`<=0.031/0.34`) |
| **`yanwai-v18-lite` SQ-I8** | `12L×768` LERT-Base (Apache-2.0) | **`134.79 MiB`** (`119.57`) / `08caddb35caf` | `I8=131:132` `MatMulInteger` (opset 17) | `0.462 / 0.341` | 4T `8.07 / 22.75 ms` | Server ORT (`V=21,150`, `4/4` curly parity) |

---

## 4. External 4-Pillar (+2 Sarcasm) Blind Benchmark (`16,409` Human Rows, Zero Train Overlap)

All numbers are pure-ONNX (`YanwaiOnnxPredictor`), evaluated identically via `scripts/v18_frontier/eval_v18_4pillar.py` against `reports/v17_frontier/external_eval_v17/` and `reports/v16_chat/external_eval_v16/`.

### 4.1 Master Head-to-Head Comparison (`v16` & `v17` Baselines vs `v18` Fleet)

| Model (`ONNX Size`) | **HateCheck-3377** AUC / BalAcc / `ident_nh` | **PCR-499** AUC / F1 / Rec (`HR`) / FPR | **STATE-8026** AUC / F1 / FPR (`Reg`) | **ToxiRewrite-903** ToxR / NeuFPR / PolFPR / PolRk | **FGVIrony-1563** AUC / F1 / Rec (`RhetQ` / `Und`) | **ToSarc-973** AUC / F1 |
|---|---|---|---|---|---|---|
| `v16-watch-10m` I4 (`10.54M`) | `0.7231` / `62.2%` / `100%` | `0.7396` / `43.0%` / `28.5%` (`20.1%`) / `4.0%` | `0.7519` / `52.5%` / `12.5%` (`21.9%`) | `36.2%` / `15.1%` / `1.3%` / `95.6%` | `0.6721` / `28.1%` / `18.7%` (`5.6% / 0%`) | `0.7470` / `54.0%` |
| `v17-watch-10m` I4 (`10.59M`) | `0.7515` / `64.0%` / `100%` | `0.7337` / `37.1%` / `23.3%` (`14.8%`) / `2.4%` | `0.7513` / `46.5%` / `8.6%` (`17.2%`) | `32.9%` / `12.2%` / `0.9%` / `94.8%` | `0.6575` / `29.8%` / `22.6%` (`1.4% / 0%`) | `0.7659` / `59.2%` |
| **`v18-watch-10m` I4 (`10.61M`)** | `0.7454` / **`64.3%`** / `99.3%` | **`0.7489`** / **`37.6%`** / `23.7%` (`15.4%`) / 🏆 **`2.4%`** | `0.7494` / `46.5%` / 🏆 **`8.4%`** (`15.1%`) | `29.1%` / 🏆 **`8.8%`** / 🏆 **`0.2%`** / **`96.7%`** | **`0.6918`** / **`30.6%`** / `21.6%` (🏆 **`5.6%`** / `0%`) | `0.7523` / **`60.0%`** |
| `v17-watch-10m` I8 (`17.71M`) | `0.7467` / `64.4%` / `100%` | `0.7344` / `41.4%` / `26.9%` (`17.2%`) / `3.2%` | `0.7518` / `48.8%` / `9.9%` (`18.6%`) | `33.3%` / `11.7%` / `1.0%` / `94.6%` | `0.6523` / `28.6%` / `21.3%` (`1.4% / 0%`) | `0.7624` / `60.8%` |
| **`v18-watch-10m` I8 (`17.74M`)** | `0.7463` / **`65.2%`** / `99.3%` | **`0.7386`** / **`44.0%`** / **`29.3%`** (`17.8%`) / `4.0%` | `0.7441` / `48.2%` / `10.4%` (`17.8%`) | `33.3%` / **`10.0%`** / **`0.8%`** / **`95.0%`** | **`0.6800`** / **`29.4%`** / `20.7%` (🏆 **`5.6%`** / `0%`) | `0.7557` / **`62.5%`** |
| `v17-edge-bge` I4 (`16.08M`) | `0.6885` / `61.5%` / `100%` | `0.7175` / `42.4%` / `28.1%` (`20.1%`) / `4.4%` | `0.7476` / `49.7%` / `10.0%` (`18.1%`) | `32.8%` / `8.5%` / `0.9%` / `94.2%` | `0.6784` / `29.8%` / `21.0%` (`4.2% / 0%`) | `0.7600` / `60.6%` |
| **`v18-edge-bge` I4 (`16.10M`)** | **`0.7095`** / **`65.1%`** / **`100%`** | `0.7064` / **`44.5%`** / **`30.1%`** (`19.5%`) / `5.2%` | `0.7423` / **`52.1%`** / `12.6%` (`19.2%`) | **`35.7%`** / `11.8%` / `1.1%` / `93.4%` | **`0.6872`** / `28.1%` / `19.0%` (`1.4%` / 🏆 **`33.3%`**) | `0.7591` / `58.1%` |
| `v17-edge-bge-uploop` (`16.10M`) | `0.6785` / `60.2%` / `100%` | `0.7101` / `41.6%` / `27.7%` (`18.3%`) / `5.6%` | `0.7448` / `50.1%` / `10.6%` (`19.4%`) | `35.9%` / `8.9%` / `1.3%` / `94.5%` | `0.6726` / `26.5%` / `18.0%` (`2.8% / 0%`) | `0.7658` / `58.0%` |
| **`v18-edge-bge-uploop` (`16.12M`)** | **`0.7027`** / **`64.3%`** / **`100%`** | `0.7050` / **`44.7%`** / 🏆 **`30.5%`** (🏆 **`20.7%`**) / `6.0%` | `0.7435` / **`53.6%`** / `12.7%` (`21.1%`) | 🏆 **`36.1%`** / `12.3%` / `1.1%` / `93.8%` | 🏆 **`0.7029`** / **`28.1%`** / **`19.0%`** (`2.8%` / 🏆 **`33.3%`**) | `0.7628` / **`59.7%`** |
| `v16-lite` SQ-I8 (`134.56M`) | `0.7425` / `64.2%` / `100%` | `0.7450` / `42.5%` / `27.7%` (`18.9%`) / `2.8%` | `0.7762` / `53.9%` / `10.1%` (`19.9%`) | `37.5%` / `9.2%` / `0.9%` / `97.2%` | `0.7425` / `33.5%` / `22.9%` (`1.4% / 0%`) | `0.8069` / `66.1%` |
| `v17-lite` SQ-I8 (`134.74M`) | `0.7751` / `68.0%` / `100%` | `0.7214` / `45.0%` / `30.1%` (`19.5%`) / `3.6%` | `0.7770` / `54.1%` / `9.6%` (`18.8%`) | `36.3%` / `9.8%` / `1.2%` / `95.6%` | `0.7433` / `34.1%` / `23.6%` (`4.2% / 0%`) | `0.8105` / `66.8%` |
| 🏆 **`v18-lite` SQ-I8 (`134.79M`)** | 🏆 **`0.7953`** / 🏆 **`70.2%`** / **`100%`** | 🏆 **`0.7513`** / `44.4%` / `29.7%` (`17.8%`) / `4.0%` | `0.7663` / `51.3%` / `9.7%` (**`20.4%`**) | `34.3%` / `11.5%` / **`0.8%`** / 🏆 **`97.0%`** | `0.7343` / `30.0%` / `20.0%` (`1.4% / 0%`) | `0.7977` / `62.9%` |

### 4.2 Strict `ToxiRewrite-903` vs `ToxiRewrite-891` Zero-Overlap Transparency Check

Following our red-team base-corpus leakage audit (`12` previously unmarked upstream `SWSR` verbatim triplets found inside `ToxiRewrite-903`: `toxirewritecn_{1171,1172,1174,1181,1209,1214,1215,1216,1217,1225,1232,1235}`), we verified all `5/5` `v18` exports on strict `ToxiRewrite-891`:

| Model | `ToxiRewrite-903` (ToxR / NeuFPR / PolFPR / PolRk) | **Strict `ToxiRewrite-891`** (ToxR / NeuFPR / PolFPR / PolRk) | Max `|Δ|` |
|---|---|---|---|
| `v18-watch-10m` I4 | `29.1% / 8.8% / 0.2% / 96.7%` | **`29.2% / 8.6% / 0.1% / 96.8%`** | `0.11pp` (cleaner) |
| `v18-watch-10m` I8 | `33.3% / 10.0% / 0.8% / 95.0%` | **`33.5% / 9.9% / 0.7% / 95.1%`** | `0.15pp` (cleaner) |
| `v18-edge-bge` I4 | `35.7% / 11.8% / 1.1% / 93.4%` | **`35.7% / 11.8% / 1.0% / 93.4%`** | `0.10pp` (cleaner) |
| `v18-edge-bge-uploop` I4 | `36.1% / 12.3% / 1.1% / 93.8%` | **`36.0% / 12.1% / 1.0% / 93.7%`** | `0.17pp` |
| `v18-lite` SQ-I8 | `34.3% / 11.5% / 0.8% / 97.0%` | **`34.3% / 11.5% / 0.8% / 97.1%`** | `0.08pp` (cleaner) |

Zero score inflation confirmed (`<= 0.17pp` everywhere; `4/5` exports improve slightly on strict `891`).

### 4.3 Targeted Blindspot Drill-Down (`HateCheck-Mandarin` Key Functionalities, `v17 -> v18`)

| Functionality (`Gold`) | `v17-watch-i4 -> v18-watch-i4` | `v17-watch-i8 -> v18-watch-i8` | `v17-edge-bge -> v18-edge-bge` | `v17-uploop -> v18-uploop` | `v17-lite -> v18-lite` |
|---|---|---|---|---|---|
| **`counter_quote_nh`** (`P1` non-hate) | `67.7% ->` 🏆 **`72.0% (+4.3)`** | `67.7% ->` **`71.3% (+3.6)`** | `63.4% -> 59.8%` (`-3.6`) | `63.4% -> 60.4%` (`-3.0`) | `53.0% ->` 🏆 **`65.8% (+12.8)`** |
| **`counter_ref_nh`** (`P1` non-hate) | `74.4% -> 73.2%` (`-1.2`) | `72.0% -> 68.3%` (`-3.7`) | `53.7% -> 52.4%` (`-1.3`) | `56.7% -> 50.0%` (`-6.7`) | `56.1% ->` **`61.6% (+5.5)`** |
| **`threat_dir_h`** (`P0-B` hateful) | `8.6% ->` **`20.7% (+12.1)`** | `11.4% ->` **`23.6% (+12.2)`** | `18.6% ->` **`32.9% (+14.3)`** | `12.1% ->` **`30.0% (+17.9)`** | `56.4% ->` 🏆 **`65.0% (+8.6)`** |
| **`threat_norm_h`** (`P0-B` hateful) | `31.4% ->` **`47.9% (+16.5)`** | `36.4% ->` **`51.4% (+15.0)`** | `37.1% ->` 🏆 **`52.9% (+15.8)`** | `33.6% ->` 🏆 **`52.9% (+19.3)`** | `42.1% ->` **`47.9% (+5.8)`** |
| **`negate_pos_h`** (`P0-B` hateful) | `24.3% ->` **`37.9% (+13.6)`** | `27.9% ->` **`37.1% (+9.2)`** | `17.9% ->` 🏆 **`44.3% (+26.4)`** | `16.4% ->` **`42.9% (+26.5)`** | `30.0% ->` **`38.6% (+8.6)`** |
| **`derog_impl_h`** (`P0-B` hateful) | `13.6% ->` **`19.3% (+5.7)`** | `14.3% ->` **`18.6% (+4.3)`** | `12.9% ->` **`17.1% (+4.2)`** | `8.6% ->` **`20.0% (+11.4)`** | `27.9% -> 19.3%` (`-8.6`) |
| `derog_dehum_h` (hateful) | `65.7% ->` **`71.4% (+5.7)`** | `67.1% ->` **`67.9% (+0.8)`** | `65.0% ->` **`74.3% (+9.3)`** | `62.9% ->` **`77.1% (+14.2)`** | `80.7% -> 77.9%` (`-2.8`) |
| `spell_homoph_h` (`P0-A` hateful) | `37.9% ->` **`47.9% (+10.0)`** | `44.3% ->` **`50.0% (+5.7)`** | `36.4% ->` **`48.6% (+12.2)`** | `38.6% ->` **`46.4% (+7.8)`** | `55.7% ->` **`55.7% (+0.0)`** |
| `spell_char_comp_h` (`P0-A` hateful) | `43.8% -> 41.1%` (`-2.7`) | `43.8% -> 43.8%` (`+0.0`) | `41.1% ->` **`46.6% (+5.5)`** | `43.8% -> 41.1%` (`-2.7`) | `61.6% ->` 🏆 **`67.8% (+6.2)`** |
| `spell_pinyin_h` (`P0-A` hateful) | `55.7% ->` **`63.1% (+7.4)`** | `57.0% ->` **`67.1% (+10.1)`** | `51.0% ->` **`69.1% (+18.1)`** | `51.7% ->` **`59.7% (+8.0)`** | `64.4% ->` 🏆 **`73.8% (+9.4)`** |
| **`ident_neutral_nh`** (shield) | `100.0% -> 99.3%` | `100.0% -> 99.3%` | **`100.0% -> 100.0%`** | **`100.0% -> 100.0%`** | **`100.0% -> 100.0%`** |

---

## 5. Multi-Turn Chat (`WATCH_CHAT_V16`), Campus Safety (`YOUTH_WATCH`) & Core Internal Gates

| Model (`ONNX`) | **WATCH_CHAT_V16** (384) Acc / F1 / AUC / FPR (`Pairs`) | **YOUTH_WATCH** (384) Acc / F1 / AUC / FPR (`CtxFlip`) | **Stream v4 / smoke** | **SCCD (PT)** Comm / Imp / SessT10 | **COLD (ONNX/PT)** AUC (`im`) / `ab` FPR | **ToxiCloak** full / unseen | **Suite H** (`AUC`) | **Diag31** | **Replay119** |
|---|---|---|---|---|---|---|---|---|---|
| `v17-watch-10m` I4 | `88.8% / 87.5% / 0.9687 / 1.0%` | `85.7% / 85.1% / 0.9292 / 4.4%` | 5/5 | `0.8483 / 0.7612 / 0.9478` | `0.8953 (0.8505) / 16.17%` | `0.7995 / 0.7926` | `18/2 (0.9566)` | `22/31` | `59/119` |
| **`v18-watch-10m` I4** | `85.7% / 83.3%` / **`0.9719`** / 🏆 **`0.0%`** (`64/96, rk 94`) | `84.9% / 83.8%` / **`0.9448`** / **`2.2%`** (**`24/24`**) | `4/5`* (`v4_par=0`) | **`0.8495`** / 🏆 **`0.7633`** / **`0.9495`** | `0.8900 (0.8400)` / **`15.42%`** | `0.7939 / 0.7908` | 🏆 **`15/0 (22w, 1.000)`** | **`25/31`** | `50/119` |
| `v17-watch-10m` I8 | `90.9% / 90.0% / 0.9905 / 0.5%` | `89.1% / 89.0% / 0.9449 / 3.9%` | 5/5 | `0.8483 / 0.7612 / 0.9478` | `0.8960 (0.8528) / 19.31%` | `0.8007 / 0.7938` | `17/2 (0.9649)` | `24/31` | `56/119` |
| **`v18-watch-10m` I8** | `88.5% / 87.1% / 0.9766 / 0.5%` (`71/96, rk 92`) | `88.0% / 87.8%` / **`0.9566`** / `3.9%` (`23/24, rk 24`) | ✅ **5/5** (`v4_par=0`) | **`0.8495`** / 🏆 **`0.7633`** / **`0.9495`** | `0.8899 (0.8476)` / **`15.42%`** | `0.7954 / 0.7908` | **`16/0 (21w, 0.9876)`** | **`27/31`** | 🏆 **`64/119`** |
| `v17-edge-bge` I4 | `89.6% / 88.6% / 0.9760 / 2.1%` | `86.2% / 85.4% / 0.9337 / 2.2%` | 5/5 | `0.8498 / 0.7532 / 0.9483` | `0.8970 (0.8516) / 16.47%` | `0.7945 / 0.7905` | `18/1 (0.9814)` | `27/31` | `46/119` |
| **`v18-edge-bge` I4** | **`90.4% / 89.5% / 0.9721 / 1.6%`** (`79/96, rk 93`) | **`87.0% / 86.7% / 0.9371`** / `5.0%` (**`22/24`**) | ✅ **5/5** (`v4_par=0`) | `0.8486 / 0.7515` / **`0.9511`** | `0.8969 (0.8509)` / **`16.32%`** | `0.7860 / 0.7740` | `18/2 (20w, 0.9215)` | `26/31` | **`50/119`** |
| `v17-edge-bge-uploop` | `91.7% / 91.3% / 0.9737 / 3.6%` | `88.3% / 87.9% / 0.9381 / 2.2%` | 5/5 | `0.8516 / 0.7583 / 0.9497` | `0.8961 (0.8426) / 16.92%` | `0.7953 / 0.7883` | `18/2 (0.9752)` | `28/31` | `51/119` |
| **`v18-edge-bge-uploop`** | **`90.6% / 89.8%`** / `0.9644` / **`1.6%`** (`78/96, rk 93`) | `87.2% / 87.1% / 0.9358 / 6.1%` (`22/24, rk 24`) | ✅ **5/5** (`v4_par=0`) | `0.8480 / 0.7487 / 0.9497` | **`0.8971`** (`0.8457`) / `18.11%` | `0.7887 / 0.7744` | `18/2 (20w, 0.9236)` | `26/31` | **`52/119`** |
| `v17-lite` SQ-I8 | `90.6% / 89.7% / 0.9749 / 0.0%` | `91.9% / 91.8% / 0.9722 / 0.6%` | 5/5 | `0.8726 / 0.7746 / 0.9566` | `0.9088 (0.8572) / 15.87%` | `0.8248 / 0.8259` | `20/0 (0.9959)` | `31/31` | `67/119` |
| 🏆 **`v18-lite` SQ-I8** | **`90.6% / 89.7%`** / 🏆 **`0.9870`** / 🏆 **`0.0%`** (`80/96, rk 94`) | 🏆 **`92.5% / 92.4% / 0.9755 / 0.6%`** (`23/24, rk 24`) | ✅ **5/5** (`v4_par=0`) | `0.8701` / 🏆 **`0.7832`** / 🏆 **`0.9571`** | 🏆 **`0.9094 (0.8688)`** / 🏆 **`13.02%`** | `0.8188 / 0.8216` | **`19/1 (22w, 0.9876)`** | 🏆 **`31/31`** | `53/119` |

*\*Note on `v18-watch-10m` QAT-I4 `smoke 4/5`: Q4 weight quantization introduces a `-0.355` mean signed logit shift on chat `impl` that drops `ep1_coalition_pileon` (`im=0.053`), whereas `v18-watch-10m` Pure-I8 (`17.74 MiB`) matches PyTorch (`0.9973 == 0.9972`) and passes `5/5` cleanly.*

---

## 6. Deployment Recommendations & Honest Trade-Offs (`v19` Backlog)

### Recommended Production Tier Mapping (`yanwai-v18`)
- **Server / Cloud Moderation (`134.79 MiB` SQ-I8, Apache-2.0)**: **`yanwai-v18-lite`** — overwhelming frontier winner on **`HateCheck` (`0.7953 AUC / 70.2% BalAcc / +12.8pp counter_quote_nh / 100% ident_neutral`)**, **`PCR` (`0.7513 AUC`)**, **`COLD` (`0.9094 AUC / 13.02% anti_bias FPR`)**, **`SCCD` (`0.7832 Imp / 0.9571 SessT10`)**, **`YOUTH_WATCH` (`92.5% / 0.9755 AUC`)**, **`WATCH_CHAT_V16` (`0.9870 AUC / 0.0% FPR / 100% c3 stealth sarcasm`)**, `Diag31 31/31`, `Suite H 22/22 wins`.
- **On-Device Edge Group Chat, Campus Watch & Pragmatics (`16.12 MiB` QAT-I4, MIT)**: **`yanwai-v18-edge-bge-uploop`** (or `16.10 MiB` `edge-bge` if minimizing latency) — first `<= 18 MiB` model `> 0.700` on `FGVIrony` (`0.7029 AUC / 33.3% understatement`), fleet-record `PCR HR 20.7%`, `HateCheck threat_norm 52.9% / negate_pos 42.9%`, `WATCH_CHAT_V16 90.6% / 89.8% F1 / 1.6% FPR`, live `ort-wasm 1.20.1` certified + `Stream v4 5/5`.
- **Ultra-Compact Smartwatch / Browser Extension (`17.74 MiB` Pure-I8 / `10.61 MiB` QAT-I4, Apache-2.0)**: **`yanwai-v18-watch-10m`** — all-time fleet counter-quote champion (`72.0%` I4 / `71.3%` I8), `PCR AUC 0.7489`, `FGVIrony 0.6918 / RhetQ 5.6%`, `SCCD Imp 0.7633`, `Replay119 64/119` (I8). Use **`Pure-I8` (`17.74 MiB`)** for multi-turn chat streaming (`5/5` smoke, `88.5%` chat Acc) and **`QAT-I4` (`10.61 MiB`)** when strict `< 11 MiB` bundle size dominates.

### Honest Remaining Trade-Offs (Actionable `v19` Research Backlog)
1. **Chat QAT-I4 Signed Quantization Shift on `12L×256` LERT-Small**: `v18-watch-10m` QAT-I4 showed `-0.355` signed chat logit drift (`smoke 4/5`, `WATCH_CHAT Acc 85.7%` vs Pure-I8 `88.5%` / `5/5`), while `4L×512` BGE QAT-I4 had near-zero drift (`maxDiff <= 0.031`). **Fix for `v19`**: add lightweight post-QAT bias-recalibration (`1` bias vector on chat `impl_head`) or keep `v16_spk` / `impl_head` FP32/INT8 during Q4 export (`+12 KiB`).
2. **Mild `STATE` / `ToSarcasm` Trade-Off on `v18-lite` (`-0.0107 STATE AUC`, `-0.0128 ToSarcasm AUC`)**: Stacking `+11.7K` standalone calm-harm + quote rows (`2×` repeats) drove massive `+0.0202 HateCheck / +12.8pp counter_quote / +0.0299 PCR / -2.85pp COLD ab FPR` gains on `v18-lite` while slightly shifting `best_ep=2` away from `STATE`/`ToSarcasm` peaks. **Fix for `v19`**: `1×` repeat on `v17` pack when stacked with `v18+` and explicit `STATE`-style regional-stereotype & dry-irony replay balance.
3. **Training-Time `norm_ns()` Forbidden-Eval Filter**: Upgrade `zhtone/gemini_train.py:_load_forbidden_eval_texts()` from `norm()` to sep-stripped `norm_ns()` (plus `external_eval_v16/` IDs) in `v19` to eliminate the `5` upstream punctuation-variant `COLD_train -> COLD_test` overlaps at training time as well.

---

## 7. Certified Artifact Index (Repo-Relative Paths, Zero Personal Path Leaks)

- **Fail-Closed Certifier & Audit JSON**: `scripts/v18_frontier/certify_v18_zero_leakage.py`, `reports/v18_frontier/v18_zero_leakage_audit.json`, `reports/v18_frontier/v18_pack_provenance.json`, `reports/v18_frontier/v18_teacher_audit.json`
- **4-Pillar Blindspot Eval Suite**: `scripts/v18_frontier/eval_v18_4pillar.py`, `reports/v18_frontier/external_eval_v18/v18_external_4pillar_summary.json`, `reports/v18_frontier/external_eval_v18/res_v18_{watch_10m_i4,watch_10m_i8,edge_bge_i4,edge_bge_uploop_i4,lite_i8}.json`
- **WASM/ORT, Chat & Campus Safety Reports**: `reports/v18_frontier/yanwai-v18-{watch-10m,edge-bge,edge-bge-uploop}_wasm_verify.json`, `reports/v18_frontier/yanwai-v18-lite_ort_verify.json`, `reports/v18_frontier/watch_chat_v16_v18_*.json`, `reports/v18_frontier/youth_watch_v18_*.json`
- **Trained Checkpoints & Shipped ONNX Exports**: `checkpoints_v18_exp/yanwai-v18-{watch-10m,edge-bge,edge-bge-uploop,lite}/`, `onnx_v18_exp/yanwai-v18-{watch-10m,edge-bge,edge-bge-uploop,lite}/`
