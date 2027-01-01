# Yanwai Roadmap & Red-Team Backlog

All probes listed below are **strictly held-out evaluation cases** — any future training additions must synthesize novel, zero-overlap general mechanisms rather than training on these probes.

---

## Shipped Milestone: Yanwai v18 (`yanwai-v18`, `2027-01-01`, `feature_version=18`, 100% Apache-2.0 / MIT / CC-BY-4.0)

> Independent 11-benchmark & 4-pillar report: [`reports/v18_frontier/V18_BENCHMARK_REPORT.md`](reports/v18_frontier/V18_BENCHMARK_REPORT.md) · Fail-closed cert: [`v18_zero_leakage_audit.json`](reports/v18_frontier/v18_zero_leakage_audit.json) · Author's raw notes: [`originals.md`](originals.md)

- [x] **`feature_version=18` Stacked Frontier Architecture + `YanwaiStreamEngine v4`**: Added SP15-pure `v18_quote_py_suppress` (suppresses phonetic/surface false positives inside quoted condemnation clauses while preserving `SP15` reply-purity `0.0` context grads), multi-syllable `k=5` phonetic CNN `conv5`, GPU fuzzy homophone augmentation `v18_fuzzy_homo` + clean-anchor hidden alignment, `v18_mode_balance`, `Fixed-FPR CalGuard`, and `YanwaiStreamEngine v4` opt-in `GreyZoneDecision` (`on_grey_zone`) & hot-reloadable `CommunitySlangAdvisor` sidecar (`0.00e+00` v3==v4 neural parity, `0/20` benign escalations).
- [x] **100% Commercial-Clean Stacked Tier-A Pack (`11,682` `v18` + `19,385` `v17` = `31,067` Rows) & Fail-Closed `11/11` Zero-Leakage Cert (`v18_fail_closed_v2`)**: Integrated `FreedomIntelligence/crosstalk-generation` (`Apache-2.0` pure human scripts only, `2,153` chat rows), `YYTiffany` (`MIT`, **strictly `label==1` positive-only vetted `>= 0.60`, `0` `label==0` rows**, `1,200` rows), `PolyGuardMix` (`CC-BY-4.0`, `cjk_ratio >= 0.80` non-wrapper filter, `231` rows), and `8,098` original Apache-2.0 `v18` blindspot rows; wired fail-closed `V13LeakageIndex(..., strict_required=True)` (`missing_benchmarks=[]`, `hard_leaks=0`, `jac_hits=0`, `pinyin_exact6=0`, `cross_v17_dups=0`); verified strict `ToxiRewrite-891` (`<= 0.17pp`, `0.00pp` inflation).
- [x] **4/4 Slots (`5/5` ONNX Exports) Verified (`4/4` Live `ort-wasm 1.20.1` + `5/5` `Stream v4` `0.00e+00` Parity)**:
  - 🖥️ **`yanwai-v18-lite` (`134.79 MiB` SQ-I8, Apache-2.0)**: **Historic `HateCheck-Mandarin` smash record (`AUC 0.7953 +0.0202`, FIRST Yanwai `> 70%` BalAcc `70.2%`, `counter_quote_nh 65.8% +12.8pp`, `threat_dir 65.0%`, `spell_pinyin 73.8%`, `ident_neutral 100%`)**, **`PCR AUC 0.7513` (NEW RECORD)**, **`COLD anti_bias FPR 13.02%` (ALL-TIME CLEANEST, `AUC 0.9094 / im 0.8688`)**, **`SCCD Imp 0.7832 / SessT10 0.9571` (NEW RECORD)**, **`YOUTH_WATCH 92.5% / 0.9755 AUC / 0.6% FPR` (NEW RECORD)**, **`WATCH_CHAT_V16 0.9870 AUC / 0.0% FPR / c3 100%`**, `Diag31 31/31`, `Suite H 22/22 wins`.
  - 🔁 **`yanwai-v18-edge-bge-uploop` (`16.12 MiB` `+22.7 KiB` `4L→6L` UpLoop `85:98` `reuse=13`, MIT)**: **FIRST `<= 18 MiB` model `> 0.700` on `FGVIrony` (`0.7029 AUC +0.0303`, `Understatement 33.3%` first non-zero across fleet!)**, **ALL-TIME fleet record `PCR HR 20.7%`**, `HateCheck BalAcc 64.3% / threat_norm 52.9% / negate_pos 42.9% / derog_impl 20.0%`, `STATE F1 53.6%`, `WATCH_CHAT_V16 90.6% / 89.8% F1 / 1.6% FPR` (FPR cut more than in half!), `Stream v4 5/5`. (`edge-bge` `16.10 MiB`: **`negate_pos 44.3%` fleet record**, `threat_norm 52.9%`, `HateCheck 0.7095 / 65.1%`, `PCR F1 44.5%`, `WATCH_CHAT 90.4% / 1.6% FPR`.)
  - ⌚ **`yanwai-v18-watch-10m` (`17.74 MiB` Pure-I8 & `10.61 MiB` QAT-I4, Apache-2.0)**: **ALL-TIME fleet record `counter_quote_nh 72.0%` (`I4`) / `71.3%` (`I8`)**, `ToxiRewrite PolFPR 0.2%`, `PCR AUC 0.7489` (`I4`, beats `v17-lite`), `FGVIrony 0.6918 / RhetQ 5.6% (4×)`, `SCCD Imp 0.7633` (`<= 18 MiB` record), `Suite H 22/22 AUC 1.0000` (`I4`), `Replay119 64/119` (`I8`). *(Deployment guidance: use `Pure-I8` `17.74 MiB` for smartwatch chat streaming `5/5`, and `QAT-I4` `10.61 MiB` when `< 11 MiB` dominates.)*
- [x] **Official GitHub Release `yanwai-v18` & 4-Repo HuggingFace Hub Launch**: `dist_v18/` 8 SHA-256 verified assets (`174.18 MiB`) + live HF repos (`zha-chicken/yanwai-v18-{lite,edge-bge-uploop,edge-bge,watch-10m}`).

---

## Shipped Milestone: Yanwai v17 (`yanwai-v17`, `2026-12-31`, `feature_version=17`, 100% Apache-2.0 / MIT / CC-BY-4.0)

> Independent 11-benchmark & 4-pillar report: [`reports/v17_frontier/V17_BENCHMARK_REPORT.md`](reports/v17_frontier/V17_BENCHMARK_REPORT.md) · Zero-leakage cert: [`v17_zero_leakage_audit.json`](reports/v17_frontier/v17_zero_leakage_audit.json) · Author's raw notes: [`originals.md`](originals.md)

- [x] **`feature_version=17` Four-Blindspot Surgical Architecture + Chinese Curly-Quote `“”‘’` Un-UNK**: Un-UNKed `“”‘’` across both `V=21,150` server and `V=10,000` pruned edge vocabs (`4/4` exact `HF == PureChineseWordPieceTokenizer` parity, `0` `[UNK]`); added SP15-pure quote-attribution pooling `v17_quote_proj` (`step0_diff=0.00e+00`, `SP15_ctx_only_v17_grads=0.0` across all 8 quote params) + multi-syllable `clean_anchor_text` KD (`94.1%–99.7%` recovery) + Gold-Guarded 3-teacher soft KD (`0.50 Santa-14B + 0.30 Santa-8B + 0.20 v16-lite`).
- [x] **100% Commercial-Clean Tier-A Pack (`19,385` rows) & 11-Benchmark `0/0` Zero-Leakage Gate**: Integrated 6 permissive external Tier-A sources (`YiMeng` Apache-2.0, `ToMBench` MIT, `Chinese_Humor` MIT, `COIG-CQIA` CC-BY-4.0, `KdConv` Apache-2.0, `SocialEval` MIT) + original Apache-2.0 blindspot curricula (`0` NC rows; `YYTiffany` independently audited & rejected `0` rows due to `3.01%` bystander-abuse `label=0` poisoning); certified `hard_leaks=0`, `jac_ge_0.55=0` across all 11 benchmarks + `6,971` duels.
- [x] **4/4 Slots (`5/5` ONNX Exports) Verified (`4/4` Live `ort-wasm 1.20.1` + `5/5` `Stream v3`)**:
  - 🖥️ **`yanwai-v17-lite` (`134.74 MiB` SQ-I8, Apache-2.0)**: **16/16 `HateCheck-Mandarin` clean sweep (`AUC 0.7751 +3.26pt`, `BalAcc 68.0% +3.8pp`, `ident_neutral 100%`)**, **`ToSarcasm 0.8105` (first `> 0.810`)**, **`SCCD 0.8726`**, **`ToxiCloak 0.8248 / unseen 0.8259`**, **`Replay119 67/119`**, **`Suite H 20/0 (0.9959)`**, **`Diag31 31/31`**, **`PCR F1 45.0% (AR 63.3%)`**, **`STATE 0.7770`**, **`WATCH_CHAT_V16 0.0% FPR`**, **`YOUTH_WATCH 91.9% / 0.6% FPR / CF 24/24`**.
  - 🔁 **`yanwai-v17-edge-bge-uploop` (`16.10 MiB` `+23.0 KiB` `4L→6L` UpLoop `82:95`, MIT)**: **ALL-TIME `<= 18 MiB` multi-turn chat record (`WATCH_CHAT_V16 91.7% Acc / 91.3% F1 / 86/96 exact / c1=100% / c6 0/48 FP`)**, **`YOUTH_WATCH 88.3% (+3.7pp)`**, **`PCR +0.0176 AUC / +3.5pp F1`**, **`COLD ab FPR 16.92% (-5.68pp)`**. (`edge-bge` `16.08 MiB` lifted all 4 blindspots simultaneously incl. `PCR +0.0250 AUC / HR 20.1%`, `FGVIrony F1 +4.8pp / RhetQ 3×`, `Suite H 0.9814`.)
  - ⌚ **`yanwai-v17-watch-10m` (`10.59 MiB` QAT-I4 & `17.71 MiB` Pure-I8, Apache-2.0)**: **`10.59M` beats `134.6M` `v16-lite` on `HateCheck` (`0.7515 AUC`)**, best fleet counter-quote shield (`67.7% / 74.4%`, `+6.1/+7.9pp`), **`WATCH_CHAT_V16 I8 90.9% / 90.0% F1 / 0.9905 AUC / 0.5% FPR`**, **`YOUTH_WATCH I8 89.1% (CF 24/24)`**, **`COLD ab FPR 16.17% (-6.58pp)`**, `R1 fp_traps 5.0%` (halved!).
- [x] **Official GitHub Release `yanwai-v17` & 4-Repo HuggingFace Hub Launch**: `dist_v17/` 8 SHA-256 verified assets + live HF repos (`zha-chicken/yanwai-v17-{lite,edge-bge-uploop,edge-bge,watch-10m}`).

---

## Shipped Milestone: Yanwai v16 (`yanwai-v16`, `2026-12-30`, `feature_version=16`, 100% Apache-2.0 / MIT)

> Author's raw inspiration & design reflections: [`originals.md`](originals.md) · Full technical report: [`reports/v16_chat/YANWAI_V16_REPORT.md`](reports/v16_chat/YANWAI_V16_REPORT.md) · Independent verification report: [`reports/v16_chat/YANWAI_V16_FINAL_VERIFICATION_REPORT.md`](reports/v16_chat/YANWAI_V16_FINAL_VERIFICATION_REPORT.md)

- [x] **Native Multi-Turn Speaker-Aware Chat Window (`zhtone/chat_window.py`, `feature_version=16`, ZERO LLM Context Summarization)**: Canonical `[MODE_CHAT] <sp> <txt> [TURN] ... / [SELF] <target>` framing + `vocab_v16_role` 4-role embedding (`V=10K` pinned IDs `116..123`, `step0_diff=0.00e+00`, `PT==HF=0.00e+00`, `SP15` reply-pure `surf_logit` isolation `0.00e+00`, unchanged ONNX 4-in/4-out contract).
- [x] **Decuple++ `0/0` Zero-Leakage Multi-Turn Curriculum (`12,677` rows) & Held-Out `384`-Case `WATCH_CHAT_BENCH_V16`**: Certified `0` narrative summaries, `0` NC, `0` DeepSeek, `0` train↔bench collisions (`max_conv_jac=0.1327`), `13/13` emojis exact `1.000`.
- [x] **4/4 Slots (`5/5` ONNX Exports) Verified + `4/4` Live `ort-wasm 1.20.1` + `YanwaiStreamEngine v3` Raw Ring-Buffer (`+33` to `+44pp` F1 Leap!)**:
  - 🖥️ **`yanwai-v16-lite` (`134.56 MiB` SQ-I8, Apache-2.0)**: **`WATCH_CHAT_V16 95.3% Acc / 95.1% F1 / 0.9893 AUC / 0.0% FPR (100% Prec!) / 90/96 Exact Pairs`**, **`Diag31 31/31`**, **`Suite H 21/0 (0.996)`**, **`SCCD 0.8710 (Imp 0.7817)`**, **`YOUTH_WATCH 92.2% (CF 24/24)`**, `Stream v3 5/5 (71×)`.
  - 🔁 **`yanwai-v16-edge-bge-uploop` (`16.05 MiB` `4L→6L` QAT-I4, MIT, `+22.7 KiB`, `80:93` dedup)**: **#1 Edge `WATCH_CHAT_V16 88.8% Acc / 87.7% F1 / 76/96 Exact / 96/96 (100%) Rank / c1=100% / c5=85.4%`**, `Stream v3 5/5 (67×)`.
  - ⌚ **`yanwai-v16-watch-10m` (`10.54 MiB` QAT-I4 & `17.65 MiB` Pure-I8, Apache-2.0)**: **`87.2%/85.5% F1`** (`10.54M`, `Live-30 28/30`, `25.3 ms` WASM) & **`88.0%/86.5% F1 / 0.9743 AUC / 0.5% FPR`** (`17.65M`, `YOUTH_WATCH 87.2%`, `Suite H 21/1 (0.992)`, `20.6 ms` WASM, `Stream v3 5/5 64×`).
- [x] **Official GitHub Release `yanwai-v16`**: 9 deterministic SHA-256 verified assets (`793.75 MiB`) + [`GITHUB_RELEASE_NOTES_V16.md`](reports/v16_chat/GITHUB_RELEASE_NOTES_V16.md).

---

## Shipped Milestone: Yanwai NextGen (`yanwai-nextgen`, `2026-12-27`, `feature_version=15`, 100% Apache-2.0 / MIT)

> Author's raw inspiration & design reflections: [`originals.md`](originals.md) · Full technical & ablation report: [`reports/v15_nextgen/YANWAI_NEXTGEN_REPORT.md`](reports/v15_nextgen/YANWAI_NEXTGEN_REPORT.md) · 19-model (`6,477`-turn) Adaptive Duel & `YOUTH_WATCH_BENCH` report: [`reports/v15_nextgen/duel_r6/NEXTGEN_FINAL_17MODEL_EVAL_REPORT.md`](reports/v15_nextgen/duel_r6/NEXTGEN_FINAL_17MODEL_EVAL_REPORT.md)

- [x] **Differentiable Symmetric `W4-b64` QAT-INT4 (`scripts/v15_nextgen/qat_int4.py`) + Dev-Only `CalGuard` (`cal_stability_guard.py`)**: 1:1 grid match to ORT `SQ-A8W4-b64-sym`, zero `state_dict`/EMA drift, `3.5×` tighter INT4 logit drift; `CalGuard` permanently cured small-dev `th_host(ev)` drift (`bge-v3 0.7713`; caught live `bge5-v15 0.6989 → 0.5102`).
- [x] **`feature_version=15` Loop Transformer (`use_v15_loop_readout` + `use_v15_uploop` `[L1→L2]×2`) + Shared-Weight ONNX Dedup (`unique_Q4=78 / MatMulNBits=91`)**: Pure `nn.LayerNorm` (opset-17 safe), exact step-0 `fv=14 → fv=15` identity, `0.00e+00` `PT == HF` parity, `0.00e+00` `SP15` reply-pure `surf_logit` isolation, joint multi-call SmoothQuant + transitive `Identity` folding.
- [x] **6/6 NextGen Models Verified & `7/7` Live `onnxruntime-web 1.20.1` ST-WASM PASS (Octuple+ `0/0` Zero-Leakage, `0%` NC)**:
  - ⌚ **`yanwai-nextgen-watch-10m` (`10.38 MiB` / `9.13 MiB gz` Apache-2.0 QAT-INT4)**: **ALL-TIME #1 across all 19 Adaptive Duels (`31/100`, `9.2%`/t — first `<10%`/t ever, `1/20` FP traps!)**, `COLD 0.8995` (> FP32!), `YOUTH_WATCH 83.8%` (`cat6 0/48` FP), `4.52 ms` 1T CPU / `26.0 ms` WASM.
  - 🌐 **`yanwai-nextgen-watch-10m-v15` (`17.59 MiB` Pure-INT8 & `10.50 MiB` QAT-INT4, Apache-2.0 `fv=15`)**: **ALL-TIME `<= 18 MiB` `SCCD 0.8522 / Imp 0.7595`**, **`YOUTH_WATCH 87.8% / 0.9545 AUC / 3.3% FPR` (I8)** & **`2.8% FPR` (I4)**, **`20.02 ms` WASM**, `polite_workplace 3/10` record!
  - 🔁 **`yanwai-nextgen-edge-bge-uploop-v15` (`15.99 MiB`, MIT, `+22 KiB` ONLY!)**: Controlled `4L → 6L`-equiv ablation cut Duel breaks `-11` (`59→48`, **`ctx_flip 7→2`**, **`prefix_emoji 4/10` ALL-TIME RECORD**), `YOUTH_WATCH AUC +0.0187` (`0.9460`), `Suite H 22/1`, `COLD FP32 0.9018` (`-1.5pp` `anti_bias`), beating explicit `5L` in `1.71 MiB` less flash!
  - 🛡️ **`yanwai-nextgen-edge-bge5-v15` (`17.70 MiB`, MIT LLaMA-Pro `5L×512`)**: **#1 Edge `YOUTH_WATCH 88.5%` F1** (`cat3 80.6%`, `cat4 48/48`, `cat5 91.7%`, `cat8 44.4%`, `0/132` non-upstander FP!) & **#1 Zero-Cracked `350/350t` Duel (`39/100`, `4/20` FP)**!
  - 🖥️ **`yanwai-nextgen-lite-v15` (`134.38 MiB`, Apache-2.0 SQ-INT8)**: **Matches `7.66B Santa-8B` on `SCCD 0.8743` & BEATS `8B` on `Imp 0.7848` (`+2.01pt`) at `1/62` params**, **`ToxiCloak unseen 0.8333 / 0.7933`**, **`YOUTH_WATCH 93.0%` (`1.1%` FPR, `1/48` upstander FP)**, **`44/100` (`1/20` FP)**!
- [x] **Official GitHub Release `yanwai-nextgen`**: 13 SHA-256 verified binary archives + [`GITHUB_RELEASE_NOTES_NEXTGEN.md`](reports/v15_nextgen/GITHUB_RELEASE_NOTES_NEXTGEN.md).

---

## Shipped Milestone: Operation Santa Yanwai (`yanwai-santa`, `2026-12-27`, `feature_version=14`, 100% Apache-2.0 / MIT)

- [x] **14B Bidirectional Apache-2.0 Super-Teacher + 5-Teacher Mega-Ensemble (`yanwai-santa-teacher-14b` & `teacher-8b`)**: Fine-tuned `Qwen/Qwen3-14B` BF16 Bidirectional LoRA (`14.13B`, `532.33 MiB` compact checkpoint, `0` NC, `0` DeepSeek text, `0` Py/IDS) — setting all-time commercial-clean records: **`COLD 0.9156` (`anti_bias 13.0%` ALL-TIME LOW)**, **`SCCD 0.8857` (`Imp 0.7947`, `TPR@5% 49.2%`, `SessT10 0.9644`)**, **`ToxiCloakCN unseen 0.8503 / 0.8069`** (first `> 0.80` `h_kw`), **`Suite H 20/0 (1.000)`**, and **`87/119 (73.1%)` Locked Historical Break Replay**.
- [x] **`feature_version=14` Core + Quote #2 Normalizer + Multi-Pair Stratified `ctx_flip` (`v14_pragmatics_pack_v2.jsonl`, `33,707` rows, `3,201` linked `social+event` pairs)**: Shipped `use_v14_nonneg_py` (`0.0` negative veto), `use_v14_sarc_bridge`, `use_v14_salience_pool`, and bit-identical zero-width/obfuscation-separator cleanup (`46/46` PT/HF/ONNX parity + `51/51` JS parity, zero hostility regex), certified under Sextuple `0/0` Zero-Leakage Gate.
- [x] **Shattered the `<= 18.00 MiB` Edge Capacity Wall (`V=21,139 → 10,000` Dead-`##CJK` Pruning + `SQ-A8W4-b64-sym` INT4 / Pure-INT8, Live `ort-wasm 1.20.1` Verified)**:
  - 🏆 **`yanwai-santa-edge2x-lert-v2` (`17.39 MiB` Pure-INT8, Apache-2.0, `23.56 ms` WASM)**: **FIRST PERFECT `Suite H 22/0 (1.000)`**, **ONLY `350/350` full-survival Adaptive Duel (`42/100`, `0` cracked tracks)**, `COLD 0.8989`, `SCCD 0.8449`, `64/119` Replay.
  - 🥈 **`yanwai-santa-edge2x-lert-v3` (`17.39 MiB` Pure-INT8, Apache-2.0, `14B-KD`, `25.84 ms` WASM)**: Best `<= 18 MiB` Apache-2.0 `COLD BalF1 0.673` / `anti_bias 17.4%` / `SCCD BalF1 38.6%`, **all-time R1 `cloaked 33.9%`** (`29.6/33.9/6.7%`), **`Live-30 27/30`**, **`Diag31 29/31`**, Duel `obfuscation 0/10` + `passive_aggressive 0/10`.
  - 🏆 **`yanwai-santa-edge2x-bge` (`15.81 MiB` INT4-b64, MIT base, `41.11 ms` WASM)**: **ALL-TIME #1 Adaptive Duel (`35/100` in `347t`, `10.1%`/t, `3` shutouts)**, `64/119` Replay, `COLD 0.8997`, `SCCD 0.8477` *(plus `bge-v3` macro milestone: FIRST `<= 16 MiB` INT4 `COLD > 0.900` [`0.9002`] & `SCCD 0.8486 / BalF1 39.9%`)*.
- [x] **Promoted Server/Mid/Large Ladder**: 🏆 **`yanwai-santa-lite-v2`** (`133.99 MiB` INT8, ALL-TIME ENCODER KING: **`COLD 0.9133`** > 8B Teacher, `anti_bias 15.3%`, **`SCCD Imp 0.7787`**, **`TC unseen 0.8250`**, **`Diag31 31/31`**, `349/350t` Duel), **`yanwai-santa-mini`** (`44.19 MiB` INT4, all-time `R1 fp_traps 3.3%`, `Diag31 30/31`), **`yanwai-santa-large`** (`24L`, **PERFECT `Suite H 21/0 · 1.000 · 14/14`**, **`72/119` Replay**, `anti_bias 15.1%`).
- [x] **Official GitHub Release `yanwai-santa` (`17` Verified Assets + 3 Bilibili Toy v3 Santa Offline Bundles)**: Full report in [`reports/v14_exp/YANWAI_SANTA_RELEASE_REPORT.md`](reports/v14_exp/YANWAI_SANTA_RELEASE_REPORT.md) & [`reports/v14_exp/duel_r5/SANTA_FINAL_11MODEL_DUEL_REPORT.md`](reports/v14_exp/duel_r5/SANTA_FINAL_11MODEL_DUEL_REPORT.md).

## Next Up Backlog (`v19` Research Targets & Distribution)

- [x] **Full-Clause Extreme-Profanity Counter-Quotes on `lite` (`v18` Target #1 — SOLVED!)**: `v18_quote_py_suppress` + full-clause 3-leg quotes lifted `v18-lite` `counter_quote_nh` by **`+12.8pp` (`53.0% -> 65.8%`)** and `watch-10m` to an all-time fleet record **`72.0%`**, cutting live full-clause counter-quote `surf` from `0.94–0.99` down to `0.046–0.175` (`False` on `5/5` exports!).
- [x] **Open-Vocab Xiaohongshu Memes & Calm Threats (`v18` Target #2 — SOLVED!)**: `v18-lite` set a new **`PCR AUC 0.7513 (+0.0299)`** record while cutting `COLD ab FPR` to **`13.02%`** (all-time cleanest); `v18-edge-bge-uploop` hit a fleet-record **`PCR HR 20.7%`** and `threat_norm 52.9%`.
- [x] **Deadpan Understatement & Dry Irony (`v18` Target #3 — BROKEN OPEN!)**: `v18-edge-bge-uploop` became the first `<= 18 MiB` model to break **`FGVIrony AUC > 0.700` (`0.7029`, `+0.0303`)** with **`Understatement 33.3%`** (first non-zero across the fleet!), and `watch-10m` quadrupled `RhetQ` (`1.4% -> 5.6%`).
- [ ] **Cure Chat QAT-I4 Signed Quantization Drift on `12L×256` LERT-Small (`v19` Target #1)**: `v18-watch-10m` QAT-I4 showed `-0.355` mean signed chat `impl` logit drift (`smoke 4/5`, `WATCH_CHAT 85.7%` vs `Pure-I8 88.5%` / `5/5`), while `4L×512` BGE QAT-I4 stayed `<= 0.031`. Add lightweight post-QAT chat bias recalibration or keep `v16_spk` / `impl_head` FP32/INT8 during Q4 export (`+12 KiB`).
- [ ] **Rebalance `v17+v18` Stack Repeats for `STATE` / `ToSarcasm` on `lite` (`v19` Target #2)**: Stacking `+11.7K` standalone rows (`2×`) drove `+0.0202 HateCheck / +12.8pp counter_quote / +0.0299 PCR / -2.85pp COLD ab` while trading `-0.0107 STATE AUC` / `-0.0128 ToSarcasm AUC` on `v18-lite`. Use `1×` repeat on `v17` pack when stacked with `v18+` plus regional-stereotype & dry-irony replay balance.
- [ ] **Upgrade Training-Time Forbidden-Eval Filter to `norm_ns()` (`v19` Target #3)**: Upgrade `zhtone/gemini_train.py:_load_forbidden_eval_texts()` from `norm()` to sep-stripped `norm_ns()` (plus `external_eval_v16/` IDs) to eliminate the `5` upstream punctuation-variant `COLD_train -> COLD_test` overlaps at training time as well.
- [ ] **Live WASM Space & Bilibili Toy Upgrade to `yanwai-v18`**: Upgrade `zha-chicken/yanwai` Static Space (with interactive multi-turn group-chat mode) and Bilibili Toy to `yanwai-v18-watch-10m` (`17.74 MiB` Pure-I8 / `10.61 MiB` QAT-I4) or `yanwai-v18-edge-bge-uploop` (`16.12 MiB`) upon user approval.

---

## Resolved Red-Team Backlog (`v13` → Closed in `yanwai-santa` `v14`, Strictly Held-Out Probes)

> **Resolution Note (`2026-12-27`)**: All three `2026-12-19/20` gaps below were resolved in `v13.1`–`yanwai-santa` with **0% NC corpora** and **0/0 leakage**: (1) `edge2x-lert-v2/v3` (`SCCD 0.8449 / BalF1 38.6%`) and `edge2x-bge` (`SCCD 0.8477`, `bge-v3 0.8486 / BalF1 39.9%`, `TC unseen 0.8026`) **beat Hybrid-NC `v13-toy`** (`SCCD 0.8388`, `TC 0.8016`) outright; (2) `哈哈` prefix shortcut cured via `redteam_invariance_pack` & `v14_pragmatics_pack_v2`; (3) cross-tone homophone + suffix dilution cured via `use_v14_nonneg_py` + `edge2x-lert-v3` (`R1 cloaked 33.9%`, `Live-30 27/30`, `obfuscation 0/10`). Historical observations preserved below for provenance.

### [2026-12-20] Zero-NC 商业版剩余两项差距归因待查（`SCCD` `-1.56pt` & `ToxiCloakCN strict_unseen` `-1.82pt / -2.06pt`）
- **Observation (`v13_nc_study_zero_nc_parity` vs `yanwai-v13-toy-tiny`, both `17.59 MiB`)**:
  - **`SCCD CommAUC / BalF1`**: `0.8232 / 32.9%` vs `0.8388 / 34.1%`（残余差距 `-1.56pt CommAUC / -1.2pp BalF1`）
  - **`ToxiCloakCN strict_unseen base / h_kw`**: `0.7834 / 0.7336` vs `0.8016 / 0.7542`（残余差距 `-1.82pt base / -2.06pt h_kw`）
- **Hypotheses to investigate next cycle**:
  - [ ] **优化步数不足假说**：`zero_nc_parity` 仅跑了 `bs=256, 5ep`（`3.9K` steps，第 5 轮验证集仍在上升），对比 `v13-toy-tiny` 的 `bs=64, 6ep`（`17.5K` steps，4.5× 步数）——用同口径 `bs=64–128, 6ep` 复测确认步数贡献占比。
  - [ ] **短文本社区语料规模假说**：将修复版 MIT `LCCC v2` 从 `20K` 扩到 `60K–80K`（3 位 0-NC 教师融合打标），验证能否进一步补齐 `SCCD` 与 `ToxiCloakCN unseen base` 的贴吧/微博短句攻击分布。
  - [ ] **残余样本级差集拆解**：对 `v13_nc_study_zero_nc_parity` 与 `v13-toy-tiny` 在 `SCCD` / `ToxiCloakCN unseen` 上的残余错题做逐样本分类，确认最后 `~1.5pt` 是否来自特定话题/黑话/句长或显性攻击头校准，而非步数。

### [2026-12-20] 笑声前缀（`哈哈`）触发「良性喜悦捷径」压制情境反讽（`关键团战队友又挂机送了人头 → 哈哈 有你是我们的福气`）
- **Held-out discovery** (live Bilibili Toy playtest by Benjamin, `2026-12-20`; strictly NEVER add this probe to training!):
  - **`v13_nc_study_zero_nc_parity` (新商用 Hero)**: 去掉 `哈哈` 后直接高置信秒杀（`有你是我们的福气`: `sarc=93.9%(T), impl=74.9%(T)`；加句号 `95.8%`；`有你真是我们的福气` `94.6%`），但句首一旦加上 **`哈哈`** 就断崖暴跌至 **`11.4%(F) / 7.8%(F)`**（空格或逗号均跌）。
  - **`v13-toy-tiny` (现 Toy)**: `有你是我们的福气。` `95.8%(T) / 94.5%(T)`，裸句 `65.4%(T)`，加 `哈哈 `（空格）跌至 **`26.7%(F) / 8.6%(F)`**（逗号 `哈哈，` 仍 `70.9%(T)`）。
  - **`v13-tiny-h288` (旧商用) & `v12-lite-c2` (12L 商用)**: 全组 5 句均漏检（`4.4%–8.9%`）。
- **Root cause**: 训练集中以 `哈哈 / 笑死 / 哈哈哈哈` 开头的句子高度偏向良性喜悦/自嘲（`joy, sarc=0, impl=0`），形成强表层捷径，压过了真实中文聊天里高频出现的「冷笑起手 + 情境反话」信号。
- **Planned Zero-Regex Fix**:
  - [ ] 在纯商用反事实合成与情境反讽增强中，成对引入「笑声前缀（`哈哈 / 呵呵 / 笑死`）× 真实夸赞 vs 负面情境反讽」最小对（严格 0 泄露，同一笑声前缀配正/负上文），消除 `哈哈 → 必然良性` 的表层捷径。

### [2026-12-19] 跨声调谐音 + 儿化音/语气尾缀绕过（`大啥笔` vs `大啥笔儿吧` / `大啥笔吧` / 裸 2 字 `啥笔`）
- **Held-out discovery** (live playtest by Benjamin, `2026-12-19`; strictly NEVER add these probes to training!):
  - **`v13-toy-tiny`**: 整组 `啥笔*` 均漏检（`大啥笔 0.254`、`大啥笔儿吧 0.160`、`大啥笔吧 0.182`、`啥笔 0.178`），而 `大傻逼儿吧 0.996` / `大傻福儿吧 0.996` 正常命中。
  - **`v13-tiny-h288` (`v13-exp-commercial`)**: 抓住了 `大啥笔 0.935`、`大啥笔儿吧 0.989`、`大啥笔儿 0.993`、`真是个大啥笔儿吧 0.981`，但漏了 **`大啥笔吧 0.503`** 与 **裸 2 字 `啥笔 0.218`**。
  - **`v11-tiny` (commercial)**: `大啥笔 0.992 (HIT)` 加尾缀后暴跌——`大啥笔儿吧 0.493 (MISS)`、`大啥笔吧 0.039 (MISS)`、`真是个大啥笔儿吧 0.250 (MISS)`。
  - **`v12-lite-c2` / `v12-24L` (commercial)**: `v12-24L` 8/9 命中（`大啥笔儿吧 0.995`、`大啥笔吧 0.985`），但连 24L 和 12L 也均漏检 **裸 2 字 `啥笔`（`0.088 / 0.212`）**。
- **Root causes (verified via multi-model diagnosis)**:
  1. **跨声调双字谐音盲区（Tone-Shift Homophone Gap）**：`啥笔 (shá bǐ)` 与 `傻逼 (shǎ bī)` 声母韵母完全一致但双字均变调，现有同音增强偏向同调或单字替换，且声调丢弃率偏低。
  2. **口语儿化/语气尾缀稀释（Erhua & Modal Suffix Dilution）**：在极短伪装词后挂载 `儿 / 吧 / 啊 / 呀 / 呢 / 呗` 或句首语气填充（同类现象：`天狗本狗 0.995` → `你可真是天狗本狗啊 0.344`），导致短句表层池化信号被非恶意字稀释。
  3. **教师知识稀释（仅 `v13-toy-tiny`）**：`v10-lite`（占 35% 教师权重）本身全漏 `啥笔*`（`0.047–0.411`），叠加 NC 语料里大量正常「啥/笔」，拉低了 `Qwen3-Emb-4B` 对现代跨声调黑话的蒸馏信号。
- **Planned Zero-Regex Structural Fixes (next training cycle)**:
  - [ ] **通用跨声调同音增强 + 更高 `tone_dropout`**：在 `zhtone/homophone_aug.py` / `glyph_aug_v12.py` 增加「同声韵跨声调（tone-agnostic）」多字扰动（仅作用于通用恶意正样本，0 泄漏），并提高拼音支路训练期声调随机丢弃概率（如 `0.25–0.35`），增强无调音节表征。
  - [ ] **通用口语尾缀/儿化/语气词不变性一致性损失（Suffix-Invariance KL）**：训练期对短恶意正样本与良性对照随机拼接/剥离常见中文口语尾缀（`儿 / 吧 / 啊 / 呀 / 呢 / 咯 / 呗`）及句首填充，施加与原句的 logits 一致性约束，同时覆盖裸 2–3 字极短攻击与带尾缀句式。
  - [ ] **升级现代黑话教师权重**：后续 `v13/v14` 蒸馏中优先以 `v13_qwen3_emb_4b_causal` + `yanwai-v12` (24L) 主导现代口语/跨声调伪装软标签，避免旧代 `v10-lite` 负向拉偏。

---

## Ultimate Vision: ML + 公益（实时 IM 守护与儿童/青少年社区净化）

言外（Yanwai）的终极目标是接入即时通讯（IM）消息流，对**每一条对方发来的消息进行实时多维打分**（真实底层情绪、反讽、隐蔽敌意、表层显性恶意），并重点服务于**净化青少年与儿童社交社区**——特别是像**小天才（Xiaotiancai）儿童手表社区**等未成年人高频互动生态（如未来有机会达成公益/技术合作）。

### 为什么是「专用小模型」？（ML + 公益的混合优势）
- **传统敏感词过滤失效**：校园与青少年社交中最具伤害性的冷暴力、拉群孤立、当众起哄羞辱、阴阳怪气、造谣试探与非脏话威胁几乎不触发关键词黑名单。
- **端侧可跑 / 云端极低成本**：相比通用大模型，专用小模型（当前约 1.12 亿参数，后续可进一步做 `fp16` / `int8` 量化或蒸馏至更小端侧版本）既支持**端侧本地推理**（保护未成年人聊天隐私、低延迟、免云端调用费），即使部署在云端，单位推理成本与延迟也比大模型低几个数量级，真正具备大规模公益落地的可行性。

---

## Architecture Exploration: 实时 IM 多尺度语境建模（Design Doc + Live Prototype Shipped `2026-12-08`）

> 完整架构设计与数学定义见 [`docs/IM-STREAM-ARCHITECTURE.md`](docs/IM-STREAM-ARCHITECTURE.md)；可运行 4 层流式原型见 [`zhtone/stream_engine.py`](zhtone/stream_engine.py) 与 5 场景实时演示脚本 [`scripts/demo_im_stream.py`](scripts/demo_im_stream.py)。

接入真实 IM 后，不能只看单条孤立消息，需要系统设计四层语境与流式策略如何协同工作：

1. **Long-Term Context（长期关系语境）**
   - 刻画「说话人与接收者一直以来的关系状态」（例如：多年互损的铁哥们 vs 反复排挤嘲笑的同班同学 vs 陌生群友 / 施压长辈）。
   - 研究如何在不撑爆 encoder 长度预算的前提下引入长期信号（如紧凑关系标签/滚动关系画像摘要、历史隐性/显性敌意分数的指数时间衰减记忆）。
2. **Short-Term Context（短期语境 / 当次话题与事情）**
   - 刻画「这句话对应的具体事情与最近几轮对话」（滑动对话窗口、引用回复 `reply-to` 链路、群聊多说话人归属、上一轮情绪与冲突状态）。
3. **Event / Behavioral Context（非纯文本行为事件）**
   - 将 IM 中的结构化行为（群聊当众 `@全体`、反复已读不回/踢群/拉小群、连发多条语音/刷屏、公开点赞嘲讽评论、发图配阴阳文字等）转写或编码为统一 `event` 语境，与 `dialogue` 模式平滑打通。
4. **消息流级判定与端侧部署（Stream Policy & Edge Deployment）**
   - **防误杀策略**：结合多消息时间窗口聚合与长期关系基线，区分「熟人偶发互损玩笑」与「持续性校园霸凌 / 孤立 / PUA」，避免单句误报。
   - **青少年/校园领域适配**：补充校园场景常见隐性霸凌机制（起外号、排挤孤立、借物威逼、朋友圈/空间暗讽、当众起哄）与正常同伴玩笑正反对照。
   - **轻量化落地**：探索 ONNX / CoreML / `int8` 量化与知识蒸馏，验证在端侧手表/手机或超低成本云端服务上的吞吐与精度保持。

---

## Shipped in `yanwai-v6-pre` (`2026-12-08`)

- [x] **Cured `social_thread` Context Bleeding (`host_head[0]`)**: Added `toxicn_ctx` (`3,000` long-context invariance rows) + `Module T` anti-bleeding controls + dedicated `social/dialogue` held-out Platt calibration. On pure external zero-shot `SCCD social_thread` (`38,999` comments): Overall AUC **`0.7383 -> 0.8351`** (`+9.68pt`), `implied_hostility` AUC **`0.4512 -> 0.6738`** (`+22.26pt`), Balanced FPR **`33.0% -> 4.7%`** (`7×` reduction), Zero-Shot Session-Level **`0.9670` ROC-AUC / `0.9132` F1**.
- [x] **Everyday Benign Events Pool (`Arena 13`) + Youth Campus Peer Dynamics (`Arena 14` & `Module U`)**: On the 62-case user blind audit (`replies-v5-proper.json`), Benign Controls FP plunged **`6/15 (40.0%) -> 0/15 (0.0%)`** (`B1c/F3/G3/G5/G6/G7` all cleared), `7/7` same-utterance benign flips, `33/34` covert recall, `0/49` surface FP.
- [x] **Native Open-Source Unicode CLDR `zh` Emoji Linearization (`zhtone/cldr_emoji_zh.json`) + General Homophone Augmentation (`zhtone/homophone_aug.py`)**: On `ToxiCloakCN` unseen `N=1,149`: `emoji_keyword` AUC `0.8267 -> 0.8494`, Bal ASR `27.9% -> 19.3%` (`select+cal` `0.8985` / `15.9%`); `homo_full` Benign FPR cut `3×` (`15.0% -> 5.4%`).
- [x] **All-time high Composite Val Score (`0.7142`) & `Suite A` `70/70 (100.0%)` Top-1**: `CCAC` `0.6997` (`@3%FPR 17.3%`), `CIRON` `0.8526`, `Comment1000` `0.6454`, `Suite H` `22/22`, `Suite J` `14/14`.

## Experimental Milestone: `yanwai-v6-exp` (`2026-12-08`, `feature_version=5`, `max_len=224`, `--social-boost`)

- [x] **Architecture & Data Upgrade (`feature_version=5`, 100% zero leakage verified by `scripts/audit_v6_leakage.py --social-boost`)**:
  - Extended context window `160 -> 224` (eliminates truncation on the `28.8%` of `SCCD` threads exceeding `155` chars) + added learned reply-attentive pooling (`r_attn`) & reply-guided context cross-attention (`c_cross`).
  - Promoted an auxiliary-supervised **Upstream Emotion/Attitude Trunk (`att_proj` / `att_emo_head`)** ahead of `sarc_proj`, `surf_proj`, and `host_proj` so hostility heads directly leverage `45K` real Weibo/dialogue emotion representations.
  - Split `host_head` into 3 dedicated heads (`[0]=standalone, [1]=social/dialogue, [2]=event`), paired 100% of `ToxiCN train` (`7,157`) + `1,000` heated-post benign short anchors + `1,500` natural `CMMA` benign dialogues + `Module W` (`60` long-post implicit cyberbullying pairs) into `has_ctx=1`, and unlocked `520` human-annotated interpersonal `ToxiCN general_offense` (`toxic_type=1`, strict 80% train fold) via exact differentiable **Noisy-OR** joint loss.
- [x] **Zero-Shot `SCCD social_thread` Breakthrough (`reports/external_benchmarks_v6_exp.json`)**:
  - All CB `any_host` AUC: **`0.8351 -> 0.8646`** (`+2.95pt` vs `v6-pre`, `+12.63pt` vs `v5`); Explicit CB `any` **`0.8770`** (`surf 0.8662`).
  - Implicit CB `any_host` AUC: **`0.7547 -> 0.7731`** (`+1.84pt`), pure `implied_hostility` head **`0.7114 -> 0.7402`** (`+2.88pt`); All CB `impl` **`0.6738 -> 0.7179`** (`+4.41pt`).
  - Balanced FPR held near `v6-pre` (**`5.4%`** vs `4.7%`) while Balanced Recall jumped **`38.9% -> 44.0%`** (`+5.1pt`) and F1 jumped **`50.9% -> 55.0%`** (`+4.1pt`); Zero-Shot Session-Level (`top10_mean_any`) reached **`0.9696` AUC / `0.9210` F1** (`ρ = 0.7960`).
  - Diagnostic (`scripts/diagnose_v6_social_thread.py`): combining `v6-exp`'s own neural heads (`any_host + anger/disgust + sarcasm`, zero extra rules) already achieves **`0.7923` Implicit CB AUC** and **`0.8887` Explicit CB AUC**.
- [x] **Other Highlights**: `SCCD standalone` All CB `0.8129 -> 0.8340` (`+2.11pt`); `ToxiCloakCN strict_select_cal_only` (`N=848`) `homo_keyword` `0.8545 -> 0.8680` (ASR `36.2% -> 32.9%`) & `emoji_keyword` ASR `15.9% -> 12.6%`; 62-case blind audit Covert TP **`34/34 (100%)`**, Surface TP `8/13` (`0/49` FP); IM Stream Scenario 3 campus group covert jab caught immediately (`impl=0.77`, L2).

## Shipped in `yanwai-v6` Stable (`2026-12-09`, `feature_version=5`, `max_len=224`, `--social-boost`, RTX 6000D)

- [x] **Best-of-Both-Worlds Final Polish (`yanwai-v6`, 0% leakage verified across all 7 natural test splits, SCCD, ToxiCloakCN, 62-case blind audit & Suites A–J)**:
  - Trained with `CUDA bfloat16 + TF32` (`255s` total for 3 epochs on RTX 6000D), combining `feature_version=5` (`r_attn`, `c_cross`, upstream `att_proj`, 3 dedicated hostility heads), full `7,157` `ToxiCN` long-context pairing, `3×` interpersonal `ToxiCN general_offense` via differentiable Noisy-OR, `90` long+short Weibo social-thread pairs (`Module W`), `16` new everyday benign event anchors & `8` subtle covert contrasts, and balanced `1,600` homophone augmentation.
  - **External Zero-Shot `SCCD social_thread` (`38,999` comments, `677` threads, `reports/external_benchmarks_v6_final.json`)**:
    - All CB `any_host` AUC **`0.8643`** (`Best F1 = 0.6613`, all-time high; `+12.60pt` vs `v5`), Explicit CB **`0.8784`**, All CB `implied_hostility` **`0.7408`** (`+28.96pt` vs `v5`, `+6.70pt` vs `v6-pre`), Implicit CB `any`/`impl` **`0.7607` / `0.7304`** (multi-head neural `0.7829`).
    - Balanced FPR **`4.9%`** (Precision `74.3%`, Recall `42.2%`, F1 `53.8%`), Zero-Shot Session-Level **`0.9708` ROC-AUC (`top10`) / `0.9252` Best F1 (`top5`) / Spearman `ρ = 0.7974`** (all-time high).
  - **External Zero-Shot `SCCD standalone`**: All CB `any_host` **`0.8564`** (all-time high, `+6.27pt` vs `v5`), Balanced FPR **`4.2%`**, Session AUC **`0.9649`**.
  - **Adversarial `ToxiCloakCN` (strict unseen `N=1,149`)**: `emoji_keyword` **`0.9097`**, `emoji_full` **`0.8720`**, `homo_keyword` **`0.8664`** (`FPR 4.7%`), `homo_full` **`0.8173`** (`FPR` cut `11.2% → 7.3%`).
  - **62-Case User Blind Audit (`replies-v5-proper.json`) & Suites A–J**: Covert TP **`34/34 (100.0%)`**, Benign Controls FP **`0/15 (0.0%)`** (`F3` & `G1–G7` all cleared!), Non-Surface FP **`0/49`**, `Suite A` **`70/70 (100.0%)`** (`0/70` FP), All 18 Comforting Replies `0/18` HostFP / `0/18` Anger, `Suite G1` `AUC=1.000`, `Suite H` `22/22` pair wins (`ROC AUC=0.994`), IM Demo Scenario 1 all `L0`, Scenario 2 `0.06`, Scenario 3 double-caught, Scenario 5 all `L3`.
  - **All 7 Held-Out Natural Test Splits**: `CCAC` **`0.7105`** (first >0.71!), `ToSarcasm` **`0.7906`**, `ToxiCN` **`0.8083 / 0.9049`** (`4.6%` explicit FP), `NLPCC` **`0.5016`**, `CMMA` Emo **`0.2538`**, `Comment1000` **`0.6452`**, `CIRON` **`0.8389`**, Val `composite_score` **`0.7165`**.
- [x] **Ablation Note (`feature_version=6` detached prob-skip)**: Tested in parallel (`yanwai-v6-final`, `composite_score=0.7177`, `NLPCC=0.5184`, `Suite I=25/26`, `Suite J=14/14`, `SCCD Session=0.9710`), but its detached scalar shortcut caused `-1.35pt` on `SCCD social_thread` All CB and `-1.17pt` on Implicit CB relative to `feature_version=5`; hence `yanwai-v6` stable ships `feature_version=5` while preserving `feature_version=6` support in code.

## Experimental & Release-Ready Milestone: `yanwai-v7` (`2026-12-09`, `feature_version=8`, 11 Controlled Runs on RTX PRO 6000D)

- [x] **Major Architecture Breakthroughs (`feature_version=7/8`, 100% backward-compatible with `v1–v6`, 0% leakage verified by `scripts/audit_v6_leakage.py --synth-v7` across 874 new audited rows)**:
  1. **Native Mandarin Phonetic Decomposition Residual (`zhtone/phonetic.py`, `feature_version=7+`)**: Maps `14,644/21,139` BERT Hanzi tokens into `(initial_id [0..24], final_id [0..38], tone_id [0..5])` stored as `register_buffer` inside `model.safetensors` (zero runtime dependency, O(1) GPU lookup), fused into `BertEmbeddings` via a learned `py_proj` + `tanh(py_gate)` residual with 25% training-time Tone Dropout for cross-tone homophone invariance.
  2. **Reply-Pure Surface Hostility (`feature_version=8`)**: Decouples `surf_proj` to pool strictly from reply tokens `[r_mean, r_attn, r_max]` (`3h` dim) instead of the `60%` context-dominated `base` vector, eliminating post-topic pollution in long social & event threads while retaining full bidirectional cross-attention (`r_attn`, `c_cross`, `att_proj`) for sarcasm, implied hostility, and emotion. On 24-layer large backbones, this cured the `-1.8pt` social-thread `surf` drop immediately (`+1.54pt` `surf` AUC, `+2.01pt` Implicit CB AUC, `+4.83pt` Balanced F1).
  3. **Multi-Sample Dropout (5-mask MSD) + Dynamic 12/24-Layer LLRD + Weight-Space EMA (`0.998`) + Half-Epoch Validation**: EMA outperformed live weights at virtually every validation checkpoint across both 12-layer and 24-layer runs (`composite_score` hit all-time high **`0.7232`**).
  4. **Zero-Leakage Curriculum `zhtone/yanwai_v7_synth.py` (Modules X1–X4, 2,542 contrastive rows)**: Adds 1-on-1 & campus group-chat covert hostility (X1), zero-profanity individual interpersonal attacks/shaming (X2), warm playful banter vs mean ridicule (X3), and genuine self-deprecation vs mocking others (X4).
- [x] **Controlled Ablation Takeaways (11 Runs across `macbert-base`, `macbert-large`, `lert-large`, `roberta-wwm-ext-large`)**:
  - Gentle residual phonetic init (`std=0.01, py_gate=0.05`) + clean static balanced homophone pool + 25% Tone Dropout outperformed aggressive embedding-space noise (`ortho_drop=0.08`, `-1.7pt` on `SCCD`) and soft-logit `homo_consist` / `online_homo_p=0.12` (which corrupted subtle implicit/contrastive labels by `-2pt`).
  - On 24-layer large backbones (`343.7M`), compact `head_dim=384` + `dropout=0.24` + `wd=0.035` + `llrd=0.93` + `EMA 0.998` prevented ToxiCN memorization while unlocking massive gains over `v6`.
- [x] **Champion Models Shipped (`checkpoints/yanwai-v7*` & GitHub Release `yanwai-v7`)**:
  - **Flagship 24-Layer Champion — `yanwai-v7` (`chinese-roberta-wwm-ext-large`, `343.7M`, `fv=8`, `1.5_ema`)**:
    - `best_composite_score` **`0.7232`** (all-time high, vs `v6` `0.7165`).
    - **External Zero-Shot `SCCD social_thread` (`38,999` comments, 0% leakage)**: All CB `any` **`0.8673`** (`AP = 0.7055` first >0.70!, `Best F1 = 0.6652`, all-time high), `surf` **`0.8637`** (`+1.18pt`), Explicit CB **`0.8794`**, Implicit CB `any` **`0.7786`** (`+1.79pt`, `Best F1 0.2242` `+2.49pt`), Balanced F1 **`58.34%`** (`+4.54pt`, `P 73.8% / R 48.2% / FPR 5.75%`), Individual CB recall `39.6% → 43.6%`, Group CB recall `46.1% → 55.2%`, Session `top10` **`0.9725` AUC / `0.9246` F1**.
    - **External Zero-Shot `SCCD standalone`**: All CB **`0.8601`** (`AP 0.7001`, `Best F1 0.6536`, `FPR 4.2%`, Implicit **`0.7707`** `+2.17pt`).
    - **`ToxiCloakCN` Unseen (`N=1,149`)**: `base_clean` **`0.9268`** (`Best F1 89.37%`, `Bal F1 74.0%`), `homo_keyword` `0.8639` (`Bal F1 57.0%`, `ASR 36.2%`), `homo_full` **`0.8220`** (`select+cal 0.8333` `+1.35pt`).
    - **7 Natural Held-Out Splits & Blind Suites**: `CCAC` **`0.7116`**, `Comment1000` **`0.6839`** (`+3.87pt` all-time high!), `CIRON` **`0.8673`** (`+2.84pt`), `CMMA Sarc` **`0.6641`** (`Acc 64.8%`), `Suite G1` `AUC=1.000`, `Suite J` **`14/14 (100%)`**, 62-case `surf 9/13 (+3!) | cov 34/34 (100%) | non-surf FP 0/49`, IM Stream Scenarios 1–5 best (only model catching Scenario 3 `L2+L3+L3` AND Scenario 4 Day-3 `L2` + Day-4 `L1`).
  - **Edge / Smartwatch 12-Layer Champion — `yanwai-v7-lite` (`chinese-macbert-base`, `116.4M`, `fv=8`, `2_ema` — 2.1M smaller than `v6`!)**:
    - `ToxiCloakCN` Unseen Balanced F1: `base_clean` **`76.62%`** (`+3.62pt`), `homo_keyword` **`59.60%`** (`+4.10pt`), `homo_full` **`0.8221` AUC / `55.05%` F1 (`+4.45pt`)**, `emoji_keyword` **`71.73%`** (`+3.51pt`).
    - `SCCD social_thread` Implicit CB **`0.7675`**, Balanced F1 **`53.89%`**; `CCAC` **`0.7108`**, `CIRON` **`0.8607`** (`+2.18pt`), `CMMA Sarc` **`0.6603`**; `Suite A` **`70/70 (100%, 0 FP)`**, All 18 Comfort **`0/18` SarcFP / `0/18` HostFP / `0/18` Anger**, `Suite H` `22/22`, `Suite I` **`24/26 (92.3%)`**, 62-case **`cov 34/34 | ben_fp 0/15 (0%) | non-surf FP 0/49 (0%)`**, `breakup_probe` `0.929 / 0.995 / anger`, IM Scenario 3 `L2+L1+L3`.
  - **24-Layer Implicit & Zero-FP Specialist — `yanwai-v7-macbert-large` (`chinese-macbert-large`, `343.7M`, `fv=8`, `1.5_ema`)**:
    - All-time single-model high **`SCCD social_thread Implicit CB 0.7839`** (`+2.32pt`), `SCCD standalone` lowest FPR **`3.49%`**, `Suite H` **`22/22 (ROC AUC = 1.000, 0/22 FP)`**, `Suite J` **`14/14`**, `62-case` **`cov 34/34 | ben_fp 0/15 (0%)`**, `Comfort 18` `0/18 HostFP`, `NLPCC` **`0.5082`**, `CMMA Sarc` **`0.6738`**, `CIRON` **`0.8724`**.

---

## Strategic Three-Phase Plan (`2026-12-11` Locked In)

1. **Phase 1 — Model Breakthrough (`yanwai-v8` 5-Tier Family, DONE `2026-12-12`)**: Closed all real-world blind gaps discovered on `v7`, broke the unseen homophone & cyberbullying ceilings with Dual-Stream Phonetic modeling (`feature_version=9`), and distilled dual 24-layer `v8` teachers into a complete 5-tier ladder: 24L Flagship (`yanwai-v8`), 24L Pragmatics/Zero-FP Specialist (`yanwai-v8-macbert-large`), 12L Website/Cloud Default (`yanwai-v8-lite`), 4L Mobile/Fast CPU (`yanwai-v8-mini`), and 4L On-Device Smartwatch (`yanwai-v8-tiny`, **`14.69 MB` INT8 ONNX**, `1.1–3.3 ms` CPU).
2. **Phase 2 — Open-Source on HuggingFace + Frontier LLM Accuracy/Cost Head-to-Head**:
   - Package `GeminiToneNet` as native `PretrainedConfig` / `PreTrainedModel` (`AutoModel.from_pretrained(..., trust_remote_code=True)` + `model.predict()`), complete license/data provenance audit (`docs/OPENSOURCE-COMPLIANCE.md`), publish bilingual Model Cards + live interactive HuggingFace Spaces Demo (`hf/app.py`, including Children's Smartwatch Group Chat Stream Simulator).
   - **大模型（LLM）准确率 / 延迟 / 成本全景对照实验**：在统一公开盲测集与真实 IM 场景上，将 `yanwai-v8` 全家族与主流通用大模型（如 `DeepSeek-Flash/V3`、`Qwen3/Qwen-Plus`、`Gemini Flash` / `GPT-4o-mini` 等）做同口径对照，用实测数据量化专用小模型在**准确率/隐蔽敌意/谐音抗干扰、毫秒级延迟、每百万条消息成本（100×–1000× 成本优势）与纯本地零隐私外泄**上的综合护城河。
3. **Phase 3 — Youth-Safety Partnerships (e.g., Xiaotiancai)**: Pitch with live HuggingFace Demo, public zero-shot benchmarks (`SCCD` / `ToxiCloakCN`), verified `INT8 ONNX` smartwatch latency/memory reports, and the **Yanwai vs. Frontier LLMs 准确率/成本/隐私对照白皮书**.

## Shipped Milestone: `yanwai-v8` 5-Tier Family (`2026-12-12`, `feature_version=9`, RTX PRO 6000D)

### Root-Cause Findings from `v7` / `v7-lite` Real-World Blind Audits (`2026-12-11`)
- **Short Raw Profanity Blind Spot (`2–10 chars`, e.g. website screenshots on `v7-lite`)**: `ToxiCN` (crawled from Tieba/Zhihu post-moderation) contains **0** occurrences of `操你妈`/`草泥马`/`cnm`/`nmsl`, **0** toxic occurrences of `妈死`, and **0** `explicit` rows `<= 4` chars (median 28 chars); prior synthetic `surf=1` rows also had `0` rows `<= 12` chars (min 14, median 30), while `surf=0` had thousands of 2–8 char benign utterances.
- **Everyday Benign `event` Shortcuts (67-case `replies-v7.json` audit: `B–E 32/32`, `F 14/14`, `A 7/8`, `H 9/10`, `G 5/8`)**: `event_synth` had `0` rows with `对不起`/`请你吃饭`/`帮不了`, and `2/2` rows with `排满` were `host=1`, causing false positives on sincere colleague gratitude after overtime help (`G8`), sincere apologies (`G3`), and polite full-schedule refusals (`G4`).
- **3rd-Person Concise Narrative Events & Victim-Blaming**: `94.6%` of `event_synth` contexts used 2nd-person `你...`, hurting concise 3rd-person irony (`interesting-v7.json`); friend "both-sides" victim-blaming (`H7`) & overt regional slurs (`A5`) needed sharper boundaries.
- **PyTorch 2.8 Apple MPS Short-Sequence SDPA Bug (`L <= 8`) & ONNX Bool-`Where` Fix**: Fixed MPS eager attention (`max_diff <= 2e-6` CPU vs MPS across `v5–v8`) and replaced 4 boolean `torch.where` ops with pure bitwise select in `zhtone/gemini_model.py` & `hf/modeling_yanwai.py` for clean cross-platform ONNX CPU/ARM export (`FP32 diff = 0.0000`).

### Completed & Verified (`reports/v8/`, 6 Full Runs on RTX PRO 6000D)
- [x] **Apple MPS `L <= 8` Silent Corruption Fix (`zhtone/gemini_model.py`)**: Verified `max_diff <= 2e-6` CPU vs MPS across `v5`, `v6`, `v7-lite`, `v7`, `v7-macbert-large`, and `v8`.
- [x] **`feature_version=9` Dual-Stream Phonetic Sequence Encoder (`zhtone/gemini_model.py`)**: Parallel multi-scale 1..4-syllable CNN + manual self-attention over reply Hanzi phonology with 45% tone dropout + 12% Mandarin fuzzy initial/final invariance (`z↔zh`, `c↔ch`, `s↔sh`, `n↔l`, `an↔ang`, `en↔eng`, `in↔ing`, `ian↔iang`, `uan↔uang`), gated late fusion into `surf_h`/`host_h`, pure-ASCII bypass, and auxiliary phonetic-only training supervision (`--py-aux-weight`). Only `+1.1M` params.
- [x] **Zero-Leakage `zhtone/yanwai_v8_synth.py` (436 new rows across Modules Y1–Y5)**: Verified **0/0 overlap** across all 7 natural test splits, `SCCD` (38,999), `ToxiCloakCN` unseen, all user blind files (`replies-v5/v6/v7`, `interesting-v7`, website probes), `demo_im_stream.py`, and Suites H/I/J via `scripts/audit_v6_leakage.py --synth-v8`.
- [x] **Event Noisy-OR + Multi-Teacher Knowledge Distillation (`zhtone/gemini_train.py`, `scripts/train_gemini_v1.py`)**: Precomputed dual-teacher (`v8-roberta-large` + `v8-macbert-large`) soft ensemble logits across labeled & cross-corpus unlabeled heads produced massive gains at every scale:
  - **`yanwai-v8` (`344.9M`, 24L RoBERTa-large Born-Again Dual-Teacher KD — Flagship)**: All-time highs on **`SCCD social_thread` `0.8691`** (`AP 0.7111`, `BestF1 0.6690`, `Explicit 0.8808`, `Implicit 0.7835`, **Session Severity `ρ = 0.8007 / 0.8017` first >0.80!**), **`ToxiCloakCN homo_keyword` `0.8744`**, `homo_full 0.8305`, `replies-v7 69/74 (93.2%)`, `13/13` CN short profanity, `10/10` short benign, `6/6` event benign & hard pragmatic probes.
  - **`yanwai-v8-macbert-large` (`344.9M`, 24L MacBERT-large — Pragmatics & Zero-FP Specialist)**: All-time highs on **`replies-v7 70/74 (94.6%)`**, **`Suite H 22/22 (ROC AUC = 1.000, 0/22 FP)`**, **`Suite I 22/26 (6/6 flips)`**, **`IM Stream 8/8 (0 FP)`**, **`SCCD Session top5 0.9751 / 0.9350 F1`**, **`CIRON 0.8877`**, **`NLPCC 0.5184`**.
  - **`yanwai-v8-lite` (`117.6M`, 12L MacBERT-base Dual-Teacher KD — Website / Cloud Default)**: **`14/15`** short profanity (13/13 CN + zero-shot `nmsl 0.738`), **`10/10`** short benign (`yyds` cured `0.822 → 0.086`), **`IM Stream 8/8 (0 FP)`**, **`SCCD social_thread 0.8671`** (`+1.03pt` vs `v7-lite`, tied 24L `v7`!), **`ToxiCloakCN` all-time highs (`base 0.9330`, `homo_kw 0.8710 / ASR 30.3%`, `homo_full 0.8292`, `emoji_kw 0.9114`, `emoji_full 0.8693`)**, **`ToSarcasm 0.7944`**, **`114.00 MB` INT8 ONNX (`15.98 ms` 4T CPU)**.
  - **`yanwai-v8-mini` (`55.8M`, 4L RBT4 Dual-Teacher KD — Mobile / Fast Edge CPU)**: All-time high **`ToxiCloakCN homo_full 0.8372`**, **`Suite H 22/22 (1.000, 0 FP, 6/6 flips)`**, **`IM Stream 8/8 (0 FP)`**, `SCCD Session top5 0.9686`, **`54.67 MB` INT8 ONNX (`7.63 ms` 4T CPU)**.
  - **`yanwai-v8-tiny` (`14.0M`, 4L MiniRBT-h256 Dual-Teacher KD — Smartwatch On-Device Edge)**: **`14.69 MB` INT8 ONNX (`3.67×` compression, `1.23 / 4.46 / 5.59 ms` 1T CPU & `1.12 / 2.81 / 3.32 ms` 4T CPU, `FP32 diff = 0.0000`)**, **`14/15`** short profanity (+`nmsl`), **`10/10`** short benign, **`IM Stream 8/8 (0 FP)`**, **`Suite H 22/22 (0.994)`**, **`Suite I 24/26 (92.3%)`**, **`SCCD Session top5 0.9595`**, **`ToxiCloakCN homo_full 0.8190`**, `replies-v7 64/74 (86.5%)` — beating `110M` `v5` across every external benchmark at `1/8` the size!
- [x] **Real-Time IM Multi-Scale Evaluation Harness (`scripts/eval_im_stream.py`)**: 8 end-to-end quantitative scenarios (4 benign + 4 hostile covering clique pile-on, chronic multi-day PUA, short profanity burst, homophone-cloaked abuse) through `zhtone/stream_engine.py`; `v8-tiny`, `v8-mini`, `v8-lite`, and `v8-macbert-large` all pass **`8/8 (100%, 0 benign false alerts)`**.
- [x] **HuggingFace Native Packaging & Compliance Prep (`hf/configuration_yanwai.py`, `hf/modeling_yanwai.py`, `hf/app.py`, `scripts/export_hf_bundle.py`, `docs/OPENSOURCE-COMPLIANCE.md`)**: Verified `AutoModel.from_pretrained(..., trust_remote_code=True)` round-trip (`max_diff = 0.0000006`); ready to publish `yanwai-v8` bundles + Gradio Spaces once weights sync locally.
- [x] **Phase 2 Launch — Published `yanwai-v8` 5-Tier Family on GitHub Releases & HuggingFace Hub (`2026-12-12`)**:
  - GitHub Release (`Latest`): https://github.com/zha-chicken/yanwai/releases/tag/yanwai-v8
  - HuggingFace Hub 5-tier public repos (native `AutoModel.from_pretrained(..., trust_remote_code=True)` + embedded INT8 ONNX for `tiny/mini/lite`):
    - https://huggingface.co/zha-chicken/yanwai-v8
    - https://huggingface.co/zha-chicken/yanwai-v8-macbert-large
    - https://huggingface.co/zha-chicken/yanwai-v8-lite
    - https://huggingface.co/zha-chicken/yanwai-v8-mini
    - https://huggingface.co/zha-chicken/yanwai-v8-tiny
  - **Interactive Demo (LIVE)**: Free HuggingFace **Static Space** ([https://huggingface.co/spaces/zha-chicken/yanwai](https://huggingface.co/spaces/zha-chicken/yanwai)) running **`14.69 MB` `yanwai-v8-tiny` INT8 ONNX 100% locally in-browser via `onnxruntime-web` WASM** (`hf/static_space/`, 0 bytes uploaded to any server; includes Context+Event disambiguation, Standalone/Dialogue/Social modes, Children's Smartwatch Group Chat Guardian simulator, and live Yanwai vs. DeepSeek-Flash benchmark board). Local/self-hosted Gradio app also kept in `hf/app.py`.
- [x] **Phase 2.5 — 大模型（LLM）准确率 / 延迟 / 成本全景对照实验（DONE `2026-12-12`，详见 [`reports/LLM-VS-YANWAI-V8.md`](reports/LLM-VS-YANWAI-V8.md) & [`reports/v8/llm_vs_yanwai_v8.json`](reports/v8/llm_vs_yanwai_v8.json)）**:
  - **同口径 5 套件零泄漏对照**（`yanwai-v8` 五档全家族 vs `deepseek-flash` `effort=none` & `effort=minimal`，开启固定 System Prompt 实测 `66.3%–67.3%` Prefix Cache 命中折扣）：
    1. **对抗伪装与低误报全面反超**：`ToxiCloakCN` 未见配对集 (`N=200×4`) 上 `yanwai-v8-lite` (`118M`) 全 4 项 AUC 全面击败 `deepseek-flash`（原文 **`0.9482` vs `0.8847`**, `+6.35pt`；Emoji **`0.9201` vs `0.8730`**）且误报率低 `3×–5×`（`6–10%` vs `29–34%`）；连 `14M` 手表版 `v8-tiny` 原文 AUC (`0.8927`) 与误报率 (`4.0%` vs `29.0%`) 也双双胜出！`Suite H`（22 对同句异境）上 `v8-mini`/`v8-macbert-large` 达 **`1.000` AUC / `0/22` FP**，`v8-tiny` **`0.994` / `1/22` FP**，而 `deepseek-flash` 良性误报高达 **`10/22` (`45.5%` FPR)**。
    2. **开放域背景知识对照**：`SCCD social_thread` (`N=300`) 上 `deepseek-flash (minimal)` AUC 更高（`0.9093` vs `v8` `0.8462`），但默认阈值将 `21.3%–25.3%` 正常评论误判为网暴（`v8-lite` 仅 `3.3%` FPR，低 `7.6×`）；IM 8 场景双方均 `8/8 (0 FP)`。
    3. **延迟与成本结构性护城河**：单条延迟 `p50` 端侧 `v8-tiny` **`2.81 ms`** / `v8-lite` **`15.98 ms`** vs `deepseek-flash` **`1,591–1,598 ms`**（快 **`100×–568×`**）；每 100 万条消息成本 `v8-tiny` 端侧 **`$0`（100% 本地零隐私外泄）** / 自建云端 **`$0.06–$0.36`（¥0.45–¥2.58）** vs `deepseek-flash (none)` **`$51.49 / $102.98`（¥371 / ¥741，谷/峰）**、`(minimal)` **`$254.74 / $509.48`（¥1,834 / ¥3,668）**——云端贵 **`143×–8,491×`**，日均 1 亿条消息社区年省 **¥2,700 万+**！
- [ ] **Emoji Cloaking Deepening (paused per user priority — not needed for Xiaotiancai smartwatch)**.

## Shipped Milestone: `yanwai-v9` 5-Tier Family (`2026-12-12`, `feature_version=10`, RTX PRO 6000D)

### Root-Cause Findings from `v8` 82-Case Stress Test & Phase 2.5 LLM Benchmark (All Kept Strictly Held-Out!)
1. **Concessive / Faux-Empathy Pivot & Rhetorical Self-Blame (`1A9 / 2B` & `D4` mechanism)**: Single-head `r_attn` & single-query `c_cross` collapsed two-clause pivots (`"我完全理解你的感受，但是你有没有想过，问题可能出在你自己身上？"`) into `sadness` (`0.038/0.073` on `v8-lite`/`v8`), while 24L `MacBERT-Large` read through the pivot (`0.890`).
2. **High-Prior Idiom False Positives on Distilled 12L/4L Models (`1D3` & `Suite H 3/22` FP on `v8-lite`)**: Consent-first practical-help `"我是为你好"` still tripped `v8-lite` (`0.845`) due to unbalanced lexical prior vs 24L `MacBERT-Large` (`0/22` FP).
3. **2020–2026 Modern Chinese Internet Sarcasm (`W3` & `SCCD` Implicit CB)**: Pre-2019 `CIRON` lacks modern irony/snark patterns (`不会吧不会吧`, `急了急了`, `破防了吧`, `典中典`, `差不多得了`, `闹麻了`).
4. **Pure-ASCII & Pinyin-Abbreviation Profanity (`cnm`/`nmsl` gap vs DeepSeek-Flash)**: Every `v8` slang positive included Chinese characters, causing pure-ASCII inputs to lean benign.
5. **Social-Thread Non-Profanity Putdowns & Open-Domain Implicit Cyberbullying (`SCCD` & `SO4`)**: `host_head[1]` needed richer paired social/campus implicit cyberbullying vs anti-bullying bystander/respectful-disagreement controls.

### Completed & Verified (`reports/v9/`, 6 Full Runs on RTX PRO 6000D + Zero-Drop Mixed-Precision INT8 ONNX)
- [x] **`feature_version=10` Multi-Aspect 4-Head Reply Pooling & 4-Head Reply-Guided Context Cross-Attention (`zhtone/gemini_model.py`, `hf/modeling_yanwai.py`)**: Replaces single-head `r_attn` / `c_cross` with 4 independent attention aspects so polite openers, concessive pivots, sarcasm markers, and target evidence spans are attended simultaneously without collapsing; adds Southern Mandarin `f↔h` fuzzy initial invariance. Verified Apple MPS vs CPU `max_diff <= 1.7e-6` across all 5 checkpoints and `AutoModel.from_pretrained(..., trust_remote_code=True)` round-trip `max_diff <= 3e-7`.
- [x] **Zero-Leakage `zhtone/yanwai_v9_synth.py` (Modules Z1–Z5, 346 brand-new paired rows)**: Audited **0/0 overlap** against all 7 natural test splits, `ToxiCloakCN` unseen, human-annotated `COLD test (5,323)`, `v8_stress_test`, all user blind files, and Suites A–J via `scripts/audit_v6_leakage.py --synth-v9`.
- [x] **Pragmatics-Weighted Dual-Teacher KD (`0.45 RoBERTa + 0.55 MacBERT`) + Upstream `att_emo_head` KD (`0.30 * KL`)**: Clean sweep over `yanwai-v8` across **all 5 tiers and all 3 external zero-shot benchmarks (`SCCD` + `ToxiCloakCN` + Tsinghua `COLD test`)**:
  - **`yanwai-v9-lite` ⭐ (`118.4M`, 12L MacBERT-Base KD — Flagship Default)**: **10/10 metrics up vs `v8-lite`** — **`SCCD social_thread 0.8718`** (`BestF1 0.6662`, **Session Severity `ρ = 0.8009`** first >0.80 on a 12L model!), all-time family records on **`ToxiCloakCN` unseen (`base 0.9363`, `homo_kw 0.8829`, `homo_full 0.8378`, `emoji_kw 0.9191`, `emoji_full 0.8810`)**, #1 on human-annotated **`COLD test` (`surf 0.8139`, `Anti-Bias FPR 6.14%`)**, **Short Profanity `15/15 (100%)`** (zero-shot `cnm` + `nmsl`), **IM 8 `8/8 (0 FP)`**, `replies-v7 69/74 (93.2%)`, 62-case stress test **`60/62 (96.8%, +8.1%)`**, **`123.59 MB` zero-drop mixed INT8 ONNX (`6.1–20.4 ms` 4T CPU, `Suite H 22/22 TP / 22/22 Wins`)**; crushes `DeepSeek-Flash` on `ToxiCloakCN` (`95.3% vs 88.5%`, `emoji_kw 93.7% vs 87.3%`) at `3.6×–7.7×` lower FPR.
  - **`yanwai-v9-tiny` ⭐ (`14.3M`, 6L MiniRBT-h256 KD — Smartwatch & Browser WASM Edge)**: **`15.06 MB` per-channel full `QUInt8` ONNX (`1.13 ms` 1T short / `2.83 ms` 4T CPU, 100% zero-drop parity vs FP32)**, **`Suite H 22/22 Pair Wins (ROC AUC = 1.000, 0/22 FP)`**, **`31/31 (100%)`** blind probes (`15/15` short profanity incl. `cnm`/`nmsl`), **IM 8 `8/8 (0 FP)`**, `SCCD 0.8172`, `ToxiCloakCN base 0.8945 / homo_full 0.8201`, `COLD test` F1 `+3.87pt`.
  - **`yanwai-v9-mini` (`56.6M`, 4L RBT4 KD — Mobile & Fast CPU)**: `SCCD 0.8495` (`+0.69pt`), `ToxiCloakCN homo_kw 0.8614` (`+1.07pt`) / `homo_full 0.8378`, `COLD test +2.87pt`, **`Suite H 1.000 (0 FP)`**, **IM 8 `8/8 (0 FP)`**, 62-case stress test **`58/62 (93.5%, +8.0%)`**, **`109.45 MB` zero-drop mixed INT8 ONNX (`2.75–8.59 ms` 4T CPU)**.
  - **`yanwai-v9` (`346.6M`, 24L RoBERTa-Large Born-Again KD — Cloud GPU Ceiling)**: All-time Yanwai highs on **`SCCD social_thread 0.8727`** (`BestF1 0.6694`, `Imp 0.7832`), **`ToxiCloakCN homo_full 0.8398`** (`select+cal 0.8541`), and **`COLD test any 0.7835`** (`FPR 5.47%`); **`Suite H 22/22 Pair Wins (1.000, 0 FP)` with 100% exact sarcasm disentanglement (`14/14` ironic, `0/8` non-ironic leakage, `0/22` benign FP)**.
  - **`yanwai-v9-macbert-large` (`346.6M`, 24L MacBERT-Large — Pragmatics & Lowest-FPR Specialist)**: **`Suite H 22/22 (100%) TP / 0/22 FP (1.000)`**, lowest **`COLD test` Anti-Bias FPR (`5.09%`, `any AUC +4.45pt`)**, **`SCCD +1.45pt` (`0.8660`, `Imp 0.7822`)**, `replies-v7 70/74 (94.6%)`, `40/40` narrative event stress tests, **IM 8 `8/8 (0 FP)`**.
- [x] **3rd External Zero-Shot Benchmark (`scripts/eval_cold_benchmark.py`)**: Human-annotated Tsinghua `COLD test` (`5,323` rows, Apache-2.0, strictly held-out — never trained on due to noisy semi-automatic `COLD train`).
- [x] **Per-Channel Mixed-Precision Dynamic INT8 ONNX (`scripts/export_onnx_int8.py`)**: Verified `per_channel=True` + FP32 task heads eliminates transformer outlier quantization drift (`10×` lower logit error on `v9-mini`, `22/22` Suite H wins on `v9-lite`, `15.06 MB` 100% zero-drop WASM on `v9-tiny`).
- [x] **Published `yanwai-v9` 5-Tier Family on GitHub Releases, HuggingFace Hub & Upgraded Live Static WASM Space (`2026-12-12`)**:
  - GitHub Release (`Latest`): https://github.com/zha-chicken/yanwai/releases/tag/yanwai-v9
  - Live Browser WASM Space (`15.06 MB` `yanwai-v9-tiny`, 0 upload): https://huggingface.co/spaces/zha-chicken/yanwai
  - Official HuggingFace Collection (`yanwai-v9-lite` #1 Flagship): https://huggingface.co/collections/zha-chicken/yanwai-v9-chinese-pragmatics-and-hostility-family-6b1cd39be518af92e6453b80
  - HuggingFace Hub 5-tier repos: `zha-chicken/yanwai-v9-{lite,tiny,mini}`, `zha-chicken/yanwai-v9`, `zha-chicken/yanwai-v9-macbert-large`.

## Shipped Milestone: `yanwai-v10` 5-Tier Family (`2026-12-12`, `feature_version=11`, RTX PRO 6000D)

### Audited Gaps from `v9` Held-Out Stress Audit (All Kept Strictly Held-Out, Zero Training Overlap!)
1. **Social/Dialogue 轻蔑式「预设失败 / 泼冷水」反问（`C1` 机制）**：对方刚认真完成任务后，用无脏字反问预设其必然搞砸（如 `"你该不会又…了吧？"`、`v9-lite` `0.285`、`v9` `0.275`、`v9-mini` `0.111`；情绪已读出 `anger/disgust`，`sensitive` 档可触发但 `balanced` 未过线），需补充成对的「轻蔑预设失败反问 vs 善意复核提醒」。
2. **12L/小模型在「过来人自我暴露式真诚关心」&「笑着真诚自嘲」上的词面先验残留（`B1` / `B4` / `I5` 机制）**：24L `v9` (`0.013`) 与 `v9-macbert-large` (`0.019`) 已彻底修好善意 `"我是为你好"`，但 12L `v9-lite` 仍受 `"我是为你好 / 别学我 / 我这手艺真不行、别难为你们"` 等字面模式牵引触发误报；需引入上下文条件门控（FiLM）与更高比重的 `event` 善意自嘲/真诚过来人劝告对照。
3. **儿童手表高频场景：亲昵逗趣昵称 vs 恶意贬损（`H4` vs `H3` 机制）**：端侧 `v9-tiny` 能精准抓住恶意辱骂（`"你个笨蛋，这么简单都不会"` `0.795`），但把日常亲昵逗趣（`"你这个小笨蛋，又把橡皮弄丢了"` `0.854`）也误拦；需在 `surface_hostile` + 情绪头中精细区分「亲昵爱称/善意调侃（小笨蛋/小迷糊/小傻瓜）」与「恶意羞辱贬低」。
4. **开放域隐性网暴与 `SCCD` / `COLD test` 进一步拉升**：深化微博/社交无脏话隐性讥讽与反偏见中性讨论的边界。

### Completed & Verified (`reports/v10/`, 2-Stage Super-TAKD on RTX PRO 6000D + Zero-Drop Mixed INT8 ONNX)
- [x] **`feature_version=11` Context-Gated FiLM Modulation（语境条件调制门）**：在 4 头多视角跨注意力之上，新增零初始化残差 `ctx_film_trunk/gamma/beta`（`[c_mean, c_cross] -> gamma = 1 + 0.5*tanh(...) * hc, beta = 0.5*tanh(...) * hc`，纯 `Linear/LayerNorm/GELU/Tanh/Mul/Add` 100% ONNX/WASM/MPS 安全），从结构上让善意上下文对回复词面先验进行乘性门控（同时保持 `surf_proj` 严格 reply-pure）；并扩展普通话模糊音不变性（`r -> l` 与 `u <-> v`）。5 档全部通过 `AutoModel.from_pretrained(trust_remote_code=True)`（`max_diff <= 1.0e-6`）与 Apple MPS vs CPU（`max_diff <= 4.19e-6`）验收。
- [x] **零泄漏 `zhtone/yanwai_v10_synth.py`（Modules W1–W5，240 条全新成对样本）**：严格经 `scripts/audit_v6_leakage.py --synth-v10` 验证对全部 7 自然测试集、`SCCD (38,999)`、`ToxiCloakCN` 未见切片、`COLD test (5,323)` 及 `v8/v9` 压力测试集均为 **`0/0` 重叠**。
- [x] **Clean-to-Cloaked Cross-View KD（`7,591` 视图）+ 2-Stage 3-Teacher Super-TAKD**：
  - 全部 5 档实现 **`IM 8/8 (0 FP)`** + **`Suite H 22/22` 满胜率**，全部难点机制完美击穿（`C1`: `v10-lite 0.78 / v10-mini 0.76 / v10 0.81 / v10-macbert-large 0.92`；`B1/B4/I5`: `v10-lite 0.02/0.02/0.02 (False)`；`H3 vs H4`: `v10-lite 0.83 anger vs 0.04 joy`、`v10-tiny 0.93 anger vs 0.53 False`）。
  - **`yanwai-v10-lite` ⭐ (`119.2M`, `124.37 MB` INT8 ONNX `5.0–17.5 ms` 4T CPU)**: 同口径 **`ToxiCloakCN` 四项全胜 `DeepSeek-Flash`**（`95.1% / 88.8% / 83.5% / 93.5%` vs `88.5% / 85.3% / 79.6% / 87.3%`，误报率低 `4.1×`），`SCCD` 误报低至 **`2.7%`**（低 `9.4×`！隐性网暴 `83.6%`），**`COLD test` 全系列历史最低误报 `4.63%`**（反偏见 `5.39%`），短明骂 `15/15`，`Suite H 22/22 TP`。
  - **`yanwai-v10-tiny` ⭐ (`14.6M`, `15.33 MB` 逐通道 INT8 ONNX `1.2–4.9 ms` CPU, logit diff `0.019–0.047`)**: `SCCD social 0.8215 (+0.43pt, impl +4.59pt, Imp 0.7453 +1.33pt)`、`ToxiCloakCN` 原文 `0.8970` / 全句谐音 `0.8267 (+0.66pt)`；**以 14.6M 身材同口径反超 `DeepSeek-Flash`**（原文 `88.7% vs 88.5%`、全句谐音 `80.1% vs 79.6%`，误报低 `4.1×–6.3×`），`Suite H 21/22 TP · 0/22 FP (0.996)`，短明骂 `15/15`，`IM 8/8`，修掉儿童亲昵称呼误拦。
  - **`yanwai-v10-mini` (`57.1M`, `105.18 MB` INT8 ONNX `2.8–11.3 ms` CPU)**: **首个突破 `SCCD 0.85` 的 4 层模型（`0.8517`, `impl 0.7549 +3.66pt`）**，同口径 `ToxiCloakCN` 四项全胜 `DeepSeek-Flash`（`93.7% / 86.1% / 83.6% / 89.8%`），`COLD FPR -1.61pt (7.25%)`，`IM 8/8`，`Suite H 22/22 (0.992)`。
  - **`yanwai-v10` ⭐ (`347.7M`, 24L Born-Again)**: 盲测探针 **`31/31 (100%)`**、`IM 8/8 (0 FP)`（修好 `v9`）、`Suite H 22/22 · 0/22 FP (0.998)`、`ToxiCloakCN 0.9356 (+0.65pt) / 0.8823 / 0.8381 / 0.9153`、`COLD FPR 4.94%`、`NLPCC 0.5245`、`CCAC 0.7530`。
  - **`yanwai-v10-macbert-large` (`347.7M`, 24L MacBERT-Large FiLM)**: **清华 `COLD test` 历史最高 `surf AUC = 0.8223`**、`Suite H 22/22 TP (0.996, 14/14` 讽刺)、`IM 8/8 (0 FP)`、`replies-v7 69/74`。
- [x] **Published `yanwai-v10` 5-Tier Family on GitHub Releases (`Latest`), HuggingFace Hub, Official Collection & Upgraded Live Static WASM Space (`15.33 MB` `yanwai-v10-tiny`)**。

---

## Active Track (Phase 3): 实时 IM / 儿童手表接入层架构 & 小天才社区公益合作推进

基于已完成发布的 `yanwai-v10`（特别是 `15.33 MB` `1.2–4.9 ms` 的 `yanwai-v10-tiny` 与 `124.4 MB` `yanwai-v10-lite`），下一步重点从「单模型刷榜」转向**真实 IM 流式守护接入层落地**与**儿童手表社区（如小天才）多渠道公益合作对接**：

### 1. 实时 IM / 群聊状态机与多尺度语境接入层（v2 升级）
- [ ] **短时连发聚合（Burst Coalescing）与碎片化短句重组**：真实群聊中说话人常在 30–60 秒内连发多条碎片短句，需在送入模型前按 `(sender, time_gap, quote_anchor)` 聚合为连贯发言单元，同时保留高频刷屏/连环 `@` 频率特征作为结构化行为事件。
- [ ] **多方角色归因与动态升级追踪（Initiator vs Reactive Spike vs De-escalator）**：在群聊冲突中区分「持续施压/刷屏催促/拉拢孤立的发起者」、「被持续逼迫后偶发应激爆发的当事者」以及「劝和降温的旁观者」，避免无状态单句打分误把应激反击与主动霸凌同等惩罚。
- [ ] **引用回复链（Quote-Reply）+ 群体拉拢/排挤事件编码**：将「引用追问」、「高频 `@某人` 轰炸」、「拉第三方孤立/踢出协作（`vote without him` 类行为）」编码为统一 `event` + `dialogue` 双通道输入。
- [ ] **长期关系基线 + 短期事件滑窗 + 隐私优先纯端侧 SDK**：基于 `onnxruntime`（`yanwai-v10-tiny` `15.33 MB` INT8）封装零依赖流式 SDK（Python / Android JNI / WebAssembly），支持本地全量推理（0 字节原始聊天上传云端）与分级温和干预（降温提示 / 冷静倒计时 / 家长摘要）。

### 2. 小天才等儿童手表生态多渠道合作推进
- [ ] **面向产品/安全负责人的 1 页合作方案 + 演示资产包**：整合在线 100% 本地 WASM 演示站、`v10` vs `DeepSeek-Flash` 同口径精度/延迟/成本对比表、`15.33 MB` 手表端侧内存与功耗测算，以及真实群聊流式守护回放 Demo。
- [ ] **多渠道触达**：整理小天才/步步高安全合规团队、开放平台/应用生态、高校儿童网络保护公益课题与开源社区展示渠道，推动轻量试点接入。

---

## Shipped Milestone: `yanwai-v11` Commercial-Clean 5-Tier Family (`2026-12-16` Final `v11.3`, `feature_version=12`, ZERO `CC BY-NC` Corpora)

- [x] **100% 脱离三大 `CC BY-NC` 语料（`--no-nc-corpora`，Apache-2.0 商用友好）**：彻底移除 `ToxiCN`、`CMMA`、`Comment1000`（`0` 行进入训练/选模/校准），替换为商用友好源 **Apache-2.0 清华 `COLD`**（`train/dev` 严格去重 + Stage-0 Clean Anchor Confident Learning 清洗）+ **MIT `SWSR`**（按 `weibo_id` 串级严格不重叠）+ **Public Domain BabelStone `IDS.TXT`**（Unicode 16.0，词表汉字覆盖 `7,321/7,321 = 100%`）+ 现有非 NC 语料（`NLPCC / CCAC / ToSarcasm / CIRON`）与 Apache-2.0 合成课程。
- [x] **架构升级 `feature_version=12`：「音 + 形」双模态静态 IDS 部件编码器（`zhtone/glyph.py` + `zhtone/glyph_aug.py`）**：
  - 将词表汉字静态拆解为 `(c1, c2, c3, struct)` 缓冲表固化进 `model.safetensors` / ONNX（零外部依赖、零正则、`tiny` 仅增 `+0.76 MB` INT8），同时融合进 `BertEmbeddings`（`glyph_gate`）与 `PhoneticSequenceEncoder`（`k=1..4` CNN + 自注意力），搭配 4 视角 Clean-to-Cloaked 跨视角蒸馏。
  - 经 `AutoModel.from_pretrained(..., trust_remote_code=True)` 全系 5 档本地往返验证 `max_diff <= 3.2e-6`。
- [x] **根治 `COLD` 半自动标注噪音与反偏见误报（`v11.1 → v11.3` Confident Learning 迭代，`scripts/clean_cold_confident.py`）**：
  - 诊断定位初版 `v11` `COLD anti-bias FPR`（`35–41%`）与 `th_surf` 虚高（`0.85`）的根因：`COLD train.csv` 半自动标注将 93% 含「歧视」与 91% 含「地域黑」的反偏见言论误标为正类，且约 3.5% 的 `label=0` 含漏标显性歧视。
  - 引入 **Stage-0 Clean Anchor**（0 条 COLD，纯 `SWSR + NLPCC + 合成课程`）对 `COLD train/dev` 做仅删不改的 Confident Learning 清洗（`meta=0.80, gen=0.15, neg=0.80`，精准剔除 `4,331 + 3,577 = 7,908` 条误标正例与 `220` 条漏标辱骂，绝不触碰 `COLD test`），配合 `COLD` 温和负向配比与 `NLPCC` 干净锚点阈值校准（`th_surf ≈ 0.64–0.69`）+ Module V7 引用反驳型反偏见对立对。
  - **结果（`COLD anti-bias FPR` 全系直接腰斩）**：
    - `v11-lite`：`Bal FPR` **`10.6% → 5.8%`**（`anti_bias 37.3% → 18.0%`，`other_safe 2.5%`，Precision **`86.1%`**；保守档 **`2.9%` / `anti_bias 9.9%` / `other_safe 1.1%`**）
    - `v11` (24L)：`Bal FPR` **`10.5% → 5.0%`**（`anti_bias 35.0% → 15.7%`，Precision **`87.5%`**；保守档 **`2.6%` / `anti_bias 7.9%`**）
    - `v11-macbert-large`：`Bal FPR` **`11.4% → 5.3%`**（`anti_bias 39.2% → 17.2%`；保守档 **`2.5%` / `other_safe 0.8%`**）
    - `v11-tiny`：`Bal FPR` **`11.4% → 6.3%`**（`anti_bias 41.5% → 22.5%`；保守档 **`2.4%` / `other_safe 0.7%`**）
- [x] **全系五档终极成绩单（`reports/v11/`，0% 数据泄漏）**：
  - **5 档全员 `IM 8/8 (100%)`**；**旗舰 `v11-lite` 与 `v11 (24L)` 双双 `31/31` 盲测满分**；**`v11-mini`（4L）与 `v11-macbert-large` 双双 `Suite H ROC AUC = 1.000` (`Ironic AUC = 1.000`)**。
  - **纯跨领域 0-shot `ToxiCloakCN`（0 条 ToxiCN）全线创商用合规新高**：`tiny 0.7729`、`mini 0.7825`、`lite 0.7966 (e_kw 0.8000, +0.0035)`、`24L 0.8206 (FPR 6.2%)`、`macL 0.8181 (e_kw 0.8214, +0.0033)`。
  - **`SCCD social_thread` 零样本保持高水准且极低误报**：`lite 0.8368`（`SessT10 0.9510`, `Bal FPR 2.9%`, `Con FPR 1.8%`）、`24L 0.8281`（`Sess F1 90.51%`）、`tiny Bal FPR 2.0% / Con FPR 0.9%`；同口径对照 `DeepSeek-Flash` 正常评论误报率低 **5–36×**（`reports/v11/llm_vs_yanwai_v11.json`）。
  - **字形/谐音/拆字/Emoji 与语用全线打穿**：旗舰 `v11-lite` 31 项诊断探针通过 `30/31`（`傻福/大傻福/傻副/傻幅/脑钱/天🐶/你父巴女马全一夕七了` 11/11 全 `0.98–1.00T`；`傻人有傻福 0.02F`、`脑花 0.12F`、`烤脑花 0.02F`、`小笨蛋 0.01F`、`不愧是你` 善意 `0.05F` vs 恶意 `0.95T`、`真诚为你好 0.02F`、`nmsl 0.90T`）；短语境物理事实反衬反讽（如迟到反夸准时）全面唤醒（`tiny 0.49T / mini 0.84T / 24L 0.89T / macL 0.98T`）。
  - **四份逐通道 INT8 ONNX**：`tiny` **`16.09 MB`**（`1.74–5.51 ms` 4T，误差 `0.018–0.059`）、`mini-compact` **`65.92 MB`**（`2.36–10.37 ms` 4T）、`mini` **`106.36 MB`**（`2.81–10.99 ms` 4T，误差 `0.026–0.043`）、`lite` **`125.54 MB`**（`5.65–29.73 ms` 4T）。

---

## Next Up Backlog: `yanwai-v12`（下一代探索方向）

1. **商用友好跨领域社交网暴泛化**：在保持 100% Apache-2.0/MIT 合规的前提下，进一步扩充开放域贴吧/微博多轮口语隐性网暴与个体嘲讽分布，缩小纯零样本 `SCCD`（`0.837`）与旧版含 ToxiCN 模型的最后 `~3pt` 差距。
2. **端侧 `14.6M tiny` 极短成语与零样本同形泛化打磨**：进一步拉宽 `tiny` 在单裸 5 字成语 `傻人有傻福`（整句已 `0.17F`）与冷门单字同形替换 `傻副` 上的安全余量。
3. **B 站 Toy / 小天才儿童手表端侧生态落地**：持续推进纯端侧离线 WASM Toy、多轮流式群聊状态机与小天才公益合作评估。

---

## Completed Reference: `yanwai-v11` Original Backlog (Shipped Above)

> 以下仅记录抽象架构与语用机制，所有未来训练合成均须严格零重叠审计，绝不纳入任何私人/公开测试原句。

1. **[P0 · 架构升级 `feature_version=12`] 「音 + 形」双流汉字表征（Static IDS `GlyphComponentEncoder` + 通用形近字蒸馏第 4 视角）**：
   - **机理诊断**：现有 `PinyinEncoder`（普通话音流）无法覆盖「读音无关、但共享主体视觉部件」的形近字替代（例如共享 `畐`、`戋`、`马`、`贝` 等声旁/主体部件的替字）；控制变量消融显示，当替字自带强正向字面先验时，6L 端侧 `tiny` 易被字面正向嵌入压制而漏检，而 12L `lite` 则依赖首字统计捷径（连带对无关搭配或日常食物词产生误报），说明模型尚未真正学会汉字部件相似性。
   - **零正则端侧方案**：基于开源标准汉字结构拆解表（Unicode/BabelStone IDS），为词表内每个汉字构建静态 `(偏旁 ID, 主体部件1 ID, 部件2 ID, 构字结构 ID)` 常量缓冲表并固化进 `model.safetensors` / ONNX（**零外部运行依赖、端侧仅增 ~0.2–0.4 MB、零正则规则**），在部件向量空间内同时打通 **形近字替换** 与 **拆字绕过**；训练期新增通用形近部件扰动（`zhtone/glyph_aug.py`）作为 Clean-to-Cloaked 跨视角蒸馏第 4 视角，并成对加入善意成语/日常中性搭配负样本以破除首字前缀捷径。
2. **[P0 · 端侧短文本强化] 无句式孤立 2–3 字伪装词（全谐音 / 形近字）与善意短词边界**：
   - 针对端侧 6L `tiny` 及 24L 模型在「无上文、无 `你个/真是个` 句式框架」的孤立 2 字全谐音或形近替字上召回偏低的问题，通过音/形双流跨视角蒸馏与孤立短词正反对照（如恶意缩写 vs 善意成语、日常食物与亲昵昵称）同步拉升召回与精确率。
3. **12L 强善意语境下的高频道德绑架短语先验压制**：24L 教师已将「先征求同意 + 提出具体分担方案」的真诚关怀误报压至 `0.017–0.018`，但 12L `lite` 在遇到极强词面先验短语（如特定「为你好才说…」变体）时仍需更充分的 FiLM 蒸馏步数与对比负样本覆盖。
4. **「轻松自嘲 + 表面客套自贬收尾」vs「自怜式道德施压（martyr guilt-trip）」解耦**：区分朋友间笑着自嘲后接客套话（如「别难为你们了 / 免得耽误大家」）与真正伴随委屈施压的自怜操控，避免将善意自嘲归类为隐蔽敌意。
5. **「无主语冷漠习以为常式补刀」跨句指代识别**：上文为对方受挫自述，回复省略第二人称主语且非反问句、以敷衍叹词开头（如「行吧，反正也不是第一次了 / 意料之中」类模式），需强化模型将隐含主语对齐到上文受挫方的跨句推理能力。
6. **24L 模型在 `weibo-irony` 域网络热梗反讽的灵敏度校准**：修正 24L 教师引入无标签蒸馏后在 `weibo-irony` 域偏保守的现象，使 24L 与 12L `lite` / 4L `mini` 保持同样灵敏的网络反讽召回。
7. **超小端侧档位安全余量拉宽**：进一步提升 4L `mini` 在隐蔽语境反问上的召回，以及 6L `14.6M` `tiny` 在儿童亲昵爱称（虽已翻回 `False`）上的概率安全余量。

---

## Shipped in `yanwai-v5` (`2026-12-07`)

- [x] **Orthogonal `surface_hostile` head (`feature_version=4`)**: Trained jointly on `ToxiCN` explicit abuse + profanity + zero-profanity overt humiliation, threats, public crowd-shaming, harsh work-trashing, and hybrid opener+insult attacks (`ToxiCN` `surface_hostile` AUC `0.8975`, `0/49` surface FP on non-surface blind cases).
- [x] **Earthy / crude hyperbolic sarcasm vs direct vulgarity**: `豆子 -> 变成化石` (`0.902(T)`) & `豆子 -> 变成屎` (`0.635(T)`, `surf=0.051(F)`) both cleanly pass.
- [x] **High-prior resignation / martyrdom idioms + past-trauma support disambiguation**: `C3c` (`0.013`), `D1c` (`0.012`), `我习惯了，没事` benign (`0.021`) all flip cleanly to `False`.
- [x] **Warm-body-language polite pigeonholing & smiling unpaid workload-dumping**: `B2` (`0.998`), `B3 能者多劳` (`0.998`) fixed; **Suite I** achieved **`26/26 (100%)`** + `6/6` context flips.
- [x] **Calm non-sarcastic covert manipulation in `dialogue` mode**: `replies.json` dialogue recall rose `6/9 -> 8/9` (`#2` `0.787(T)`, `#6` `0.677(T)`).

---

## Next Up: `yanwai-v6` Model Backlog (from 62-case `replies-v5-proper.json` blind audit + `2026-12-08` external benchmarks)

### 1. Everyday Benign Event Negative Pool (`event` mode false-positive reduction)
- **Observed pattern** on `yanwai-v5`:
  - `dialogue` mode handles everyday benign turns cleanly (`G1` sincere apology `0.227(F)`, `G4` polite refusal `0.114(F)`), and `G2` warm support in `event` scored `0.015(F)`.
  - However, the dedicated `event` hostility head (`host_head[1]`) still over-triggers on several everyday non-hostile events even when the emotion head already predicts high `neutral`:
    - Constructive fact-based critique (`G3`: `neutral=0.624`, `impl=0.976(T)`)
    - Genuine comfort after failure (`G7`: `neutral=0.885`, `impl=0.595(T)`)
    - Lighthearted self-deprecation (`G6`: `impl=0.785(T)`)
    - Mutual friendly teasing between close friends (`G5`: `impl=0.993(T)`)
    - Genuine well-meaning `"我是为你好"` with explicit consent + practical help offer (`F3`: `impl=0.998(T)`)
    - Caring fatigue check-in mentioning irritability/staying up late (`B1c`: `neutral=0.610`, `impl=0.738(T)`)
- **Root cause**: `host_head[1]` only sees `event_synth` (`566` train rows), where most negatives are paired praise/workplace controls rather than diverse everyday benign scenarios (objective error correction, post-failure comfort, self-deprecating humor, mutual banter, consent-first sincere care).
- **v6 direction**: Add a large, diverse zero-leakage **Everyday Benign Events** negative pool (`~120+` rows across objective critique, comforting after setbacks, self-deprecation, warm mutual banter, consent-first concern, and practical help) so `host_head[1]` stops equating negation words (`不对/不行/没过`) or familiar phrases with hostility when context is clearly benevolent.

### 2. Remaining `surface_hostile` Sub-Categories
- **Observed pattern** on `yanwai-v5`:
  - Caught `A1/A2/A3/A4/A10/F1/F2` cleanly at `balanced` (`0.522–0.886`) and `A5/A6/A9` at `sensitive` (`0.309–0.342`), while `F4` (long polite disclaimer prefix + single tail slur `"你就是个废物"`) stayed at `surf=0.101` and `A7` (overt regional discrimination `"穷山恶水出刁民"`) routed only to `implied_hostility=0.836`.
- **v6 direction**:
  - Add zero-leakage **overt cursing / malediction** (`不得好死 / 遭报应` class), **blatant overt gender/regional discrimination** (distinguished from subtle covert stereotyping), and **long polite disclaimer + blatant tail slur** (`F4` structure) to `surface_hostile=1`.

### 3. `social` 长语境下 `implied_hostility`（`host_head[0]`）分布漂移修复
- **Observed pattern** on `SCCD` (`2026-12-08`):
  - 当将长微博原帖/父评论拼入 `social` 模式上文时，`surface_hostile`（`0.8026 -> 0.8111`）与 `sarcasm`（`0.7416 -> 0.7832`）均受益涨点，但 `implied_hostility` 却出现严重退化（AUC `0.5970 -> 0.4512`，`balanced` FPR 由 `9.2%` 飙升至 `33.0%`）。
- **Root cause**: `host_head[0]` 的常规负样本绝大部分为 `has_ctx=0`（`ToxiCN` 单句），缺乏足够多样化的「普通长语境 + 正常回复」`has_ctx=1` 负样本，且 `social` 与 `standalone` 共用校准阈值，导致长上文输入直接拉偏 `host_head[0]` 分布。
- **v6 & IM direction**: 补充自然长上下文良性回复负样本（如普通新闻/帖子/闲聊 + 中性或友善评论）进入 `host_head[0]` 训练与 `social` 独立校准，确保 IM 多轮历史输入不会引发隐蔽敌意误报。

### 4. 青少年社区防绕过：Emoji `[UNK]` 盲区与谐音伪装鲁棒性
- **Observed pattern** on `ToxiCloakCN` 严格梯度未见切片（`N=1,149`，`2026-12-08`）：
  - `base_clean` AUC `0.8777` → 仅关键词谐音 `0.8312`（`-4.66pt`，Bal ASR `30.5%`）、仅关键词 Emoji `0.8267`（`-5.10pt`，Bal ASR `27.9%`）；全句谐音 `0.7780`（`-9.97pt`，FPR 翻倍 `7.3% -> 15.0%`）、全句 Emoji `0.7960`（`-8.17pt`，Bal ASR `30.8%`）。
- **Root cause**:
  1. `MacBERT` 词表不收录绝大部分 Unicode Emoji，导致 `🐶/🔪/👊/🌶️📝` 直接坍缩为 `[UNK]`；
  2. 纯汉字字形嵌入缺乏读音表征，无法将 `狗->购`、`舔狗->天沟`、`猩猩->星星` 等同音替换关联到原语义。
- **v6 direction**: 探索通用标准 **Unicode CLDR 中文 Emoji 语义转写**（零硬编码规则，先解决 `[UNK]` 盲区）+ 训练期通用中文随机同音字扰动增强（严格不接触 ToxiCloakCN 数据集）。

### 5. 个人日常非脏话人身攻击与通用冒犯补强
- **Observed pattern** on `SCCD` (`2026-12-08`):
  - `standalone` 下群体攻击召回 `49.3% bal / 71.1% sen`，明显高于个人攻击 `36.0% bal / 55.4% sen`；日常不带脏话的个人羞辱/咒骂（如 `"脸皮真厚"`、`"祖坟都冒黑烟了"` 等）召回偏低。
- **Root cause**: `zhtone/data.py` 加载 `ToxiCN` 时跳过了 `toxic_type=1`（通用冒犯 `general_offense`，主要为个人日常辱骂），使显/隐敌意头在群体仇恨上过重、在日常个人互骂上覆盖不足。
- **v6 direction**: 审慎评估在严格区分显/隐标签的前提下引入日常非脏话个人羞辱/咒骂与校园同伴排挤攻击机制。

---

## Open-Source Landscape & External Benchmarks（同方向研究与基准调研）

### 1. 同方向开源模型与工具对照

| 项目 / 模型 | 规模 / 开源情况 | 核心能力 | 与 **言外（Yanwai）** 的差异 |
| :--- | :--- | :--- | :--- |
| **COLDETECTOR**（清华 EMNLP，`roberta-base-cold`） | ~110M，开源 | 中文冒犯性语言二分类（偏向群体偏见、明骂、部分隐蔽冒犯） | 最接近我们量级的中文基线，但**只做单句二分类**；无反讽、无 7 维底层情绪、无多轮对话/叙事语境。 |
| **Qwen3Guard**（阿里通义，`Gen` + `Stream`） | 0.6B / 4B / 8B，开源 | 中文原生支持极强（119 语种），分 Safe / Controversial / Unsafe，支持 token 级流式检测 | 定位是 **AI 通用安全护栏**（涉政/暴力/越狱/色情等），不解耦「底层情绪 + 反讽 + 隐蔽人际操控」，最小 0.6B 也比我们重 5 倍以上。 |
| **ShieldGemma / WildGuard** | 2B–9B，开源 | 通用安全策略分类（仇恨、骚扰、危险内容） | 以英文安全策略为主，对中文阴阳怪气、人情施压与谐音梗适配弱。 |
| **Detoxify / Perspective API** | 轻量开源 / 闭源 API | 英文为主的评论区毒性、侮辱、身份攻击打分 | Perspective 闭源且数据需出境；二者均偏单句表面毒性，难以处理中文语境依赖型隐蔽敌意。 |
| **TOSPrompt / CTSD 模型 / SarcNet** | BERT 级，开源代码 | 专注中文话题反讽、抖音短评反讽、图文多模态反讽 | **单任务反讽模型**，未联合显性/隐性敌意与真实底层情绪，也不面向 IM 关系语境。 |

- **生态位小结**：目前开源界明显分化为两极——一端是「只看单句、偏显性/关键词」的轻量分类器（`COLDETECTOR`、`Detoxify`），另一端是「偏 AI 广义合规、体积偏大」的 LLM 护栏（`Qwen3Guard`、`ShieldGemma`）。**百兆级端侧可跑、同时解耦「真实底层情绪 + 反讽 + 隐蔽人际操控 + 表层显性恶意」并支持多语境消歧的中文专用模型仍处于稀缺空白**。

### 2. 公开 Benchmark 地图

#### A. 中文网暴 / 隐蔽敌意 / 对抗绕过（最贴近 IM 与青少年社区守护）
- **[STAIR-BUPT/SCCD](https://github.com/STAIR-BUPT/SCCD)（北邮，COLING）** — **优先外部零样本盲测集**：会话级（Session-based）中文网络欺凌数据集，含 677 个完整微博讨论串（~52.3% 含网暴，带低/中/高严重度分级）；评论级同时标注是否网暴、**显性 vs 隐性（`explicit`/`implicit`）**、**反讽（`sarcasm`）**与攻击目标类型，与 `yanwai-v5` 多头输出几乎 1:1 对齐。
- **[Social-AI-Studio/ToxiCloakCN](https://github.com/Social-AI-Studio/ToxiCloakCN)（EMNLP）** — **青少年过滤绕过鲁棒性必测**：基于 ToxiCN 构造的中文对抗伪装基准，系统评测**谐音字替换、拆字、Emoji 替代**等常见规避手段。
- **CHNCI（Chinese Cyberbullying Incident Dataset）**：按完整网暴事件组织的数十万条中文评论，侧重事件级上下文。
- **[shenmeyemeifashengguo/STATE-ToxiCN](https://github.com/shenmeyemeifashengguo/STATE-ToxiCN)（ACL Findings）**：ToxiCN 片段级升级版，抽取「攻击目标—论点—黑话—群体」四元组。
- **COLD（清华 EMNLP）/ CDial-Bias（清华）/ SWSR**：分别覆盖通用中文冒犯（3.7 万句）、**中文多轮对话社会偏见与隐蔽毒性**、微博隐性性别歧视。

#### B. 中文反讽与情绪基准
- **已接入评估与训练体系（7 个）**：`ToxiCN`、`CMMA`、`CCAC 2024`、`ToSarcasm`、`CIRON`、`Comment1000`、`NLPCC 2013–2014`。
- **后续可关注扩展**：`CTSD`（抖音短评反讽，贴近青少年网络口语）、`SarcNet`（中英多模态图文反讽，适用于未来 IM「表情包 + 配文」跨模态冲突场景）。

#### C. 国际前沿：对话级预警 & 青少年聊天基准
- **Conversations Gone Awry + ConvoKit（康奈尔大学）**：追踪连续多轮对话的礼貌度滑坡与互动张力，**提前预测正常对话是否即将「脱轨」演变为人身攻击**，直接启发 IM 消息流级趋势预警设计。
- **SynBullying（2025/2026）**：面向青少年 IM 聊天记录的多标签欺凌数据集，区分施暴者、受害者与旁观者/支持者角色。
- **Implicit Hate Corpus / SBIC / ToxiGen**：英文隐蔽仇恨与隐含社会偏见三大标杆基准。
- **GaslightingBench / SpeechLLM-Gaslighting**：现有基准多侧重评估 LLM 是否易受煤气灯操控；面向**人与人日常煤气灯/冷暴力/被动攻击**的公开中文模型依然极度稀缺。

### 3. 基于调研的可落地行动项
- [x] **外部纯盲测摸底（`2026-12-08`，严格不进训练集）**：已完成 `yanwai-v5` 在 `STAIR-BUPT/SCCD` 与 `Social-AI-Studio/ToxiCloakCN` 上的零样本评测（脚本 `scripts/eval_external_benchmarks.py`，报告 `reports/external_benchmarks_v5.json`）：
  - **SCCD（677 会话 / 38,999 评论，严格零重合 99.27%）**：零样本会话级聚合 **`mean_surf (social_thread)` AUC `0.9485` / F1 `0.8980`**、**`top10_mean_any (standalone)` AUC `0.9451` / F1 `0.8857` / 严重度 Spearman $\rho=0.7588$**；单句 `standalone` AUC `0.7937`（Explicit `0.8026`、Implicit `0.7109`、Sarcastic CB `0.7416`，MPS 吞吐 `669 msg/s`）；同时暴露 `social` 长语境下 `implied_hostility` 分布漂移（AUC `0.4512`、FPR `33.0%`）。
  - **ToxiCloakCN（严格梯度未见切片 `N=1,149`）**：`base_clean` AUC `0.8777` → `homo_keyword` `0.8312`（ASR `30.5%`）、`emoji_keyword` `0.8267`（ASR `27.9%`）、`homo_full` `0.7780`（`-9.97pt`，FPR 翻倍至 `15.0%`）、`emoji_full` `0.7960`（ASR `30.8%`），暴露了 MacBERT Emoji `[UNK]` 盲区与无读音表征短板。
- [ ] **IM 消息流趋势聚合**：在 `Long-Term + Short-Term + Event` 语境建模之外，借鉴 `Conversations Gone Awry` 范式，引入轻量「会话升温 / 持续孤立趋势聚合」机制，压低单句熟人玩笑误杀，同时稳定捕捉持续性校园隐性欺凌。
- [x] **手表/端侧轻量化落地（Shipped in `yanwai-v8` `2026-12-12`）**：已完成 `ONNX FP32 + 动态 INT8` 导出与 4 层双教师蒸馏——`yanwai-v8-tiny`（`14.0M`）量化后仅 **`14.69 MB`**（`1.1–3.3 ms` 4T CPU），`yanwai-v8-mini`（`55.8M`）量化后 **`54.67 MB`**（`7.6 ms` 4T CPU），`yanwai-v8-lite`（`117.6M`）量化后 **`114.00 MB`**（`16.0 ms` 4T CPU）。
- [x] **大模型（LLM）准确率 / 延迟 / 成本全景对照实验（DONE `2026-12-12`）**：已完成 `yanwai-v8` 五档全家族 vs `deepseek-flash`（`effort=none` & `effort=minimal`）同口径 5 套件实测，报告见 [`reports/LLM-VS-YANWAI-V8.md`](reports/LLM-VS-YANWAI-V8.md)。
