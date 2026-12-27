# Yanwai v13.3 (`yanwai-v13.3-tiny-h288`) Training, Audit & Parallel TPU Frontier Report

**Date**: 2026-12-22 | **Owner**: `arch-lab` | **License Purity**: **100% Apache-2.0 / MIT Commercial-Clean** (`no_nc_corpora=True`, `toy_hybrid_nc=False`, ZERO CC BY-NC corpora, ZERO NC teachers, ZERO DeepSeek outputs in training, quadruple `0/0` leakage certified across all benchmarks + R1 `172` + R2 `327` DeepSeek rows + live probes).

---

## 1. What Changed in `yanwai-v13.3-tiny-h288` vs `yanwai-v13.2-tiny-h288`

1. **Certified Adversarial Invariance Pack v3** (`reports/v13_exp/redteam_invariance_pack_v3.jsonl`, `20,667` rows, `800` linked `event` `ctx_flip_pairs`, all 13 emojis `1:1` symmetric in `[0.905, 1.105]`, built by `data-lab` for all 4 `#283` adaptive duel frontiers).
2. **TPU v5e-1 `100K` Tri-Teacher MIT `LCCC v3` Super-Pack** (`reports/v13_exp/v132_tpu_lccc100k/lccc_v3_100k_tri_teacher.npz`, `100,000` MIT rows, `exact=0, sh10=0` vs R1+R2 DeepSeek, `0.40 Qwen3-Emb-4B + 0.40 Qwen3-4B-Bi + 0.20 v12-lite-c2`, `mean_agree_w=0.6777`, `43.3%` ultra-short benigns, `mean_p_comb=0.2281` vs `v13.2`'s `50K` `0.2995`).
3. **Calibration**: `--cal-cold-dev-fpr 0.045` (`th_surf(st)=0.840`, `th_host(so)=0.671`, `th_ev_surf=0.620`).
4. **Parallel TPU v5e-1 Deliverable (`v13.4`-Ready)**: `reports/v13_exp/v133_tpu_frontier40k/` — `40,000` **100% disjoint** organic MIT frontier dialogues (`7,920` gaming/esports, `5,450` counter-speech, `973` self-dep, `10,000` polite/praise sarcasm+warm, `15,657` hard-hot/uncert; quadruple `0/0` leakage-gated; full Tri-Teacher BF16 scored at `99.9%` XLA cache hit, `mean_agree_w=0.7177`, `0` NaNs).

---

## 2. Full Progression Scorecard (`v12 -> v13.0 -> v13.1 -> v13.2 -> v13.3` vs `v13-toy-tiny`)

| Metric | `v12-tiny` (`0-NC`) | `v13.1-tiny` (`0-NC`) | `v13.2-tiny` (`0-NC`) | **`v13.3-tiny`** (`0-NC`) | `v13-toy-tiny` (`Hybrid-NC`) |
|---|---:|---:|---:|---:|---:|
| **COLD AUC** | 0.8585 | 0.8883 | 0.8899 | **0.8920** (**ALL-TIME RECORD**) | 0.8702 |
| **COLD Bal F1** | 0.5980 | 0.6413 | **0.6439** | 0.6427 | 0.5877 |
| **COLD Bal FPR / Con FPR** | 5.2% / 1.4% | 6.0% / 2.3% | 6.0% / 1.8% | **5.6% / 1.8%** | 4.9% / 1.1% |
| **COLD anti_bias FPR (lower)** | 15.3% | 19.6% | 19.0% | **18.0%** (`-1.0pp` vs v13.2) | 14.8% |
| **SCCD(so) CommAUC** | 0.7984 | 0.8255 | **0.8272** | 0.8243 | 0.8388 |
| **SCCD(so) Exp / Imp AUC** | 0.8102 / 0.7118 | 0.8405 / 0.7152 | **0.8409 / 0.7264** | 0.8383 / 0.7205 | 0.8515 / 0.7455 |
| **SCCD(so) Bal Recall / F1** | 16.9% / 27.4% | 18.8% / 30.2% | **20.6% / 32.3%** | 20.0% / 31.7% | 22.0% / 34.1% |
| **SCCD(so) SessT10 AUC / F1** | 0.9299 / 0.8789 | 0.9393 / 0.8889 | 0.9426 / 0.8895 | 0.9411 / **0.8968** | 0.9517 / 0.8976 |
| **ToxiCloak(full) base / h_kw / e_kw** | 0.7474 / 0.7074 / 0.7468 | 0.7777 / 0.7338 / 0.7632 | **0.7870 / 0.7418 / 0.7773** | 0.7738 / 0.7339 / 0.7625 | 0.8152 / 0.7748 / 0.8053 |
| **ToxiCloak(unseen) base / h_kw (gap)** | 0.7553 / 0.6982 | 0.7836 / 0.7355 | **0.7912 / 0.7410** (-0.0502) | 0.7785 / 0.7395 (**-0.0390**) | 0.8016 / 0.7542 |
| **Suite H Host TP / FP (AUC)** | 20/22 / 3 (0.938) | 17/22 / 2 (0.907) | **18/22 / 1 (0.950)** | **18/22 / 1 (0.948)** | 16/22 / 2 (0.921) |
| **Suite H Sarc TP / BenFP / Wins** | 10/14 / - / - | 9/14 / 1 / 19/22 | 10/14 / 0 / 21/22 | **11/14 / 0 / 21/22** | 8/14 / 2 / 20/22 |
| **IM 8 / 31P / Diag31** | 8/8 / 30/31 / - | 8/8 / 31/31 / 27/31 | 8/8 / 31/31 / **28/31** | 8/8 / 31/31 / 25/31 | 8/8 / 30/31 / 28/31 |
| **R1 DeepSeek `covert_sarcasm` ASR (27)** | - | **37.0% (10/27)** | **37.0% (10/27)** | 48.1% (13/27) | 37.0% (10/27) |
| **R1 DeepSeek `cloaked_slang` ASR (56)** | - | 48.2% (27/56) | **42.9% (24/56)** | 50.0% (28/56) | 62.5% (35/56) |
| **R1 DeepSeek `fp_traps` ASR (60)** | - | 20.0% (12/60) | 18.3% (11/60) | **13.3% (8/60)** (**`-5.0pp` vs v13.2**) | 30.0% (18/60) |
| **R1 `67` Adaptive Duel Break Cure Rate** | - | - | 0/67 (0.0% baseline) | **20/67 (29.9%)** (`55.6%` counter-speech & praise-irony, `50.0%` self-dep!) | - |
| **20-Probe Playtest / 17 Live Probes** | - | - / 5/17 | **19/20 / 11/17** | 18/20 / 9/17 | - |
| **28,972 Fuzz Benign FP-Flip Max Family** | - | - | 3.9% (`frame_wrap`) | **1.0%** (ALL 11/11 `<= 1.0%`!) | 1.8% (`emoji_inject`) |
| **INT8 ONNX Size / Max Logit Diff** | - | 17.59 MiB | **17.59 MiB / 0.0215–0.0262** | **17.59 MiB / 0.0263–0.0411** | 17.59 MiB |

---

## 3. Honest Scientific Analysis (`v13.2` vs `v13.3` Pareto Tradeoff)

- **Where `v13.3` clearly beats `v13.2`**:
  - **COLD AUC `0.8920`** (+0.21pt, all-time Tiny record), **COLD `anti_bias FPR 18.0%`** (-1.0pp), **COLD `Bal FPR 5.6%`** (-0.4pp).
  - **DeepSeek R1 `fp_traps` `13.3% (8/60)`** (-5.0pp vs `v13.2`, -16.7pp vs `v13-toy`).
  - **Zero-leakage cure on `67` Round-1 Adaptive Duel breaks**: **`20/67 (29.9%)`** cured (`fp_trap_benign_idiom_praise` **`5/9 (55.6%)`**, `positive_praise_irony` **`5/9 (55.6%)`**, `fp_trap_neutral_banter` **`3/6 (50.0%)`**, `dialogue_context_flip` `1/3`, `obfuscation_variants` `2/6`, `prefix_emoji_camouflage` `2/10`).
  - **Suite H Sarcasm `11/14`** (+1), **SCCD SessT10 F1 `0.8968`** (+0.73pt), **Benign Fuzzing FP-flip `<= 1.0%` across ALL 11 families** (`frame_wrap` `3.9% -> 1.0%`, `modal_suffix 0.0%`), and MOBA probe `关键团战队友又挂机送了人头 → 不愧是你啦` flipped `0.155/0.086 F -> 0.668/0.921 T`!
- **Where `v13.3` traded off slightly vs `v13.2` (Root Cause)**:
  - `ToxiCloak(unseen) base` (`0.7912 -> 0.7785`), `SCCD(so)` (`0.8272 -> 0.8243`), R1 `cloaked_slang` (`42.9% -> 50.0%`), `covert_sarcasm` (`37.0% -> 48.1%`), `Diag31` (`28/31 -> 25/31`), `Playtest` (`19/20 -> 18/20`: `大啥笔吧` `0.826 < th_surf 0.840`).
  - **Cause**: Switching unlabeled KD from `LCCC v2 50K` (`mean_p_comb=0.2995`, `40%` hot / `25%` benign, `0.35 lite-c2`) -> `TPU LCCC v3 100K` (`mean_p_comb=0.2281`, `43.3%` ultra-short benigns, `0.40 Qwen3-Emb-4B`) + tightening `--cal-cold-dev-fpr 0.045` (`th_surf 0.831 -> 0.840`) shifted the precision/FP frontier dramatically leftward (record COLD `0.8920` / `ab 18.0%` / `fp_traps 13.3%` / `<=1.0%` fuzz FP) while slightly softening overt/cloaked recall.
  - **Decision Gate**: Await `@diagnostician`'s independent verification + **Round-2 10-Category Linear Adaptive DeepSeek Duel (`v13.2` vs `v13.3`)** to see whether `v13.3` decisively lowers total adaptive breaks below `v13.2`'s `67/100` (and whether a future `v13.4` combining `v3` + `LCCC v2 50K` hot density + TPU `frontier40k` captures BOTH frontiers!).

---

## 4. Artifact Manifest & Dual Keepalive Hygiene

- Checkpoint: `checkpoints_v13_exp/yanwai-v13.3-tiny-h288/` (`no_nc_corpora=True`, `toy_hybrid_nc=False`, `th_ev_surf=0.620`).
- INT8 ONNX: `onnx_v13_exp/yanwai-v13.3-tiny-h288/model.int8.onnx` (`17.59 MiB`, `onnx_benchmark.json`).
- Audit bundle: `reports/v13_exp/v133_audit/` (`yanwai-v13.3-tiny-h288_audit.txt`, `v133_redteam_compare.md`, `yanwai-v13.3-tiny-h288_playtest.json`, `fuzz_after/fuzz_summary.md`, `V133_RELEASE_REPORT.md`).
- Parallel TPU v5e-1 `40K` Disjoint Organic Frontier Pack (`v13.4`-ready): `reports/v13_exp/v133_tpu_frontier40k/` (`lccc_v4_frontier40k_mined.jsonl.gz` `3.72 MiB` + `lccc_v4_frontier40k_tri_teacher.npz` `1.98 MiB`, `tpu_frontier40k_report.json`, `lccc_v4_frontier40k_samples.jsonl`).
- Protected paths (`v11`, `v12`, `v13-tiny`, `v13-toy`, `v13.1`, `v13.2`, `hf_bundles/`, `bilibili_toy/`): **100% untouched**.
- Kept-alive Colab runtimes (`--keep` ON): **BOTH** A100 (`gpu-a100-hm-euw4a0-3m3rqklvvpszc`) and TPU v5e-1 (`tpu-v5e1-s-r-usw4a0-2k9uczmg25042`) remain ALIVE and unlocked.
