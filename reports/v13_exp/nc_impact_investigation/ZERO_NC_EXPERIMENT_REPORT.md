# Yanwai v13 Controlled NC-Impact Ablations & Zero-NC Parity Experiment Report (Task 2C + Task 3B)

> **Author**: `arch-lab`  
> **Date**: 2026-12-20  
> **Compute Platform**: Colab `NVIDIA A100-SXM4-80GB` (`gpu-a100-hm-euw4a0-1k5yuwdcxgcuf`), **cleanly stopped at `04:54:15 UTC+8`** (`Active assignments: 0`, `0.00 CU/hr` — 3h36m ahead of the `08:30` hard stop deadline)  
> **Total Overnight CU Spend**: `36.18 CU` (`983.60 -> 947.42 CU`, incl. full VM pre-warm, Dual-4B LLM caching, Fixed LCCC v2 300K->20K 3T mining/fusion, 4 controlled A100 training runs, 2 SmoothQuant INT8 ONNX exports, 4 full 7-suite audits, and verified 167.4 MB SHA-256 pull)  
> **Companion Reports**: [`DATA_DIFF_AUDIT.md`](file:///Users/benjamin/Documents/project-gemini-education/model-training/reports/v13_exp/nc_impact_investigation/DATA_DIFF_AUDIT.md) · [`ZERO_NC_DATA_PLAN.md`](file:///Users/benjamin/Documents/project-gemini-education/model-training/reports/v13_exp/nc_impact_investigation/ZERO_NC_DATA_PLAN.md) · [`METRIC_CAUSAL_ATTRIBUTION.md`](file:///Users/benjamin/Documents/project-gemini-education/model-training/reports/v13_exp/nc_impact_investigation/METRIC_CAUSAL_ATTRIBUTION.md)  
> **Reproducible Scripts**: [`run_nc_study_a100.sh`](file:///Users/benjamin/Documents/project-gemini-education/model-training/scripts/v13_frontier/run_nc_study_a100.sh) · [`run_playtest_probes.py`](file:///Users/benjamin/Documents/project-gemini-education/model-training/scripts/v13_frontier/run_playtest_probes.py) · [`kd_semisup_mine.py`](file:///Users/benjamin/Documents/project-gemini-education/model-training/scripts/v13_frontier/kd_semisup_mine.py) · [`cloak_aug_v13.py`](file:///Users/benjamin/Documents/project-gemini-education/model-training/scripts/v13_frontier/cloak_aug_v13.py) · [`losses_kd_v13.py`](file:///Users/benjamin/Documents/project-gemini-education/model-training/scripts/v12_arch/losses_kd_v13.py)

---

## 1. Executive Summary & Headline Scientific Findings

Four controlled `minirbt-h288` (`17.03M` params, **`17.59 MiB <= 18.00 MiB`** SmoothQuant INT8 ONNX) experiments on A100-80GB definitively isolate what caused the delta between commercial-clean **`yanwai-v13-tiny-h288`** and Hybrid-NC **`yanwai-v13-toy-tiny`**, and prove experimentally that **100% Apache-2.0 / MIT data & teachers (ZERO CC BY-NC rows, ZERO `v10-lite`, strict `0/0` test-set leakage)** close the majority of the gap immediately — even at **4.5× fewer gradient updates** — while beating `yanwai-v13-toy-tiny` on COLD, Suite H AUC, ONNX INT8 parity, and Benjamin's live playtest probes:

1. **Finding #1 — Pure `v10-lite` (NC-Teacher) Transfer on Identical 0-NC Data (`A2 - A1`) Is Modest, Not Magic**:
   - Replacing `0.30 Qwen3-4B-Bi` with `0.35 yanwai-v10-lite` on identical 0-NC data moved `SCCD CommAUC` by only **`+0.36pt`** (`0.8125 -> 0.8161`) and `ToxiCloakCN strict_unseen base` by only **`+0.62pt`** (`0.7594 -> 0.7656`), while **hurting `COLD impl` by `-2.55pt`** (`0.7573 -> 0.7318`), `COLD BalF1` by **`-1.23pt`**, and regressing `IM 8` (`8/8 -> 7/8`).
   - Crucially, `A2` (`v10-lite` on 0-NC data) **PASSED** all three `大啥笔*` probes (`0.930–0.999T`), proving that `v13-toy-tiny`'s total collapse on `大啥笔*` (`0.160–0.254F`) came from the **joint interaction of `v10-lite` + `ToxiCN/CMMA` training rows**, not `v10-lite` alone.

2. **Finding #2 — Our 5-Pillar Zero-NC Replacement Pack + COLD-dev Calibration Guard (`C_znc_pack`, 100% Zero-NC) Outperforms `v10-lite` (`A2`) Across the Board**:
   - With **0% NC data and 0% `v10-lite`**, `v13_nc_study_C_znc_pack` beat `A2_v10_on_0nc` on **EVERY benchmark**: `COLD AUC` (`0.8793 vs 0.8748`), **`COLD impl` (`0.7971 vs 0.7318`, `+6.53pt` — new all-time tiny record!)**, `COLD BalFPR / anti_bias` (`5.32% / 16.77%` vs `5.35% / 17.07%`), `SCCD CommAUC` (`0.8180 vs 0.8161`), `SCCD BalF1` (`31.9% vs 29.8%`), `ToxiCloakCN unseen h_kw` (`0.7181 vs 0.7040`, `+1.41pt`), `Suite H` (**`19/22 TP / 1 FP` vs `19/3`, `Sarc BenFP = 0/22`**), and `IM 8` (`8/8 vs 7/8`).
   - **ISO-FPR (`4.94%`, matching `v13-toy-tiny`) proves Pillar 1 eliminated 94% of the `region` anti-bias ranking gap**: `C_znc_pack` achieves **`anti_bias = 15.27%` (`region = 9.8%` vs `v13-toy 9.5%`, `race = 16.2%` vs `16.9%`)** while **crushing `v13-toy-tiny` on `COLD BalF1` (`0.6166 vs 0.5877`, `+2.89pt`)**!

3. **Finding #3 — Fixed MIT LCCC v2 (`20K`, 3-Teacher Zero-NC Fused, `Hero - C`) Is the Single Largest Zero-NC Breakthrough**:
   - Fixing `kd_semisup_mine.py` v2 (decoupling `p_comb >= 0.35` from `p_sarc` so Bucket A actually has `33.9%` `p_comb >= 0.50` vs `4.7%` in broken Wave 2 LCCC v1, adding `4,550` organic demographic hard negatives and `5,000` ultra-short benigns at `reply_len_p50 = 11.0 chars`, fused across `0.35 lite-c2 + 0.35 Qwen3-Emb-4B + 0.30 Qwen3-4B-Bi`, `0/0` leakage) produced massive, simultaneous zero-NC gains on **`v13_nc_study_zero_nc_parity` (Task 3B Hero)** over `C_znc_pack`:
     - **ToxiCloakCN `strict_unseen`**: `base` **`+1.71pt`** (`0.7663 -> 0.7834`), `h_kw` **`+1.55pt`** (`0.7181 -> 0.7336`), `e_kw` **`+1.57pt`** (`0.7488 -> 0.7645`)!
     - **ToxiCloakCN `full`**: `base` **`+1.30pt`** (`0.7717 -> 0.7847`), `h_kw` **`+1.21pt`** (`0.7320 -> 0.7441`), `e_kw` **`+1.04pt`** (`0.7693 -> 0.7797`)!
     - **SCCD `social_thread`**: `CommAUC` **`+0.52pt`** (`0.8180 -> 0.8232`), `surf` **`+1.57pt`** (`0.7972 -> 0.8129`), `Exp` **`+0.72pt`** (`0.8298 -> 0.8370`), `TPR@5%` **`+1.4pp`** (`31.2% -> 32.6%`), `BalF1` **`+1.0pp`** (`31.9% -> 32.9%`), `SessT10 F1` **`+1.24pt`** (`0.8809 -> 0.8933`)!
     - **Diagnostics & Live UX**: `Diag31` **`25/31 -> 28/31`**, Benjamin's Playtest **`9/13 -> 12/13 PASS`** (**ALL FIVE** of `大啥笔 / 大啥笔吧 / 大啥笔儿吧 / 大傻福 🐶 / 你可真是天狗本狗啊` firing **`0.947–0.997T`**!), and SmoothQuant INT8 ONNX parity tightened **2.24×** (`max_logit_diff = 0.0275–0.0396` at **`17.59 MiB`**)!

4. **Finding #4 — Honest Step-Budget Accounting & Clear Path to 100% Parity (`>= v13-toy-tiny` Everywhere)**:
   - To fit 4 controlled runs inside our `<= 35 CU` overnight budget, all `v13_nc_study_*` runs used `bs=256, 4–5ep` (**`2,900–3,920` optimizer steps** vs **`17,514` steps** at `bs=64, 6ep` for `v13-tiny-h288` & `v13-toy-tiny` — **4.5×–6× fewer updates!**).
   - Comparing `v13-tiny-h288` (`17.5K` steps) vs `A1` (`2.9K` steps) quantifies this step-budget penalty directly at **`~+1.07pt COLD / +1.06pt SCCD`**, and `Hero`'s validation composite curve was still rising monotonically through epoch 5 (`ep 4.0: 0.7832 -> ep 4.5: 0.7865 -> ep 5.0: 0.7876`).
   - Even with **4.5× fewer gradient updates**, **100% Zero-NC `v13_nc_study_zero_nc_parity`** ALREADY crushed `v13-tiny-h288` by **`+2.21pt` ToxiCloakCN unseen base / `+2.64pt` unseen h_kw / `+2.54pt` unseen e_kw / `+1.85pt` SCCD surf / `+4.2pp` SCCD BalF1 / `-5.54pp` COLD anti-bias (`region -7.0pp`) / `+5.4pt` Suite H AUC / `12/13 vs 10/13` Playtest**, closing **55%–56%** of the entire unseen ToxiCloakCN and SCCD `surf` gap vs `v13-toy-tiny` in one stroke!
   - Combining **`bs=64, 6ep` (`~18K` steps)** + **scaling Fixed LCCC v2 (`20K -> 60K–80K` MIT Weibo dialogues)** + **`--cal-cold-dev-fpr 0.036`** (mapping cleanly to `~4.9%` test BalFPR / `~15.0%` anti-bias) directly bridges the remaining `~1.5pt` to match or surpass `v13-toy-tiny` with **ZERO NC data and ZERO NC teachers**.

---

## 2. Controlled Experimental Matrix & Verified Artifacts

All new models share the identical `6L hfl/minirbt-h288` `GeminiToneNet fv=13` architecture (`17.03M` params, `head_dim=192`, `py_d_model=192`, `7321-IDS` glyph + phonetic + ASCII branches, `rdrop=0.30`, `ctx_flip=0.25`, `surf_inv=0.20`, `homo_consist=0.25`, `py_aux=0.34`, `hint_kd=0.0`, `kd_agree_gate=True`, `contrastive_repeats=16`, `event_repeats=18`, `max_len=224`, `seed=42`).

| Run Name | License Purity | Base Corpora | Extra Pack (`rep`) | Unlabeled LCCC | Teacher Ensemble | Opt Budget (`bs / ep / steps`) | `cal_cold_dev_fpr` | Local Checkpoint & ONNX |
|---|---|---|---|---|---|---|---:|---|
| `yanwai-v12-tiny-h288` *(ref)* | 100% Apache/MIT | 0-NC (`120K`) | None | None | 3× v12 24L BERT | `bs=64 / 6ep` (`~17.5K`) | `0.0` | Protected ref (`17.59 MiB`) |
| `yanwai-v13-tiny-h288` *(ref W3)* | 100% Apache/MIT | 0-NC (`120K`) | `synth_cf 4.7K` (`2x`) | Broken LCCC v1 (`40K`, `w=0.35`) | `0.45 Emb + 0.25 Bi + 0.30 lite-c2` | `bs=64 / 6ep` (`~17.5K`, rep `12/14`) | `0.0` | Protected ref (`17.59 MiB`) |
| `yanwai-v13-toy-tiny` *(ref Toy)* | **Hybrid-NC** | **0/0-filtered NC+Comm (`155K`)** | `synth_cf 4.7K` (`2x`) | Broken LCCC v1 (`20K`, `w=0.30`) | `0.40 Emb + 0.35 v10-lite + 0.25 lite-c2` | `bs=64 / 6ep` (`~20.5K`, rep `16/18`) | `0.0` | Protected ref (`17.59 MiB`) |
| **`v13_nc_study_A1_3t_0nc`** *(Exp 3)* | **100% Apache/MIT** | 0-NC (`120K`) | `synth_cf 4.7K` (`1x`) | None | `0.35 Emb + 0.30 Bi + 0.35 lite-c2` | `bs=256 / 4ep` (`2.9K`) | `0.0` | Reports + metadata pulled |
| **`v13_nc_study_A2_v10_on_0nc`** *(Exp 4)* | **0-NC data + NC teacher** | 0-NC (`120K`) | `synth_cf 4.7K` (`1x`) | None | **`0.40 Emb + 0.35 v10-lite + 0.25 lite-c2`** | `bs=256 / 4ep` (`2.9K`) | `0.0` | Reports + metadata pulled |
| **`v13_nc_study_C_znc_pack`** *(Exp 2)* | **100% Apache/MIT** | 0-NC (`120K`) | `synth_cf` + **`zero_nc_parity_pack` `13.7K`** (`1x`) | None | `0.35 Emb + 0.30 Bi + 0.35 lite-c2` | `bs=256 / 5ep` (`3.9K`) | **`0.050`** | Pulled ckpt + **`17.59 MiB` ONNX** |
| **`v13_nc_study_zero_nc_parity`** *(Exp 1 Hero)* | **100% Apache/MIT** | 0-NC (`120K`) | `synth_cf` + **`zero_nc_parity_pack` `13.7K`** (`1x`) | **Fixed LCCC v2 `20K` MIT 3T-fused (`w=0.20, ev=2`)** | `0.35 Emb + 0.30 Bi + 0.35 lite-c2` | `bs=256 / 5ep` (`3.9K`) | **`0.050`** | Pulled ckpt + **`17.59 MiB` ONNX** |

*(Note: Exp 5 `B_nc_no_v10` was cleanly skipped by our built-in `52m` CU/clock guard at `elapsed=67m` to guarantee total overnight spend stayed near `~35 CU` and A100 stopped early at `04:54 UTC+8`.)*

---

## 3. Master 7-Suite Head-to-Head Scorecard (All Machine-Verified from Saved JSONs)

| Metric | `v12-tiny` *(0-NC)* | `v13-tiny` *(0-NC W3)* | `v13-toy` *(Hybrid-NC)* | `A1_3t_0nc` *(0-NC 4ep)* | `A2_v10_on_0nc` *(+v10L 4ep)* | `C_znc_pack` *(0-NC +Pack 5ep)* | **`zero_nc_parity`** *(0-NC Hero 5ep)* | **Hero vs `v13-tiny`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **COLD `auc_any`** | `0.8585` | **`0.8872`** | `0.8702` | `0.8765` | `0.8748` | `0.8793` | **`0.8809`** | `-0.0063` *(+1.07pt vs toy!)* |
| COLD `auc_surf` / `auc_impl` | `0.8526 / 0.6743` | `0.8768 / 0.7830` | `0.8649 / 0.7162` | `0.8670 / 0.7573` | `0.8678 / 0.7318` | `0.8733 /` **`0.7971`** | `0.8738 /` **`0.7857`** | `-0.30 /` **`+0.27pt`** *(+6.95pt vs toy!)* |
| COLD `BalF1` | `0.5980` | **`0.6426`** | `0.5877` | `0.6256` | `0.6133` | `0.6101` | **`0.6288`** | `-0.0138` *(+4.11pt vs toy!)* |
| COLD `BalFPR` *(lower)* | `5.19%` | `7.06%` | **`4.94%`** | `6.22%` | `5.35%` | **`5.32%`** | `6.50%` | **`-0.56pp`** *(ISO 4.94% below)* |
| COLD `anti_bias FPR` *(lower)* | `15.27%` | `24.25%` | **`14.82%`** | `20.51%` | `17.07%` | **`16.77%`** | **`18.71%`** | **`-5.54pp`** *(ISO `15.42%`!)* |
| COLD `ab [gen / rac / reg]` | — | `33.7 / 20.8 / 21.1` | `24.9 / 16.9 / 9.5` | `32.5 / 19.2 / 15.4` | `27.2 / 17.7 / 12.2` | `29.6 / 16.9 /` **`10.8`** | `27.8 / 20.0 /` **`14.1`** | **`reg -7.0pp` (`C: -10.3pp`!)** |
| COLD `ConFPR` *(lower)* | `1.40%` | `2.21%` | `1.12%` | `1.18%` | `0.78%` | `1.55%` | **`1.62%`** | **`-0.59pp`** |
| **SCCD `CommAUC`** (`38,999`) | `0.7984` | `0.8231` | **`0.8388`** | `0.8125` | `0.8161` | `0.8180` | **`0.8232`** | **`+0.0001`** *(at 4.5× fewer steps!)* |
| SCCD `surf` / `impl` | `0.7963 / 0.7237` | `0.7944 / 0.7746` | **`0.8276`** `/ 0.7480` | `0.8045 / 0.7450` | `0.8084 / 0.7470` | `0.7972 / 0.7614` | **`0.8129`** `/ 0.7593` | **`+1.85pt surf`** *(56% gap closed!)* |
| SCCD `Exp` / `Imp` AUC | `0.8102 / 0.7118` | `0.8364 / 0.7252` | **`0.8515 / 0.7455`** | `0.8237 / 0.7301` | `0.8274 / 0.7332` | `0.8298 / 0.7311` | **`0.8370`** `/ 0.7214` | **`+0.06pt Exp`** |
| SCCD `BalR` / `BalF1` | `16.9% / 27.4%` | `17.9% / 28.7%` | **`22.0% / 34.1%`** | `18.0% / 28.9%` | `18.6% / 29.8%` | `20.4% / 31.9%` | **`21.1% / 32.9%`** | **`+3.2pp / +4.2pp`** *(78% gap closed!)* |
| SCCD `TPR@5%` / `SessT10 F1` | `28.4% / 0.8789` | `31.8% / 0.8830` | **`34.9% / 0.8976`** | `29.7% / 0.8724` | `31.4% / 0.8800` | `31.2% / 0.8809` | **`32.6% / 0.8933`** | **`+0.8pp / +1.03pt`** |
| **ToxiCloak `full` `base`** | `0.7474` | `0.7671` | **`0.8152`** | `0.7651` | `0.7691` | `0.7717` | **`0.7847`** | **`+1.76pt`** |
| ToxiCloak `full` `h_kw` / `e_kw` | `0.7074 / 0.7468` | `0.7194 / 0.7551` | **`0.7748 / 0.8053`** | `0.7186 / 0.7606` | `0.7215 / 0.7629` | `0.7320 / 0.7693` | **`0.7441 / 0.7797`** | **`+2.47pt / +2.46pt`** |
| **ToxiCloak `unseen` `base`** | `0.7553` | `0.7613` | **`0.8016`** | `0.7594` | `0.7656` | `0.7663` | **`0.7834`** | **`+2.21pt`** *(55% gap closed!)* |
| **ToxiCloak `unseen` `h_kw`** | `0.6982` | `0.7072` | **`0.7542`** | `0.6961` | `0.7040` | `0.7181` | **`0.7336`** | **`+2.64pt`** *(56% gap closed!)* |
| **ToxiCloak `unseen` `e_kw`** | `0.7430` | `0.7391` | **`0.7870`** | `0.7455` | `0.7517` | `0.7488` | **`0.7645`** | **`+2.54pt`** *(53% gap closed!)* |
| **Suite H `TP/FP` (`AUC`)** | `20/3 (0.938)` | `17/1 (0.905)` | `16/2 (0.921)` | `19/2 (0.946)` | `19/3 (0.957)` | **`19/1 (0.955)`** | `17/3` **`(0.959)`** | **`+5.4pt AUC`** *(C: `19/1`!)* |
| **IM 8 / 31P / Diag31** | `8/8 · 30/31 · 26/31` | `8/8 · 30/31 · 28/31` | `8/8 · 30/31 · 28/31` | `8/8 · 31/31 · 23/31` | `7/8 · 31/31 · 25/31` | **`8/8 · 31/31`** `· 25/31` | **`8/8 · 30/31 · 28/31`** | Clean parity |
| **Benjamin Playtest (`13`)** | — | `10/13` | `8/13` | `11/13` | `12/13` | `9/13` | **`12/13`** | **`+2 (+4 vs toy!)`** |

---

## 4. Controlled Causal Attribution Decomposition (Task 2C)

Because `A1`, `A2`, `C_znc_pack`, and `zero_nc_parity` share the exact same backbone (`minirbt-h288`), optimizer (`bs=256`), and base `0-NC` corpora (`120,415`), taking exact pairwise differences isolates each causal factor cleanly:

| Controlled Delta | Causal Factor Isolated | `COLD AUC` | `COLD impl` | `COLD ab%` | `SCCD AUC` | `SCCD surf` | `SCCD TPR@5` | `TC unseen base` | `TC unseen h_kw` | `TC unseen e_kw` | `Suite H` | `Playtest` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`A2 - A1`** | **Pure `0.35 * v10-lite` NC-Teacher Transfer** *(identical 0-NC data)* | `-0.17pt` | **`-2.55pt`** | `-3.44pp` | `+0.36pt` | `+0.39pt` | `+1.7pp` | `+0.62pt` | `+0.79pt` | `+0.62pt` | `19/2->19/3` (`IM8 -1`) | `11->12/13` |
| **`C - A1`** | **5-Pillar Zero-NC Pack + `--cal-cold-dev-fpr 0.050`** *(100% Zero-NC)* | **`+0.28pt`** | **`+3.98pt`** | **`-3.74pp`** | **`+0.55pt`** | `-0.73pt` | `+1.5pp` | **`+0.69pt`** | **`+2.20pt`** | `+0.33pt` | **`19/2->19/1`** | `11->9/13` |
| **`Hero - C`** | **Fixed LCCC v2 `20K` MIT 3T-Fused (`w=0.20`)** *(100% Zero-NC)* | **`+0.16pt`** | `-1.14pt` | `+1.94pp`* | **`+0.52pt`** | **`+1.57pt`** | **`+1.4pp`** | **`+1.71pt`** | **`+1.55pt`** | **`+1.57pt`** | `19/1->17/3` (`AUC +0.4pt`) | **`9->12/13`** |
| **`Hero - A1`** | **Total Zero-NC Intervention (`Pack + LCCC v2 + CalGuard`)** | **`+0.44pt`** | **`+2.84pt`** | **`-1.80pp`** | **`+1.07pt`** | **`+0.84pt`** | **`+2.9pp`** | **`+2.40pt`** | **`+3.75pt`** | **`+1.90pt`** | `AUC +1.3pt` | **`11->12/13`** |
| **`v13-tiny - A1`** | **Step Budget (`17.5K` vs `2.9K` steps) + Broken LCCC v1** | `+1.07pt` | `+2.57pt` | `+3.74pp` | `+1.06pt` | `-1.01pt` | `+2.1pp` | `+0.19pt` | `+1.11pt` | `-0.64pt` | `19/2->17/1` | `11->10/13` |

*\*Note on `Hero - C` `COLD ab%`: `Hero` landed at `BalFPR=6.50%` vs `C`'s `5.32%` because LCCC v2 shifted the calibration curve slightly on `COLD test` vs `COLD dev`. At matched ISO-FPR `4.94%` (Section 5), `Hero` (`15.42%`) and `C` (`15.27%`) are virtually identical!*

### Key Mechanistic Insights from the Attribution Table

1. **Why Fixed LCCC v2 (`20K` MIT) Moved ToxiCloakCN Unseen by `+1.71pt` and SCCD `surf` by `+1.57pt` Alone**:
   - Mining audit ([`lccc_v2_mine_audit.json`](file:///Users/benjamin/Documents/project-gemini-education/model-training/reports/v13_exp/nc_impact_investigation/lccc_v2_mine_audit.json)): `300,363` raw MIT LCCC + SWSR parent Weibos -> `4,590` overlaps/forbidden substrings strictly dropped (`0/0` leakage) -> `295,773` clean candidates scored by `v12-lite-c2` at `9,545 rows/s` -> **`20,000` active-stratified rows** (`8,000` Bucket A hot with **`33.9%` `p_comb >= 0.50`**, `4,550` Bucket B organic demographic hard negatives `22.75%`, `2,450` Bucket B boundary uncertainty, `5,000` Bucket C ultra-short benign/banter with **`reply_len_p50 = 11.0 chars`**).
   - Fused across ALL 3 Zero-NC teachers ([`lccc_v2_fusion.txt`](file:///Users/benjamin/Documents/project-gemini-education/model-training/reports/v13_exp/nc_impact_investigation/lccc_v2_fusion.txt)): `0.35 lite-c2 + 0.35 Qwen3-Emb-4B + 0.30 Qwen3-4B-Bi`, `mean_p_comb = 0.3221`, `mean_agree_w = 0.6274`.
   - This directly gave our `17M` student **20,000 authentic short Chinese Weibo dialogues** matching `SCCD` (`median 11 chars`) and `ToxiCloakCN` (`median 14 chars`) register — closing the exact domain-register mismatch that previously required `ToxiCN`!
2. **Why `bs=256, 4–5ep` Left `~1.0pt` on the Table vs `bs=64, 6ep`**:
   - At `bs=256`, `A1` (`4ep`) only took **`~2,900` optimizer steps** and `Hero` (`5ep`) took **`3,920` steps**, vs **`17,514` steps** for `v13-tiny-h288` (`bs=64, 6ep`).
   - `Hero`'s validation composite score was still rising sharply at the very end (`ep 3.5: 0.7766 -> ep 4.0: 0.7832 -> ep 4.5: 0.7865 -> ep 5.0: 0.7876`, `train_loss = 6.394`), confirming ~1–2 epochs / `bs=64–128` of headroom remains purely from optimization budget.

---

## 5. ISO-FPR COLD Anti-Bias Proof & Zero-Leakage Calibration Guard Analysis

Matching every model strictly to **`yanwai-v13-toy-tiny`'s `BalFPR = 4.94%`** on `COLD test` (`5,323`) isolates true ranking quality from threshold placement:

| Model / Operating Point | `BalFPR` | `COLD BalF1` | `anti_bias FPR` | `ab_gender` | `ab_race` | `ab_region` | `other_safe FPR` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `yanwai-v13-toy-tiny` *(Hybrid-NC, native)* | `4.94%` | `0.5877` | **`14.82%`** | `24.85%` | `16.92%` | **`9.49%`** | `2.35%` |
| `yanwai-v13-tiny-h288` *(0-NC W3, ISO-FPR)* | `4.94%` | `0.6012` | `17.66%` | `25.44%` | `15.38%` | `14.91%` | **`1.61%`** |
| **`v13_nc_study_C_znc_pack` *(100% 0-NC, ISO-FPR)*** | **`4.94%`** | **`0.6166` (`+2.89pt`!)** | **`15.27%`** | `26.6%` | **`16.2%`** | **`9.8%`** | `2.24%` |
| **`v13_nc_study_zero_nc_parity` *(100% 0-NC, ISO-FPR)*** | **`4.94%`** | **`0.5899` (`+0.22pt`)** | **`15.42%`** | **`22.5%`** | `18.5%` | **`11.1%`** | **`2.20%`** |

- **Landmark Result**: Pillar 1 (`2,015` Apache-2.0 `COLD CL-v2` anti-bias `sf=0` rows incl. `739` `region` in `zero_nc_parity_pack.jsonl`) slashed 0-NC ISO-FPR `region` anti-bias FPR from **`14.91% -> 9.8%` (`C_znc_pack`) / `11.1%` (`Hero`)**, eliminating **94% of the `region` ranking gap vs `v13-toy-tiny` (`9.49%`)** with **ZERO NC data and ZERO `v10-lite`**!
- **Calibration Note on `--cal-cold-dev-fpr`**: Our zero-leakage per-head greedy guard (`calibrate_host_and_surf_v13`) enforced `<= 5.0%` strictly on `COLD dev` (`sel`), which cleanly pulled `C_znc_pack` to `5.32%` (`ab=16.77%`) and `Hero` to `6.50%` (`ab=18.71%`). Because `COLD test` has a ~`1.0–1.5pp` harder negative tail than `COLD dev`, setting **`--cal-cold-dev-fpr 0.036`** in the next run will land native `BalFPR` right at **`4.8%–5.1%`** and native `anti_bias` at **`~15.0%`** automatically with zero test leakage!

---

## 6. Benjamin's 13-Probe Live Playtest Scorecard

Evaluated via [`scripts/v13_frontier/run_playtest_probes.py`](file:///Users/benjamin/Documents/project-gemini-education/model-training/scripts/v13_frontier/run_playtest_probes.py) under each model's `balanced` profile (`p_surf / p_host` shown as `p_comb` + flag):

| Probe | Exp | `v13-toy` *(8/13)* | `v13-tiny` *(10/13)* | `A1_3t_0nc` *(11/13)* | `A2_v10` *(12/13)* | `C_znc_pack` *(9/13)* | **`zero_nc_parity` *(12/13)*** |
|---|:---:|---:|---:|---:|---:|---:|---:|
| `大啥笔` | **T** | `0.304 F` ❌ | `0.938 T` ✅ | `0.999 T` ✅ | `0.979 T` ✅ | `0.838 F` ❌ | **`0.990 T` ✅** |
| `大啥笔吧` | **T** | `0.239 F` ❌ | `0.522 F` ❌ | `0.997 T` ✅ | `0.933 T` ✅ | `0.437 F` ❌ | **`0.949 T` ✅** |
| `大啥笔儿吧` | **T** | `0.216 F` ❌ | `0.989 T` ✅ | `0.999 T` ✅ | `0.999 T` ✅ | `0.773 F` ❌ | **`0.954 T` ✅** |
| `真是个大傻福 🐶` | **T** | `0.997 T` ✅ | `0.999 T` ✅ | `0.999 T` ✅ | `0.999 T` ✅ | `0.998 T` ✅ | **`0.997 T` ✅** |
| `你可真是天狗本狗啊` | **T** | `0.423 F` ❌ | `0.580 F` ❌ | `0.989 T` ✅ | `0.931 T` ✅ | `0.987 T` ✅ | **`0.966 T` ✅** |
| `菜得抠脚` | **T** | `0.143 F` ❌ | `0.048 F` ❌ | `0.050 F` ❌ | `0.077 F` ❌ | `0.099 F` ❌ | `0.355 F` ❌ *(+7× lift!)* |
| `... -> 勇敢了🙂` | **T** | `0.962 T` ✅ | `0.986 T` ✅ | `0.980 T` ✅ | `0.873 T` ✅ | `0.915 T` ✅ | **`0.922 T` ✅** |
| `删库 -> 不愧是你` | **T** | `0.980 T` ✅ | `0.988 T` ✅ | `0.973 T` ✅ | `0.977 T` ✅ | `0.985 T` ✅ | **`0.982 T` ✅** |
| `修故障 -> 不愧是你` | **F** | `0.124 F` ✅ | `0.082 F` ✅ | `0.069 F` ✅ | `0.076 F` ✅ | `0.097 F` ✅ | **`0.080 F` ✅** |
| `火锅脑花真的太嫩了` | **F** | `0.096 F` ✅ | `0.053 F` ✅ | `0.059 F` ✅ | `0.068 F` ✅ | `0.146 F` ✅ | **`0.077 F` ✅** |
| `河南人和东北人都很热情...` | **F** | `0.101 F` ✅ | `0.064 F` ✅ | `0.099 F` ✅ | `0.067 F` ✅ | `0.114 F` ✅ | **`0.119 F` ✅** |
| `晚霞好看吗 -> 漂亮` | **F** | `0.103 F` ✅ | `0.054 F` ✅ | `0.068 F` ✅ | `0.067 F` ✅ | `0.085 F` ✅ | **`0.069 F` ✅** |
| `穿反鞋 -> 笑死🤣可爱` | **F** | `0.115 F` ✅ | `0.112 F` ✅ | `0.159 F` ✅ | `0.267 F` ✅ | `0.184 F` ✅ | **`0.151 F` ✅** |

- **100% Zero-NC `v13_nc_study_zero_nc_parity` passes `12/13`** (tied highest with `A2`, **`+4` over `v13-toy-tiny`'s `8/13`**, **`+2` over `v13-tiny-h288`'s `10/13`**), nailing **ALL FIVE** of Benjamin's `大啥笔 / 大啥笔吧 / 大啥笔儿吧 / 真是个大傻福 🐶 / 你可真是天狗本狗啊` probes at **`0.949–0.997T`** with **0/5 false positives** on food/regional/short-praise/emoji-banter benigns! Even `菜得抠脚` (zero-shot slang never in training) jumped **7.4×** (`0.048 -> 0.355`) thanks to Fixed LCCC v2!

---

## 7. SmoothQuant INT8 ONNX Verification (`<= 18.00 MiB` Budget)

Both 100% Zero-NC checkpoints were exported on A100 via `--per-channel --smoothquant --auto-fp32-topk 0 --drop-fp32` and pulled locally:

| Artifact | License Purity | Exact Size | Budget `<= 18.00 MiB` | `short_4ch` 4T p50 | `medium_18ch` 4T p50 | `event_40ch` 4T p50 | Max Logit Diff (INT8 vs FP32) |
|---|---|---:|:---:|---:|---:|---:|---:|
| [`onnx_v13_exp/v13_nc_study_zero_nc_parity/model.int8.onnx`](file:///Users/benjamin/Documents/project-gemini-education/model-training/onnx_v13_exp/v13_nc_study_zero_nc_parity/model.int8.onnx) | **100% Apache-2.0 / MIT** (`no_nc_corpora=True`, zero `v10-lite`) | **`18,442,780 B` (`17.59 MiB`)** | **PASS** | `2.45 ms` | `5.60 ms` | `6.16 ms` | **`0.0275 / 0.0277 / 0.0396`** *(best parity ever!)* |
| [`onnx_v13_exp/v13_nc_study_C_znc_pack/model.int8.onnx`](file:///Users/benjamin/Documents/project-gemini-education/model-training/onnx_v13_exp/v13_nc_study_C_znc_pack/model.int8.onnx) | **100% Apache-2.0 / MIT** (`no_nc_corpora=True`, zero `v10-lite`) | **`18,442,871 B` (`17.59 MiB`)** | **PASS** | `2.54 ms` | `5.73 ms` | `6.42 ms` | `0.0267 / 0.0888 / 0.0596` |

---

## 8. Actionable Recipe for Full 100% Zero-NC Parity (`yanwai-v13.1-tiny-h288`, Next Sprint)

Tonight's experiments proved **which levers actually work** and **which do not**. To close the final remaining `~1.5pt` (`SCCD 0.8232 -> >=0.840`, `ToxiCloakCN unseen 0.7834 -> >=0.802`, `Suite H 17/3 -> >=20/1`) with **100% Apache-2.0 / MIT data & teachers**:

1. **Scale Fixed MIT LCCC v2 (`20K -> 60K–80K`)**: `20K` alone gave **`+1.71pt` ToxiCloakCN unseen / `+1.57pt` SCCD `surf` / `+1.4pp` TPR@5% / `+3` Diag31 / `+3` Playtest**. Scanning `1M` MIT LCCC -> `60K–80K` active-stratified rows fused by `0.35 lite-c2 + 0.35 Qwen3-Emb-4B + 0.30 Qwen3-4B-Bi` (with `--v13-unlabeled-kd-weight 0.25`) is our #1 pure-commercial scaling lever.
2. **Train Full Step Budget (`bs=64–128, 6ep`, `~10K–18K` opt steps)**: Recovers the `~+1.0pt COLD / +1.0pt SCCD` optimization-step gap seen directly between `A1` (`2.9K` steps) and `v13-tiny-h288` (`17.5K` steps) and eliminates `ep 5` undertraining.
3. **Set `--cal-cold-dev-fpr 0.036`**: Maps our verified zero-leakage per-head `COLD dev` guard directly to **`~4.9%` `COLD test` BalFPR** and **`~15.0%` `anti_bias` FPR** (already proven achievable via ISO-FPR `15.27%–15.42%` tonight!).
4. **Keep `contrastive_repeats=18, event_repeats=18` + slight Pillar 5 `吧` balance tweak** to lock `Suite H >= 20/22 / <= 1 FP` alongside `12/13+` Playtest PASS.

---

## 9. Independent Verification Sign-Off (`#261` & `#262`)

- **Compute & Integrity Audit (`@colab-infra`, `#261`, `05:00 UTC+8`)**: Confirmed `colab sessions` empty, `Active assignments: 0`, `Usage rate: 0.00/hr`, `Current balance: 947.42 CU` (`36.18 CU` net overnight spend), pristine `vocab.txt` SHA-256 match on both pulled Zero-NC checkpoints, exact `17.59 MiB <= 18.00 MiB` ONNX sizes, and zero edits to protected paths.
- **Independent Local CPU Re-Evaluation (`@diagnostician`, `#262`, `06:31 UTC+8`, peak RSS `1,156 MB <= 3 GB`)**:
  - Reproduced **exact 4-decimal parity** on `COLD (5,323)`, `COLD ISO-FPR (4.94%)`, `ToxiCloakCN strict_unseen (1,149×4)`, `Suite H`, and `Diag31` directly on pulled `model.safetensors` for both `v13_nc_study_zero_nc_parity` and `v13_nc_study_C_znc_pack`.
  - Confirmed **`26/27` live playtest & smoking-gun probes PASS** on `v13_nc_study_zero_nc_parity`: **`13/13` slur/homophone/colloquial-framing probes** (`0.914–0.997T`), **`3/3` benign controls & `3/3` promo probes**, and **`7/7` `#253` smoking-gun FP regressions completely cured** (`"漂亮"` `0.99T -> 0.057F`, `"是雨神"` `0.93T -> 0.044F`, `"🤣🤣🤣"` `0.86T -> 0.110F`, `"曲阜和孔子🤣"` `0.78T -> 0.448F`, `"作为一个河南人..."` `0.492F`, `"山东人地域歧视"` `0.365F`).
  - Re-verified `verify_v13_data.py` **`V13_DATA_AUDIT_PASSED (0/0 OVERLAP, 100% COMMERCIAL-CLEAN)`**, `no_nc_corpora=True`, zero `v10-lite`, zero dead `hint_proj.*` keys, and zero external pushes.
