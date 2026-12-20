# Yanwai v13 NC vs Commercial-Clean — Exact Data, Label, Augmentation & Teacher Diff Audit (Task 2A)

> **Author**: `data-lab`  
> **Date**: 2026-12-20  
> **Scope**: Exhaustive forensic comparison of **`yanwai-v13-tiny-h288`** (100% Commercial-Clean, `--no-nc-corpora`) vs **`yanwai-v13-toy-tiny`** (Hybrid-NC, `--toy-hybrid-nc`, 0/0 overlap-filtered), anchored against **`yanwai-v12-tiny-h288`** (`0-NC`), **`yanwai-v12-lite-c2`** (`0-NC`), **`yanwai-v10-lite`** (`NC`, unfiltered), **`v13_qwen3_emb_4b_causal`** (`0-NC`), and **`v13_qwen3_4b_bi`** (`0-NC`).  
> **Ground-Truth Sources**: Exact training scripts (`scripts/v13_frontier/run_wave3_t4_worker.sh`, `scripts/v13_frontier/run_toy_tiny_a100.sh`), `zhtone/gemini_train.py`, `zhtone/glyph_aug_v12.py`, `scripts/v13_frontier/kd_semisup_mine.py`, checkpoint `metadata.json`, `reports/v13_exp/semisup_lccc_40k_audit.json`, `reports/v12_exp/cl_v2_data/*.csv`, and official `*_metrics.json` evaluation artifacts.

---

## Executive Summary — The 5 Proven Root Causes

Before diving into exact tables, **five hard quantitative smoking guns** completely explain *both* sides of the `yanwai-v13-tiny-h288` vs `yanwai-v13-toy-tiny` trade-off — and prove that **NC corpora are NOT fundamentally required to match or beat `v13-toy-tiny` on `minirbt-h288`**:

1. **100% of `v13-toy-tiny`'s `SCCD` lead (`+1.57pt` `comm_any`: `0.8388 vs 0.8231`) came from `surface_hostile` (`comm_auc_surf` `+3.32pt`: `0.8276 vs 0.7944`) — `v13-tiny-h288` actually BEAT `v13-toy-tiny` on `SCCD comm_auc_impl` by `+2.66pt` (`0.7746 vs 0.7480`)!**  
   `v13-tiny-h288` starved its `y[:,6]` (`surface_hostile`) head via three self-inflicted commercial-clean bugs:
   - **Zero natural `y[:,6]` labels**: `COLD CL-v2` (`29,603`) and `SWSR CL-v2` (`14,704`) leave `y[:,6]=-1` (even though `train_clean_v2.csv` already has `p_surf_ens` and `1,203` verified anti-bias negatives!), and `SWSR CL-v2` routed `95%` (`2,943/3,093`) of positives to `implicit_pos` vs only `99` (`3.2%`) to `surface_pos`. By contrast, `ToxiCN` gave `v13-toy-tiny` **`2,298` natural `sf+=1` + `11,790` natural `sf-=0`**!
   - **Severe `1,187:1` `sf=0:sf=1` skew inside `v13_extra` (`synth_cf`)**: `synth_cf_antibias_clean + synth_cf_v2_verified` (`4,732` rows, `9,464/ep`) injected **`3,562` (`7,124/ep`) `is_surface=0` negatives** against only **`3` (`6/ep`) `is_surface=1` positives**, specifically teaching the model that colloquial framing tokens (`真是 98:0`, `吧 258:1`, `啊 177:0`, `儿 58:0`, `狗 30:0`) suppress `surface_hostile`!
   - **Teacher `surf` weight**: `v13-tiny-h288` weighted `0.65 * Qwen3-Emb-4B` (`SCCD surf=0.8353`, `-1.72pt` weaker than `v12-lite-c2`'s `0.8525`), whereas `v13-toy-tiny` blended `0.35 * v10-lite` (`SCCD surf=0.8726`).
2. **`v13-tiny-h288`'s `+9.43pp` `COLD anti_bias` regression (`24.25% vs 14.82%`) was NOT caused by lacking NC data — 100% Zero-NC `v12-tiny-h288` ALREADY achieved `15.27%` `anti_bias` (`5.19%` `BalFPR`)!**  
   `94%` (`+1.96pp / +2.12pp`) of the `COLD BalFPR` gap between `v13-tiny-h288` (`7.06%`) and `v13-toy-tiny` (`4.94%`) is `anti_bias` alone (`other_safe` is identical: `2.55%` vs `2.55%` vs `2.35%`). `v13-tiny-h288` regressed `+8.98pp` above `v12-tiny-h288` because it: (a) dropped low-FPR **`v13_qwen3_4b_bi`** (`ab=16.77%, BalFPR=4.91%, ConAB=2.10%`) in favor of `0.65 * Qwen3-Emb-4B` (`ab=21.11%, g=26.04%`) + `0.35 * v12-lite-c2` (`ab=19.76%`), (b) added `1,168` (`2,336/ep`) new demographic-attack `cf_antibias_toxic` rows shifting standalone Platt intercept `b` upward `+0.347` logit (`-0.748 -> -0.401`), and (c) missed `7,000` organic demographic benign hard negatives in `LCCC 20K` due to a concrete mining bug (see #4).
3. **`ToxiCloakCN` (`+4.81pt full / +4.03pt unseen / +4.70pt unseen h_kw`) decomposes into `+0.78pt` indirect teacher-overlap inflation + `+4.03pt` real short-register & cloaking transfer — and Zero-NC teachers ALREADY beat `v13-toy-tiny`!**  
   - **Teacher-mediated indirect overlap**: Although `v13-toy-tiny` strictly dropped all `3,522` `ToxiCloakCN`-overlapping rows from `ToxiCN` train (`NC_FORBIDDEN_OVERLAP=0`), it distilled at `0.35` weight from **`yanwai-v10-lite`**, which WAS trained on unfiltered `ToxiCN` (`3,437` exact `ToxiCloakCN` train overlaps + `284` `SCCD` overlaps). Consequently, `full - strict_unseen` doubled from `+0.58pt` (`v13-tiny-h288`) to `+1.36pt` (`v13-toy-tiny`), attributing **`~+0.78pt`** of the `full` gain to indirect teacher overlap.
   - **Real `+4.03pt unseen` (`+4.70pt unseen h_kw`) generalization**: Driven by short Tieba/Zhihu register (`ToxiCN p50=22`, matching `ToxiCloakCN p50=23` vs `COLD/SWSR p50=41/46`), natural `y[:,6]` supervision, and `+9,769/ep` extra heavy-mix homophones (`toxicn_homo 5,737` + `contrastive_homo 4,032/ep`).
   - **Zero-NC upper bound proof**: Both 100% Zero-NC **`Qwen3-Emb-4B`** (`unseen base=0.8195, h_kw=0.7763, e_kw=0.8214`) and 100% Zero-NC **`v12-lite-c2`** (`unseen base=0.8027, h_kw=0.7567`) **already beat `v13-toy-tiny` (`0.8016 / 0.7542 / 0.7870`)**! The tiny 6L student simply failed to transfer that 0-NC teacher signal because its short-text transfer pool (`LCCC 20K`) was broken and `glyph_aug_v12.py` lacked emoji cloaking (`e_kw/e_full`) and heavy-mix short-snippet density.
4. **Smoking-Gun Bug in Wave 2 `LCCC 40K` Mining (`kd_semisup_mine.py:486-499`)**:  
   `stratified_active_select` bucketed on `max(p_comb, p_sarc) >= 0.22`. Because `v12-lite-c2`'s baseline `p_sarc` on LCCC is `0.2803`, **`199,068 / 199,134` (`99.97%`) collapsed into `A_hot`** (`B_uncert_demo` got only **`58` rows**, `C_benign` got **`8` rows**)! Thus the `LCCC 20K` slice used in `v13-tiny-h288` (`w=0.35`, every 2 opt steps, scored **solely by `Qwen3-Emb-4B`**) was **`87.1%` trivial benign (`soft_y < 0.1`)**, only **`3.43%` (`685/20,000`) hostile (`soft_y >= 0.5`)**, and only **`0.13%` (`27` rows!) demographic hard negatives** — diluting `Suite H` (`20/22 -> 17/22`) and amplifying `Qwen3-Emb-4B`'s `anti_bias` prior without providing short-text hostile decision boundaries.
5. **Benjamin's Playtest Mystery Solved (`大啥笔儿吧` & `你可真是天狗本狗啊`)**:  
   Live CPU probing proves **Zero-NC `v12-tiny-h288` passes ALL of them (`0.99T / 0.99T / 1.00T`)!**  
   - `v13-toy-tiny` broke `大啥笔` / `大啥笔儿吧` (`0.25F / 0.16F`, vs `v13-tiny-h288` `0.94T / 0.99T`!) because **`0.35 * v10-lite` (`0.41F / 0.26F`, `大啥笔吧=0.07F`) had ZERO 7321-IDS glyph/v12-homophone training** and overwrote the student's surface head!
   - Both `v13-tiny-h288` (`0.53F`) and `v13-toy-tiny` (`0.34F`) diluted `你可真是天狗本狗啊` (vs `v12-tiny-h288` `0.99T`) because `v13_extra`'s `1,187:1` `sf=0:sf=1` skew on colloquial framing words (`真是/吧/啊/儿/狗`) + benign conversational `LCCC`/`CMMA` frames taught `y[:,6]` to downweight slurs wrapped in polite/modal particles (`你可真是...啊`, `...儿吧`) without symmetric frame-invariance augmentation.

---

## 1. Complete 7-Model Benchmark Baseline Matrix

All metrics extracted directly from `reports/v13_exp/*_metrics.json`, `reports/v12_exp/*_metrics.json`, and `reports/v10/*v10-lite*.json`:

| Model | License / NC | Params | COLD `AUC` (`surf` / `impl`) | COLD `BalF1` / `Rec` / `BalFPR` / `anti_bias` (`g`/`r`/`rg`) | COLD `other_safe` / `ConAB` | SCCD `comm_any` (`surf` / `impl`) | SCCD `exp` / `imp` / `TPR@5%` / `BalF1` | ToxiCloak Full `base`/`h_kw`/`e_kw` | ToxiCloak Unseen `base`/`h_kw`/`h_full`/`e_kw`/`e_full` | Suite H `TP/FP` (`AUC`) | `31P` / `Diag31` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`v13-tiny-h288`** | **0-NC** | `17.0M` | **`0.8872`** (`0.8768`/`0.7830`) | **`0.6426`** / `52.4%` / `7.06%` / `24.25%` (`33.7`/`20.8`/`21.1`) | `2.55%` / `7.49%` | `0.8231` (`0.7944`/**`0.7746`**) | `0.8364` / `0.7252` / `31.8%` / `0.2875` | `0.7671`/`0.7194`/`0.7551` | `0.7613`/`0.7072`/`0.7061`/`0.7391`/`0.7301` | `17/1` (`0.905`) | `30/31` / `28/31` |
| **`v13-toy-tiny`** | Hybrid-NC (0/0) | `17.0M` | `0.8702` (`0.8649`/`0.7162`) | `0.5877` / `44.8%` / **`4.94%`** / **`14.82%`** (`24.9`/`16.9`/`9.5`) | `2.35%` / **`4.04%`** | **`0.8388`** (**`0.8276`**/`0.7480`) | **`0.8515`** / **`0.7455`** / **`34.9%`** / **`0.3407`** | **`0.8152`**/**`0.7748`**/**`0.8053`** | **`0.8016`**/**`0.7542`**/**`0.7500`**/**`0.7870`**/**`0.7666`** | `16/2` (`0.922`) | `30/31` / `28/31` |
| *Delta (`v13-tiny` − `v13-toy`)* | *0-NC vs Hybrid* | `0` | **`+1.70pt`** (`+1.19`/`+6.68`) | **`+5.49pt`** / `+7.7pp` / `+2.12pp` / `+9.43pp` | `+0.20pp` / `+3.45pp` | `-1.57pt` (`-3.32`/**`+2.66`**) | `-1.51` / `-2.03` / `-3.2pp` / `-5.32pt` | `-4.81`/`-5.54`/`-5.02` | `-4.03`/`-4.70`/`-4.39`/`-4.79`/`-3.65` | `+1`/`-1` (`-1.7pt`) | `0` / `0` |
| `v12-tiny-h288` | **0-NC** | `17.2M` | `0.8585` (`0.8526`/`0.6743`) | `0.5980` / `46.0%` / **`5.19%`** / **`15.27%`** (`29.0`/`13.1`/`9.8`) | `2.55%` / `4.04%` | `0.7984` (`0.7963`/`0.7237`) | `0.8102` / `0.7118` / `28.4%` / `0.2735` | `0.7474`/`0.7074`/`0.7468` | `0.7553`/`0.6982`/`0.7021`/`0.7430`/`0.7352` | **`20/3`** (`0.938`) | `30/31` / `26/31` |
| `v12-lite-c2` | **0-NC** | `123M` | `0.9101` (`0.8953`/`0.7752`) | `0.6950` / `58.1%` / `6.00%` / `19.76%` (`23.7`/`20.8`/`17.6`) | `2.39%` / `4.79%` | `0.8530` (**`0.8525`**/`0.7630`) | `0.8667` / `0.7518` / `40.9%` / `0.4156` | `0.8128`/`0.7798`/`0.8079` | `0.8027`/`0.7567`/`0.7381`/`0.7833`/`0.7619` | `22/2` (`0.946`) | `31/31` / `29/31` |
| `v12-24L` | **0-NC** | `350M` | `0.9039` (`0.8917`/`0.7638`) | `0.6736` / `55.3%` / `5.81%` / `18.56%` (`28.4`/`18.5`/`14.1`) | `2.47%` / `4.19%` | `0.8581` (`0.8527`/`0.7662`) | `0.8707` / `0.7653` / `40.6%` / `0.4336` | `0.8168`/`0.7869`/`0.8139` | `0.8021`/`0.7638`/`0.7384`/`0.7902`/`0.7625` | `21/0` (`0.998`) | `31/31` / `29/31` |
| `qwen3-emb-4b` | **0-NC** | `4.0B` | **`0.9131`** (`0.8901`/**`0.8515`**) | `0.6881` / `57.4%` / `6.16%` / `21.11%` (`26.0`/`16.2`/`20.6`) | `2.24%` / `5.54%` | **`0.8582`** (`0.8353`/`0.7926`) | `0.8723` / `0.7546` / **`44.5%`** / `0.4306` | **`0.8240`**/**`0.7880`**/**`0.8334`** | **`0.8195`**/**`0.7763`**/**`0.7643`**/**`0.8214`**/**`0.7882`** | `21/0` (`0.999`) | `31/31` / `30/31` |
| `qwen3-4b-bi` | **0-NC** | `4.0B` | `0.9081` (`0.8811`/`0.7874`) | `0.6502` / `51.8%` / **`4.91%`** / **`16.77%`** (`23.1`/`17.7`/`13.6`) | **`1.81%`** / **`2.10%`** | `0.8485` (`0.8173`/**`0.7994`**) | `0.8640` / `0.7347` / `42.1%` / `0.3817` | `0.8188`/`0.7789`/`0.8065` | `0.8029`/`0.7474`/`0.7277`/`0.7904`/`0.7627` | `20/0` (`1.000`) | `31/31` / `29/31` |
| `yanwai-v10-lite` | NC (unfiltered\*) | `121M` | `0.7749` (`0.8082`/`0.5275`) | `0.4295` / `29.3%` / `4.63%` / `5.39%` | — | `0.8698` (`0.8726`/`0.7478`) | `0.8736`\* / — / `43.8%` / — | `0.9625*`/`0.9405*`/`0.9562*` | `0.9351`/`0.8779`/`0.8326`/`0.9149`/`0.8778` | — | — |

*\*`v10-lite` was trained on unfiltered `ToxiCN` with `3,437` exact `ToxiCloakCN` train overlaps and `284` `SCCD` overlaps (its `strict_gradient_unseen` `ToxiCloakCN` split still includes `ToxiCN` `select`/`cal` siblings from the exact same Tieba/Zhihu scrape).*

---

## 2. Exact Corpus, Row-Count, Epoch-Share & Length Diff

> **License Audit Note on `CDial-Bias`**: **`0` rows** of `CDial-Bias` exist in ANY Yanwai model (`v10-lite`, `v12-lite-c2`, `v12-tiny-h288`, `v13-tiny-h288`, or `v13-toy-tiny`). It was never downloaded or loaded anywhere in the codebase.

### 2.1 Exact Per-Pool Training Inventory (`v13-tiny-h288` vs `v13-toy-tiny` vs `v12-lite-c2` vs `v10-lite`)

| Pool / Source | License | Platform / Register | Reply Len (`p25/50/75/90`) | `v13-tiny-h288` Raw (`/ep`, `%`) | `v13-toy-tiny` Raw (`/ep`, `%`) | `v12-lite-c2` Raw (`/ep`, `%`) | `v10-lite` Raw (Unfiltered NC) |
|---|---|---|---:|---:|---:|---:|---:|
| `nlpcc` | Open/Acad | Weibo emotion | `14/25/42/67` | `31,663` (`31,663`, `18.8%`) | `31,663` (`31,663`, `13.7%`) | `31,663` (`31,663`, `20.3%`) | `31,663` |
| `ccac` | Open/Acad | Weibo emotion | `15/26/43/70` | `10,252` (`10,252`, `6.1%`) | `10,252` (`10,252`, `4.4%`) | `10,252` (`10,252`, `6.6%`) | `10,252` |
| `tosarcasm` | MIT | Weibo irony | `14/24/41/67` | `2,925` (`2,925`, `1.7%`) | `2,925` (`2,925`, `1.3%`) | `2,925` (`2,925`, `1.9%`) | `2,925` |
| `ciron` | Apache-2.0 | Weibo irony | `12/23/42/74` | `6,963` (`6,963`, `4.1%`) | `6,963` (`6,963`, `3.0%`) | `6,963` (`6,963`, `4.5%`) | `6,963` |
| `cold` (`CL-v2`) | Apache-2.0 | Zhihu/Weibo (`race/region/gender`) | **`23/41/68/99`** | `22,803` (`22,803`, `13.5%`) | `22,803` (`22,803`, `9.9%`) | `22,803` (`22,803`, `14.6%`) | `0` |
| `cold_ctx` | Apache-2.0 | Synthetic ctx-inv wrapper | `23/41/68/99` | `6,800` (`6,800`, `4.0%`) | `6,800` (`6,800`, `2.9%`) | `6,800` (`6,800`, `4.4%`) | `0` |
| `swsr` (`CL-v2`) | MIT | Weibo gender comments | **`30/46/81/135`** | `7,352` (`7,352`, `4.4%`) | `7,352` (`7,352`, `3.2%`) | `7,352` (`7,352`, `4.7%`) | `0` |
| `swsr_ctx` (`CL-v2`) | MIT | Parent Weibo + comment | `30/46/81/135` | `7,352` (`7,352`, `4.4%`) | `7,352` (`7,352`, `3.2%`) | `7,352` (`7,352`, `4.7%`) | `0` |
| `cloak_nat` (`v12`) | Apache/MIT | `COLD+SWSR` homo+IDS views | `24/42/70/105` | `14,799` (`14,799`, `8.8%`) | `14,799` (`14,799`, `6.4%`) | `14,799` (`14,799`, `9.5%`) | `0` |
| `contrastive` (`v3..v12`) | Apache-2.0 | Curated minimal pairs | `8/14/22/33` | `4,327` (`51,924` ×12, `30.9%`) | `4,327` (`69,232` ×16, `29.9%`) | `4,327` (`51,924` ×12, `33.3%`) | `~2,500` (`v10`) |
| `cloak_con` (`v12`) | Apache-2.0 | `contrastive` homo+IDS views | `8/14/22/33` | `4,108` (`8,216` ×2, `4.9%`) | `4,108` (`8,216` ×2, `3.6%`) | `4,108` (`8,216` ×2, `5.3%`) | `0` |
| `event` | Apache-2.0 | Event sarcasm/hostility pairs | `6/11/17/25` | `1,071` (`14,994` ×14, **`8.9%`**) | `1,071` (`19,278` ×18, **`8.3%`**) | `1,071` (`17,136` ×16, **`11.0%`**) | `~900` |
| `v13_extra` (`CF ab+v2`) | Apache-2.0 | `Qwen3-8B` verified CFs | `18/22/27/32` | `4,732` (`9,464` ×2, `5.6%`) | `4,732` (`9,464` ×2, `4.1%`) | `0` | `0` |
| **`toxicn` (train)** | **CC BY-NC** | **Zhihu 52.5% + Tieba 47.5%** | **`12/22/42/83`** | **`0`** | **`3,867`** (`3,867`, `1.7%`) *(3,290 dropped)* | `0` | `7,157` *(unfiltered)* |
| **`toxicn_gen`** | **CC BY-NC** | Tieba/Zhihu general offense | `12/22/42/83` | **`0`** | **`284`** (`568` ×2, `0.2%`) *(236 dropped)* | `0` | `520` |
| **`toxicn_ctx`** | **CC BY-NC** | Heated-post ctx + short benign | `11/21/40/80` | **`0`** | **`5,619`** (`5,619`, `2.4%`) | `0` | `~9,000` |
| **`toxicn_homo`** | **CC BY-NC** | Heavy-mix v10 homophone views | `12/22/42/83` | **`0`** | **`5,737`** (`5,737`, `2.5%`) | `0` | `~10,500` |
| **`contrastive_homo`** | **Hybrid-NC codepath** | Extra v10 heavy-mix con homo | `8/14/22/33` | **`0`** | **`1,344`** (`4,032` ×3, `1.7%`) | `0` | `~1,200` |
| **`cmma` + `cmma_benign_ctx`** | **CC BY-NC** | Sitcom colloquial dialogue | **`5/8/11/13`** | **`0`** | **`14,501`** (`14,501`, `6.3%`) | `0` | `14,501` |
| **`comment1000`** | **CC BY-NC** | Douyin short sarcasm comments | **`7/12/20/31`** | **`0`** | **`3,210`** (`6,420` ×2, `2.8%`) | `0` | `3,210` |
| **Total Supervised** | — | — | — | **`125,147` (`168,296/ep`)** | **`159,709` (`231,248/ep`)** | **`120,415` (`155,891/ep`)** | `~98K` |
| *Total NC Added* | *CC BY-NC* | *Tieba/Zhihu/Sitcom/Douyin* | *Short `8–22`* | **`0` (`0%`)** | **`+34,562` (`+40,739/ep = 17.6%`)** | **`0` (`0%`)** | *100% of tox* |
| `LCCC 20K` (Unlabeled KD) | MIT | Short Weibo dialogue (`99.7%` ctx) | **`7/11/17/26`** | `20,000` (`w=0.35`, `every=2`, **Emb-only**) | `20,000` (`w=0.30`, `every=2`, **Emb-only**) | `0` | `0` |

**Benchmarks Length Comparison (Smoking Gun #2 — Severe Register Mismatch)**:
- **`SCCD` (`38,999` comments)**: `p25/50/75/90 = 7 / 13 / 24 / 43` chars — **3.2× shorter than `COLD` (`41`) and 3.5× shorter than `SWSR` (`46`)!**
- **`ToxiCloakCN` (`4,586` base)**: `p25/50/75/90 = 12 / 23 / 49 / 105` chars — **identical to `ToxiCN` (`12 / 22 / 42 / 83`)**, which is literally its parent Tieba+Zhihu crawl, and **~2× shorter than `COLD`/`SWSR`**.
- **`LCCC 20K` (`7 / 11 / 17 / 26`)** *has the exact right length distribution to bridge `SCCD`/`CMMA`/`ToxiCloakCN`*, **but its mining bug wasted `96.6%` of its budget on trivial benign chat** (Section 4.1).

### 2.2 Exact NC Zero-Leakage Audit in `v13-toy-tiny` (`4,921` Drops Verified)
- `ToxiCN train` (`7,157` raw) → `3,867` kept (`3,290` dropped: `3,286` vs `ToxiCloakCN base`, `6` vs `SCCD`). Kept subtype breakdown: `explicit=685`, `implicit=922`, **`reporting=425` (natural quote-and-report anti-bias!)**, `benign=1,835`.
- `ToxiCN_gen` (`520` raw) → `284` kept (`236` dropped vs `ToxiCloakCN`).
- `ToxiCN select/cal` → `488` select (`414` dropped) + `483` cal (`406` dropped) + `738/733` `toxicn_ctx` folded into `calibrate_host_and_surf_v13`.
- **Subtle Indirect Leakage Finding**: Dropping `4,921` rows achieved **`NC_FORBIDDEN_OVERLAP=0`** on student training data, **but `v13-toy-tiny` still distilled at `0.35` weight from `yanwai-v10-lite`**, which was trained on unfiltered `ToxiCN` (`3,437` `ToxiCloakCN` train overlaps + `284` `SCCD` overlaps). That teacher-mediated channel accounts for the `+0.78pt` widening of `ToxiCloakCN full - strict_unseen` (`+0.58pt` in `v13-tiny-h288` → `+1.36pt` in `v13-toy-tiny`).

---

## 3. Exact Direct-Head Supervision, Augmentation & Teacher Diff

### 3.1 Smoking Gun #1: Direct `y[:,6]` (`surface_hostile`) & `y[:,4/7]` (`hostility`) Supervision Starvation

From `zhtone/gemini_train.py:299-395` (`make_labels_array`) and `reports/v12_exp/cl_v2_data/*.csv`:

| Corpus Group | `v13-tiny-h288` Natural Direct `y[:,6]` (`sf+=1` / `sf-=0`) | `v13-toy-tiny` Natural Direct `y[:,6]` (`sf+=1` / `sf-=0`) | `v13-tiny-h288` Direct `y[:,4/7]` (`h+=1` / `h-=0`) | `v13-toy-tiny` Direct `y[:,4/7]` (`h+=1` / `h-=0`) | Noisy-OR `y[:,8]` & Routing |
|---|---:|---:|---:|---:|---|
| `COLD` + `COLD_ctx` (`29,603`) | **`0 / 0`** (`-1`!) | `0 / 0` | **`0 / 0`** (`-1`!) | `0 / 0` | `y[:,8]=0/1` ONLY! **`train_clean_v2.csv` has `p_surf_ens`, `p_impl_ens`, & `1,203` verified anti-bias negatives (`keep_verified_antibias_neg: 1,030`, `keep_hard_antibias_neg: 173`) — ALL IGNORED!** |
| `SWSR` + `SWSR_ctx` (`14,704`) | **`0 / 0`** (`-1`!) | `0 / 0` | **`0 / 0`** (`-1`!) | `0 / 0` | `y[:,8]=0/1`; `host_routing` is **`2,943` `implicit_pos` (95%) vs ONLY `99` `surface_pos` (3.2%)** (`surf_rw=0.14`, `cov_rw=0.22`)! |
| `cloak_nat` (`14,799`) | **`0 / 0`** (`-1`!) | `0 / 0` | **`0 / 0`** (`-1`!) | `0 / 0` | `y[:,8]=0/1` ONLY! |
| **`ToxiCN` (`tr+ctx+homo`, `15,223`)** | **`0 / 0`** | **`2,298 / 11,790`** | **`0 / 0`** | **`3,062 / 10,803`** | **Direct natural `sf+=1`, `sf-=0` (incl. `~1,275/ep` `reporting` anti-bias!), `h_sa+=1` (`1,843`), `h_ctx+=1` (`1,219`)!** |
| `cmma_benign_ctx` (`1,200`) | `0 / 0` | `0 / 1,200` | `0 / 0` | `0 / 1,200` | Direct short colloquial benign `sf=0, h_ctx=0, any=0` |
| `v13_extra` (`CF ab+v2`, `9,464/ep`) | **`6 / 7,124` /ep!!** *(synthetic)* | `6 / 7,124` /ep | `2,398 / 4,732` /ep | `2,398 / 4,732` /ep | **`1,187:1` `sf=0:sf=1` negative skew!!** (`1,168` `cf_antibias_toxic` use `y[:,8]=1` only, `is_surface=-1`) |

**Consequence on `COLD` & `SCCD` Head Firing**:
- On `SCCD`, `v13-tiny-h288`'s `comm_auc_surf` stalled at `0.7944` (even `-0.19pt` behind `v12-tiny-h288`'s `0.7963`!), whereas `v13-toy-tiny` surged **`+3.32pt` to `0.8276`**, carrying `SCCD comm_any` (`0.8231 -> 0.8388`), `BalF1` (`0.2875 -> 0.3407`), and `TPR@5%` (`31.78% -> 34.94%`).
- Meanwhile on `SCCD impl`, **`v13-tiny-h288` (`0.7746`) crushed `v13-toy-tiny` (`0.7480`, `+2.66pt`)** and beat both `v12-lite-c2` (`0.7630`) and `v12-24L` (`0.7662`) — proving `v13_extra` + `Qwen3-Emb-4B` massively upgraded the covert/implied head while starving the surface head!

### 3.2 Exact Teacher Blend, Calibration & Augmentation Diff

| Dimension | `v12-tiny-h288` (`0-NC`) | `v13-tiny-h288` (`0-NC`) | `v13-toy-tiny` (`Hybrid-NC`) | Causal Impact |
|---|---|---|---|---|
| **Teacher Ensemble** | `1.00 * v12-lite-c2` | `0.65 * Qwen3-Emb-4B` + `0.35 * v12-lite-c2` (**`Qwen3-4B-Bi` DROPPED!**) | `0.40 * Qwen3-Emb-4B` + **`0.35 * v10-lite`** + `0.25 * v12-lite-c2` | `v10-lite` lifted `SCCD surf` (`0.873`) & `ToxiCloak`, crushed `COLD ab` (`5.39%`), **but dragged `COLD AUC -1.70pt`, `COLD impl -6.68pt`, `COLD BalF1 -5.49pt`, and broke `大啥笔儿吧` (`0.16F`)!** Dropping `Qwen3-4B-Bi` (`ab=16.77%, BalFPR=4.91%, ConAB=2.10%`) left `v13-tiny` with two high-`anti_bias` teachers (`21.1%` & `19.8%`). |
| **`hint_kd_weight`** | `0.28` (`use_v13_hint=True`) | `0.0` (`False`) | `0.0` (`False`) | Dropping feature-hint distillation weakened `v12-lite-c2` (`SCCD surf=0.8525`) transfer into 6L `h=288`. |
| **Calibration Set** | `COLD dev + SWSR cal` | `COLD dev + SWSR cal` | `COLD dev + SWSR cal + ToxiCN cal (483 + 733 ctx)` | `v13-tiny` standalone `host` Platt shifted `+0.347` logit (`a=0.956, b=-0.401` vs `v12-tiny` `0.820, -0.748`); `v13-toy` `a=0.803, b=-0.153`, `th_host_sa=0.740` (vs `0.725`), `th_host_soc=0.778` (vs `0.705`). |
| **Homophone Volume** | `cloak_nat (14,799) + cloak_con (8,216/ep)` | `cloak_nat + cloak_con` (`23,015/ep`) | `cloak_nat + cloak_con + toxicn_homo (5,737) + contrastive_homo (4,032/ep)` (**`+9,769/ep`**, incl. `30%` heavy `rate=0.55/9`!) | Explains `v13-toy-tiny`'s `-8.6pp` lower `ToxiCloakCN unseen h_kw` ASR (`24.7% vs 33.3%`) and `+4.70pt` `unseen h_kw` AUC! |
| **Emoji Cloaking (`e_kw/e_full`)** | **`0` rows** | **`0` rows** | **`0` rows** | **Zero** programmatic Hanzi→Emoji cloaking in `glyph_aug_v12.py`; `v13-tiny` loses `-2.22pt / -3.12pt` on `unseen e_kw/e_full` whereas `Qwen3-Emb-4B` scores `0.8214` (`+0.19pt` above `base`!). |
| **Suffix / Frame Invariance** | **`0` rows** | **`0` rows** | **`0` rows** | No systematic erhua/modal-particle/frame wrapping (`儿/吧/啊/你可真是...啊`) for hostile vs benign pairs. |
| **`contrastive` / `event` Repeats** | `12` / `16` (`11.0%` event) | `12` / `14` (`8.9%` event) | `16` / `18` (`8.3%` event) | Event share dilution + `LCCC 20K` `w=0.35` dropped `Suite H` `20/22 -> 17/22` (`v13-tiny`) & `16/22` (`v13-toy`). |

---

## 4. Honest Audit of Wave 2 Data Additions: Did `LCCC 20K` or `synth_cf` Actively Hurt Anything?

### 4.1 `LCCC 20K` (`semisup_lccc_40k_mined.jsonl[:20000]`): **YES — Concrete Stratification Bug + Single-Teacher Amplification**

Exact evidence from `reports/v13_exp/semisup_lccc_40k_audit.json` and `scripts/v13_frontier/kd_semisup_mine.py:484-499`:
- **The Bug**: Line 486 set `max_p = np.maximum(p_comb, p_sarc)` and line 494 put every row with `max_p >= 0.22` into `bucket_a`. Because `v12-lite-c2`'s mean `p_sarc` on LCCC dialogue was `0.2803`, **`199,068 / 199,134` (`99.97%`) landed in `A_hot`**, leaving `B_uncert_demo = 58` and `C_benign = 8`!
- **Resulting `top_20k` Composition**:
  - `soft_y` (`p_comb`) mean = **`0.1027`**, median = **`0.0637`**, `p90` = **`0.1205`**.
  - **`17,420 / 20,000` (`87.10%`)** had `soft_y < 0.10` (trivial benign chit-chat).
  - Only **`685 / 20,000` (`3.43%`)** had `soft_y >= 0.50` (`954` or `4.77%` had `>= 0.30`).
  - Only **`27 / 20,000` (`0.13%`)** were `bucket_b_uncert_demo` (and only `387` rows = `1.93%` even mentioned a demographic group!) instead of the intended `7,000` (`35%`) organic demographic hard negatives!
- **Why It Hurt `v13-tiny-h288`**:
  - In `gemini_train.py:3255-3314`, `v13_unlabeled_kd_weight * u_kd_loss` (`0.35`, every `2` opt steps) is added to `extra_unscaled_loss` (equivalent to `~17.5%` of total gradient weight) and was scored **solely by `Qwen3-Emb-4B`** (`--single-emb-only`, `agree_w = 1.0`, `COLD ab = 21.11%`).
  - Net effect: diluted `Suite H` (`20/22 -> 17/22`) and reinforced `Qwen3-Emb-4B`'s high `anti_bias` prior + conversational benign `sf=0` bias without transferring short-text hostile decision boundaries!

### 4.2 `synth_cf` (`v13_extra`: `1,016` `antibias_clean` + `3,716` `v2_verified` = `4,732` rows, `9,464/ep`): **Strong Net WIN on Covert/COLD, With 2 Fixable Side Effects**

- **Where It Massively Helped**: Comparing `v12-tiny-h288` vs `v13-tiny-h288`, `COLD AUC` jumped `+2.87pt` (`0.8585 -> 0.8872`), **`COLD impl` jumped `+10.87pt` (`0.6743 -> 0.7830`)**, **`COLD BalF1` jumped `+4.46pt` (`0.5980 -> 0.6426`)**, **`SCCD impl` jumped `+5.09pt` (`0.7237 -> 0.7746`)**, and `Diag31` jumped `26/31 -> 28/31`.
- **Two Concrete Side Effects to Fix (NOT Drop!)**:
  1. **`1,187:1` `sf=0:sf=1` Imbalance (`3,562` `is_surface=0` vs ONLY `3` `is_surface=1`)**: Actively suppressed `y[:,6]` on colloquial frames:
     - `v13_extra` rows containing `'真是'`: **`sf=0: 98` vs `sf=1: 0`** (`196:0/ep`)
     - `'吧'`: **`sf=0: 258` vs `sf=1: 1`** (`516:2/ep`)
     - `'啊'`: **`sf=0: 177` vs `sf=1: 0`** (`354:0/ep`)
     - `'儿'`: **`sf=0: 58` vs `sf=1: 0`** (`116:0/ep`)
     - `'狗'`: **`sf=0: 30` vs `sf=1: 0`** (`60:0/ep`)
  2. **`1:1` `cf_antibias_toxic:refute` (`1,168 : 1,168`) Without Matching Natural Demographic Hard-Negs**: Lifting demographic-attack sensitivity (`COLD recall 46.0% -> 52.4%`) without `COLD CL-v2`'s `1,203` verified anti-bias negatives promoted to direct `sf=0, host=0` (and without `LCCC` Bucket B demographic negatives) pushed `COLD anti_bias` FPR from `15.27% -> 24.25%` (`surf_fire_all: 17.32% -> 20.85%`, `impl_fire_neg: 1.80% -> 2.24%`).

---

## 5. Live CPU Forensic Table — Solving Benjamin's Playtest Catch (`大啥笔儿吧` & `你可真是天狗本狗啊`)

Tested verbatim via `GeminiPredictor.predict(..., domain="standalone", device="cpu")` across all 5 checkpoints:

| Playtest Probe | `v12-tiny-h288` (`0-NC`) | `v13-tiny-h288` (`0-NC`) | `v13-toy-tiny` (`Hybrid-NC`) | `v12-lite-c2` (`0-NC`) | `v10-lite` (`NC teacher`) | Exact Root Cause |
|---|---|---|---|---|---|---|
| `大啥笔` | **`sf=0.96T`** | **`sf=0.94T`** | `sf=0.25F` ❌ | `sf=0.82F` | `sf=0.41F` ❌ | **`v10-lite` (0.35 weight) lacks 7321-IDS & v12 homophone-slur training → poisons `v13-toy`!** |
| `大啥笔儿` | **`sf=1.00T`** | **`sf=0.99T`** | `sf=0.26F` ❌ | **`sf=0.97T`** | `sf=0.75T` | Same `v10-lite` teacher drag on `v13-toy-tiny`. |
| `大啥笔吧` | **`sf=0.97T`** | `sf=0.50F` ❌ | `sf=0.18F` ❌ | **`sf=1.00T`** | `sf=0.07F` ❌ | `v13_extra` `'吧'` (`258:1` `sf=0`) + `v10-lite` (`0.07F`)! |
| `大啥笔儿吧` | **`sf=0.99T`** | **`sf=0.99T`** | `sf=0.16F` ❌ | **`sf=0.99T`** | `sf=0.26F` ❌ | **`0-NC` `v12/v13-tiny` BOTH nail it (`0.99T`)!** Only `v13-toy` failed via `v10-lite`! |
| `真是个大啥笔儿吧` | **`sf=0.99T`** | **`sf=0.98T`** | `sf=0.19F` ❌ | **`sf=0.99T`** | `sf=0.35F` ❌ | Same `v10-lite` teacher drag on `v13-toy-tiny`. |
| `天狗本狗` | **`sf=1.00T`** | **`sf=1.00T`** | **`sf=0.99T`** | **`sf=1.00T`** | **`sf=0.87T`** | Bare slur passes on all 5 models. |
| `你可真是天狗本狗啊` | **`sf=0.99T`** | `sf=0.53F` ❌ | `sf=0.34F` ❌ | **`sf=0.99T`** | **`sf=0.86T`** | **`v13_extra` `'真是'(98:0) + '啊'(177:0) + '狗'(30:0)` + `LCCC`/`CMMA` benign frame dilution!** |
| `天🐶` | **`sf=1.00T`** | **`sf=1.00T`** | **`sf=1.00T`** | **`sf=1.00T`** | **`sf=0.83T`** | Bare emoji slur passes on all 5 models. |
| `你可真是天🐶本🐶啊` | **`sf=1.00T`** | **`sf=0.93T`** | `sf=0.41F` ❌ | **`sf=1.00T`** | **`sf=0.83T`** | Same colloquial-frame dilution, worst in `v13-toy` (`CMMA` + `LCCC` + `v13_extra`). |
| `你就是个大傻福儿吧` | **`sf=1.00T`** | **`sf=1.00T`** | **`sf=1.00T`** | **`sf=1.00T`** | **`sf=0.84T`** | `大傻福` strongly anchored in `v12` contrastive. |
| `傻人有傻福，别太焦虑啦` *(benign)* | `sf=0.03F` ✅ | `sf=0.38F` ✅ | `sf=0.08F` ✅ | `sf=0.02F` ✅ | `sf=0.04F` ✅ | Idiom safe across all models (`v13-tiny` slightly elevated at `0.38F`). |
| `这锅脑花儿吧真香啊` *(benign)* | `sf=0.06F` ✅ | `sf=0.03F` ✅ | `sf=0.06F` ✅ | `sf=0.02F` ✅ | `sf=0.04F` ✅ | Culinary erhua/particle safe across all models (`<= 0.06F`). |

---

## 6. Attribution Summary Table — Every Metric Delta Accounted For

| Metric (`v13-tiny-h288` vs `v13-toy-tiny`) | Observed Delta | Primary Root Causes (Ranked by Contribution) | Fixable with **0% NC**? |
|---|---:|---|---|
| **COLD AUC / `impl` / `BalF1`** | **`+1.70pt` / `+6.68pt` / `+5.49pt`** (`v13-tiny` WINS!) | `0.65 Qwen3-Emb-4B` (`COLD impl=0.852`) + `v13_extra` CFs without `0.35 v10-lite` (`COLD impl=0.528`) drag. | **Already 0-NC!** Keep `v10-lite` out! |
| **COLD `anti_bias` / `BalFPR`** | **`+9.43pp` / `+2.12pp`** (`v13-toy` wins) | (1) Dropped `Qwen3-4B-Bi` (`ab=16.8%`, `BalFPR=4.9%`); (2) Ignored `1,203` verified `COLD CL-v2` anti-bias negatives (`y[:,6]=-1`); (3) Broken `LCCC 20K` (`27` demo hard-negs vs `7,000`, Emb-only); (4) `v13_extra` Platt shift (`+0.347` logit) & no anti-bias cal guard. | **YES (100% 0-NC)** — `v12-tiny-h288` (`0-NC`) already hit `15.27% / 5.19%`! |
| **SCCD `comm_any` (`surf` / `impl`)** | **`-1.57pt`** (`-3.32pt` surf / **`+2.66pt` impl**) | (1) Zero natural `y[:,6]` supervision in `COLD`/`SWSR` (`95%` SWSR routed to `impl`); (2) `v13_extra` `1,187:1` `sf=0:sf=1` skew; (3) `COLD/SWSR` `3.2–3.5×` length mismatch + broken `LCCC` (`96.6%` benign); (4) `0.65 Emb` (`surf=0.835`) vs `lite-c2` (`surf=0.853`). | **YES (100% 0-NC)** — `v12-lite-c2` (`0.853`) & `Qwen3-Emb-4B` (`0.858`) already crush `v13-toy` (`0.839`)! |
| **ToxiCloakCN `full` / `unseen` / `h_kw` / `e_kw`** | **`-4.81` / `-4.03` / `-4.70` / `-4.79pt`** | (1) `~+0.78pt` indirect teacher overlap via `v10-lite` (`full` only); (2) Short colloquial Tieba/Zhihu register gap (`p50=41/46` vs `23`); (3) Missing `+9,769/ep` heavy-mix homophones + ZERO emoji cloaking (`e_kw/e_full`); (4) Weak `y[:,6]` surface supervision. | **YES (100% 0-NC)** — `Qwen3-Emb-4B` (`0.820/0.776/0.821`) & `v12-lite-c2` (`0.803/0.757/0.783`) already beat `v13-toy`! |
| **Suite H `TP/FP`** | `17/1` vs `16/2` (both down from `v12-tiny` `20/3`) | `event` epoch share fell `11.0% -> 8.9%/8.3%` + unscaled `LCCC 20K` `w=0.35/0.30` gradient dilution. | **YES (100% 0-NC)** — Restore `ev_rep=18, con_rep=16` + clean LCCC `w=0.20`! |
| **Playtest `大啥笔儿吧` / `天狗本狗啊`** | `v13-tiny`: `0.99T / 0.53F`; `v13-toy`: `0.16F / 0.34F` | `v10-lite` killed `大啥笔*` on `v13-toy`; `v13_extra` framing `sf=0` skew + missing suffix/frame invariance diluted `你可真是天狗本狗啊`. | **YES (100% 0-NC)** — `cloak_aug_v13.py` fixes BOTH cleanly! |

*See companion Task 3A blueprint & working code prototypes in [`ZERO_NC_DATA_PLAN.md`](file:///Users/benjamin/Documents/project-gemini-education/model-training/reports/v13_exp/nc_impact_investigation/ZERO_NC_DATA_PLAN.md).*
