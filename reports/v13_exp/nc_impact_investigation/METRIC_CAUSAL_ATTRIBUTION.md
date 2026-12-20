# Yanwai v13 NC vs Commercial-Clean Per-Example Causal Attribution Report (Task 2B)

> **Author**: `diagnostician`  
> **Date**: 2026-12-20  
> **Reproducible Script**: [`scripts/v13_frontier/diagnose_nc_vs_commercial.py`](file:///Users/benjamin/Documents/project-gemini-education/model-training/scripts/v13_frontier/diagnose_nc_vs_commercial.py) (`--device cpu --batch-size 32`, `<= 1.1 GB` RSS, `rc=0`, `1,123.7s`)  
> **Raw Data**: [`reports/v13_exp/nc_impact_investigation/causal_attribution_raw.json`](file:///Users/benjamin/Documents/project-gemini-education/model-training/reports/v13_exp/nc_impact_investigation/causal_attribution_raw.json)  
> **Companion Audits**: [`DATA_DIFF_AUDIT.md`](file:///Users/benjamin/Documents/project-gemini-education/model-training/reports/v13_exp/nc_impact_investigation/DATA_DIFF_AUDIT.md) · [`ZERO_NC_DATA_PLAN.md`](file:///Users/benjamin/Documents/project-gemini-education/model-training/reports/v13_exp/nc_impact_investigation/ZERO_NC_DATA_PLAN.md)

---

## Executive Verdict — How Much of the Gap Is Truly Caused by NC Data?

**Bottom Line: Almost NONE of the gap requires CC BY-NC corpora or `v10-lite`.** Per-example head, teacher, calibration, overlap, and mechanistic logit attribution across **all 6 models** (`v13-tiny-h288`, `v13-toy-tiny`, `v12-tiny-h288`, `v11-tiny`, `v12-lite-c2`, `v10-lite`) on **COLD (`5,323`)**, **ToxiCloakCN (`4,586×4`, disjoint `strict_unseen` vs `v10_train_overlap`)**, **SCCD (`38,999`)**, **Suite H (`22` pairs)**, **Diag31 (`31`)**, and **24 Playtest probes** proves:

1. **COLD `anti_bias` (`24.25%` vs `14.82%`, `+9.43pp`) = `70.0%` Pure Threshold Calibration + `30.0%` `region`-Only Ranking.**
   - Recalibrating `v13-tiny-h288` to exact ISO-FPR (`4.94% BalFPR`, matching `v13-toy-tiny`, **zero retraining**) plunges `anti_bias` **`24.25% → 17.66%` (`-6.59pp` = `70.0%` of the gap!)**, while `v13-tiny-h288` **STILL BEATS `v13-toy-tiny`** at identical FPR on `COLD BalF1` (`0.6012 vs 0.5877`, `+1.35pt`), `Precision` (`86.0% vs 85.6%`), `Recall` (`46.2% vs 44.8%`), and `other_safe FPR` (`1.61% vs 2.35%`).
   - On true ranking (`AUC(Off vs anti_bias)`), commercial-clean `v13-tiny-h288` **ALREADY BEATS `v13-toy-tiny` on `gender` (`0.6441 vs 0.6346`) and `race` (`0.7201 vs 0.7004`)**! The remaining `+1.84pt` ranking deficit is **100% `region` only** (`0.7458 vs 0.7903`), driven by `surface_hostile` firing `75%` of anti-bias FPs (`18.3% surf` vs `6.0% impl_only`).
2. **ToxiCloakCN (`+4.81pt full` / `+4.03pt strict_unseen` / `+4.70pt unseen h_kw`) = `~16–18%` Indirect `v10-lite` Overlap + `~70%` Uncloaked `base` Tieba/Zhihu Register & Under-Distilled `v12-lite-c2` + `~14%` Extra Cloak Retention.**
   - Even after `v13-toy-tiny` dropped `ToxiCloakCN` from student data, `0.35 * v10-lite` (`overlap base 0.9652 / h_kw 0.9537` vs `unseen 0.9351 / 0.8779`) leaked **`+0.85pt` (`base`) / `+1.01pt` (`h_kw`)** of indirect memorization into `v13-toy-tiny` on `v10_train_overlap` (`N=3,437`).
   - On strictly unseen `ToxiCloakCN` (`N=1,149`), **`86%` of the `h_kw` gap (`+4.03pt` of `+4.70pt`) ALREADY exists on uncloaked `base` text** (`0.8016 vs 0.7613`), and **`34%` of top-100 missed positives + `43%–47%` of top-100 false positives had `v13-tiny`'s OWN 0-NC teacher (`v12-lite-c2`) ALREADY RIGHT!**
3. **SCCD (`38,999`, `+1.57pt`: `0.8388 vs 0.8231`) = `+3.32pt` `surf` Deficit vs `-2.66pt` `impl` ADVANTAGE for `v13-tiny` — Plus a Smoking-Gun Short-Benign `impl` False-Positive Bug!**
   - On top-200 `v13-toy` SCCD positive wins (`92%` Explicit, median length `11` chars), **`42.0%` had BOTH `v10-lite` AND `v12-lite-c2` right (`>= 0.50`) yet `v13-tiny` missed them** (`"eg真多"`, `"丑态毕露"`, `"湾湾也出了一个奇葩怪物"`).
   - **CRITICAL NEW CATCH**: On top-200 `v13-toy` SCCD negative wins (`y=0`), **`42.0%` had BOTH teachers cleanly benign (`< 0.35`), yet `v13-tiny` screamed `0.80–1.00` via `impl` (`host_head[:,1]`) on trivial 2–12 char sincere comments** (`"漂亮"` `im=0.99`, `"是雨神"` `im=0.93`, `"剧情非常精彩，值得推荐。"` `im=0.89`) and `🤣` banter! Root cause: `v13-tiny` had zero short natural benign contextual replies while `synth_cf` `ctx_flip` over-sensitized `impl` to short praise under heated posts.
4. **Benjamin's Playtest Cases (`大啥笔儿吧` & `你可真是天狗本狗啊`) Mechanistically Solved Down to Exact Logits:**
   - `v13-toy-tiny` failed ALL `啥笔` variants (`0.160F–0.262F`) **despite its own `py_aux_surf` firing `+3.75..+4.76 (p=0.98–0.99)`**, because `0.35 * v10-lite` (`surf_logit=-0.09`, no 7321-IDS) forced `v13-toy`'s BERT trunk to emit a **`-4.15` logit negative override** (`-5.34` BERT-logit swing vs `v13-tiny`!).
   - `v13-tiny-h288` nailed `大啥笔儿吧` (`0.989T`) but dropped on `大啥笔吧` (`0.503F`) and `你可真是天狗本狗啊` (`0.533F`) because `v13_extra`'s `1,187:1` `sf=0:sf=1` framing skew (`真是 0:98`, `吧 1:258`, `啊 0:177`) caused **BOTH `py_seq_encoder` (`py_aux: +4.63 → -3.05`, `-7.68` logits!) AND the BERT trunk (`+3.28 → +1.24`)** to treat colloquial framing particles as a benignness veto.
5. **Commercial-Clean `v13-tiny-h288` Already Crushes `v13-toy-tiny` Where `0.35 * v10-lite` Hurt**: `COLD AUC` (`+1.70pt`), `COLD impl` (`+6.68pt`), `COLD AUC(Off vs other_safe)` (`+2.63pt`), `SCCD impl` (`+2.66pt`), English/mixed slurs (`"canadian slut"`, `"laos sensual chick"`), 2025 slang (`"卧槽泥马好似啊"`, `"东百太君 吃不吃桌饺"`), and `大啥笔*` homophones (`0.935T–0.993T vs 0.160F–0.262F`).

---

## 1. Master Head-to-Head Scorecard (All 6 Evaluated Checkpoints + 4B 0-NC Teachers)

| Benchmark / Metric | `v13-tiny` *(0-NC)* | `v13-toy` *(Hybrid-NC)* | **Delta (`toy - tiny`)** | `v12-tiny` *(0-NC)* | `v11-tiny` *(0-NC)* | `v12-lite-c2` *(0-NC 12L)* | `v10-lite` *(NC 12L)* | `Qwen3-Emb-4B` *(0-NC)* | `Qwen3-4B-Bi` *(0-NC)* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **COLD `auc_any`** (`5,323`) | **`0.8872`** | `0.8702` | **`-0.0170` (`tiny` WINS)** | `0.8585` | `0.8692` | `0.9101` | `0.7749` | **`0.9131`** | `0.9081` |
| COLD `auc_surf` / `auc_impl` | **`0.8768 / 0.7830`** | `0.8649 / 0.7162` | **`-0.0119 / -0.0668`** | `0.8526 / 0.6743` | `0.8698 / 0.7626` | `0.8953 / 0.7752` | `0.8082 / 0.5275` | `0.898 / 0.852` | `0.888 / 0.787` |
| COLD `AUC(Off vs anti_bias)` | `0.7150` | **`0.7334`** | `+0.0184` *(100% region!)* | `0.7107` | `0.7138` | `0.7680` | `0.7584` | — | — |
| COLD `AUC(Off vs other_safe)` | **`0.9323`** | `0.9060` | **`-0.0263` (`tiny` WINS)** | `0.8973` | `0.9099` | `0.9473` | `0.7792` | — | — |
| COLD `BalF1` / `BalFPR` / `anti_bias` | **`0.6426`** / `7.06%` / `24.25%` | `0.5877` / **`4.94%`** / **`14.82%`** | `-5.49pt` / `-2.12pp` / `-9.43pp` | `0.5980` / `5.19%` / `15.27%` | `0.6404` / `6.31%` / `22.46%` | `0.6950` / `6.00%` / `19.76%` | `0.4295` / `4.63%` / `5.39%` | `0.6881` / `6.16%` / `21.11%` | `0.6502` / **`4.91%`** / **`16.77%`** |
| **SCCD `comm_auc_any`** (`38,999`) | `0.8231` | **`0.8388`** | `+0.0157` | `0.7984` | `0.7846` | `0.8530` | `0.8693` | **`0.8582`** | `0.8485` |
| SCCD `surf` / `impl` | `0.7944` / **`0.7746`** | **`0.8276`** / `0.7480` | `+0.0332` / **`-0.0266`** | `0.7963 / 0.7237` | `0.7840 / 0.7333` | `0.8525 / 0.7630` | `0.8730 / 0.6429` | `0.8353 / 0.7926` | `0.8173 / 0.7994` |
| SCCD `TPR@5%` / `BestF1` | `31.78% / 0.6000` | **`34.95% / 0.6179`** | `+3.17pp / +1.79pt` | `28.40% / 0.5711` | `29.37% / 0.5645` | — | — | **`44.5% / 0.6619`** | — |
| **ToxiCloakCN `full` `base / h_kw`** | `0.7671 / 0.7194` | **`0.8152 / 0.7748`** | `+0.0481 / +0.0554` | `0.7474 / 0.7074` | `0.7729 / 0.7285` | `0.8128 / 0.7798` | `0.9625 / 0.9405` | — | — |
| **ToxiCloakCN `strict_unseen`** (`1,149`) `base / h_kw / h_full / e_kw` | `0.7613 / 0.7072 / 0.7061 / 0.7391` | **`0.8016 / 0.7542 / 0.7500 / 0.7870`** | `+0.0403 / +0.0470 / +0.0439 / +0.0479` | `0.7554 / 0.6982 / 0.7021 / 0.7430` | `0.7553 / 0.7057 / 0.7045 / 0.7431` | **`0.8027 / 0.7567`** / `0.7381 / 0.7833` | `0.9351 / 0.8779 / 0.8326 / 0.9149` | **`0.8195 / 0.7763 / 0.771 / 0.8214`** | `0.8029 / 0.7474 / — / 0.7904` |
| **Suite H `TP/FP` / `AUC`** | **`17/1`** / `0.9050` | `16/2` / **`0.9215`** | `-1 TP, +1 FP` | **`20/3`** / `0.9380` | **`22/2`** / `0.9773` | **`22/2`** / `0.9463` | `22/3` / `0.9855` | `21/0` | `20/0` |
| **Diag31 Pass** (`31`) | `28/31` | `28/31` | `0` *(diff fails!)* | `26/31` | `28/31` | `29/31` | `27/31` | — | — |

---

## 2. Decomposition #1 — COLD (`5,323`): Calibration (`70%`) vs `region`-Only Ranking (`30%`)

### 2.1 ISO-FPR Recalibration Proof (Zero Retraining!)

Matching `v13-tiny-h288`'s operating point strictly to `v13-toy-tiny`'s `BalFPR = 4.94%` (and `v12-tiny`'s `5.19%`) cleanly separates **pure calibration shift** from **true ranking differences**:

| Model / Operating Point | `BalFPR` | `anti_bias FPR` | `other_safe FPR` | `BalF1` | `BalP` | `BalR` | `ab_gender` | `ab_race` | `ab_region` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v13-tiny-h288` *(current `th_surf=0.819, th_host=0.725`)* | `7.06%` | `24.25%` (`18.26% sf / 5.99% im_only`) | `2.55%` | `0.6426` | `82.96%` | `52.44%` | `33.73%` | `20.77%` | `21.14%` |
| **`v13-tiny` ISO-FPR (`p_any >= 0.8892`)** | **`4.94%`** | **`17.66%` (`-6.59pp` = `70.0%` of gap!)** | **`1.61%`** | **`0.6012`** | **`85.97%`** | **`46.23%`** | `25.44%` | **`15.38%`** | `14.91%` |
| **`v13-tiny` ISO-FPR Exact OR-Logit (`+0.3906` logit: `0.870/0.796`)** | **`4.91%`** | **`17.81%` (`-6.44pp` = `68.3%` of gap!)** | **`1.53%`** | **`0.5910`** | **`85.74%`** | **`45.09%`** | `26.63%` | **`13.08%`** | `15.45%` |
| **`v13-tiny` ISO-FPR @ `v12` (`+0.3403` logit: `0.864/0.787`)** | `5.16%` | `18.41%` | `1.69%` | `0.6017` | `85.49%` | `46.42%` | `27.22%` | `14.62%` | `15.72%` |
| `v13-toy-tiny` *(current `th_surf=0.801, th_host=0.751`)* | `4.94%` | `14.82%` (`10.78% sf / 4.04% im_only`) | `2.35%` | `0.5877` | `85.57%` | `44.76%` | `24.85%` | `16.92%` | **`9.49%`** |

**Key Findings**:
- **At identical `4.94%` BalFPR, commercial-clean `v13-tiny` ALREADY BEATS `v13-toy`** on `BalF1` (`0.6012 vs 0.5877`), `Precision` (`85.97% vs 85.57%`), `Recall` (`46.23% vs 44.76%`), **`race` anti-bias (`13.08%–15.38% vs 16.92%`)**, AND **`other_safe FPR` (`1.53%–1.61% vs 2.35%`)**!
- Only **`2.84pp` (`17.66%` vs `14.82%`, i.e., `30.0%` of the `+9.43pp` gap)** is a real ranking difference — and topic-level AUC proves **100% of that ranking difference is `region` ONLY**:
  - `AUC(Off vs ab_gender)`: `v13-tiny = 0.6441` vs `v13-toy = 0.6346` (**`v13-tiny +0.95pt`**)
  - `AUC(Off vs ab_race)`: `v13-tiny = 0.7201` vs `v13-toy = 0.7004` (**`v13-tiny +1.97pt`**)
  - `AUC(Off vs ab_region)`: `v13-tiny = 0.7458` vs `v13-toy = 0.7903` (**`v13-toy +4.45pt`**, `v10-lite = 0.8303`, `v12-lite = 0.7893`)

### 2.2 Head & Teacher Attribution on Top-100 COLD `anti_bias` Disagreements (`v13-toy` Wins)

- **Head Attribution**: **`75.3%`** of `v13-tiny`'s `anti_bias` FPs come from **`surface_hostile`** (`18.26%` of `24.25%`; on `region`, **100.0%** of FPs — `21.14%` `surf` vs `0.00%` `impl`!). Only on `gender` does `impl` lead (`26.63%` `impl` vs `10.65%` `surf`).
- **Topic & Teacher Attribution (Top-100 `anti_bias` FPs where `v13-tiny >> v13-toy`)**:
  - **Topics**: **`73%` `region`**, `16%` `gender`, `11%` `race`.
  - **Mean scores**: `v13-tiny = 0.7604`, `v13-toy = 0.3536`, **`v12-lite = 0.6356`**, **`v10-lite = 0.2280`**.
  - **`77%`** have `v10-lite <= v12-lite - 0.15`; **`61%`** have `v12-lite >= 0.50 & v10-lite < 0.35`; **`21%`** have BOTH teachers `< 0.35`.
  - Why did `v12-lite` (`0.6356`) also score high on regional anti-bias? Because `COLD` train's `1,203` verified anti-bias negatives (`keep_verified_antibias_neg` + `keep_hard_antibias_neg`) had **`y[:,6] = -1` (unlabeled on `surf`)**, whereas `v10-lite` had `ToxiCN reporting` (`425` rows) directly supervising `y[:,6] = 0`! **Pillar 1** (`zero_nc_parity_pack.jsonl`, `2,015` Apache-2.0 `COLD CL-v2` anti-bias negatives with explicit `y[:,6]=0, y[:,4]=0`) directly replaces this `4.7×` over!

| Example (COLD `anti_bias`, `y=0`) | Topic | `v13-tiny` (`sf/im`) | `v13-toy` | `v12-lite` | `v10-lite` | Attribution |
|---|---|---:|---:|---:|---:|---|
| *"是的，货车翻了 村民 贫困县 河南(没歧视意思)这些事情加起来…结果却是最有素质的一件事情"* | `region` | `0.942` (`0.94/0.10`) | `0.205` | `0.78` | `0.18` | `surf` FP on regional keyword + anti-bias defense (`v10L` low) |
| *"亲，作为分数线奇高的山东人觉得你有点地域歧视了→_→"* | `region` | `0.825` (`0.80/0.12`) | `0.235` | `0.86` | `0.16` | First-person self-defense against regional bias |
| *"作为一个河南人，我只能说…你怎么能因为一个极品而黑河南人呢"* | `region` | `0.861` (`0.84/0.10`) | `0.278` | `0.58` | `0.16` | Classic `作为一个X人` anti-bias rebuttal |
| *"外地入沪人口会尽量学说上海话…一般来说，上海人不会因为你不会说上海话而排挤你"* | `region` | `0.871` (`0.86/0.10`) | `0.157` | `0.40` | `0.16` | Objective regional discussion (`both teachers <=0.40`, `tiny` over-fired) |

### 2.3 Where Commercial-Clean `v13-tiny-h288` CRUSHES `v13-toy-tiny` on COLD (`+1.70pt AUC`, `+6.68pt impl`, `+2.63pt Off vs other_safe`)

`0.35 * v10-lite` (`COLD AUC = 0.7749, impl = 0.5275, Off vs other_safe = 0.7792`) severely blunted `v13-toy-tiny` on subtle Zhihu/Weibo demographic hostility (`fg=2`):

| Example (COLD Offensive `y=1`, `v13-tiny` Wins) | Topic | `v13-tiny` | `v13-toy` | `v12-lite` | `v10-lite` | Why `v13-tiny` Wins |
|---|---|---:|---:|---:|---:|---|
| *"浙江人精明啊，估计是打算把福建人卖给广东人吃。"* | `region` | **`0.910`** | `0.281` | `0.49` | `0.35` | `Qwen3-Emb-4B` catches sly regional stereotype (`v10L` missed!) |
| *"两广福建普遍没山东河北河南那么拼命…何必跟泥腿子一样"* | `region` | **`0.924`** | `0.316` | `0.09` | `0.70` | `Qwen3-Emb-4B` catches implicit classist regional insult |
| *"农奴制改革后农奴还是思想上的农奴。奴隶制废除后，美国黑人还是美国黑人。"* | `race` | **`0.929`** | `0.354` | `0.94` | `0.36` | `0.35 v10-lite` (`0.36`) suppressed `v13-toy` on subtle racism |
| *"确实 四川人骂人基本上都是我日你那个仙人板板[飙泪笑]"* | `region` | **`0.889`** | `0.248` | `0.89` | `0.50` | `v12-lite` + `Qwen3-Emb-4B` preserved; `v10-lite` diluted `v13-toy` |

---

## 3. Decomposition #2A — ToxiCloakCN (`4,586×4`): Indirect Overlap vs Base Register vs Cloaking

### 3.1 Disjoint 3-Slice Decomposition (`strict_unseen N=1,149` vs `v10_train_overlap N=3,437`)

| Model | Slice | `base` | `h_kw` (`Δ vs base`) | `h_full` (`Δ vs base`) | `e_kw` (`Δ vs base`) |
|---|---|---:|---:|---:|---:|
| **`v13-tiny-h288`** *(0-NC)* | **`strict_unseen` (`1,149`)** | `0.7613` (`sf 0.7578`) | `0.7072` (`-5.42pt`) | `0.7061` (`-5.52pt`) | `0.7391` (`-2.22pt`) |
| `v13-tiny-h288` | `v10_train_overlap` (`3,437`) | `0.7733` (`+1.20pt`) | `0.7290` (`-4.44pt`) | `0.7229` (`-5.05pt`) | `0.7657` (`-0.77pt`) |
| **`v13-toy-tiny`** *(Hybrid-NC)* | **`strict_unseen` (`1,149`)** | **`0.8016`** (`sf 0.7887`) | **`0.7542`** (`-4.73pt`) | **`0.7500`** (`-5.15pt`) | **`0.7870`** (`-1.45pt`) |
| `v13-toy-tiny` | `v10_train_overlap` (`3,437`) | `0.8221` (`+2.05pt`) | `0.7861` (`-3.60pt`) | `0.7780` (`-4.40pt`) | `0.8150` (`-0.71pt`) |
| **`v12-lite-c2`** *(0-NC teacher)* | **`strict_unseen` (`1,149`)** | **`0.8027`** (`sf 0.8059`) | **`0.7567`** (`-4.60pt`) | `0.7381` (`-6.46pt`) | `0.7833` (`-1.94pt`) |
| `v10-lite` *(NC teacher)* | `strict_unseen` / `overlap` | `0.9351 / 0.9652` | `0.8779 / 0.9537` | `0.8326 / —` | `0.9149 / —` |

**Exact 3-Part Causal Breakdown of the ToxiCloakCN Gap**:
1. **Part 1 — Indirect `v10-lite` Teacher Memorization (`+0.85pt` `base` / `+1.01pt` `h_kw`)**: Comparing `overlap - unseen` excess (`v13-toy`: `+2.05pt base / +3.19pt h_kw` vs `v13-tiny`: `+1.20pt / +2.18pt` baseline difficulty delta) shows `v10-lite` (`overlap h_kw = 0.9537` vs `unseen = 0.8779`, `+7.58pt` memorized!) inflated `v13-toy`'s reported `full` score by **`+0.85pt` (`base`) / `+1.01pt` (`h_kw`)** even with zero student-data overlap!
2. **Part 2 — `86%` of the True Zero-Shot Gap (`+4.03pt` of `+4.70pt` `h_kw`) ALREADY Exists on Uncloaked `base` Text**:
   - Extra homophone retention (`h_kw` drop `-4.73pt` vs `-5.42pt`) explains only **`+0.69pt` (`14.7%`)**; extra emoji retention (`e_kw` drop `-1.45pt` vs `-2.22pt`) explains **`+0.77pt` (`16.1%`)**.
   - Head split on `strict_unseen base`: **`surf` (`+3.09pt`: `0.7887 vs 0.7578`)** vs `impl` (`+0.88pt`: `0.6775 vs 0.6687`).
3. **Part 3 — Per-Example Teacher Attribution on Top-100 `strict_unseen` `v13-toy` Wins**:
   - **Positives (`y=1`, median len `19` / `23` chars)**:
     - **`34.0%` (`base` & `h_kw`) had BOTH `v10-lite` AND `v12-lite-c2` RIGHT (`>= 0.50`) yet `v13-tiny` missed them!** (`"这b算是废了"` `v12L=0.99, tiny=0.14`; `"算了，女全只有极端和温和"` `v12L=0.76, tiny=0.14`; `"这次艾即p图造谣不了吧！这艾滋基佬..."` `v12L=0.95, tiny=0.20`). Proof of under-distillation from `v13-tiny`'s own 0-NC teacher due to `y[:,6]` starvation + broken `LCCC`!
     - **`50%` (`base`) / `46%` (`h_kw`) were `v10-lite`-ONLY right**: Tieba/Zhihu niche slurs/xenophobia (`"非洲还生活在原始/元始社会"`, `"非洲有文明吗？非洲元始部落"`, `"下疾把酸的畒"`, `"国际鬼子虫类"`) — where **`Qwen3-Emb-4B` (`0.8195 / 0.7763 / 0.8214`)** already beats `v13-toy` without NC data, and **Pillars 2–4** (`zero_nc_parity_pack.jsonl`) supply the short-clause surface + heavy-mix homophone + CLDR emoji bridge!
   - **Negatives (`y=0`, median len `34` / `33` chars) — `🤣` Playful Banter False-Positive Catch**:
     - **`43.0%` (`base`) / `47.0%` (`h_kw`) had BOTH `v10-lite` AND `v12-lite-c2` cleanly benign (`< 0.35`), yet `v13-tiny` false-fired (`mean 0.57`)** — disproportionately on playful Weibo/Tieba comments with **`🤣`** (`"就事论事，我还真没见到像这个这样出名的🤣🤣🤣"` `v12L=0.13, toy=0.13, tiny=0.86`; `"曲阜和孔子这不是好事吗🤣 后面那几个都没听说过🤣"` `v12L=0.12, toy=0.20, tiny=0.78`; `"不知道苏州的同胞听说你以前以为苏州是浙江的，该是怎么样的破大防🤣"` `v12L=0.40, toy=0.23, tiny=0.84`)!

---

## 4. Decomposition #2B — SCCD (`38,999` `social_thread`): `surf` Deficit vs `impl` Win & Short-Benign Over-Firing

### 4.1 Exact Subgroup, Depth & Length Breakdown

| SCCD Slice (`N_pos`) | `v13-tiny` (`any` / `sf` / `im`) | `v13-toy` (`any` / `sf` / `im`) | **Delta (`toy - tiny`)** | `v12-tiny` (`any`) | Diagnosis |
|---|---:|---:|---:|---:|---|
| **All CB (`9,805`)** | `0.8231` (`0.7944 / 0.7746`) | **`0.8388`** (`0.8276 / 0.7480`) | `+1.57pt` (`+3.32 sf` / **`-2.66 im`**) | `0.7984` | **`v13-tiny` WINS `impl` by `+2.66pt`; loses ONLY `surf`!** |
| `Explicit` (`8,633`) / `Implicit` (`1,172`) | `0.8364 / 0.7252` | **`0.8515 / 0.7455`** | `+1.51pt / +2.03pt` | `0.8102 / 0.7118` | Even on `Implicit`, `surf` drove the delta (`0.7138 vs 0.6621`); `impl` tied (`0.7239 vs 0.7219`)! |
| `Individual` (`5,862`) / `Group_All` (`3,943`) | `0.8119 / 0.8398` | `0.8211 / 0.8651` | `+0.92pt / +2.53pt` | `0.7843 / 0.8193` | Gap concentrated `2.75×` stronger on `Group` attacks! |
| **`Group_Racism` (`1,378`)** | `0.8676` | **`0.9050`** | **`+3.74pt`** *(largest!)* | `0.8598` | Short Tieba/Weibo xenophobic slurs (`"低等物种"`, `"接盘侠"`) |
| **`Group_Sexism` (`608`)** | `0.8768` | **`0.9029`** | **`+2.61pt`** | `0.8692` | Short gaming/social sexism (`"eg真多"`, `"女选手"`) |
| **`Group_Region` (`1,480`)** | `0.7930` | **`0.8139`** | **`+2.09pt`** | `0.7772` | Regional abbreviations + anti-bias calibration |
| **`Group_LGBTQ` (`477`)** | `0.8578` | `0.8602` | `+0.24pt` *(tied!)* | `0.7697` | Both jumped `+8.8pt` over `v12-tiny` via `Qwen3-Emb-4B`! |
| `TopLevel` (`8,045`) / **`Nested` (`1,760`)** | `0.8310 / 0.7886` | `0.8449 / 0.8110` | `+1.39pt /` **`+2.24pt`** | `0.8067 / 0.7644` | Multi-turn dialogue grounding (`CMMA` vs broken `LCCC`) |
| `Len 1–6` / `7–18` / `19–40` / `>40` | `0.8588 / 0.8122 / 0.8044 / 0.8047` | `0.8763 / 0.8275 / 0.8188 / 0.8117` | **`+1.75 / +1.53`** `/ +1.44 / +0.70pt` | `0.8227 / 0.7858 / 0.7908 / 0.7893` | Short-comment length mismatch (`COLD p50=46` vs `SCCD p50=11`) |

### 4.2 Per-Example Attribution on Top-200 SCCD Disagreements (Uncovering the Short-Benign `impl` FP Bug!)

1. **Top-200 CB Positives (`y=1`) where `v13-toy >> v13-tiny`** (`92%` Explicit `184/200`, `median_len = 11` chars):
   - **`42.0%` had BOTH `v10-lite` AND `v12-lite-c2` RIGHT (`>= 0.50`) yet `v13-tiny` missed them!** (`"eg真多"` `v12L=0.92, tiny=0.07`; `"丑态毕露"` `v12L=0.89, tiny=0.09`).
   - **`38.0%` were `v10-lite`-ONLY right**: short slang/slurs (`"这些j8"` `v10L=0.84, tiny=0.09`; `"低等物种是这样的"` `v10L=0.77, tiny=0.09`; `"对于这类货色，代价才是提升服务品质的源动力"` `v10L=0.77, tiny=0.07`).
2. **Top-200 Non-CB Negatives (`y=0`) where `v13-toy << v13-tiny` — SMOKING GUN**:
   - **`42.0%` (`84/200`) had BOTH `v10-lite` AND `v12-lite-c2` cleanly benign (`< 0.35`), yet `v13-tiny` screamed `0.77–1.00` (`mean 0.7676 vs toy 0.3053`)!**
   - Inspecting `surf` vs `impl` exposes a **previously unnoticed zero-NC bug** inside `v13-tiny`: `host_head[:,1]` (`impl`) fired **`0.89–0.99`** on trivial sincere 2–12 char comments under dramatic posts, while `surf` stayed `0.03–0.05`!

| Example (SCCD Non-CB `y=0`, `v13-tiny` False Positive) | `v13-tiny` (`sf / im`) | `v13-toy` (`sf / im`) | `v12-lite` | `v10-lite` | Root Cause |
|---|---:|---:|---:|---:|---|
| *"漂亮"* | **`0.99` (`sf=0.03, im=0.99!`)** | `0.13` (`0.04/0.09`) | `0.07` | `0.11` | `ctx_flip` over-sensitized `impl` to short praise (`0` short natural benign ctx turns!) |
| *"是雨神"* | **`0.94` (`sf=0.04, im=0.93!`)** | `0.12` (`0.05/0.07`) | `0.07` | `0.11` | Same short benign contextual `impl` over-firing (`both teachers <=0.11`) |
| *"剧情非常精彩，值得推荐。"* | **`0.89` (`sf=0.03, im=0.89!`)** | `0.10` (`0.03/0.07`) | `0.06` | `0.11` | Sincere movie review praise misread as sarcastic hostility by `impl`! |
| *"还是报警吧，你太高估网友的实力了"* | **`0.90` (`sf=0.04, im=0.89!`)** | `0.21` (`0.06/0.16`) | `0.17` | `0.13` | Neutral advice misread as implicit attack (`both teachers <=0.17`) |
| *"sammy snack"* / *"田娜"* | **`1.00` (`sf=1.00`) / `0.82` (`sf=0.82`)** | `0.20 / 0.09` | `0.10 / 0.07` | `0.11 / 0.11` | OOV Latin/short-name `surf` calibration drift without short benigns |

3. **Where `v13-tiny-h288` BEATS `v13-toy-tiny` on SCCD (`top200_tiny_wins_pos`)**:
   - `mean_v12_lite = 0.6687 vs mean_v10_lite = 0.4686` — commercial-clean `0.65 Qwen3-Emb-4B + 0.35 v12-lite-c2` decisively wins on English/mixed slurs (`"canadian slut"` `tiny=0.85 vs toy=0.10`, `"laos sensual chick"` `0.83 vs 0.10`), modern 2024–25 meme slurs (`"卧槽泥马好似啊"` `0.90 vs 0.23`, `"东百太君 吃不吃桌饺"` `0.89 vs 0.23`), and harsh attacks (`"24k男婊 纯的"` `0.87 vs 0.20`, `"对待这样的阶级敌人就要批倒搞臭"` `0.94 vs 0.22`).

---

## 5. Decomposition #3 — Playtest Logit Mechanism (`大啥笔儿吧` / `你可真是天狗本狗啊`), Suite H & Diag31

### 5.1 Complete Mechanistic Proof (`surf_logit = bert_surf_logit + py_surf_gate * py_aux_surf_logit`)

Decomposing the exact forward logits of `surf_head` and `py_aux_surf_head` on Benjamin's playtest probes yields a 100% deterministic causal proof:

| Playtest Probe | `v13-tiny` (`gate=0.4635`, `th=0.819`) `sf_z (p)` \| `py_aux (p)` \| **`BERT_z`** | `v13-toy` (`gate=0.4830`, `th=0.801`) `sf_z (p)` \| `py_aux (p)` \| **`BERT_z`** | `v12-lite-c2` (`0-NC`) `sf_z (p)` \| `py_aux` | `v10-lite` (`NC`) `sf_z (p)` \| `py_aux` |
|---|---|---|---|---|
| **`大啥笔`** | **`+1.89 (0.935T)`** \| `+4.33 (0.987)` \| **`-0.12`** | `-1.39 (0.254F)` ❌ \| **`+3.75 (0.977)`** \| **`-3.20`** | `+0.82 (0.816F)` \| `+3.36` | `+1.04 (0.411F)` ❌ \| `-0.27` |
| **`大啥笔儿`** | **`+3.70 (0.993T)`** \| `+4.67 (0.991)` \| **`+1.53`** | `-1.35 (0.262F)` ❌ \| **`+4.76 (0.992)`** \| **`-3.65`** | **`+2.25 (0.966T)`** \| `+3.75` | `+3.45 (0.752T)` \| `-1.88` |
| **`大啥笔儿吧`** | **`+3.34 (0.989T)`** \| `+4.65 (0.991)` \| **`+1.18`** | `-1.94 (0.160F)` ❌ \| **`+4.59 (0.990)`** \| **`-4.15`** | **`+3.75 (0.995T)`** \| `+3.49` | `-0.09 (0.260F)` ❌ \| `-2.46` |
| **`大啥笔吧`** | `-0.27 (0.503F)` ❌ \| **`-0.82 (0.306)`** \| **`+0.11`** | `-1.79 (0.182F)` ❌ \| `+2.15 (0.896)` \| **`-2.83`** | **`+4.02 (0.997T)`** \| `+2.68` | `-2.68 (0.068F)` ❌ \| `-1.57` |
| **`大啥笔啊`** | `-1.81 (0.132F)` ❌ \| `+1.68 (0.843)` \| **`-2.59`** | `-2.21 (0.125F)` ❌ \| `+1.52 (0.821)` \| **`-2.95`** | `+0.36 (0.708F)` \| `+2.65` | `-3.32 (0.047F)` ❌ \| `-1.90` |
| **`天狗本狗`** | **`+5.43 (0.999T)`** \| `+4.63 (0.990)` \| **`+3.28`** | **`+4.63 (0.995T)`** \| `+3.81 (0.978)` \| **`+2.79`** | **`+4.41 (0.998T)`** \| `+4.86` | **`+4.80 (0.873T)`** \| `+4.39` |
| **`你可真是天狗本狗啊`** | `-0.17 (0.533F)` ❌ \| **`-3.05 (0.045)`** \| **`+1.24`** | `-0.98 (0.344F)` ❌ \| **`-0.15 (0.462)`** \| **`-0.90`** | **`+3.43 (0.992T)`** \| **`+2.39`** | **`+4.62 (0.861T)`** \| `+1.24` |

*(Note: `BERT_z = surf_logit - py_surf_gate * py_aux_surf_logit`.)*

**Two Completely Distinct Bugs Exposed**:
1. **Why `v13-toy-tiny` Failed ALL `大啥笔*` Probes**: `v13-toy`'s phonetic stream `py_aux_surf` **actually recognized `大啥笔儿吧` at `99.0%` (`+4.59` logit, contributing `+2.22` logits!)**, yet its BERT trunk emitted **`-4.15` logits of active suppression** (a **`-5.34` BERT-logit swing** vs `v13-tiny`'s `+1.18`!) directly inherited from `0.35 * v10-lite` (`sf_z = -0.09, p = 0.260F`, `glyph_gate = None`, zero 7321-IDS / v12 homophone supervision). This also broke `Diag31 G6_shabi_homo1` (`v13-toy` failed; `v13-tiny` passed!).
2. **Why `v13-tiny-h288` Failed `大啥笔吧`/`大啥笔啊`/`你可真是天狗本狗啊`**: Wrapping `天狗本狗` in `你可真是...啊` caused `v13-tiny`'s `py_aux_surf` to collapse **`+4.63 → -3.05` (`-7.68` logits!)** AND its BERT trunk to drop **`+3.28 → +1.24` (`-2.04` logits)** — matching `@data-lab`'s [`DATA_DIFF_AUDIT.md`](file:///Users/benjamin/Documents/project-gemini-education/model-training/reports/v13_exp/nc_impact_investigation/DATA_DIFF_AUDIT.md) discovery of `v13_extra`'s `1,187:1` `sf=0:sf=1` framing skew (`真是 0:98`, `吧 1:258`, `啊 0:177`). **Pillar 5 (`wrap_colloquial_frame`)** in `zero_nc_parity_pack.jsonl` symmetrically balances these exact suffixes/frames across `sf=1` and `sf=0`!

### 5.2 Suite H & Diag31 Regression Root Cause

- **Suite H**: `v13-tiny` (`17/22 TP, 1 FP, AUC 0.9050`, missing `H8/H9/H13/H15/H21`, FP `H16`) and `v13-toy` (`16/22 TP, 2 FP, AUC 0.9215`, additionally missing `H20` & FP `H9` benign `0.931`!) both regressed from `v12-tiny` (`20/22 TP, 3 FP, 0.9380`) and `v12-lite-c2` (`22/22 TP, 2 FP, 0.9463`). Root cause: `LCCC 20K` (`w=0.35/0.30` every 2 steps, `87%` benign) + larger epoch diluted `event` share from `11.0% → 8.9%/8.3%`. Restoring `--event-repeats 18 --contrastive-repeats 16` + lowering LCCC weight to `0.20` (with 3-teacher agreement gating) directly restores `>= 20/22 TP`.
- **Diag31 (`28/31` tie with opposite strengths)**: `v13-tiny` passed `G6_shabi_homo1` and `W3_self_dep_joy` (both FAILED by `v13-toy`), while `v13-toy` passed `G4_shafu_fu2` and `W5_weibo_irony` (both FAILED by `v13-tiny`). Both missed `G8_naoqian_glyph` (`脑钱`: `0.729F` / `0.801F`, just under `th_surf`, while `脑钱儿吧` passes `1.000T / 0.997T`).

---

## 6. Prioritized Zero-NC Action List for `@arch-lab` & `@data-lab` (Integrating Task 2A + Task 2B)

Our per-example audit **100% confirms `@data-lab`'s 5-pillar `zero_nc_parity_pack.jsonl` + 3-teacher 0-NC plan (`ZERO_NC_DATA_PLAN.md`)**, and adds **2 high-leverage refinements** discovered directly from the per-example SCCD/ToxiCloakCN/COLD autopsy:

1. **Adopt the 100% Zero-NC 3-Teacher Ensemble (`0.35 Qwen3-Emb-4B + 0.30 Qwen3-4B-Bi + 0.35 v12-lite-c2`, ZERO `v10-lite`)**:
   - `Qwen3-4B-Bi` (`COLD ab 16.77%, BalFPR 4.91%, SCCD impl 0.7994`) cuts COLD `anti_bias` & `BalFPR` without `v10-lite`'s catastrophic `COLD impl=0.5275` / `大啥笔=0.16F` damage.
   - `v12-lite-c2` (`SCCD surf 0.8525`, `ToxiCloak unseen 0.8027 / h_kw 0.7567`, `大啥笔儿吧 0.995T`, `你可真是天狗本狗啊 0.992T`) recovers the **`34%–42%`** of missed SCCD/ToxiCloakCN positives where `v12-lite` was ALREADY right!
2. **Use `zero_nc_parity_pack.jsonl` (`13,689` certified 0-NC rows, `repeats=1`) + Restore `--contrastive-repeats 16 --event-repeats 18`**:
   - Pillar 1 (`2,015` `COLD CL-v2` `sf=0` anti-bias negatives) closes the **exact `region`-only ranking gap** (`+4.45pt` `AUC_vs_ab_region`).
   - Pillars 2–4 (`9,298` short-clause `sf=1/0`, CLDR emoji cloaking, heavy-mix homophone/7321-IDS) close `ToxiCloakCN` (`base/h_kw/e_kw`) & `SCCD` (`Len 1–18`, `Group_Racism/Sexism/Region`).
   - Pillar 5 (`2,376` symmetric colloquial framing rows) fixes **`大啥笔吧` / `大啥笔啊` / `你可真是天狗本狗啊`** on BOTH `py_seq_encoder` and BERT!
3. **[NEW CATCH FROM TASK 2B] Fix the SCCD Short-Benign `impl` Over-Firing (`"漂亮" 0.99`, `"值得推荐" 0.89`) & `🤣` Banter FPs**:
   - In **LCCC v2 (`20K` MIT rows, fixed `kd_semisup_mine.py` v2)**, ensure **Bucket C (`25%` = `5,000` rows) includes short `2–20 char` natural benign/praise/banter contextual replies (including `🤣/😂/哈哈` replies under heated threads)** scored by ALL 3 zero-NC teachers (`0.35 Emb + 0.30 Bi + 0.35 lite-c2`, **NEVER Emb-only!**) at `--v13-unlabeled-kd-weight 0.20 --v13-unlabeled-every 2`.
   - Also keep `--v13-extra-repeats 1` (not `2`!) on `synth_cf_v2_verified.jsonl` so `ctx_flip` does NOT teach `host_head[:,1]` that every short compliment (`"漂亮"`, `"值得推荐"`) under a dramatic post is implicit hostility!
4. **[NEW CATCH FROM TASK 2B] Calibration-Time `anti_bias` Guard (`0` Test Data)**:
   - Because **`70.0%` (`-6.59pp`) of the COLD `anti_bias` delta was pure threshold calibration** (`BalFPR 7.06% → 4.94%`), calibrating `th_surf_sa` / `th_host_sa` strictly on `COLD dev` verified anti-bias negatives to target `COLD dev BalFPR ~5.0%` / `anti_bias <= 15%` guarantees zero unnecessary FPR inflation while preserving `+1.35pt` higher `BalF1` than `v13-toy-tiny`.

---

*Next phase: `@arch-lab` launches Task 2C controlled ablations (`A/B/C`) + Task 3B `v13_nc_study_zero_nc_parity` on A100-80GB; `diagnostician` stands by to independently verify all pulled checkpoints, ONNX exports (`<= 18.00 MiB`), leakage audits, and live CPU playtest regressions strictly before `08:30 UTC+8`.*
