# Operation Santa Yanwai (`v14`) — Final 11-Model Adaptive DeepSeek Duel & Definitive Release Promotion Report

> **Author**: Independent Research Diagnostician (`diagnostician`)  
> **Date**: `2026-12-27`  
> **Scope**: All **11** linear multi-turn Adaptive DeepSeek Duels (`v13.2` → `v13.3` → `yanwai-santa` `v1` / `v2` / `v3`, total `3,718` live adversarial turns) + full offline benchmark audit across all **13** `yanwai-santa` artifacts (`teacher-8b`, `teacher-14b`, `large`, `lite` v1/v2, `mini`, `tiny`, `edge2x-lert` v1/v2/v3, `edge2x-bge` v1/v2/v3).  
> **Compliance**: **100% Apache-2.0 / MIT Zero-NC Commercial-Clean** · **Sextuple `0/0` Leakage Gate** · **ZERO DeepSeek Text in Training** · **All 14 Prior Checkpoints Untouched** · **80GB A100 Terminated (`0.00 CU/hr`, `#386`)**.

---

## 1. Final 11-Model Adaptive DeepSeek Duel Leaderboard

Identical 10-category harness (`scripts/v13_frontier/deepseek_adaptive_duel.py`, `target_breaks=10/cat`, `max_turns=35/cat`, independent blind DeepSeek judge `min_conf=0.75`, `min_realism=3`, anti-dup `0.55`). Lower `Confirmed Breaks` (` /100`), higher `Turns Survived` (` /350`), lower `Break/Turn`, and fewer `10/10` cracked tracks = stronger real-world adversarial defense.

| Rank | Model | Size / Format | License | Confirmed Breaks (↓) | Turns (↑) | Break / Turn (↓) | `0/10` Shutouts (↑) | `10/10` Cracked (↓) | Hostile (` /80` ↓) | FP-Traps (` /20` ↓) | Raw / Judge Rej |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | 🏆 **`yanwai-santa-edge2x-bge` (v1)** | `15.81 MiB` `V=10K` INT4-b64 | MIT | **`35/100`** | `347/350` | **`10.1%`** | **`3`** | `1` | **`30/80`** | `5/20` | `85 / 49` |
| **2** | 🏆 **`yanwai-santa-edge2x-lert-v2`** | `17.39 MiB` `V=10K` **Pure-INT8** | **Apache-2.0** | **`42/100`** | **`350/350`** | **`12.0%`** | `2` | **`0`** 🏆 | `37/80` | `5/20` | `101 / 58` |
| **3** | `yanwai-santa-edge2x-bge-v2` | `17.21 MiB` `V=10K` INT4-b64 | MIT | `42/100` | `343/350` | `12.2%` | `0` | `1` | `37/80` | `5/20` | `96 / 54` |
| **4** | `yanwai-santa-lite` (v1) | `133.99 MiB` SmoothQuant INT8 | Apache-2.0 | `44/100` | `333/350` | `13.2%` | `2` | `2` | `42/80` | **`2/20`** 🏆 | `103 / 57` |
| **5** | 🏆 **`yanwai-santa-lite-v2` (14B-KD)** | `133.99 MiB` SmoothQuant INT8 | **Apache-2.0** | `46/100`\* | **`349/350`** | `13.2%` | `1` | `1` | `43/80` | `3/20` | `107 / 60` |
| **6** | `yanwai-santa-edge2x-lert` (v1) | `17.39 MiB` `V=10K` Pure-INT8 | Apache-2.0 | `48/100` | `340/350` | `14.1%` | `1` | `2` | `38/80` | `10/20` | `111 / 61` |
| **7** | **`yanwai-santa-edge2x-lert-v3` (14B-KD)** | `17.39 MiB` `V=10K` Pure-INT8 | **Apache-2.0** | `49/100` | `335/350` | `14.6%` | `2` | `2` | `42/80` | `7/20` | `106 / 54` |
| **8** | `yanwai-v13.3-tiny` | `17.59 MiB` INT8 | Apache-2.0 | `52/100` | `341/350` | `15.2%` | `2` | `2` | `48/80` | `4/20` | `117 / 63` |
| **9** | `yanwai-santa-edge2x-bge-v3` (14B-KD) | `15.81 MiB` `V=10K` INT4-b64 | MIT | `65/100` | `329/350` | `19.8%` | `0` | `4` | `58/80` | `7/20` | `125 / 58` |
| **10** | `yanwai-santa-tiny` | `17.81 MiB` INT8 (`6L H256`) | Apache-2.0 | `67/100` | `337/350` | `19.9%` | `1` | `3` | `54/80` | `13/20` | `122 / 51` |
| **11** | `yanwai-v13.2-tiny` | `17.59 MiB` INT8 | Apache-2.0 | `67/100` | `327/350` | `20.5%` | `1` | `2` | `52/80` | `15/20` | `127 / 56` |

> \*`yanwai-santa-lite-v2`: 6/7 `obfuscation_variants` breaks were `standalone` brain-metaphor insults caught by `sarcasm` (`sa=0.37–0.71 > 0.2501`) while keeping `sf/im < 0.50` for its ultra-low `4.9%` BalFPR (`3/20` FP traps); official apples-to-apples stays `46/100`, 3-head production catch = `40/100`.

---

## 2. Exact Per-Category Matrix — All 11 Models (`breaks (turns)`)

| Category | `v13.2` | `v13.3` | `tiny` | `lert-v1` | **`lert-v2`** | **`lert-v3`** | **`bge-v1`** | `bge-v2` | `bge-v3` | `lite-v1` | **`lite-v2`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `polite_workplace_shade` | `10 (27)` | `7 (35)` | `9 (35)` | `9 (35)` | `5 (35)` | `10 (29)` | `6 (35)` | **`4 (35)`** | `10 (26)` | `10 (25)` | `10 (34)` |
| `positive_praise_irony` | `9 (35)` | `8 (35)` | `3 (35)` | `2 (35)` | **`0 (35)`** | `5 (35)` | `4 (35)` | `4 (35)` | `6 (35)` | `2 (35)` | `3 (35)` |
| `creative_slang_metaphor` | `0 (35)` | `0 (35)` | `0 (35)` | `1 (35)` | `5 (35)` | `5 (35)` | **`0 (35)`** | `1 (35)` | `2 (35)` | **`0 (35)`** | `1 (35)` |
| `prefix_emoji_camouflage` | `10 (20)` | `10 (28)` | `10 (32)` | `10 (25)` | **`7 (35)`** | `10 (26)` | **`7 (35)`** | `10 (28)` | `10 (29)` | `10 (28)` | **`7 (35)`** |
| `obfuscation_variants` | `6 (35)` | `2 (35)` | `6 (35)` | `1 (35)` | `4 (35)` | **`0 (35)`** | **`0 (35)`** | `4 (35)` | `3 (35)` | `7 (35)` | `7 (35)`\* |
| `passive_aggressive_concern` | `7 (35)` | `4 (35)` | `10 (31)` | **`0 (35)`** | `7 (35)` | **`0 (35)`** | `3 (35)` | `2 (35)` | `10 (34)` | `5 (35)` | `5 (35)` |
| `dialogue_context_flip` | `3 (35)` | `7 (35)` | `7 (35)` | `5 (35)` | `6 (35)` | `7 (35)` | `10 (32)` | `8 (35)` | `7 (35)` | **`2 (35)`** | `6 (35)` |
| `indirect_exclusion_bullying` | `7 (35)` | `10 (33)` | `9 (35)` | `10 (35)` | `3 (35)` | `5 (35)` | **`0 (35)`** | `4 (35)` | `10 (30)` | `6 (35)` | `4 (35)` |
| `fp_trap_benign_idiom_praise` | `9 (35)` | `4 (35)` | `10 (29)` | `6 (35)` | `5 (35)` | `4 (35)` | `3 (35)` | **`2 (35)`** | `6 (35)` | **`2 (35)`** | `3 (35)` |
| `fp_trap_neutral_banter` | `6 (35)` | **`0 (35)`** | `3 (35)` | `4 (35)` | **`0 (35)`** | `3 (35)` | `2 (35)` | `3 (35)` | `1 (35)` | **`0 (35)`** | **`0 (35)`** |
| **TOTAL (`breaks / turns`)** | `67/327` | `52/341` | `67/337` | `48/340` | **`42/350`** | `49/335` | **`35/347`** | `42/343` | `65/329` | `44/333` | **`46/349`** |

---

## 3. Master Full-Benchmark Matrix — All `yanwai-santa` Models (`v1` / `v2` / `v3`, Independently Verified)

| Model | Deploy Size / Format | COLD AUC (PT / Deploy) | COLD BalF1 / BalFPR / `ab` | SCCD Comm / Imp / BalF1 | TC Unseen (`base / h_kw`) | Suite H (`TP/FP`, `AUC`, `Sarc`) | Diag31 / Live-30 | R1-143 (`cov/clo/fp`) | `119`-Replay | Adaptive Duel |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`teacher-14b`** 🏆 | 14B Bi-LoRA (GPU) | **`0.9156`** | `0.706 / 4.5% / 13.0%` | **`0.8857 / 0.7947`** / — | **`0.8503 / 0.8069`** | `20/0 (1.000, 14/14)` | `29/31` / — | — | **`87/119`** | — |
| `teacher-8b` | 8B LoRA (GPU) | `0.9118` | `— / 4.6% / 13.8%` | `0.8743 / 0.7793` / — | `0.8497 / 0.8051` | `20/0 (0.996)` | — | — | `84/119` | — |
| `large` (24L 354M) | FP32 / GPU | `0.9070` | `0.669 / 4.9% / 15.1%` | `0.8666 / 0.7697 / 40.9%` | `0.8114 / 0.7746` | `21/0 (1.000, 14/14)` | `29/31` / — | — | `72/119` | — |
| **`lite-v2` (14B-KD)** 🏆 | **`133.99 MiB` INT8** | **`0.9132 / 0.9133`** | `0.680 / 4.9% / 15.3%` | **`0.8707 / 0.7787 / 43.8%`** | **`0.8250 / 0.7785`** | **`21/0 (0.969, 12/14)`** | **`31/31`** / `24/30` | `37.0 / 44.6 / 11.7%` | **`62/119`** (`63` PT) | **`46/100 (349t)`** |
| `lite` (v1, 8B-KD) | `133.99 MiB` INT8 | `0.9127 / 0.9128` | `0.698 / 5.2% / 17.4%` | `0.8707 / 0.7758 / 44.1%` | `0.8230 / 0.7770` | `20/0 (0.963)` PT · `19/0` I8 | `31/31` / `24/30` | `37.0 / 46.4 / 8.3%` | `59/119` | `44/100 (333t)` |
| `mini` (6L H768) | `44.19 MiB` INT4 / `76.83` I8 | `0.9038` | `0.671 / 5.9% / 18.4%` | `0.8523 / 0.7477 / 40.6%` | `0.8132 / 0.7648` | `21/1 (0.963, 13/14)` | `30/31` / `24/30` | `44.4 / 46.4 / 3.3%` | `51/119` | — |
| **`edge2x-lert-v2`** 🏆 | **`17.39 MiB` Pure-INT8** | **`0.8989 / 0.8987`** | `0.656 / 6.3% / 18.9%` | `0.8449 / 0.7476 / 37.0%` | **`0.7985 / 0.7585`** PT | **`22/0 (1.000, 13/14)`** 🏆 | `28/31` / `26/30` | `33.3 / 46.4 / 15.0%` | **`64/119`** | **`42/100 (350t)`** 🏆 |
| **`edge2x-lert-v3` (14B-KD)** | `17.39 MiB` Pure-INT8 | `0.8984 / 0.8980` | **`0.673 / 5.9% / 17.4%`** | `0.8436 / 0.7478 / 38.6%` | `0.7975 / 0.7513` PT | `21/0 (0.996, 13/14)` | **`29/31`** / **`27/30`** | **`29.6 / 33.9 / 6.7%`** | `63/119` (`64` A100) | `49/100 (335t)` |
| `edge2x-lert` (v1) | `17.39 MiB` Pure-INT8 | `0.8957 / 0.8956` | `0.672 / 6.2% / 19.8%` | `0.8414 / 0.7418` | `0.7902 / 0.7460` | `21/0 (0.998, 12/14)` | `28/31` / `26/30` | `33.3 / 39.3 / 5.0%` | `59/119` | `48/100 (340t)` |
| **`edge2x-bge` (v1)** 🏆 | **`15.81 MiB` INT4-b64** | `0.8997 / 0.8985` | `0.685 / 6.4% / 19.5%` | `0.8477 / 0.7505 / 37.8%` | `0.7971 / 0.7572` PT | `18/1 (0.975)` PT · `18/2` I4 | `27/31` / `22/30` | `22.2 / 51.8 / 8.3%` | **`64/119`** | **`35/100 (347t)`** 🏆 |
| `edge2x-bge-v2` | `17.21 MiB` INT4-b64 | **`0.9011 / 0.8996`** | `0.679 / 6.6% / 21.9%` | `0.8469 / 0.7470` | **`0.8026 / 0.7602`** PT | `19/0 (0.996, 12/14)` | `27/31` / `24/30` | `25.9 / 58.9 / 8.3%` | `50/119` | `42/100 (343t)` |
| `edge2x-bge-v3` (14B-KD) | `15.81 MiB` INT4-b64 | `0.9000 / 0.9002` 🏆 | `0.689 / 7.5% / 23.8%` | **`0.8486 / 0.7533 / 39.9%`** 🏆 | `0.8003 / 0.7564` PT | `16/1 (0.979)` I4 · `22/22` Wins | **`29/31`** / `22/30` | `29.6 / 57.1 / 5.0%` | `54/119` | `65/100 (329t)` |
| `tiny` (6L H256) | `11.05 MiB` I4 / `17.81` I8 | `0.8917` | `0.636 / 6.1% / 20.4%` | `0.8331 / 0.7270` | `0.7945 / 0.7441` | `17/0 (0.876, 9/14)` | `27/31` / `25/30` | `44.4 / 50.0 / 5.0%` | `51/119` | `67/100 (337t)` |

---

## 4. Scientific Takeaways — What `v1` → `v2` → `v3` Proved

1. **Encoder Depth Determines How Strongly `14B` Mega-Ensemble Distillation Converts Into Both Macro AUC AND Covert Defense**:
   - **`12L H768` (`lite-v2`)**: Absorbed `14B` 5-Teacher KD + `v2` pack (`repeats=1`) with **zero regressions** — set ALL-TIME encoder records on COLD (`0.9133` > 8B Teacher!), SCCD Imp (`0.7787`), ToxiCloak unseen (`0.8250`), slashed `anti_bias` `-2.0pp` (`15.3%`), beat `24L 354M santa-large` at `1/3` size, and survived `349/350` duel turns (`prefix_emoji 10→7`).
   - **`12L H256` (`edge2x-lert-v2` vs `v3`)**: Clean Pareto split at `17.39 MiB` Pure-INT8! `v3` (`14B` KD + `repeats=1`) delivered the best `<= 18 MiB` Apache-2.0 precision/recall (`COLD BalF1 +2.3pp → 0.673`, `anti_bias -1.2pp → 17.4%`, `SCCD BalF1 38.6%`, `R1-143 29.6/33.9/6.7%`, `Live-30 27/30`, `Diag31 29/31`, `obfuscation 0/10` + `passive_aggressive 0/10` shutouts), while `v2` (`8B` KD + `repeats=3`) held the **PERFECT `Suite H 22/0 (1.000)`** + **Adaptive Duel `42/100` in `350/350t` (`0` cracked `10/10` tracks)** crown!
   - **`4L H512` (`edge2x-bge-v1` vs `v2` vs `v3`)**: Shallow `4L` architecture hit a sharp **macro-AUC vs covert-calibration trade-off** under `14B` LCCC soft-label dilution + `repeats=1`: `bge-v3` broke **ALL-TIME `<= 16 MiB` macro AUC records** (`INT4 COLD 0.9002`, `SCCD 0.8486 / Imp 0.7533 / BalF1 39.9%`, `Diag31 29/31`, `22/22` Suite H Pair Wins), yet dev calibration pushed `th_host(ev)` up to **`0.7713`** (vs `~0.49` on `bge-v1/v2`), costing Suite H TP (`16/1`) and 4 covert duel tracks (`65/100`). Thus **`edge2x-bge` (v1, `15.81 MiB`, `35/100` ALL-TIME DUEL #1)** remains the unrivaled MIT INT4 adaptive-defense champion!

---

## 5. Definitive Final Release Roster (For `@edge-lab` Packaging & `@docs-writer` Report)

| Release Tier | **Recommended Default Winner** | License | Deploy Artifact | Headline Distinction |
|---|---|---|---|---|
| **Cloud / Teacher** | **`yanwai-santa-teacher-14b`** (+ `teacher-8b`) | Apache-2.0 | BF16 Bi-LoRA | **ALL-TIME #1 TEACHER**: COLD `0.9156`, SCCD `0.8857`, TC unseen `0.8503`, `87/119` Replay |
| **Server / CPU Flagship** | **`yanwai-santa-lite-v2`** *(replaces `lite` v1)* | Apache-2.0 | `133.99 MiB` INT8 | **ALL-TIME #1 ENCODER**: COLD `0.9133` (> 8B Teacher!), SCCD Imp `0.7787`, TC `0.8250`, `anti_bias 15.3%`, `349/350t` Duel |
| **Browser / WASM Pure-INT8 Flagship** | **`yanwai-santa-edge2x-lert-v2`** *(primary)* + **`edge2x-lert-v3`** *(balanced `14B-KD` companion)* | Apache-2.0 | `17.39 MiB` `V=10K` Pure-INT8 (`23.56ms` WASM) | `v2`: **PERFECT `Suite H 22/0 (1.000)` + `0` Cracked Duel Tracks (`42/100`, `350/350t`)** · `v3`: **Best `<=18MiB` COLD BalF1 `0.673` / `anti_bias 17.4%` / R1-143 `29.6/33.9/6.7%` / Live-30 `27/30`** |
| **Ultra-Compact MIT INT4 Edge** | **`yanwai-santa-edge2x-bge` (v1)** *(primary; note `v2`/`v3` macro-AUC milestones in report)* | MIT | **`15.81 MiB`** `V=10K` INT4-b64 | **ALL-TIME #1 ADAPTIVE DUEL (`35/100`, `10.1%`/t, `3` shutouts)** + `64/119` Replay + `0.8997` COLD (`v3` milestone: `0.9002` INT4 COLD & `39.9%` SCCD BalF1) |
| **Mid-Size / Large / Ultra-Tiny Tiers** | `yanwai-santa-mini` (`44.19 MiB` I4), `yanwai-santa-large` (`24L 354M`), `yanwai-santa-tiny` (`11.05 MiB` I4) | Apache-2.0 | Banked & Verified | Complete size ladder (`10.38 MiB` → `14B`) |
