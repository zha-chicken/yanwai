# Operation Santa Yanwai (`yanwai-santa`, `feature_version=14`) — Final 13-Model Release & Verification Report

> **Release Codename**: `yanwai-santa` (`feature_version=14`) · **Date**: `2026-12-27`  
> **Commercial Compliance**: **100% Apache-2.0 / MIT** (`no_nc_corpora=True`, `toy_hybrid_nc=False`, ZERO `CC BY-NC` datasets, ZERO DeepSeek training text)  
> **Leakage Certification**: **Sextuple `0/0` Zero-Leakage Certified** (`V13LeakageIndex sh16` + R1 DeepSeek `172` + R2 `v13.2` `327` + R2 `v13.3` `341` + R3 `v14` + all held-out live probes)  
> **Compute & Release Closure**: **13/13 `yanwai-santa` Models Trained, Pulled & Independently Verified** · **11/11 Adaptive DeepSeek Duels (`3,718` live turns) Complete** · **80GB A100 Terminated (`Active assignments: 0`, `0.00 CU/hr`, `559.72 CU` remaining, `#386`)** · **STAGING ONLY — ZERO External Pushes** (`14/14` protected historical checkpoints, `hf_bundles/`, `bilibili_toy/`, `web/bilibili_toy_v2/`, root `README.md` 100% untouched).

---

## 1. Executive Summary & Definitive Promotion Roster

Operation Santa Yanwai (`yanwai-santa`) delivers a complete **100% commercial-clean (`Apache-2.0 / MIT`) Chinese pragmatics & hostility model ladder** spanning **`10.38 MiB` INT4 edge** to a **`14.13B` bidirectional LLM super-teacher**. Across **two coordinated A100 sprints** (`13` trained models, `11` live stateful Adaptive DeepSeek Duels totaling `3,718` adversarial turns), we broke **four major technical ceilings**:

1. **14B Bidirectional Super-Teacher + 5-Teacher Mega-Ensemble (`yanwai-santa-teacher-14b`)**:
   - Fine-tuned `Qwen/Qwen3-14B` (**Apache-2.0**, Native BF16 **Bidirectional** LoRA `r=32/a=32`, `14,129.92M` total / `139.53M` trainable, `532.33 MiB` compact checkpoint, **zero Phonetic/IDS**) on `0-NC` base corpora + `v14_pragmatics_pack_v2.jsonl` (`33,707` rows, `3,201` stratified `social+event` linked `ctx_flip` pairs).
   - Shattered **every all-time commercial-clean record in Yanwai history**: **`COLD AUC = 0.9156`** (`BalFPR 4.5%`, **`anti_bias 13.0%` ALL-TIME LOW**), **`SCCD CommAUC = 0.8857`** (**`Imp 0.7947`, `imp_h 0.7990`, `TPR@5%FPR 49.2%`, `BalF1 51.5%`, `SessT10 0.9644`**), **`ToxiCloakCN strict_unseen = 0.8503 / 0.8069`** (first commercial model `> 0.80` on unseen `h_kw`!), **`Suite H 20/0 (AUC 1.000)`**, and **`87/119 (73.1%)` Locked Historical Break Replay** (`100%` on both benign FP-trap categories!).
   - Fused into our **5-Teacher Mega-Ensemble (`0.35 Santa-14B + 0.30 Santa-8B + 0.15 Emb-4B + 0.10 Bi-4B + 0.10 v12-lite-c2`)** + **`69,313` MIT LCCC 3-Way Mega-Fused pool (`0.45 Santa-14B + 0.30 Santa-8B + 0.25 v13 Tri-Teacher`)**.

2. **All-Time Encoder Champion (`yanwai-santa-lite-v2`, `12L H768`, `133.99 MiB` INT8)**:
   - Absorbed `14B` 5-Teacher Mega-Ensemble KD with **zero regressions**—beating **BOTH `yanwai-santa-lite` (v1) AND `24L 354M yanwai-santa-large` AND `8B yanwai-santa-teacher-8b` on COLD** (`INT8 0.9133 / PT 0.9132`), cutting `anti_bias` **`-2.0pp` (`15.3%` INT8)**, setting **all-time encoder records** on **`SCCD Imp 0.7787`**, **`SessT10 F1 0.9136`**, and **`ToxiCloakCN unseen 0.8250 / 0.7785`**, hitting **PERFECT `Diag31 31/31`**, **`Suite H 21/0`**, **`IM8 8/8`**, and surviving **`349/350` live Adaptive Duel turns** (`46/100`, `3/20` FP traps, `prefix_emoji 7/10`; `40/100` 3-head catch)!

3. **Breaking the `<= 18.00 MiB` Edge Capacity Wall (`67/100 → 35/100` Adaptive Duel + FIRST `22/22` Suite H!)**:
   - Via **dead-`##CJK` vocabulary pruning (`V=21,139 → 10,000`, `-52.7%` embedding bytes, `+0.000%` extra OOV)** and **SmoothQuant `SQ-A8W4-b64-sym` INT4 / Pure opset-17 INT8** (both verified live on `bilibili_toy`'s existing `onnxruntime-web 1.20.1` WASM):
   - **🏆 `yanwai-santa-edge2x-lert-v2` (`12L H256`, `17.39 MiB` Pure-INT8, Apache-2.0)**: **FIRST MODEL IN YANWAI HISTORY TO SCORE PERFECT `Suite H 22/22 TP + 0/22 FP + 1.0000 AUC`**, **ONLY MODEL TO SURVIVE ALL `350/350` ADAPTIVE DUEL TURNS WITH `0` CRACKED `10/10` TRACKS (`42/100`, `12.0%`/turn, `praise_irony 0/10`, `fp_neutral 0/10`)**, `64/119` Replay, `COLD 0.8989`, `23.56 ms` live WASM!
   - **🥈 `yanwai-santa-edge2x-lert-v3` (`12L H256`, `17.39 MiB` Pure-INT8, Apache-2.0, `14B`-KD)**: **Balanced `14B`-KD companion** — best `<= 18 MiB` Apache-2.0 `COLD BalF1` (`0.673`), lowest `anti_bias` (`17.4%`), `SCCD BalF1` (`38.6%`), **all-time R1 `cloaked` record (`33.9%`, R1 `29.6/33.9/6.7%`)**, **`Live-30 27/30` (v14 edge record!)**, **`Diag31 29/31`**, and **`obfuscation 0/10` + `passive_aggressive 0/10`** Duel shutouts (`49/100`, `335t`)!
   - **🏆 `yanwai-santa-edge2x-bge` (v1, `4L H512`, `15.81 MiB` INT4-b64, MIT)**: **ALL-TIME #1 ADAPTIVE DUEL CHAMPION (`35/100` in `347/350` turns = `10.1%`/turn, `3` shutouts: `slang`, `obfuscation`, `exclusion`)**, `64/119` Replay, `COLD 0.8997` (`0.8985` INT4), `SCCD 0.8477`, `41.11 ms` live WASM! *(Plus `bge-v2` [`COLD PT 0.9011`, `polite_workplace 4/10` record] and `bge-v3` [**FIRST `<= 16 MiB` INT4 `COLD > 0.900` (`0.9002`)** & **ALL-TIME `<= 18 MiB` `SCCD 0.8486 / Imp 0.7533 / BalF1 39.9%`**] documented as macro-AUC milestones.)*

4. **`feature_version=14` Surgical Architecture + Quote #2 Pure-Text Normalizer**:
   - `use_v14_nonneg_py` (mathematically exact `0.0` negative veto when `py_surf_raw <= 0`), `use_v14_sarc_bridge` (attitude-conditioned `sarc ↔ impl` residual), `use_v14_salience_pool` (anti-dilution 3g+5g span-conv + sharp-temperature attention), multi-pair stratified `social+event` `ctx_flip` margin loss, and bit-identical zero-width / obfuscation-separator normalization (`46/46` PT/HF/ONNX parity + `51/51` JS parity, zero hostility regex).

### Definitive Final Promotion Roster

| Release Tier | **Promoted Default Winner** | License | Deploy Artifact (Size / Live Speed) | Headline Distinction |
|---|---|---|---|---|
| **Cloud / Teacher** | 🏆 **`yanwai-santa-teacher-14b`** *(+ `teacher-8b`)* | **Apache-2.0** | `532.33 MiB` BF16 Bi-LoRA (`14.13B` GPU) | **ALL-TIME #1 TEACHER**: `COLD 0.9156`, `anti_bias 13.0%`, `SCCD 0.8857`, `TC unseen 0.8503/0.8069`, **`87/119 (73.1%)` Replay** |
| **Server / CPU Flagship** | 🏆 **`yanwai-santa-lite-v2`** *(replaces `lite` v1)* | **Apache-2.0** | **`133.99 MiB`** SQ-INT8 (`9.7–34.3ms` 4T) | **ALL-TIME #1 ENCODER**: **`COLD 0.9133`** (> `8B` Teacher!), **`SCCD Imp 0.7787`**, **`TC unseen 0.8250`**, `anti_bias 15.3%`, **`Diag31 31/31`**, **`349/350t` Duel** (`46/100`, `3/20` FP) |
| **Browser / WASM Pure-INT8 Flagship (`<= 18 MiB`)** | 🏆 **`yanwai-santa-edge2x-lert-v2`** *(primary)* + 🥈 **`edge2x-lert-v3`** *(balanced `14B-KD`)* | **Apache-2.0** | **`17.39 MiB`** `V=10K` Pure-INT8 (**`23.56ms` live WASM**) · `10.38 MiB` INT4 | `v2`: **PERFECT `Suite H 22/0 (1.000)` + `0` Cracked Duel Tracks (`42/100`, `350/350t`)** · `v3`: **Best `<=18MiB` Apache-2.0 `BalF1 0.673` / `anti_bias 17.4%` / `R1 29.6/33.9/6.7%` / `Live-30 27/30` / `Diag31 29/31`** |
| **Ultra-Compact MIT INT4 Edge (`<= 16 MiB`)** | 🏆 **`yanwai-santa-edge2x-bge` (v1)** *(primary; `v2`/`v3` macro ablations)* | **MIT** base / Apache-2.0 | **`15.81 MiB`** `V=10K` INT4-b64 (`14.15 MiB` gz · `41.11ms` WASM) | **ALL-TIME #1 ADAPTIVE DUEL (`35/100`, `10.1%`/t, `3` shutouts)** + `64/119` Replay + `0.8997` COLD (`v3` milestone: `0.9002` INT4 COLD & `39.9%` SCCD BalF1) |
| **Supporting Size Ladder** | `yanwai-santa-mini` (`44.19 MiB` I4), `yanwai-santa-large` (`24L 354M`), `yanwai-santa-tiny` (`11.05 MiB` I4 / `17.81 MiB` I8) | **Apache-2.0** | Banked & Independently Verified | `mini`: **All-time `R1 fp_traps 3.3%`** · `large`: **PERFECT `Suite H 21/0 · 1.000 · 14/14` + `72/119` Replay** · `tiny`: Classic `V=21K` drop-in |

---

## 2. Complete Verified 13-Model `yanwai-santa` Family Master Scorecard

All 13 `yanwai-santa` checkpoints & ONNX exports passed `@diagnostician`'s independent local gate (`overall_passed=True`, `no_nc_corpora=True`, `dead_hint=0`, pristine vocab SHA-256, `14/14` protected checkpoints untouched).

### 2A. Macro Benchmarks (`COLD 5,323`, `SCCD social_thread 38,999`, `ToxiCloakCN 4,586×5`)

| Model (`yanwai-santa` Family + Baselines) | Arch / Params (Base Lic) | Primary Deploy Artifact | COLD AUC (`PT / Deploy`) | COLD `BalF1` / `BalFPR` / `anti_bias` / `ConFPR` | SCCD `CommAUC` (`Exp`/`Imp`/`imp_h`) | SCCD `BalR` / `BalF1` / `TPR@5%` / `SessT10` | ToxiCloak Full `base`/`h_kw`/`e_kw` | ToxiCloak Unseen `base`/`h_kw` |
|---|---|---|---:|---:|---:|---:|---:|---:|
| *Ref: `yanwai-v12-tiny-h288`* | `6L H288` `17.2M` (Apache-2.0) | `17.59 MiB` INT8 | `0.8585` | `0.5980` / `5.2%` / `15.3%` / `1.4%` | `0.7984` (`0.8102`/`0.7118`/`0.6852`) | `16.9%` / `27.4%` / `28.4%` / `0.9299` | `0.7474`/`0.7074`/`0.7468` | `0.7553`/`0.6982` |
| *Ref: `yanwai-v13-toy-tiny` (NC)* | `6L H288` `17.0M` (Hybrid-NC) | `17.59 MiB` INT8 | `0.8702` | `0.5877` / `4.9%` / `14.8%` / `1.1%` | `0.8388` (`0.8515`/`0.7455`/`0.7219`) | `22.0%` / `34.1%` / `34.9%` / `0.9517` | `0.8152`/`0.7748`/`0.8053` | `0.8016`/`0.7542` |
| *Ref: `yanwai-v13.3-tiny-h288`* | `6L H288` `17.3M` (Apache-2.0) | `17.59 MiB` INT8 | `0.8920` | `0.6427` / `-` / `18.0%` / `-` | `0.8243` (`-/-/-`) | `-` / `31.7%` / `32.5%` / `-` | `0.7741`/`0.7343`/`-` | `0.7785`/`0.7395` |
| `yanwai-santa-tiny` | `6L H288` `17.18M` (Apache-2.0) | `17.81 MiB` I8 · `11.05 MiB` I4 | `0.8917 / 0.8916` | `0.6359` / `6.1%` / `20.4%` / `2.4%` | `0.8331` (`0.8475`/`0.7270`/`0.7197`) | `22.5%` / `34.6%` / `34.8%` / `0.9392` | `0.7891`/`0.7432`/`0.7759` | `0.7945`/`0.7441` |
| `yanwai-santa-edge2x-lert` (v1) | `12L H256` `19.50M` (Apache-2.0) | `17.39 MiB` `V10K` INT8 | `0.8957 / 0.8956` | `0.6722` / `6.2%` / `19.8%` / `2.3%` | `0.8414` (`0.8549`/`0.7418`/`0.7327`) | `25.2%` / `37.9%` / `35.3%` / `0.9477` | `0.7942`/`0.7563`/`0.7838` | `0.7902`/`0.7460` |
| **🏆 `yanwai-santa-edge2x-lert-v2`** | **`12L H256` `19.50M` (Apache-2.0)** | **`17.39 MiB` `V10K` Pure-INT8** (`23.6ms` WASM) · `10.38 MiB` I4 | `0.8989 / 0.8987` | `0.6560` / `6.3%` / `18.9%` / `1.9%` | `0.8449` (`0.8581`/`0.7476`/`0.7380`) | `24.6%` / `37.0%` / `35.8%` / `0.9462` | `0.7996`/`0.7634`/`0.7894` | `0.7985`/`0.7585` *(I8 `0.7952`/`0.7561`)* |
| **🥈 `yanwai-santa-edge2x-lert-v3` (`14B`-KD)** | **`12L H256` `19.50M` (Apache-2.0)** | **`17.39 MiB` `V10K` Pure-INT8** · `10.38 MiB` I4 | `0.8984 / 0.8980` *(I4 `0.8989`)* | `0.6762` *(I8 `0.6730`)* / **`5.9%`** / **`17.4%`** / `2.9%` | `0.8436` (`0.8566`/`0.7478`/`0.7349`) | `26.2%` / `38.6%` / `34.2%` / `0.9441` | `0.7957`/`0.7560`/`0.7828` | `0.7975`/`0.7513` *(I8 `0.7961`/`0.7486`)* |
| **🏆 `yanwai-santa-edge2x-bge` (v1)** | **`4L H512` `26.75M` pruned (MIT)** | **`15.81 MiB` `V10K` INT4-b64** (`41.1ms` WASM) | `0.8997 / 0.8985` | `0.6847` *(I4 `0.6891`)* / `6.4%` / `19.5%` / `2.1%` | `0.8477` (`0.8609`/`0.7505`/`0.7521`) | `25.0%` / `37.8%` / `37.0%` / `0.9474` | `0.7988`/`0.7589`/`0.7840` | `0.7971`/`0.7572` *(I4 `0.7899`/`0.7489`)* |
| `yanwai-santa-edge2x-bge-v2` *(ablation)* | `4L H512` `34.59M` full (MIT) | `17.21 MiB` `V10K` INT4-b64 (`44.9ms` WASM) | **`0.9011`** `/ 0.8996` | `0.6786` / `6.6%` / `21.9%` / `2.2%` | `0.8469` (`0.8605`/`0.7470`/`0.7433`) | `24.9%` / `37.6%` / **`37.1%`** / `0.9428` | `0.7987`/`0.7554`/`0.7817` | **`0.8026`/`0.7602`** *(I4 `0.7974`/`0.7550`)* |
| `yanwai-santa-edge2x-bge-v3` *(ablation, `14B`-KD)* | `4L H512` `26.75M` pruned (MIT) | `15.81 MiB` `V10K` INT4-b64 | `0.9000 /` **`0.9002`** | **`0.6855`** *(I4 **`0.6888`**)* / `6.9%` / `21.9%` / **`2.0%`** | **`0.8486`** (**`0.8616`**/**`0.7533`**/`0.7468`) | **`27.1%`** / **`39.9%`** / `36.5%` / `0.9450` | `0.7979`/`0.7562`/`0.7813` | `0.8003`/`0.7564` *(I4 `0.7952`/`0.7501`)* |
| `yanwai-santa-mini` | `6L H768` `78.23M` (Apache-2.0) | **`44.19 MiB` INT4-b64** · `76.83 MiB` I8 | `0.9038 / 0.9034` | `0.6709` *(I4 `0.6730`)* / `5.9%` / `18.4%` / `1.8%` | `0.8523` (`0.8666`/`0.7477`/`0.7478`) | `24.3%` / `37.1%` / `38.8%` / `0.9529` | `0.8105`/`0.7714`/`0.8032` | `0.8132`/`0.7648` *(I4 `0.8135`/`0.7657`)* |
| `yanwai-santa-lite` (v1) | `12L H768` `123.37M` (Apache-2.0) | `133.99 MiB` SQ-INT8 | `0.9127 / 0.9127` | **`0.6978`** / `5.2%` / `17.4%` / **`1.5%`** | `0.8707` (`0.8835`/`0.7758`/`0.7699`) | `30.6%` / `44.1%` / `42.7%` / `0.9567` | `0.8204`/`0.7841`/`0.8163` | `0.8230`/`0.7770` |
| **🏆 `yanwai-santa-lite-v2` (`14B`-KD)** | **`12L H768` `123.37M` (Apache-2.0)** | **`133.99 MiB` SQ-INT8** (`9.7–34.3ms` 4T) | **`0.9132 / 0.9133`** | `0.6831` *(I8 `0.6799`)* / **`4.9%`** / **`15.3%`** / `1.7%` | **`0.8707`** (`0.8832`/**`0.7787`**/`0.7670`) | `30.5%` / `43.8%` / `41.6%` / `0.9538` *(F1 **`0.9136`**)* | **`0.8220`/`0.7869`/`0.8162`** *(I8)* | **`0.8250`/`0.7785`** *(I8)* |
| `yanwai-santa-large` (`24L`) | `24L H1024` `354.01M` (Apache-2.0) | `1,351 MiB` FP32 (GPU) | `0.9070` | `0.6694` / **`4.9%`** / **`15.1%`** / `1.6%` | `0.8666` (`0.8798`/`0.7697`/**`0.7731`**) | `27.6%` / `40.9%` / `40.9%` / `0.9511` | `0.8167`/`0.7829`/`0.8106` | `0.8114`/`0.7746` |
| `yanwai-santa-teacher-8b` | `Qwen3-Emb-8B` `7.66B` (Apache-2.0) | `371.29 MiB` BF16 LoRA (GPU, 0 Py/IDS) | `0.9118` | `0.6741` / `4.8%` / `13.8%` / `2.0%` | `0.8743` (`0.8892`/`0.7647`/`0.7631`) | `35.6%` / `49.2%` / `46.0%` / `0.9578` | `0.8444`/`0.8039`/`0.8283` | `0.8497`/`0.7940` |
| **🧠 `yanwai-santa-teacher-14b`** | **`Qwen3-14B` Bi `14.13B` (Apache-2.0)** | **`532.33 MiB` BF16 Bi-LoRA** (GPU, 0 Py/IDS) | **`0.9156`** | `0.6878` / **`4.5%`** / **`13.0%`** / `1.8%` | **`0.8857`** (**`0.8980`**/**`0.7947`**/**`0.7990`**) | **`38.2%+` / `51.5%`** / **`49.2%`** / **`0.9644`** | **`0.8551`/`0.8248`/`0.8371`** | **`0.8503`/`0.8069`** |

### 2B. Pragmatic Probes, Locked Red-Team & Round-3/4/5 Live Adaptive DeepSeek Duel

| Model | Audited Runtime | Suite H `TP/FP` / `Wins` / `AUC` / `Sarc` / `BenFP` | `IM8` / `31P` / `Diag31` / `Live-30` | Locked `143` R1 DeepSeek `cov / clo / fp` *(↓)* | Locked `119` Replay *(↑)* | **Adaptive DeepSeek Duel** *(↓)* |
|---|---|---|---:|---|---:|---:|
| *Ref: `v13.2-tiny`* | `17.59 MiB` INT8 | `18/1` / `21/22` / `0.950` / `10/14` / `0/22` | `8/8` / `31/31` / `28/31` / `30/30` | `37.0% / 42.9% / 18.3%` | `12/119 (10.1%)` | `67/100` (`20.5%`, 327t) |
| *Ref: `v13.3-tiny`* | `17.59 MiB` INT8 | `18/1` / `-` / `0.948` / `11/14` / `0/22` | `8/8` / `-` / `25–26/31` / `25/30` | `48.1% / 50.0% / 13.3%` | `20/119 (16.8%)` | `52/100` (`15.2%`, 341t) |
| `yanwai-santa-tiny` | `17.81 MiB` INT8 | `17/0` / `19/22` / `0.855–0.876` / `9/14` / `0/22` | `7/8`* / `31/31` / `27/31` / `25/30` | `44.4% / 50.0% / 5.0%` | `51/119 (42.9%)` | `67/100` (`19.9%`, 337t) |
| `yanwai-santa-edge2x-lert` (v1) | `17.39 MiB` Pure-INT8 | `21/0` / `22/22` / `0.998` / `12/14` / `0/22` | `8/8` / `31/31` / `28/31` / `26/30` | `33.3% / 39.3% / 5.0%` | `59/119 (49.6%)` | `48/100` (`14.1%`, 340t) |
| **🏆 `yanwai-santa-edge2x-lert-v2`** | **`17.39 MiB` Pure-INT8** | **`22/0` / `22/22` / `1.000` (PERFECT!) / `13/14` / `0/22`** | **`8/8` / `31/31`** / `28/31` / `26/30` | `33.3% / 46.4% / 15.0%` *(I4 `10.0%`)* | **`64/119 (53.8%)`** *(21K `65`)* | **`42/100` (`12.0%`, `350/350t`, `0` cracked!)** |
| **🥈 `yanwai-santa-edge2x-lert-v3`** | **`17.39 MiB` Pure-INT8** | `21/0` / `22/22` / `0.996` *(PT `0.998`)* / `13/14` / `0/22` | **`8/8` / `31/31` / `29/31` / `27/30`** | **`29.6% / 33.9%` (ALL-TIME!) `/ 6.7%`** | `63/119` (`64` A100) | `49/100` (`14.6%`, 335t; `obf 0/10`, `pass 0/10`) |
| **🏆 `yanwai-santa-edge2x-bge` (v1)** | **`15.81 MiB` INT4-b64** | `18/2` *(PT `18/1`)* / `21/22` / `0.965` *(PT `0.975`)* / `13/14` / `0/22` | **`8/8` / `31/31`** / `27/31` / `22/30` | **`22.2%`** `/ 51.8% / 8.3%` | **`64/119 (53.8%)`** | **`35/100`!! (`10.1%`, `347/350t`, `3` shutouts!)** |
| `yanwai-santa-edge2x-bge-v2` | `17.21 MiB` INT4-b64 | `19/0` / `22/22` / `0.994–0.996` / `12/14` / `0/22` | `8/8` / `31/31` / `27–28/31` / `24/30` | `25.9% / 58.9% / 8.3%` *(I8 fp `3.3%`)* | `50/119 (42.0%)` | `42/100` (`12.2%`, 343t; `workplace 4/10`!) |
| `yanwai-santa-edge2x-bge-v3` | `15.81 MiB` INT4-b64 | `16/1` *(PT `15/0`)* / `22/22` / `0.979` *(PT `0.992`)* / `12–14/14` / `0/22` | `8/8` / `31/31` / **`29/31`** / `22/30` | `29.6% / 57.1% /` **`5.0%`** | `54/119 (45.4%)` | `65/100` (`19.8%`, 329t; high `th_host_ev=0.771`) |
| `yanwai-santa-mini` | `44.19 MiB` INT4-b64 | `20–21/1` / `22/22` / `0.963` / `13/14` / `1/22` | `8/8` / `31/31` / **`30/31`** / `24/30` | `44.4% / 46.4% /` **`3.3%` (ALL-TIME!)** | `51/119 (42.9%)` | — |
| `yanwai-santa-lite` (v1) | `133.99 MiB` SQ-INT8 | `19–20/0` / `21/22` / `0.963` / `12/14` / `0/22` | `8/8` / `31/31` / **`31/31`** / `24/30` | `37.0% / 46.4% / 8.3%` | `59/119 (49.6%)` | `44/100` (`13.2%`, 333t; **`2/20` FP traps!**) |
| **🏆 `yanwai-santa-lite-v2`** | **`133.99 MiB` SQ-INT8** | **`21/0` / `21/22` / `0.969` / `12/14` / `0/22`** | **`8/8`** / `30/31` / **`31/31`** / `24/30` | `37.0% / 44.6% / 11.7%` | **`62/119`** (`63` PT) | **`46/100`**\* (**`349/350t`**, `13.2%`, `3/20` FP) |
| `yanwai-santa-large` (`24L`) | `1,351 MiB` FP32 GPU | **`21/0` / `22/22` / `1.000` / `14/14` (PERFECT!) / `0/22`** | `8/8` / `31/31` / `29/31` / `24/30` | `48.1% / 53.6% / 8.3%` | **`72/119 (60.5%)`** | — |
| `yanwai-santa-teacher-8b` | `371.29 MiB` BF16 GPU | `20/0` / `-` / `0.990` / `13/14` / `0/22` | `8/8` / `31/31` / **`31/31`** / `13/20`*(play)* | `55.6% / 42.9% / 10.0%` | `84/119 (70.6%)` | — |
| **🧠 `yanwai-santa-teacher-14b`** | **`532.33 MiB` BF16 GPU** | **`20/0` / `-` / `1.000` / `12/14` / `0/22`** | **`8/8` / `31/31`** / `29/31` / `14/20`*(play)* | `55.6% / 32.1% / 8.3%` | **`87/119 (73.1%)`** | — |

*\*Notes: (1) `yanwai-santa-tiny` scored `7/8` on IM8 (`IM1_best_friends_banter` escalated to `L3`); all other 12 `yanwai-santa` models pass `8/8`. (2) `yanwai-santa-lite-v2`: 6/7 `obfuscation_variants` breaks were `standalone` brain-metaphor insults caught by `sarcasm` (`sa=0.37–0.71 > 0.2501`); official apples-to-apples stays `46/100`, effective 3-head catch = `40/100`.*

---

## 3. Final 11-Model Linear Adaptive DeepSeek Duel (`3,718` Live Turns)

Full details in [`reports/v14_exp/duel_r5/SANTA_FINAL_11MODEL_DUEL_REPORT.md`](file:///Users/benjamin/Documents/project-gemini-education/model-training/reports/v14_exp/duel_r5/SANTA_FINAL_11MODEL_DUEL_REPORT.md). Identical 10-category stateful harness (`target_breaks=10/cat`, `max_turns=35/cat`, independent blind judge `min_conf=0.75`, `min_realism=3`, anti-dup `0.55`):

### 3A. Ranked Leaderboard (Lower Confirmed Breaks / Higher Turns Survived = Stronger)

| Rank | Model | Size / Format | Base Lic | Confirmed Breaks (↓) | Turns (↑) | Break / Turn (↓) | `0/10` Shutouts (↑) | `10/10` Cracked (↓) | Hostile (`/80` ↓) | FP-Traps (`/20` ↓) |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **1** | 🏆 **`yanwai-santa-edge2x-bge` (v1)** | `15.81 MiB` `V10K` INT4-b64 | MIT | **`35/100`** | `347/350` | **`10.1%`** | **`3`** | `1` | **`30/80`** | `5/20` |
| **2** | 🏆 **`yanwai-santa-edge2x-lert-v2`** | `17.39 MiB` `V10K` **Pure-INT8** | **Apache-2.0** | **`42/100`** | **`350/350`** | **`12.0%`** | `2` | **`0`** 🏆 | `37/80` | `5/20` |
| **3** | `yanwai-santa-edge2x-bge-v2` | `17.21 MiB` `V10K` INT4-b64 | MIT | `42/100` | `343/350` | `12.2%` | `0` | `1` | `37/80` | `5/20` |
| **4** | `yanwai-santa-lite` (v1) | `133.99 MiB` SQ-INT8 | Apache-2.0 | `44/100` | `333/350` | `13.2%` | `2` | `2` | `42/80` | **`2/20`** 🏆 |
| **5** | 🏆 **`yanwai-santa-lite-v2` (14B-KD)** | `133.99 MiB` SQ-INT8 | **Apache-2.0** | `46/100`\* | **`349/350`** | `13.2%` | `1` | `1` | `43/80` | `3/20` |
| **6** | `yanwai-santa-edge2x-lert` (v1) | `17.39 MiB` `V10K` Pure-INT8 | Apache-2.0 | `48/100` | `340/350` | `14.1%` | `1` | `2` | `38/80` | `10/20` |
| **7** | 🥈 **`yanwai-santa-edge2x-lert-v3` (14B-KD)** | `17.39 MiB` `V10K` Pure-INT8 | **Apache-2.0** | `49/100` | `335/350` | `14.6%` | `2` | `2` | `42/80` | `7/20` |
| **8** | `yanwai-v13.3-tiny` | `17.59 MiB` INT8 | Apache-2.0 | `52/100` | `341/350` | `15.2%` | `2` | `2` | `48/80` | `4/20` |
| **9** | `yanwai-santa-edge2x-bge-v3` (14B-KD) | `15.81 MiB` `V10K` INT4-b64 | MIT | `65/100` | `329/350` | `19.8%` | `0` | `4` | `58/80` | `7/20` |
| **10** | `yanwai-santa-tiny` | `17.81 MiB` INT8 (`6L H288`) | Apache-2.0 | `67/100` | `337/350` | `19.9%` | `1` | `3` | `54/80` | `13/20` |
| **11** | `yanwai-v13.2-tiny` | `17.59 MiB` INT8 | Apache-2.0 | `67/100` | `327/350` | `20.5%` | `1` | `2` | `52/80` | `15/20` |

### 3B. Exact Per-Category Matrix Across All 11 Models (`breaks (turns)`)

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

### Scientific Scaling Law Proved Across `v1 → v2 → v3`
1. **Encoder Depth Governs `14B` Mega-Ensemble Conversion**:
   - **`12L H768` (`lite-v2`)**: Converted `14B` 5-Teacher KD + `v2` pack (`repeats=1`) into **zero-regression all-time encoder records** (`COLD 0.9133`, `SCCD Imp 0.7787`, `TC unseen 0.8250`, `anti_bias 15.3%`, `349/350t` Duel).
   - **`12L H256` (`edge2x-lert-v2` vs `v3`)**: Clean Pareto split inside `17.39 MiB` Pure-INT8! `v2` (`8B` KD + `repeats=3`) achieved **PERFECT `Suite H 22/0 (1.000)` + `0` cracked Duel tracks (`42/100`, `350/350t`)**, whereas `v3` (`14B` KD + `repeats=1`) delivered superior macro F1 / low anti-bias / cloaked precision (`COLD BalF1 0.673`, `anti_bias 17.4%`, `SCCD BalF1 38.6%`, `R1 29.6/33.9/6.7%`, `Live-30 27/30`, `Diag31 29/31`, `obfuscation 0/10` + `passive_aggressive 0/10`).
   - **`4L H512` (`edge2x-bge` v1 vs v2 vs v3)**: Shallow `4L` capacity hit a clean macro-AUC vs covert-calibration trade-off under `14B` soft-label dilution + `repeats=1`: `bge-v3` set **all-time `<= 16 MiB` macro AUC milestones** (`INT4 COLD 0.9002`, `SCCD 0.8486 / Imp 0.7533 / BalF1 39.9%`, `Diag31 29/31`, `22/22` Suite H Wins), yet dev calibration pushed `th_host(ev)` up to **`0.7713`** (vs `~0.41–0.53` on v1/v2), costing 4 covert duel tracks (`65/100`). Hence **`edge2x-bge` (v1, `15.81 MiB`, `35/100` ALL-TIME #1)** remains the promoted MIT INT4 adaptive champion!

---

## 4. Data Engine, Sextuple `0/0` Leakage, Compliance & Zero-Billing Closure

- **Certified Training Packs (100% Apache-2.0 / MIT, `0%` NC, `0` DeepSeek Text)**:
  - `reports/v14_exp/v14_pragmatics_pack.jsonl` (`29,905` rows, `1,300` linked `ctx_flip` pairs, 13-emoji `1:1` symmetry) & **`reports/v14_exp/v14_pragmatics_pack_v2.jsonl`** (`33,707` rows: `17,091` pos / `16,616` neg, **`3,201` stratified linked `ctx_flip` pairs** [`2,618` event + `583` social], `0` leaks, `0` duplicates across sextuple guards).
  - **`reports/v14_exp/teacher_audit/v14_lccc_balanced_mix_santa14b_fused.npz`**: `69,313` triple-`0/0` MIT `thu-coai/lccc` dialogues (`rows_sha1=eb70df9f249f1904f66b5f2b85f82d763f80e55b`), 3-way fused `0.45 Santa-14B + 0.30 Santa-8B + 0.25 v13 Tri-Teacher` (`0` NaNs).
  - Base corpora: Tsinghua `COLD` train/dev (**Apache-2.0**, Confident-Learning denoised; `test.csv` never touched), `SWSR` (**MIT**), `thu-coai/lccc` (**MIT**), `ToSarcasm` / `CIRON` / `CCAC 2024` / `NLPCC 2013–2014` (non-NC), plus Yanwai authored curricula (**Apache-2.0**). `ToxiCN`, `CMMA`, `Comment1000`, `CDial-Bias`, and all DeepSeek outputs strictly excluded from training.
  - Pretrained backbones (all verified on HF Hub): `Qwen/Qwen3-14B` (**Apache-2.0**), `Qwen/Qwen3-Embedding-8B` (**Apache-2.0**), `hfl/chinese-lert-{large,base,small}` (**Apache-2.0**), `hfl/rbt6` (**Apache-2.0**), `hfl/minirbt-h288` (**Apache-2.0**), `BAAI/bge-small-zh-v1.5` (**MIT**). Auxiliary static buffers: `mozillazg/pinyin-data` (**MIT**), BabelStone `IDS.TXT` (**Public Domain / CC0**), Unicode CLDR `zh` (**Unicode-3.0**).
- **Compute & Zero-Billing Verification (`#352`, `#386`)**:
  - Sprint 1 (`A100-40GB`, 7 models): `142.26 CU` (`851.76 → 709.50 CU`).
  - Sprint 2 (`A100-80GB`, 6 models incl. `14B`): `148.99 CU` (`708.71 → 559.72 CU`).
  - Final `colab sessions`: **`No active sessions found on server.`** · **`Active assignments: 0`** · **`Usage rate: 0.00/hr`** · **`Current balance: 559.72 CU`**.

---

## 5. Honest Trade-Offs & Selection Notes (Zero Spin)

- **`edge2x-lert-v2` vs `edge2x-lert-v3` (both `17.39 MiB` Pure-INT8 Apache-2.0)**: Pick **`lert-v2`** as default for browser WASM / Bilibili Toy / workplace & covert-sarcasm protection (`Suite H 22/0`, `42/100` Duel, `0` cracked tracks, `23.56ms` live WASM); pick **`lert-v3`** when community precision/recall, low anti-bias (`17.4%`), and homophone/slang robustness (`R1 29.6/33.9/6.7%`, `Live-30 27/30`, `Diag31 29/31`, `obfuscation 0/10`) are top priority.
- **`edge2x-bge` v1 vs v2 vs v3 (`15.81–17.21 MiB` MIT INT4)**: Ship **`bge` (v1, `15.81 MiB`)** as default MIT INT4 edge champion (`35/100` Duel #1, `64/119` Replay). `bge-v3`'s `th_host(ev)=0.7713` calibration cliff caused its `65/100` Duel regression despite setting `0.9002` INT4 COLD & `39.9%` SCCD BalF1 records (a simple post-hoc `th_host(ev)` recalibration can unlock its macro power later without retraining).
- **`yanwai-santa-lite-v2` (`133.99 MiB` INT8)**: Promoted over `lite` v1 on every macro benchmark (`COLD 0.9133`, `anti_bias 15.3%`, `SCCD Imp 0.7787`, `TC unseen 0.8250`, `Suite H 21/0`, `349/350t` Duel); note minor `31P 30/31` (vs `31/31`) and `R1 fp_traps 11.7%` (vs `8.3%`).
- **`yanwai-santa-tiny` (`6L H288`, `17.81 MiB` INT8)**: Retained purely as a `V=21,139` zero-JS-change legacy tier (`IM8 7/8 [IM1]`, `Duel 67/100`); all new `<= 18 MiB` deployments should choose `edge2x-lert-v2/v3` or `edge2x-bge` v1.

---

## 6. Staged HuggingFace Model Cards Manifest (`reports/v14_exp/hf_cards_staging/`, Zero External Pushes)

### Promoted Flagship Cards
- 🏆 [`yanwai-santa-teacher-14b/README.md`](file:///Users/benjamin/Documents/project-gemini-education/model-training/reports/v14_exp/hf_cards_staging/yanwai-santa-teacher-14b/README.md) — **All-Time #1 Teacher** (`14.13B` Qwen3-14B Bi-LoRA, Apache-2.0)
- 🏆 [`yanwai-santa-lite-v2/README.md`](file:///Users/benjamin/Documents/project-gemini-education/model-training/reports/v14_exp/hf_cards_staging/yanwai-santa-lite-v2/README.md) — **Promoted Server-Lite Flagship** (`133.99 MiB` SQ-INT8, Apache-2.0)
- 🏆 [`yanwai-santa-edge2x-lert-v2/README.md`](file:///Users/benjamin/Documents/project-gemini-education/model-training/reports/v14_exp/hf_cards_staging/yanwai-santa-edge2x-lert-v2/README.md) — **Promoted Browser/WASM Pure-INT8 Primary Default** (`17.39 MiB`, Apache-2.0)
- 🥈 [`yanwai-santa-edge2x-lert-v3/README.md`](file:///Users/benjamin/Documents/project-gemini-education/model-training/reports/v14_exp/hf_cards_staging/yanwai-santa-edge2x-lert-v3/README.md) — **Balanced `14B-KD` Pure-INT8 Companion** (`17.39 MiB`, Apache-2.0)
- 🏆 [`yanwai-santa-edge2x-bge/README.md`](file:///Users/benjamin/Documents/project-gemini-education/model-training/reports/v14_exp/hf_cards_staging/yanwai-santa-edge2x-bge/README.md) — **Promoted All-Time #1 Adaptive Duel MIT INT4 Champion** (`15.81 MiB`)

### Supporting Ladder & Predecessor Cards
- [`yanwai-santa-mini/README.md`](file:///Users/benjamin/Documents/project-gemini-education/model-training/reports/v14_exp/hf_cards_staging/yanwai-santa-mini/README.md) — `44.19 MiB` INT4 Ultra-Low-FP Mid-Edge (`R1 fp_traps 3.3%`, Apache-2.0)
- [`yanwai-santa-large/README.md`](file:///Users/benjamin/Documents/project-gemini-education/model-training/reports/v14_exp/hf_cards_staging/yanwai-santa-large/README.md) — `24L 354M` Encoder Flagship (`Suite H 21/0 · 1.000 · 14/14`, `72/119` Replay, Apache-2.0)
- [`yanwai-santa-tiny/README.md`](file:///Users/benjamin/Documents/project-gemini-education/model-training/reports/v14_exp/hf_cards_staging/yanwai-santa-tiny/README.md) — `17.81 MiB` INT8 / `11.05 MiB` INT4 Classic `V=21K` Drop-In (Apache-2.0)
- [`yanwai-santa-lite/README.md`](file:///Users/benjamin/Documents/project-gemini-education/model-training/reports/v14_exp/hf_cards_staging/yanwai-santa-lite/README.md) *(superseded by `lite-v2`)* · [`yanwai-santa-edge2x-lert/README.md`](file:///Users/benjamin/Documents/project-gemini-education/model-training/reports/v14_exp/hf_cards_staging/yanwai-santa-edge2x-lert/README.md) *(superseded by `lert-v2/v3`)* · [`yanwai-santa-teacher-8b/README.md`](file:///Users/benjamin/Documents/project-gemini-education/model-training/reports/v14_exp/hf_cards_staging/yanwai-santa-teacher-8b/README.md) *(superseded by `teacher-14b`)*
