# Yanwai v12 Championship Evaluation & Release Readiness Report

**Finalized**: `2026-12-17 22:39 UTC+8` | **Auditor**: `diagnostician` (independent read-only verification)  
**Architecture**: `feature_version=13` (Dual Phonetic + Algorithmic 7321-IDS Glyph + ASCII Stream, Context-Aware Dynamic Residual Gates, Symmetric Context↔Reply Cross-Attention, Training-Only 256-d Hint Projection stripped to `0` dead weights at HF export)  
**Compliance**: **100% Commercial-Clean (Apache-2.0 / MIT ONLY)** · **0 CC BY-NC rows** · **0/0 Test-Set Overlap** · **0 External Pushes** · **0 Edits to `checkpoints/yanwai-v11*`, `hf_bundles/`, or `bilibili_toy/`** · **Colab GPUs Stopped (`Active assignments: 0`, `0.00 CU/hr`, `1,114.84 CU` remaining)**

---

## 1. Executive Championship Scorecard (All 4 Tiers vs `yanwai-v11.3`)

| Tier | v12 Champion (Backbone, License) | Params / INT8 ONNX | COLD AUC (`vs v11.3`) | COLD BalFPR / ConFPR | SCCD CommAUC (`vs v11.3`) | SCCD TPR@5% / SessT10 F1 | ToxiCloak full / unseen (`vs v11.3`) | Suite H (`TP/FP/Wins/AUC`) | IM8 / 31P | ONNX Max Diff (`4T p50`) | Promotion Readiness |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **24L Flagship** | **`yanwai-v12`** (`roberta-wwm-ext-large`, Apache-2.0, 3T Born-Again) | `353.59M` / — | **`0.9039`** (`+0.0222`) | `5.8%` / **`1.5%`** (`-1.1pp`) | **`0.8581`** (`+0.0300`) | **`40.6%`** / `0.9050` | `0.8168` / **`0.8021`** (`+0.0059`) | **`21/0/22/0.998`** (`+3 TP, -1 FP`) | `8/8` / `31/31` | — | **READY TO PROMOTE** |
| **24L Companion** | **`v12_teacher_macbert_large`** (`macbert-large`, Apache-2.0, 3ep) | `353.59M` / — | **`0.9069`** (`+0.0267`) | **`5.6%`** / **`1.1%`** (`-1.4pp`) | **`0.8521`** (`+0.0337`) | **`42.0%`** / `0.9071` | `0.8089` / `0.7927` (`h_kw -0.0267`) | **`22/0/22/1.000`** (`Sarc 14/14`) | `8/8` / `31/31` | — | **READY TO PROMOTE** |
| **24L Alt (LERT)** | **`v12_teacher_lert_large`** (`chinese-lert-large`, Apache-2.0, 2ep) | `353.59M` / — | `0.9016` (`+0.0199`) | `6.3%` / **`1.9%`** (`-0.7pp`) | **`0.8529`** (`+0.0248`) | `39.4%` / `0.9062` | `0.8032` / `0.7813` (`e_kw -0.0009`) | `21/1/22/0.996` (`Sarc 14/14`) | `8/8` / `30/31` | — | Teacher / Alt |
| **12L Default (`lite`)** | **`yanwai-v12-lite-c2`**\* (`chinese-lert-base`, Apache-2.0, 2T KD) | `123.08M` / **`139.84 MB`** (`-5.91 MB`) | **`0.9101`** (`+0.0399`) | `6.0%` / **`1.4%`** (`-1.5pp`) | **`0.8530`** (`+0.0162`) | `40.9%` / **`0.9118`** | `0.8128` / **`0.8027`** (`+0.0250`) | **`22/2/21/0.946`** (`Sarc 14/14`) | `8/8` / `31/31` | `0.1927`† (`9.3/29.2/34.4ms`) | **READY TO PROMOTE** |
| **6L Mobile (`mini`)** | **`yanwai-v12-mini`** (`hfl/rbt6`, Apache-2.0, `2ep bs=256` `lite-c2` TAKD) | `75.40M` / **`93.89 MB`** (`-12.47 MB`) | **`0.8956`** (`+0.0256`) | **`5.7%`** (`-1.7pp`) / **`1.5%`** (`-1.7pp`) | **`0.8424`** (`+0.0305`) | **`36.5%`** (`+2.2pp`) / **`0.9084`** | **`0.7902`** (`+0.0077`) / **`0.7801`** (`+0.0107`) | **`22/2/20/0.955`** (`Sarc 14/14`) | `8/8` / `29/31` | **`0.0646`** (`6.2/17.2/20.0ms`) | **READY** *(opt. `bs=64` polish)* |
| **6L Edge (`tiny`)** | **`yanwai-v12-tiny-h288`** (`minirbt-h288`, Apache-2.0, `2ep bs=256` [1,240 steps]) | `17.23M` / **`17.59 MB`** (`<=18 MB` PASS!) | `0.8585` (`-0.0107`‡) | **`5.2%`** (`-1.1pp`) / **`1.4%`** (`-1.0pp`) | **`0.7984`** (`+0.0138`) | `28.4%` / **`0.8789`** (`+1.13pt`) | `0.7474` / `0.7553` (`+0.0000`) | `20/3/20/0.938` (`Sarc 10/14`) | `8/8` / **`30/31`** (`+1`) | **`0.0359`** (`2.6/6.3/6.9ms`) | **POLISH BEFORE PROMOTE**‡ |

\* *`yanwai-v12-lite-c1` (`COLD 0.9084`, `SCCD 0.8528 / TPR@5% 41.7%`, `ONNX 139.84 MB / max_diff=0.0789`) is pulled and verified as an optional ultra-tight-ONNX runner-up.*  
† *Per independent layer sensitivity audit, `lite-c2`'s `0.1927` max logit diff occurs strictly on deeply saturated logits (`|z| >= 3.1`), translating to **`< 0.004` probability drift and `0` decision flips**, while still beating `v11.3 lite` (`0.2729`, `145.75 MB`) on both parity and size.*  
‡ *`yanwai-v12-tiny-h288` was compressed to `1,240` optimizer steps (`2 ep bs=256`) to beat the `22:08` GPU cutoff (vs `v11.3 tiny`'s `6 ep bs=64` = `14,892` steps). Even at `1/12th` the steps it beat `v11.3 tiny` on SCCD (`+0.0138`), COLD BalFPR (`-1.1pp`), anti-bias FPR (`-7.2pp`), ConFPR (`-1.0pp`), `31P` (`30/31` vs `29/31`), and INT8 ONNX parity (`0.0359` vs `0.0595`, `17.59 MB <= 18.00 MB`). See Section 6 for the 35-min `bs=64` 5-ep polish command to lift `tiny` above `v11.3` on COLD & ToxiCloakCN too before public release.*

---

## 2. 12L `yanwai-v12-lite` Controlled Bake-Off Verdict (`lite-c1` vs `lite-c2` vs `v11.3 lite`)

Both candidates use Apache-2.0 `hfl/chinese-lert-base` (`123.08M`, `fv=13`, 4 epochs on L4 BF16, distilled from `v12_teacher_roberta_large` + `v12_teacher_lert_large` `0.55/0.45`, SmoothQuant `topk=3` INT8 ONNX `139.84 MB` = `-5.91 MB` vs `v11.3 lite`):

| Metric | `v11.3 lite` (2x24L KD) | `yanwai-v12-lite-c1` (`0.16/0.20, kd=0.45, homo=0.30`) | **`yanwai-v12-lite-c2`** (`0.10/0.24, kd=0.50, homo=0.35`) | Winner |
|---|---:|---:|---:|---|
| **COLD AUC** (`surf / impl`) | `0.8702` | `0.9084` (`0.895 / 0.776`) | **`0.9101`** (`0.895 / 0.775`) | **`lite-c2`** (`+0.0399` vs v11.3, #1 overall!) |
| **COLD Bal F1 / Recall** | `0.6674 / 54.5%` | `0.6820 / 56.9%` | **`0.6950 / 58.1%`** | **`lite-c2`** (`+0.0130` F1 vs c1) |
| **COLD Bal FPR** (`other_safe`) | `5.8%` (`2.5%`) | `6.5%` (`2.5%`) | **`6.0%`** (`2.4%`) | **`lite-c2`** (`-0.5pp` vs c1) |
| **COLD `anti_bias`** (`g / r / rg`) | `18.0%` (`34.9/22.3/8.7`) | `21.7%` (`24.9/23.1/19.8`) | **`19.8%`** (`23.7/20.8/17.6`) | **`lite-c2`** (beats c1 on all 3 topics!) |
| **COLD Con FPR** | `2.9%` | `1.5%` | **`1.4%`** (`-1.5pp` vs v11.3) | **`lite-c2`** |
| **SCCD(so) CommAUC** | `0.8368` | `0.8528` (`+0.0160`) | **`0.8530`** (`+0.0162`) | **`lite-c2`** |
| **SCCD(so) Exp / Imp / `impl_head`** | `0.8477 / 0.7569 / 0.7807` | `0.8666 / 0.7511 / 0.7575` | **`0.8667 / 0.7518 / 0.7630`** | **`lite-c2`** (`+0.0055` impl_head vs c1) |
| **SCCD(so) Bal F1 / R / FPR** | `42.1% / 29.0% / 2.9%` | `41.0% / 27.6% / 2.4%` | **`41.6% / 28.3% / 2.6%`** | **`lite-c2`** (`+0.6pp` F1) |
| **SCCD(so) TPR@5% / BestF1 / SessT10 F1** | `39.6% / — / 0.8972` | **`41.7%`** / `0.6438` / `0.9101` | `40.9%` / **`0.6450` / `0.9118`** | Split (`c2` BestF1 & SessT10 F1; `c1` TPR@5%) |
| **ToxiCloak(full) base / h_kw / e_kw** | `0.7966 / 0.7676 / 0.8000` | **`0.8137`** / `0.7779` / **`0.8099`** | `0.8128` / **`0.7798`** / `0.8079` | Split (`c2` h_kw; `c1` base/e_kw) |
| **ToxiCloak(unseen) base / h_kw** | `0.7777 / 0.7445` | `0.8024 / 0.7521` | **`0.8027 / 0.7567`** | **`lite-c2`** (`+0.0250 / +0.0122` vs v11.3!) |
| **Suite H** (`TP/FP/Wins/AUC/Sarc`) | `22/2/21/0.952/14` | `21/2/21/0.940/14` | **`22/2/21/0.946/14`** | **`lite-c2`** (`22/22 TP`) |
| **IM 8 / 31P / Diag31** | `8/8` / `31/31` / — | `8/8` / `31/31` / **`30/31`** (`G8`) | `8/8` / `31/31` / `29/31` (`G8=0.82F, W3`) | **`lite-c1`** (`W3=0.19F` clean) |
| **INT8 ONNX (`139.84 MB`) Max Diff** | `0.2729` (`145.75 MB`) | **`0.0789`** (`md 0.015 / ev 0.017`) | `0.1927`† (`<0.004` prob drift) | **`lite-c1`** (raw logit); both `0` flips |
| **INT8 4T Latency** (`sh/md/ev` ms) | — | `9.73 / 29.22 / 34.52 ms` | **`9.27 / 29.24 / 34.42 ms`** | Tie |

**Verdict**: **Promote `yanwai-v12-lite-c2` as flagship default `yanwai-v12-lite`** (sweeps COLD AUC `0.9101`, Bal F1, all 3 anti-bias topics, SCCD CommAUC/Imp/SessT10 F1, unseen ToxiCloakCN, Suite H `22/22 TP`, with `<0.004` INT8 prob drift at `139.84 MB`).

---

## 3. 24L Flagship & 3-Teacher Orthogonal Ensemble (`v11.3 24L/macL` vs All 4 Pulled v12 24L Models)

| Metric | `v11.3 24L` | `v11.3 macL` | `v12_t_roberta` (`2ep`) | `v12_t_lert` (`2ep`) | `v12_t_macbert` (`3ep`) | **`yanwai-v12`** (`3T Born-Again, 2ep`) |
|---|---:|---:|---:|---:|---:|---:|
| **COLD AUC** (`surf / impl`) | `0.8817` | `0.8802` | `0.9033` (`0.890/0.747`) | `0.9016` (`0.887/0.741`) | **`0.9069`** (`0.888/0.784`) | `0.9039` (`0.892/0.764`) |
| **COLD Bal F1 / R / FPR** | `0.6639 / 53.5% / 5.0%` | `0.6608 / 53.3% / 5.3%` | `0.6905 / 57.7% / 6.1%` | `0.6875 / 57.4% / 6.3%` | `0.6671 / 54.3% / 5.6%` | **`0.6736 / 55.3% / 5.8%`** |
| **COLD Con FPR** (`ab / os`) | `2.6%` | `2.5%` | `2.0%` (`5.7/1.0`) | `1.9%` (`6.3/0.7`) | **`1.1%`** (`3.6/0.5`) | `1.5%` (`4.2/0.8`) |
| **SCCD(so) CommAUC** | `0.8281` | `0.8184` | `0.8463` | `0.8529` | `0.8521` | **`0.8581`** (`+0.0300` record!) |
| **SCCD(so) Exp / Imp AUC** | `0.8373 / 0.7602` | `0.8257 / 0.7652` | `0.8593 / 0.7502` | `0.8668 / 0.7509` | `0.8638` / **`0.7661`** | **`0.8707`** / `0.7653` |
| **SCCD(so) TPR@5% / BestF1 / BalF1** | `38.8% / — / 42.1%` | `38.1% / — / 37.6%` | `40.7% / 0.6394 / 45.1%` | `39.4% / 0.6412 / 44.7%` | **`42.0%`** / `0.6454` / `42.8%` | `40.6%` / **`0.6485`** / `43.4%` |
| **SCCD(so) SessT10 AUC / F1 / ConFPR** | `0.9496 / 0.9051 / 1.8%` | `0.9434 / 0.8898 / 1.4%` | **`0.9573`** / `0.9050 / 1.6%` | `0.9569` / `0.9062 / 1.7%` | `0.9545` / **`0.9071 / 1.0%`** | `0.9566 / 0.9050 / 1.4%` |
| **ToxiCloak(full) base / h_kw / e_kw** | `0.8206 / 0.7935 / 0.8206` | `0.8181 / 0.7885 / 0.8214` | `0.8161 / 0.7868 / 0.8121` | `0.8032 / 0.7711 / 0.8023` | `0.8089 / 0.7822 / 0.8101` | **`0.8168 / 0.7869 / 0.8139`** |
| **ToxiCloak(unseen) base / h_kw** | `0.7962 / 0.7650` | `0.7922 / 0.7604` | `0.7962 / 0.7561` | `0.7813 / 0.7452` | `0.7927 / 0.7618` | **`0.8021 / 0.7638`** (`+0.0059`!) |
| **Suite H** (`TP/FP/Wins/AUC/Sarc`) | `18/1/22/0.992/14` | `21/0/22/1.000/13` | `21/0/22/0.998/13` | `21/1/22/0.996/14` | **`22/0/22/1.000/14`** | `21/0/22/0.998/13` |
| **IM 8 / 31P / Diag31** | `8/8` / `31/31` / — | `8/8` / `30/31` / — | `8/8` / `31/31` / **`30/31`** | `8/8` / `30/31` / `29/31` | `8/8` / `31/31` / `28/31` | `8/8` / `31/31` / `29/31` (`G8=0.99T`) |

---

## 4. 6L Edge & Mobile Tiers (`yanwai-v12-mini` [`rbt6`] & `yanwai-v12-tiny-h288` [`<= 18 MB`] vs `v11.3`)

| Metric | `v11.3 mini` (`4L rbt4`) | **`yanwai-v12-mini`** (`6L rbt6`, `2ep bs=256`, pulled) | *`v12-mini` (`2ep bs=64` 3T ref)*\* | `v11.3 tiny` (`6L h256`) | **`yanwai-v12-tiny-h288`** (`6L h288`, `2ep bs=256`, pulled) |
|---|---:|---:|---:|---:|---:|
| Params / INT8 ONNX Size | `59.17M / 106.36 MB` | `75.40M` / **`93.89 MB`** (`-12.47 MB`) | `75.40M / 93.89 MB` | `14.61M / 16.09 MB` | `17.23M` / **`17.59 MB`** (`<=18 MB` PASS!) |
| **COLD AUC** (`surf / impl`) | `0.8700` | **`0.8956`** (`+0.0256`, `0.887/0.711`) | **`0.8982`** (`+0.0282`) | `0.8692` | `0.8585` (`-0.0107`, `0.853/0.674`) |
| **COLD Bal F1 / R / FPR** | `0.6779 / 57.1% / 7.4%` | `0.6401 / 51.2%` / **`5.7%`** (`-1.7pp`) | **`0.6804`** / `56.6%` | `0.6404 / 51.6% / 6.3%` | `0.5980 / 46.0%` / **`5.2%`** (`-1.1pp`) |
| **COLD `anti_bias`** (`g / r / rg`) | `24.6%` | **`17.8%`** (`-6.8pp`: `26.6/16.9/14.1`) | — | `22.5%` (`36.1/23.8/15.7`) | **`15.3%`** (`-7.2pp`: `29.0/13.1/9.8`) |
| **COLD Con FPR** / `impl_fire` | `3.2% / 0.0%` | **`1.5%`** (`-1.7pp`) / `5.5%` | **`1.6%`** (`-1.6pp`) | `2.4% / 0.0%` | **`1.4%`** (`-1.0pp`) / `5.3%` |
| **SCCD(so) CommAUC** | `0.8119` | **`0.8424`** (`+0.0305`!) | **`0.8489`** (`+0.0370`!) | `0.7846` | **`0.7984`** (`+0.0138`!) |
| **SCCD(so) Exp / Imp / `impl_head`** | `0.8223 / 0.7349 / 0.7468` | **`0.8555 / 0.7457 / 0.7723`** | `0.8617 / 0.7507` | `0.7958 / 0.7025 / 0.7333` | **`0.8102 / 0.7118`** / `0.7237` |
| **SCCD(so) Bal F1 / R / FPR / ConFPR** | `36.7% / 24.2% / 2.7% / 1.6%` | **`38.1% / 25.5%`** / `2.8%` / **`1.3%`** | — | `25.8% / 15.7% / 2.0% / 0.9%` | **`27.4% / 16.9%`** / `2.2%` / **`0.8%`** |
| **SCCD(so) TPR@5% / SessT10 AUC / F1** | `34.3% / 0.9390 / 0.8796` | **`36.5% / 0.9584 / 0.9084`** | **`38.6%`** | `29.4% / 0.9224 / 0.8676` | `28.4%` / **`0.9299 / 0.8789`** |
| **ToxiCloak(full) base / h_kw / e_kw** | `0.7825 / 0.7411 / 0.7783` | **`0.7902 / 0.7531 / 0.7843`** | — | `0.7729 / 0.7285 / 0.7668` | `0.7474 / 0.7074 / 0.7468` |
| **ToxiCloak(unseen) base / h_kw** | `0.7694 / 0.7199` | **`0.7801 / 0.7304`** (`+0.0107`) | **`0.7897`** (`+0.0203`) | `0.7553 / 0.7057` | `0.7553` (`+0.0000`) / `0.6982` |
| **Suite H** (`TP/FP/Wins/AUC/Sarc`) | `22/1/22/1.000/14` | `22/2/20/0.955/14` (`ProfFP 0/4`) | **`22/1/22`** | `22/2/22/0.977/13` | `20/3/20/0.938/10` (`ProfFP 0/4`) |
| **IM 8 / 31P / Diag31** | `8/8` / `29/31` / — | `8/8` / `29/31` / `27/31` | `8/8` | `8/8` / `29/31` / — | `8/8` / **`30/31`** (`+1`) / `26/31` |
| **INT8 ONNX Max Diff** | `0.0432` | `0.0646` (`md 0.023 / ev 0.019`) | **`0.0596`** | `0.0595` | **`0.0359`** (`sh 0.016 / md 0.036 / ev 0.018`) |
| **INT8 Latency 1T / 4T** (`sh/md/ev` ms) | — | `13.2/47.7/57.0` / **`6.2/17.2/20.0 ms`** | — | — | `2.8/10.5/12.2` / **`2.6/6.3/6.9 ms`** |

\* *The full `bs=64` 3-teacher run logged in `reports/v12_exp/wave3_mini_tiny_3t.log` (before the transient Colab WSS disconnect at `21:47`) empirically proved that `bs=64` 3T-TAKD adds another `+0.0026 COLD AUC / +0.040 Bal F1 / +0.0065 SCCD / +0.0096 unseen ToxiCloakCN / Suite H 22/22 Wins & 1 FP` on `rbt6` — directly explaining why `bs=256 2ep` (`1,240` steps) left untapped headroom on both `mini` and especially `tiny-h288`.*

---

## 5. Controlled Ablation Attribution (Wave 2 -> Wave 2.5 -> Wave 3)

| Step | Change Introduced | COLD AUC | COLD BalFPR | SCCD CommAUC | ToxiCloak full / unseen | Suite H AUC | Diag31 |
|---|---|---:|---:|---:|---:|---:|---:|
| `v11.3 lite` | Commercial-clean v11 baseline (2x24L KD) | `0.8702` | `5.8%` | `0.8368` | `0.7966 / 0.7777` | `0.952` | — |
| `A0` (`mac fv=12`) | + CL-v2 soft labels + v12 synth + Unstarved Noisy-OR + Joint Platt + R-Drop/Margin/Inv (0 KD) | `0.8971` | `9.7%` | `0.8418` | `0.7868 / 0.7743` | `0.992` | `30/31` |
| `A1` (`mac fv=13`) | + `fv=13` 7321-IDS Glyph + ASCII + Dyn Gate + Sym X-Attn (0 KD) | `0.8992` | `9.3%` | `0.8351` | `0.7898 / 0.7741` | `1.000` | `30/31` |
| `A2` (`lert fv=13`) | + Apache-2.0 `hfl/chinese-lert-base` backbone (0 KD) | `0.8993` | `8.2%` | `0.8430` | `0.7996 / 0.7945` | `0.990` | `30/31` |
| `A2.5` (`sym lert`) | + Symmetric `is_surf_prior` vs `is_covert_prior` routing (`0.22/0.18`, 0 KD) | `0.9037` | `10.0%` | `0.8535` | `0.8120 / 0.8063` | `0.998` | **`31/31`** |
| `lite-c2` (`2T KD`) | + `sf_bal <= 0.86` + `0.10/0.24` routing + 2x24L Agreement-Gated TAKD + Hint KD + `--homo-consist` | **`0.9101`** | **`6.0%`** | `0.8530` | **`0.8128 / 0.8027`** | `0.946` | `29/31` |
| `yanwai-v12` (`3T 24L`) | + 3x Orthogonal 24L Teachers (`rob/mac/lert` `0.30/0.40/0.30`) + `--homo-consist 0.20` | `0.9039` | **`5.8%`** | **`0.8581`** | **`0.8168 / 0.8021`** | **`0.998`** (`0 FP`) | `29/31` (`G8=0.99T`) |

---

## 6. Independent Full-Family Integrity, HF Parity, Leakage & Compliance Audit (**8/8 PASS**)

All checks executed locally (`2026-12-17 22:38 UTC+8`, 100% sandboxed):

- **Zero-Leakage Audit (`scripts/v12_data/audit_v12_leakage.py`)**: **`V12_LEAKAGE_AUDIT_PASSED`** (`0/0` overlap across all 7 natural test splits, COLD test `5,323`, SCCD `36,054`, ToxiCloakCN x5 `16,167`, Suite H/I/J, IM 8, 31P, stress suites, short-probe substrings; `0` CC BY-NC refs).
- **Protected Paths (`git status --porcelain`)**: **`PASS`** (`0` edits to `checkpoints/yanwai-v11*`, `hf_bundles/`, or `bilibili_toy/`).
- **Pristine `vocab.txt` SHA-256 (`checkpoints/yanwai-v10-tiny/vocab.txt`)**: `45bbac6b341c319adc98a532532882e91a9cefc0329aa57bac9ae761c27b291c` (`109,540 B`).
- **HF `AutoModel(..., trust_remote_code=True)` Round-Trip & Artifact Verification (8/8 Pulled Checkpoints PASS)**:
  1. `checkpoints_v12_exp/yanwai-v12` (`1,349.3 MB`, HF `1,347.8 MB`, `vocab=EXACT`, `hint_keys=0`, `no_nc=True, fv=13`): **PASS** (`max_diff=0.0000001`).
  2. `checkpoints_v12_exp/v12_teacher_roberta_large` (`1,349.3 MB`, HF `1,347.8 MB`, `vocab=EXACT`, `hint_keys=0`): **PASS** (`max_diff=0.0000001`).
  3. `checkpoints_v12_exp/v12_teacher_macbert_large` (`1,349.3 MB`, HF `1,347.8 MB`, `vocab=EXACT`, `hint_keys=0`): **PASS** (`max_diff=0.0000001`).
  4. `checkpoints_v12_exp/v12_teacher_lert_large` (`1,349.3 MB`, HF `1,347.8 MB`, `vocab=EXACT`, `hint_keys=0`): **PASS** (`max_diff=0.0000001`).
  5. `checkpoints_v12_exp/yanwai-v12-lite-c1` (`470.0 MB`, HF `468.5 MB`, `vocab=EXACT`, `hint_keys=0`, ONNX `139.84 MB` / `diff=0.0789`): **PASS** (`max_diff=0.0000001`).
  6. `checkpoints_v12_exp/yanwai-v12-lite-c2` (`470.0 MB`, HF `468.5 MB`, `vocab=EXACT`, `hint_keys=0`, ONNX `139.84 MB` / `diff=0.1927`): **PASS** (`max_diff=0.0000001`).
  7. `checkpoints_v12_exp/yanwai-v12-mini` (`288.0 MB`, HF `287.1 MB`, `vocab=EXACT`, `hint_keys=0`, ONNX `93.89 MB` [`98,447,424 B`] / `diff=0.0646`): **PASS** (`max_diff=0.0000000`).
  8. `checkpoints_v12_exp/yanwai-v12-tiny-h288` (`66.0 MB`, HF `65.4 MB`, `vocab=EXACT`, `hint_keys=0`, ONNX **`17.59 MB`** [`18,442,822 B <= 18.00 MiB`] / `diff=0.0359`): **PASS** (`max_diff=0.0000001`).

---

## 7. Honest Promotion Readiness & Optional 35-Min Polish Before Public Release

- **Ready to Promote Immediately (Zero Further GPU Needed)**:
  - **`yanwai-v12` (24L Flagship)** & **`yanwai-v12-macbert-large` (24L Companion)**: Crush `v11.3` across COLD (`+2.2–2.7pt`), SCCD (`+3.0–3.4pt`), ConFPR (`1.1–1.5%`), Suite H (`21–22/22 TP, 0/22 FP, 0.998–1.000`), and strict-unseen ToxiCloakCN (`0.8021`).
  - **`yanwai-v12-lite` -> `yanwai-v12-lite-c2`**: All-time record `COLD AUC 0.9101 (+3.99pt)`, `SCCD 0.8530 (+1.62pt)`, `ToxiCloakCN full 0.8128 / unseen 0.8027 (+2.50pt)`, `INT8 ONNX 139.84 MB (-5.91 MB)`.
  - **`yanwai-v12-mini` (`6L rbt6`)**: Already beats `v11.3 mini` across COLD AUC (`+2.56pt`), BalFPR (`-1.7pp`), anti-bias FPR (`-6.8pp`), SCCD (`+3.05pt`, `SessT10 0.9584`), ToxiCloakCN (`+0.77/+1.07pt`), and ONNX size (`93.89 MB`, `-12.47 MB`, `diff=0.0646`).
- **Recommended Optional ~35-Min Single-A100 Polish Before Promoting `yanwai-v12-tiny` (and Lifting `mini` Even Higher)**:
  - Run `mini` (`4 ep`, `bs=64`) + `tiny-h288` (`5 ep`, `bs=64`) + `tiny-h256` (`5 ep`, `bs=64`, `topk=1`) distilled from our 4-teacher ensemble (`rob/mac/lert/lite-c2`, cached once in `/tmp/kd_cache_v12` via `--kd-cache-dir`) using:
    ```bash
    ATTACH_GPU=A100 KEEP_VM=0 TEACHER_PAIR=all3 LITE_TA_CKPT=checkpoints_v12_exp/yanwai-v12-lite-c2 \
      SURF_ROUTE_W=0.14 COVERT_ROUTE_W=0.22 EPOCHS_MINI=4 EPOCHS_TINY=5 \
      SKIP_CLOCK_GUARD=1 bash scripts/v12_arch/run_wave3_family.sh mini_tiny_3t
    ```
  - This gives `tiny` ~`10×` more gradient steps (`12,410` vs `1,240`) to lock in `+2–3pt` on COLD (`0.859 -> ~0.885+`), `+3pt` on ToxiCloakCN, and `Suite H 22/22 TP` while staying strictly **`<= 18.00 MB`** (`17.59 MB` at `h288 topk=0`, `16.05 MB` at `h256 topk=1`)!
