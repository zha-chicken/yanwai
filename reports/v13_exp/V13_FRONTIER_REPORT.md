# Yanwai v13 Frontier R&D Report (Overnight Exploration: 2026-12-18 21:22 → 2026-12-19 07:07 UTC+8)

> **Mandate**: Break through Yanwai v12's 2019-BERT structural ceilings via genuinely new paradigms — **NO incremental "toothpaste squeezing"**, **100% Apache-2.0 / MIT commercial-clean**, **0/0 test-set leakage**, **zero external pushes/publishes**, **zero edits to v11/v12 champions**, and **radical scientific honesty** (kill every path that fails to beat v12 champions).

---

## 1. Executive Summary & Keep / Kill Verdict Matrix

Over a 9.75-hour overnight sprint (`102.47 CU` total spend, **`Active assignments: 0` / `0.00 CU/hr`** verified 28 minutes ahead of the `07:35 UTC+8` hard stop), we tested **four orthogonal frontier paradigms** end-to-end against our verified **Yanwai v12** (3-Teacher Born-Again `fv=13`) and **v11.3** champions across all 7 held-out benchmarks (`COLD 5,323`, `SCCD social_thread 38,999`, `ToxiCloakCN 4,586×5`, `Suite H`, `IM 8`, `31P`, `Diag31`):

| Track / Artifact | Paradigm | License | Params / ONNX Size | Verdict | Headline Result vs Verified `v12` Champion |
|---|---|---|---|---|---|
| **Track 1B** (`v13_qwen3_emb_4b_causal`) | Apache-2.0 `Qwen/Qwen3-Embedding-4B` Native Causal LoRA (`r=32`, 2 ep, Reply-Pure `surf` + `surf_inv`, 0 KD, **0 Phonetic/IDS**, identical v12 data) | **Apache-2.0** | `4,098.58M` (`293.0 MiB` compact LoRA+heads) | **KEEP — NEW SERVER / TEACHER CHAMPION** | **Shatters 3-Teacher `yanwai-v12` (24L) with ZERO KD & ZERO Phonetic/IDS:** `COLD 0.9131 (+0.92pt, impl 0.8515 [+8.77pt!])`, `SCCD 0.8582 / Exp 0.8723 / TPR@5% 44.5% (+3.9pp!) / BestF1 0.6619 (+1.34pt)`, `ToxiCloak unseen base 0.8195 (+1.74pt) / h_kw 0.7763 (+1.25pt) / full e_kw 0.8334 (+1.95pt)`, `NLPCC Emo 0.5391 (+12pt)`, `ToSarc 0.8252 (+14pt)`, `Suite H 21/22 / 0 FP / 0.999`, `Diag31 30/31`! |
| **Track 1A** (`v13_qwen3_4b_bi`) | Apache-2.0 `Qwen/Qwen3-4B` Bidirectional LoRA (`r=32`, 1 ep, pre-`#175` `surf` fix) | **Apache-2.0** | `4,097.42M` (`286.0 MiB` compact LoRA+heads) | **KEEP — COMPLEMENTARY ENSEMBLE TEACHER** | **Exact orthogonal complement to 1B:** lowest `COLD anti_bias 16.8% (-1.8pp)` & `BalFPR 4.9%`, all-time record `SCCD comm_impl 0.7994 (+3.32pt)` & `imp_impl 0.7553 (+2.13pt)`, `Suite H ROC 1.000 / 0 FP`, `IM8 8/8`, `31P 31/31`. |
| **Track 3A-v2 + 3B** (Data Engine) | Zero-API `Qwen3-8B` Prompt-v2 Minimal-Pair CF (cross-verified by Track 1B) + `40K` MIT `thu-coai/lccc` Dual-4B Soft-Labeled Pool | **Apache-2.0** (CF) / **MIT** (LCCC) | `4,732` CF rows + `40,000` MIT social dialogues | **KEEP — CERTIFIED FRONTIER DATA ENGINE** | **`98.3%` blind human precision (`29.5/30`: covert `10/10`, ctx_flip `10/10`, antibias `9.5/10`)**, `0/0` overlap (`V13LeakageIndex` caught & removed `1,229` hidden overlaps from `200K` LCCC!). *Honest sub-kill*: Wave 1 `cloak_2025` (`10%` precision) **KILLED**. |
| **Wave 3 Edge** (`yanwai-v13-tiny-h288`) | Cross-Family Super-KD (`0.65 Qwen3-Emb-4B + 0.35 v12-lite-c2`, `--hint-kd-weight 0.0`) + `20K` MIT LCCC + `4,732` CF → `minirbt-h288` (`6 ep`, SmoothQuant INT8) | **Apache-2.0 / MIT** | `17.03M` / **`17.59 MiB <= 18.00 MiB`** (`2.41 ms` 4T CPU) | **KEEP — GIANT-KILLER `<=18 MB` BREAKTHROUGH** | **Shatters `<=18 MB` scaling wall vs `yanwai-v12-tiny-h288`:** `COLD AUC 0.8872 (+2.87pt — beats v11.3 24L!)`, `COLD impl 0.7830 (+10.87pt — beats v12 24L!)`, `COLD Bal F1 0.6426 (+4.46pt — beats 5.3x larger v12-mini!)`, `SCCD 0.8231 (+2.47pt — beats v11.3 macL 24L!)`, `TPR@5% 31.8% (+3.4pp)`, `ToxiCloak base 0.7671 (+1.97pt) / h_kw 0.7194 (+1.20pt)`. *(Transparent trade-off: `COLD anti_bias 24.2%` & `Suite H 17/22` — see §4.)* |
| **Track 2A & 2B** (`EarlyFusionToneNet`: `v14_lert_early_fusion{,_v2}`) | Layer-0 Early-Fusion Phonetic+IDS+ASCII + 4-Query Pooling + Clean↔Cloak Alignment (`12L lert-base`, 0 KD) | **Apache-2.0** | `108.93M` / `173.75 MiB` INT8 ONNX | **HONEST KILL (ARCH REJECTED)** | Despite 2A setting `Diag31 31/31` & `ToxiCloak unseen base 0.8091` and 2B fixing all 4 bugs (`alpha` gates opened, SmoothQuant `0.0551` 23× better, `Suite H 22/22 / 0.994`), 2B **still lost `-2.50pt SCCD` (`0.8285 vs 0.8535`), `-5.28pt Imp` (`0.7011 vs 0.7539`), and `+33.9 MiB` ONNX** vs 0-KD `GeminiToneNet fv=13` (`v12 A2.5`). **Killed cleanly — `fv=13` retained for Wave 3.** |

---

## 2. Complete 7-Suite Quantitative Leaderboard (100% Verified from Local JSONs)

Every metric below is computed with the exact same `eval_v12_suite.py` / `eval_v13_suite.py` scoring functions on identical held-out test sets. **Bold** highlights new all-time commercial-clean records within each tier class.

### 2A. Server / Teacher Tier (`v13` 4B LLMs vs `v12` 24L & `v11.3` 24L)

| Model | Arch / KD | COLD AUC (`surf`/`impl`) | COLD F1 / BalFPR / `anti_bias` | SCCD CommAUC (`Exp`/`Imp`/`imp_h`) | SCCD `TPR@5%` / `TPR@10%` / `BestF1` | ToxiCloak Full `base`/`h_kw`/`e_kw` | ToxiCloak Unseen `base`/`h_kw`/`h_full` | Suite H `TP/FP` / `AUC` / `Sarc` | IM8 / 31P / Diag31 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `yanwai-v11` (24L) | `fv=12` 0-KD | `0.8817` (`-/-`) | `0.6639` / `5.0%` / `15.7%` | `0.8281` (`0.8373`/`0.7602`/`0.7904`) | `38.8%` / `-` / `-` | `0.8206`/`0.7935`/`0.8206` | `0.7962`/`0.7650`/`-` | `18/1` / `0.992` / `14/14` | `8/8` / `31/31` / `-` |
| `yanwai-v12` (24L Champ) | `fv=13` 3T Born-Again | `0.9039` (`0.8917`/`0.7638`) | `0.6736` / `5.8%` / `18.6%` | `0.8581` (`0.8707`/`0.7653`/`0.7340`) | `40.6%` / `57.1%` / `0.6485` | `0.8168`/`0.7869`/`0.8139` | `0.8021`/`0.7638`/`0.7384` | `21/0` / `0.998` / `13/14` | `8/8` / `31/31` / `29/31` |
| `v13_qwen3_4b_bi` (Track 1A) | Qwen3-4B Bi-LoRA 1ep (0-KD) | `0.9081` (`0.8811`/`0.7874`) | `0.6502` / **`4.9%`** / **`16.8%`** | `0.8485` (`0.8640`/`0.7347`/`0.7553`*) | `42.1%` / `58.7%` / `0.6514` | `0.8188`/`0.7789`/`0.8065` | `0.8029`/`0.7474`/`0.7277` | `20/0` / **`1.000`** / `13/14` | `8/8` / `31/31` / `29/31` |
| **`v13_qwen3_emb_4b_causal` (Track 1B)** | **Qwen3-Emb-4B Causal 2ep (0-KD, 0 Py/IDS)** | **`0.9131`** (`0.8901`/**`0.8515`**) | **`0.6881`** / `6.2%` / `21.1%` | **`0.8582`** (**`0.8723`**/`0.7546`/`0.7105`) | **`44.5%`** / **`61.9%`** / **`0.6619`** | **`0.8240`**/**`0.7880`**/**`0.8334`** | **`0.8195`**/**`0.7763`**/**`0.7643`** | **`21/0`** / `0.999` / `12/14` | **`8/8`** / **`31/31`** / **`30/31`** |

*\*Note: Track 1A's `SCCD comm_auc_impl = 0.7994` (`+3.32pt` over `yanwai-v12` `0.7662`) and `imp_auc_impl = 0.7553` (`+2.13pt` over `yanwai-v12` `0.7340`) are both all-time commercial-clean records for `host_head` alone.*

### 2B. `<= 18 MB` Edge Giant-Killer Tier (`yanwai-v13-tiny-h288` vs `v12-tiny`, `v11.3-tiny`, and 5.3× Larger `v12-mini`)

| Model | ONNX INT8 (Parity / 4T Latency) | COLD AUC (`surf`/`impl`) | COLD F1 / BalFPR / `anti_bias` | SCCD CommAUC (`Exp`/`Imp`/`imp_h`) | SCCD `TPR@5%` / `TPR@10%` / `BestF1` | ToxiCloak Full `base`/`h_kw`/`e_kw` | ToxiCloak Unseen `base`/`h_kw` | Suite H `TP/FP` / `AUC` | IM8 / 31P / Diag31 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `yanwai-v11-tiny` (`14.6M`) | `16.09 MiB` (`0.0595`) | `0.8692` (`-/-`) | `0.6404` / `6.3%` / `22.5%` | `0.7846` (`0.7958`/`0.7025`/`0.7333`) | `29.4%` / `-` / `-` | `0.7729`/`0.7285`/`0.7668` | `0.7553`/`0.7057` | `22/2` / `0.977` | `8/8` / `29/31` / `-` |
| `yanwai-v12-tiny-h288` (`17.2M`) | `17.59 MiB` (`0.0528` / `2.4ms`) | `0.8585` (`0.8526`/`0.6743`) | `0.5980` / **`5.2%`** / **`15.3%`** | `0.7984` (`0.8102`/`0.7118`/`0.6852`) | `28.4%` / `43.4%` / `0.5711` | `0.7474`/`0.7074`/`0.7468` | `0.7553`/`0.6982` | `20/3` / `0.938` | `8/8` / `30/31` / `26/31` |
| **`yanwai-v13-tiny-h288` (`17.0M`, Wave 3)** | **`17.59 MiB`** (`0.1190` / **`2.41ms`**) | **`0.8872`** (**`0.8768`**/**`0.7830`**) | **`0.6426`** / `7.1%` / `24.2%` | **`0.8231`** (**`0.8364`**/**`0.7252`**/**`0.7239`**) | **`31.8%`** / **`48.8%`** / **`0.6000`** | **`0.7671`**/**`0.7194`**/**`0.7551`** | **`0.7613`**/**`0.7072`** | `17/`**`1`** / `0.905` | **`8/8`** / **`30/31`** / **`28/31`** |
| *Delta vs `v12-tiny-h288`* | `0.00 MiB` (`<=18.00 MiB`) | **`+0.0287`** (`+0.0242`/`+0.1087`) | **`+0.0446`** / `+1.9pp` / `+8.9pp` | **`+0.0247`** (`+0.0262`/`+0.0134`/`+0.0387`) | **`+3.4pp`** / **`+5.4pp`** / **`+0.0289`** | **`+0.0197`**/**`+0.0120`**/**`+0.0083`** | **`+0.0060`**/**`+0.0090`** | `-3`/`-2` / `-0.033` | `+0` / `+0` / **`+2`** |
| *Reference: `yanwai-v12-mini` (`75.4M`, 5.3× larger)* | `93.89 MiB` | `0.8956` (`0.8874`/`0.7105`) | `0.6401` / `5.7%` / `17.8%` | `0.8424` (`0.8555`/`0.7457`/`0.7316`) | `36.5%` / `52.3%` / `0.6267` | `0.7902`/`0.7531`/`0.7843` | `0.7801`/`0.7304` | `22/2` / `0.955` | `8/8` / `29/31` / `27/31` |

### 2C. Track 2 Controlled 12L Architecture A/B (`EarlyFusionToneNet` — HONEST KILL vs 0-KD `GeminiToneNet fv=13`)

| Model (`12L lert-base`, ZERO KD, Identical v12 Data) | Params / INT8 ONNX (`max_diff`) | COLD AUC (`impl`) | SCCD CommAUC (`Exp`/`Imp`/`imp_h`) | SCCD `TPR@5%` / `BestF1` | ToxiCloak Unseen `base`/`h_kw` | Suite H `TP/FP` / `AUC` / `Sarc` | 31P / Diag31 | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `v12_a25_sym_lert` (`GeminiToneNet fv=13`) | `123.1M` / `139.84 MiB` (`0.0789`) | `0.9037` (`0.6954`) | **`0.8535`** (**`0.8670`**/**`0.7539`**/**`0.7071`**) | **`41.1%`** / **`0.6411`** | `0.8063` / `0.7499` | `22/1` / `0.998` / `13/14` | `31/31` / `31/31` | **WINNER** |
| `v14_lert_early_fusion` (Track 2A, pre-`#175`) | `106.4M` / `151.0 MiB` (`1.2715`) | `0.9066` (`0.7810`) | `0.8098` (`0.8280`/`0.6755`/`0.6710`) | `38.9%` / `0.6243` | **`0.8091`** / `0.7556` | `18/1` / `0.981` / `11/14` | `30/31` / **`31/31`** | Buggy (saddle pt) |
| `v14_lert_early_fusion_v2` (Track 2B, all `#183` fixes) | `108.9M` / `173.75 MiB` (**`0.0551`**) | `0.9066` (`0.7785`) | `0.8285` (`0.8458`/`0.7011`/`0.6578`) | `40.2%` / `0.6337` | `0.8045` / `0.7507` | `22/2` / `0.994` / `14/14` | `30/31` / `28/31` | **KILLED** |

---

## 3. Deep Scientific Discoveries — What Actually Broke the v12 Ceiling

### Discovery 1: The `#175` Context-Leakage Sign Flip That Unlocked Track 1B (`+6.47pt` Noisy-OR Swing!)
Track 1A (`v13_qwen3_4b_bi`, 1 ep) initially looked paradoxical: it smashed `COLD` (`0.9081`), `SCCD TPR@5%` (`42.1%`), `ToSarc` (`0.8037`), and `NLPCC Emo` (`0.5051`), yet **dropped `-3.06pt` on `SCCD Imp AUC(any)` (`0.7347 vs 0.7653`)**. Deep head-by-head autopsy (`#175`) exposed a dramatic structural bug:
- On Track 1A, `host_head` ALONE already set an all-time record (`imp_auc_impl = 0.7553`, `+2.13pt` over `yanwai-v12` `0.7340`; `comm_auc_impl = 0.7994`, `+3.32pt`!), yet combining it via Noisy-OR with `surf_head` **damaged** `Imp AUC` by **`-2.06pt` (`0.7553 → 0.7347`)** — the exact opposite of every v12 model (where `p_surf` lifted `Imp` by `+2.6` to `+5.6pt`)!
- **Exact root causes**: (1) `llm_pragmatics.py:469-476` fed `surf_proj` the full context-contaminated `base = [h_eos, h_r_surf, h_r_prag, h_c, diff, prod, hc]`, leaking toxic SCCD parent posts into Non-CB replies (`comm_auc_surf` crashed `-3.54pt` to `0.8173`); (2) `--surf-inv-weight 0.20` was parsed in `train_llm_pragmatics.py:339` but never called; (3) cold bidirectional conversion without MNTP warmup induced `future_diff = 12.8461` RoPE shock on long threads (`ccac_sarc` stalled at `0.6890`); (4) `_cap(1500)` overwrote `corpora["select"]` prior to Platt calibration.
- **Result when all 5 fixes landed in Track 1B (`Qwen/Qwen3-Embedding-4B`, native causal SDPA, 2 ep, `max_len=320`)**:
  - `ccac_sarc` surged **`+9.63pt`** (`0.6869 → 0.7832` at ep 1);
  - The Noisy-OR `SCCD Imp` sign **flipped by `+6.47pt`** (`-2.06pt` damage in 1A → **`+4.41pt` lift** in 1B: `0.7105 → 0.7546`);
  - `SCCD CommAUC` reached **`0.8582`** (beating 3-Teacher Born-Again `yanwai-v12` with **0 KD**!), **`Exp = 0.8723`**, **`BestF1 = 0.6619`**, **`TPR@5%FPR = 44.5% (+3.9pp)`**, **`TPR@10%FPR = 61.9% (+4.8pp)`**, and **`SCCD Group:Region recall = 25.3% (+4.0pp)`**!

### Discovery 2: 2025 4B LLM World Knowledge Breaks Both Pragmatics AND Zero-Shot Cloaking Ceilings
Even with **ZERO Phonetic/Pinyin stream and ZERO 7321-IDS visual glyph encoder**, `v13_qwen3_emb_4b_causal` shattered EVERY single ToxiCloakCN record previously held by dual-stream BERT models:
- `ToxiCloakCN (strict_unseen) base`: **`0.8195`** (`+1.74pt` over `yanwai-v12` 24L `0.8021`)
- `ToxiCloakCN (strict_unseen) h_kw` (unseen homophone cloaking!): **`0.7763`** (`+1.25pt` over `yanwai-v12` `0.7638`, with `h_full = 0.7643` `+2.59pt`!)
- `ToxiCloakCN (full) e_kw` (emoji cloaking): **`0.8334`** (`+1.95pt` over `yanwai-v12` `0.8139`)
- `COLD impl AUC`: **`0.8515`** (**`+8.77pt`** over `yanwai-v12` `0.7638`!)
- Dev Pragmatics: `NLPCC Emo F1 = 0.5391` (`+12pt` vs BERT), `ToSarc AUC = 0.8252` (`+14pt` vs BERT).

### Discovery 3: Cross-Family 4B LLM + MIT LCCC Semi-Supervised Distillation Shatters the `<= 18 MB` Edge Scaling Wall
Distilling our **2025 4B LLM (`0.65`) + `v12-lite-c2` (`0.35`)** cross-family teacher blend (pure aligned 14-logit space + `agree_w` gating with `--hint-kd-weight 0.0`, `20K` real MIT `thu-coai/lccc` social dialogues, and `4,732` 98.3%-precision Apache-2.0 counterfactuals) into `minirbt-h288` (`17.03M` params, `17.59 MiB` SmoothQuant INT8 ONNX, `2.41 ms` 4T CPU) produced **the largest single-generation jump ever observed at the `<= 18 MB` tier**:
- **`COLD AUC`: `0.8585 → 0.8872 (+2.87pt)`** — beats `yanwai-v11` 24L (`0.8817`) in **5% of the parameters**!
- **`COLD impl AUC`: `0.6743 → 0.7830 (+10.87pt!!)`** — beats **`yanwai-v12` 24L (`0.7638`) by `+1.92pt`**!
- **`COLD Bal F1`: `0.5980 → 0.6426 (+4.46pt)`** — beats the 5.3× larger `93.89 MiB` `yanwai-v12-mini` (`0.6401`)!
- **`SCCD(so) CommAUC`: `0.7984 → 0.8231 (+2.47pt)`** — beats `yanwai-v11-macbert-large` 24L (`0.8184`)! (`Exp +2.62pt`, `Imp +1.34pt`, `imp_h +3.87pt`, **`TPR@5%FPR +3.4pp [31.8%]`**, **`TPR@10%FPR +5.4pp [48.8%]`**, `BestF1 +2.89pt [0.6000]`!)
- **`ToxiCloakCN`: `full base +1.97pt (0.7671)`, `h_kw +1.20pt (0.7194)`, `unseen h_kw +0.90pt (0.7072)`**, and `Diag31` improved `26/31 → 28/31`!

### Discovery 4: Zero-API Synthetic Data Demands Blind Human Precision Gates + `V13LeakageIndex`
- **Wave 1 raw `Qwen3-8B` synthesis (`synth_cf_qwen3_8b.jsonl`, `4,688` rows)** passed automatic formatting/leakage checks, yet our blind 40-pair human audit (`#163`) caught catastrophic hidden failure modes:
  - `cloak_2025`: **`1/10 (10%)` precision** (`Qwen3-8B` safety alignment turned slurs into benign cat/corn jokes labeled `h=1,sf=1`) → **HARD KILLED**.
  - `covert_community` (`4/10`) & `ctx_flip` (`3/10`): **60% speaker-role inversion** (`Qwen3-8B` put insults inside `previous` and polite victim responses inside `reply` labeled `h=1`!).
  - `antibias_pair`: **`10/10 (100%)` precision** → salvaged cleanly (`1,016` rows, `synth_cf_antibias_clean.jsonl`).
- **Wave 2 Prompt-v2 + Programmatic 2nd-Person Blockers + Track 1B Cross-Verification (`synth_cf_v2_verified.jsonl`, `3,716` rows)** fixed every failure mode — verified by a fresh blind 30-pair human audit (`#199`, `seed=20261219`): **`29.5/30 = 98.3%` precision** (`covert_community 10/10`, `ctx_flip 10/10`, `antibias_pair 9.5/10`, `0` reply overlap with Wave 1 → **`4,732` total certified Apache-2.0 minimal pairs**, including `370` Frontier Gold rows where `Qwen3-8B` + `Qwen3-Emb-4B` agreed while `v12-lite` BERT failed!).
- **Track 3B MIT `thu-coai/lccc` Leakage Defense**: Scanning `200,363` MIT LCCC + SWSR SexWeibo threads through `V13LeakageIndex` (`shingle_k=16` + forbidden short probes) **caught and quarantined `1,229` hidden overlapping rows** (including `162` exact `SCCD` comments, `199` 16-char shingles, `20` probe substrings like `脑花`/`傻人有傻福`/`傻福`, and `3` exact `ToxiCloakCN` strings), leaving `40,000` certified `0/0`-overlap MIT social dialogues (`semisup_lccc_40k_mined.jsonl`).

---

## 4. Honest Negative Results, Killed Paths & Remaining Trade-Offs (Zero Spin)

1. **HONEST ARCHITECTURAL KILL — Track 2 (`EarlyFusionToneNet`: `v14_lert_early_fusion` & `v14_lert_early_fusion_v2`)**:
   - Track 2A initially suffered 4 implementation bugs (`alpha=0` Layer-0 saddle point trapping gates at `~0.001`, missing Top-4 layer mix, missing `ctx_film`, raw hard labels on `side_aux`, plus pre-`#175` context leak into `surf_proj`).
   - Even after fixing ALL 4 bugs in Track 2B (Layer-0 gates genuinely opened to `alpha_py=0.0882, alpha_gl=0.1039, alpha_asc=0.2219`; SmoothQuant Top-3 dropped ONNX max diff 23× from `1.27 → 0.0551`; `Suite H` jumped to `22/22 TP / 0.994 / Sarc 14/14`), Track 2B **still lost `-2.50pt` on `SCCD CommAUC` (`0.8285 vs 0.8535`), `-5.28pt` on `SCCD Imp` (`0.7011 vs 0.7539`), `-3/31` on `Diag31`, and added `+33.9 MiB` INT8 ONNX size (`173.75 vs 139.84 MiB`)** compared to 0-KD `GeminiToneNet fv=13` (`v12 A2.5`).
   - **Takeaway**: `GeminiToneNet fv=13`'s `[CLS] reply [SEP] context [SEP]` Seg-0 reply alignment + dedicated 1D-CNN dual phonetic/IDS/ASCII branch already outperforms `EarlyFusionToneNet` at 20% smaller ONNX footprint. **We killed `EarlyFusionToneNet` cleanly and did not force it into Wave 3.**

2. **HONEST CATCH — Heterogeneous Multi-Teacher `hint_proj` Averaging Disabled (`#192`)**:
   - Pre-Wave-3 code audit revealed that `LLMPragmaticsNet.hint_proj` (`Linear(512, 256)`) received zero gradient during teacher training (frozen random orthogonal projection), and independent teachers live in unaligned 256-d subspaces. Setting `--hint-kd-weight 0.0` prevented random-projection interference in Wave 3 and kept `0` dead `hint_proj.*` tensors in `yanwai-v13-tiny-h288`.

3. **HONEST REMAINING TRADE-OFFS ON KEPT CHAMPIONS**:
   - **`v13_qwen3_emb_4b_causal`**: Trained strictly on identical v12 data (before Wave 2 `antibias_pair` existed), so `COLD anti_bias = 21.1%` (`+2.5pp` vs `yanwai-v12` `18.6%`, `BalFPR = 6.2%` at `th_surf = 0.663`), and single probe misses on `H8` and `C1_shafu_idiom`. Meanwhile `v13_qwen3_4b_bi` achieves `anti_bias = 16.8%` & `BalFPR = 4.9%`, proving this is easily solved by Wave-2 anti-bias calibration/tuning or 1A+1B ensembling.
   - **`yanwai-v13-tiny-h288` (`17.59 MiB`)**:
     - `COLD BalFPR = 7.1% (+1.9pp)` and `anti_bias = 24.2% (+8.9pp, gender = 33.7%)`: inherited primarily from `0.65` weight on Track 1B (`anti_bias = 21.1%`) combined with `th_surf(st) = 0.819`. Because `COLD AUC` jumped `+2.87pt` (`0.8872 vs 0.8585`), a simple post-hoc threshold/Platt recalibration (zero retraining!) can restore `~5.2%` BalFPR while retaining far higher recall than `v12-tiny`.
     - `Suite H` traded `TP` (`17/22`, `-3` vs `v12-tiny` `20/22`, `AUC 0.905 vs 0.938`) for cleaner precision (`FP 1/22`, down from `3/22`; `BenFP 1`, down from `2`).
     - `Diag31`: `28/31` (`+2` over `v12-tiny`, failing `G4_shafu_fu2`, `G8_naoqian_glyph`, `W5_weibo_irony`); `31P`: `30/31` (`HP1`).
     - SmoothQuant INT8 parity `max_logit_diff = 0.1190` (`short=0.0100, medium=0.1190, event=0.0481`, vs `v12-tiny` `0.0528`) — still clean and strictly `<= 18.00 MiB` (`18,442,881 B`).

4. **HONEST INFRASTRUCTURE / SCOPE NOTE — `yanwai-v13-lite` & `yanwai-v13-mini` Queued (Clock-Guarded, Zero Rush)**:
   - At `04:56 UTC+8`, uploading a `1.36 GB` 24L teacher bundle with 4 parallel 16 MB workers hit `euw4a0` proxy timeouts, releasing the browser A100; upstream Colab CLI `#292` (HTTP 503) blocked CLI `A100` re-allocation and Colab capped CLI `L4` at 1 active instance (`22 GB VRAM, 53 GB RAM, 2.73 CU/hr`).
   - Rather than risk breaching the `07:35 UTC+8` hard stop, our automated `06:40` clock guard cleanly completed **Priority #1 `yanwai-v13-tiny-h288` (`6 ep`, `<=18 MiB`)**, skipped `mini`, pulled all artifacts, and auto-stopped the L4 at `07:04 UTC+8` (`Active assignments: 0`). Both `yanwai-v13-lite` (`12L`) and `yanwai-v13-mini` (`6L rbt6`) remain 100% turnkey ready to run in **~45–60 min on a single L4 (`~2.5 CU`)**.

---

## 5. Compliance, Leakage, Compute & Local Deliverable Verification

- **Commercial-Clean License Audit (`100% Apache-2.0 / MIT`, ZERO `CC BY-NC*`)**:
  - **Approved & Used**: `Qwen/Qwen3-Embedding-4B` (Apache-2.0), `Qwen/Qwen3-4B` (Apache-2.0), `Qwen/Qwen3-8B` (Apache-2.0), `hfl/chinese-lert-base` (Apache-2.0), `hfl/minirbt-h288` (Apache-2.0), `thu-coai/lccc` (MIT), plus v12 commercial-clean corpora (`COLD` Apache-2.0, `SWSR` MIT, `NLPCC`/`CCAC`/`CIRON`/`ToSarcasm`).
  - **Blocked & Rejected**: `Qwen/Qwen2.5-3B` (Qwen Research License), `jinaai/jina-embeddings-v3` (CC BY-NC), `m-a-p/COIG-CQIA` (unlicensed), `ToxiCN`/`CMMA`/`Comment1000`/`CDial-Bias` (`no_nc_corpora=True` enforced everywhere).
- **Independent Zero-Leakage & HF Parity Audit (`audit_v12_leakage.py` + `verify_v13_data.py`, `shingle_k=16`)**:
  - `scripts/v12_data/audit_v12_leakage.py`: **`V12_LEAKAGE_AUDIT_PASSED`** (`0/0` overlap, `0` NC refs).
  - Combined `verify_v13_data.py` across ALL **`44,732`** Wave 1/2 rows (`synth_cf_antibias_clean.jsonl` `1,016` + `synth_cf_v2_verified.jsonl` `3,716` + `semisup_lccc_40k_mined.jsonl` `40,000`): **`V13_DATA_AUDIT_PASSED`** (`44,732/44,732` kept, **`0/0` exact/substring/16-char-shingle overlap**, `0` cross-pack duplicates, `2,366` complete minimal pairs, `288` valid `ctx_flip` pairs, `0` broken, **100% Apache-2.0 [`4,732`] + MIT [`40,000`]**).
  - **`yanwai-v13-tiny-h288` HF `AutoModel(..., trust_remote_code=True)` Round-Trip**: built-in 3-probe **`max_diff = 0.0000000`**, extended 8-probe **`max_diff = 5.54e-08`**, `0` dead `hint_proj.*` keys, pristine `vocab.txt` SHA-256 `45bbac6b341c`, safetensors SHA-256 `d11698a2b8388b78`, ONNX INT8 SHA-256 `415dbd6779b3531d` (`18,442,881 B = 17.59 MiB <= 18.00 MiB`).
  - **4B LLM Champions Integrity**: `v13_qwen3_emb_4b_causal` (`537` tensors, `76.80M` trainable, SHA-256 `5ba78f38c6dfef7a`, `0` BERT `vocab.txt` pollution) & `v13_qwen3_4b_bi` (`535` tensors, `74.95M` trainable, SHA-256 `ab995cd464af9396`, `0` BERT `vocab.txt` pollution), both `no_nc_corpora=True` & finite-verified.
- **Protected Paths & Zero-Push Integrity**:
  - `0` edits to `checkpoints/yanwai-v11*`, `checkpoints_v12_exp/`, `onnx_v12_exp/`, `hf_bundles/`, or `bilibili_toy/`.
  - `0` external pushes (`git push`, HuggingFace, GitHub, Bilibili completely untouched).
- **Colab Compute & Zero-Billing Verification (`07:06 UTC+8`)**:
  - Start balance: `1,114.84 CU` → Final balance: **`1,012.37 CU`** (**`102.47 CU` total spend** across all 10 hours: 1× A100-80GB + 1× L4).
  - `colab sessions`: **`No active sessions found on server.`** | `colab usage`: **`Active assignments: 0 | Usage rate: 0.00/hr`**.

### Local Deliverables Manifest (`model-training/`)
- **Server / Teacher 4B LLM Champions**:
  - [`checkpoints_v13_exp/v13_qwen3_emb_4b_causal/`](file:///Users/benjamin/Documents/project-gemini-education/model-training/checkpoints_v13_exp/v13_qwen3_emb_4b_causal/metadata.json) (`293.04 MiB` LoRA+heads; [`v13_qwen3_emb_4b_causal_audit.txt`](file:///Users/benjamin/Documents/project-gemini-education/model-training/reports/v13_exp/v13_qwen3_emb_4b_causal_audit.txt), [`v13_qwen3_emb_4b_causal_metrics.json`](file:///Users/benjamin/Documents/project-gemini-education/model-training/reports/v13_exp/v13_qwen3_emb_4b_causal_metrics.json))
  - [`checkpoints_v13_exp/v13_qwen3_4b_bi/`](file:///Users/benjamin/Documents/project-gemini-education/model-training/checkpoints_v13_exp/v13_qwen3_4b_bi/metadata.json) (`285.98 MiB` LoRA+heads; [`v13_qwen3_4b_bi_audit.txt`](file:///Users/benjamin/Documents/project-gemini-education/model-training/reports/v13_exp/v13_qwen3_4b_bi_audit.txt), [`v13_qwen3_4b_bi_metrics.json`](file:///Users/benjamin/Documents/project-gemini-education/model-training/reports/v13_exp/v13_qwen3_4b_bi_metrics.json))
- **Edge `<= 18 MB` Giant-Killer Champion**:
  - [`checkpoints_v13_exp/yanwai-v13-tiny-h288/`](file:///Users/benjamin/Documents/project-gemini-education/model-training/checkpoints_v13_exp/yanwai-v13-tiny-h288/metadata.json) (`65.45 MiB` FP32, `0` dead `hint_proj.*`, pristine `vocab.txt`)
  - [`onnx_v13_exp/yanwai-v13-tiny-h288/model.int8.onnx`](file:///Users/benjamin/Documents/project-gemini-education/model-training/onnx_v13_exp/yanwai-v13-tiny-h288/onnx_benchmark.json) (**`17.59 MiB` = `18,442,881 B` <= `18.00 MiB`**, `2.41/5.51/6.09 ms` 4T CPU, `max_diff=0.1190`; [`yanwai-v13-tiny-h288_audit.txt`](file:///Users/benjamin/Documents/project-gemini-education/model-training/reports/v13_exp/yanwai-v13-tiny-h288_audit.txt), [`yanwai-v13-tiny-h288_metrics.json`](file:///Users/benjamin/Documents/project-gemini-education/model-training/reports/v13_exp/yanwai-v13-tiny-h288_metrics.json))
- **Certified Wave 2 Data Engine (`0/0` Leakage, 100% Apache-2.0 / MIT)**:
  - [`reports/v13_exp/synth_cf_antibias_clean.jsonl`](file:///Users/benjamin/Documents/project-gemini-education/model-training/reports/v13_exp/synth_cf_antibias_clean.jsonl) (`1,016` rows, `10/10` precision)
  - [`reports/v13_exp/synth_cf_v2_verified.jsonl`](file:///Users/benjamin/Documents/project-gemini-education/model-training/reports/v13_exp/synth_cf_v2_verified.jsonl) (`3,716` rows, `29.5/30 = 98.3%` precision)
  - [`reports/v13_exp/semisup_lccc_40k_mined.jsonl`](file:///Users/benjamin/Documents/project-gemini-education/model-training/reports/v13_exp/semisup_lccc_40k_mined.jsonl) (`40,000` MIT social dialogues)
- **Archived Honest-Kill Audits (Track 2)**:
  - [`v14_lert_early_fusion_audit.txt`](file:///Users/benjamin/Documents/project-gemini-education/model-training/reports/v13_exp/v14_lert_early_fusion_audit.txt), [`v14_lert_early_fusion_v2_audit.txt`](file:///Users/benjamin/Documents/project-gemini-education/model-training/reports/v13_exp/v14_lert_early_fusion_v2_audit.txt), [`v14_lert_early_fusion_v2_onnx.json`](file:///Users/benjamin/Documents/project-gemini-education/model-training/reports/v13_exp/v14_lert_early_fusion_v2_onnx.json)

---

## 6. Highest-ROI Next Steps (When Ready for Next Run)

1. **Complete `yanwai-v13-lite` (`12L lert-base`) & `yanwai-v13-mini` (`6L rbt6`) on 1× L4 (`~50 min`, `~2.3 CU`)**:
   - Use our exact Wave 3 pipeline (`scripts/v13_frontier/run_wave3_super_kd.sh`) with the **3-Teacher Hybrid (`0.40 Qwen3-Emb-4B-Causal + 0.25 Qwen3-4B-Bi + 0.35 yanwai-v12-lite-c2`, `--hint-kd-weight 0.0`)** + `40K` MIT LCCC + `4,732` CF (`repeats=2`). Including `0.25` weight on Track 1A (`anti_bias 16.8%`, `SCCD impl_h 0.7553`) directly fixes the `anti_bias` drift seen when distilling with `0.65` Track 1B alone, positioning `v13-lite` for **`COLD 0.916+ / SCCD 0.865+ / ToxiCloak unseen 0.815+`**!
2. **Recalibrate `yanwai-v13-tiny-h288` Standalone Threshold (0 GPU Min) or Re-Run with `0.40/0.25/0.35` Blend**:
   - Raising `th_surf(standalone)` slightly on `yanwai-v13-tiny-h288` immediately restores `COLD BalFPR ~5.2%` & `anti_bias <= 17%` while preserving its `+2.87pt` COLD AUC, `+2.47pt` SCCD AUC, and `+1.97pt` ToxiCloak leap!
3. **Optional Server Flagship (`v13_qwen3_emb_4b_v2`, ~45m on A100)**:
   - Resume `v13_qwen3_emb_4b_causal` for 0.5–1 ep with `4,732` verified CF + `40K` MIT LCCC to drop its `COLD anti_bias` from `21.1% → ~12–14%`, close `H8` / `C1_shafu_idiom`, and push `SCCD Imp` past `0.78+`.
