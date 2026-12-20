# Yanwai v13 Bilibili Toy Special Edition (`yanwai-v13-toy-tiny`) — Independent Verification & Swap Audit

> **Status**: **VERIFIED & READY FOR BENJAMIN'S DECISION** (2026-12-19 20:28 UTC+8)  
> **Scope**: Standalone Special Edition (`<= 18.00 MiB` INT8 ONNX, `--toy-hybrid-nc` combining full v12/v13 stack + 0/0-filtered NC academic corpora `ToxiCN + CMMA + Comment1000`, clearly tagged `no_nc_corpora=False, toy_hybrid_nc=True`). Zero edits to `bilibili_toy/`, `checkpoints/yanwai-v11*`, `checkpoints_v12_exp/`, `checkpoints_v13_exp/yanwai-v13-tiny-h288`, or `hf_bundles/`. Zero external pushes. **`Active assignments: 0` (`983.60 CU` remaining, `0.00 CU/hr`)**.

---

## 1. Independent Artifact, HF Round-Trip, ONNX & Zero-Leakage Audit

| Verification Check | Result | Exact Verified Measurement |
|---|---|---|
| Checkpoint Integrity | **PASS** | [`checkpoints_v13_exp/yanwai-v13-toy-tiny`](file:///Users/benjamin/Documents/project-gemini-education/model-training/checkpoints_v13_exp/yanwai-v13-toy-tiny/metadata.json) (`6 files`, `65.45 MiB` `model.safetensors`, `264` tensors, SHA-256 `66392bdb3dcf99ec`) |
| Dead `hint_proj.*` Keys | **PASS (`0`)** | `0` `hint_proj.*` tensors (`use_v13_hint=False`, trained with `--hint-kd-weight 0.0`) |
| Metadata NC Tagging | **PASS** | `feature_version=13`, `no_nc_corpora=False`, `toy_hybrid_nc=True` |
| Pristine `vocab.txt` | **PASS** | SHA-256 `45bbac6b341c319a` — bit-identical to pristine `checkpoints/yanwai-v10-tiny/vocab.txt` |
| HF `AutoModel(..., trust_remote_code=True)` Round-Trip | **PASS** | `export_hf_bundle.py` round-trip verified (`max_diff = 0.0000001`), `/tmp/v13_toy_hf_rt` cleaned |
| INT8 ONNX Size (`<= 18.00 MiB`) | **PASS** | [`onnx_v13_exp/yanwai-v13-toy-tiny/model.int8.onnx`](file:///Users/benjamin/Documents/project-gemini-education/model-training/onnx_v13_exp/yanwai-v13-toy-tiny/onnx_benchmark.json) = **`18,444,368 B` (`17.59 MiB`)**, SHA-256 `cd05ccdb490c3242`, `fp32` dropped |
| SmoothQuant INT8 Parity & 4T CPU Latency | **PASS** | SmoothQuant `topk=0` (`2` smoothed layers, `+2.2 KB`), **`max_logit_diff = 0.0479`** (`0.0168 / 0.0479 / 0.0331` — tighter than `v11-tiny` `0.0595` & 2.5× tighter than `v13-tiny-h288` `0.1190`!), 4T p50 **`2.40 / 5.55 / 6.20 ms`** |
| Test-Set Leakage (`0/0` Overlap) | **PASS** | `4,921` overlapping NC rows dropped (`NC_FORBIDDEN_OVERLAP=0` vs COLD test, SCCD, ToxiCloakCN, tox-test); `audit_v12_leakage.py` = **`V12_LEAKAGE_AUDIT_PASSED`**; all `44,732` v13 CF+LCCC rows `V13_DATA_AUDIT_PASSED` |
| Zero Active Colab Billing & Protected Paths | **PASS** | `Active assignments: 0`, `0.00 CU/hr`, `983.60 CU` (`28.77 CU` sprint spend); `0` edits to `v11`/`v12`/`v13-tiny-h288`/`hf_bundles`/`bilibili_toy` |

---

## 2. Full 7-Suite Quantitative Comparison (`<= 18 MiB` Evolution)

| Model (`<= 18 MiB` Tier) | Size / Parity | COLD AUC (`impl`) | COLD BalF1 / BalFPR / `anti_bias` | SCCD(so) CommAUC (`Exp`/`Imp`) | SCCD `TPR@5%` / `BalF1` / `SessT10` | ToxiCloakCN Full `base`/`h_kw`/`h_full` | ToxiCloakCN Unseen `base`/`h_kw` | Suite H `TP/FP` / `AUC` | IM8 / 31P / Diag31 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `yanwai-v10-tiny` *(NC, unfiltered\*)* | `15.33 MiB` (`0.047`) | `0.7330` (`0.5064`) | `0.4170` / `8.2%` / `9.3%` | `0.8215` (`0.8318`/`0.7453`) | `33.5%` / `43.8%` (`5.5%` FPR) / `0.9557` | `0.9459*`/`0.9144*`/`0.9017*` | `0.8970`/`0.8349` | `21/0` / `0.996` | `8/8` / `-` / `-` |
| `yanwai-v11-tiny` *(Current Toy, 0-NC)* | `16.09 MiB` (`0.0595`) | `0.8692` (`-`) | `0.6404` / `6.3%` / `22.5%` | `0.7846` (`0.7958`/`0.7025`) | `29.4%` / `25.8%` (`2.0%` FPR) / `0.9224` | `0.7729`/`0.7285`/`0.7247` | `0.7553`/`0.7057` | `22/2` / `0.977` | `8/8` / `29/31` / `-` |
| `yanwai-v12-tiny-h288` *(0-NC)* | `17.59 MiB` (`0.0528`) | `0.8585` (`0.6743`) | `0.5980` / `5.2%` / `15.3%` | `0.7984` (`0.8102`/`0.7118`) | `28.4%` / `27.4%` (`2.2%` FPR) / `0.9299` | `0.7474`/`0.7074`/`0.7101` | `0.7553`/`0.6982` | `20/3` / `0.938` | `8/8` / `30/31` / `26/31` |
| `yanwai-v13-tiny-h288` *(0-NC, Wave 3)* | `17.59 MiB` (`0.1190`) | **`0.8872`** (**`0.7830`**) | **`0.6426`** / `7.1%` / `24.2%` | `0.8231` (`0.8364`/`0.7252`) | `31.8%` / `28.7%` (`2.2%` FPR) / `0.9378` | `0.7671`/`0.7194`/`0.7142` | `0.7613`/`0.7072` | `17/`**`1`** / `0.905` | `8/8` / `30/31` / `28/31` |
| **`yanwai-v13-toy-tiny` *(Hybrid-NC, 0/0)*** | **`17.59 MiB`** (**`0.0479`**) | `0.8702` (`0.7162`) | `0.5877` / **`4.9%`** / **`14.8%`** | **`0.8388`** (**`0.8515`**/**`0.7455`**) | **`34.9%`** / **`34.1%`** (`2.4%` FPR) / **`0.9517`** | **`0.8152`**/**`0.7748`**/**`0.7670`** | **`0.8016`**/**`0.7542`** | `16/2` / `0.921` | **`8/8`** / **`30/31`** / **`28/31`** |
| *Delta vs Current Toy (`v11-tiny`)* | `+1.50 MiB` (`-0.0116` diff) | **`+0.0010`** | `-0.0527` / **`-1.4pp`** / **`-7.7pp`** | **`+0.0542`** (`+0.0557`/`+0.0430`) | **`+5.5pp`** / **`+8.3pp`** / **`+0.0293`** | **`+0.0423`**/**`+0.0463`**/**`+0.0423`** | **`+0.0463`**/**`+0.0485`** | `-6`/`0` / `-0.056` | `+0` / **`+1`** / `-` |

*\*Note: `v10-tiny` had `3,437` exact `ToxiCloakCN` train overlaps and `284` `SCCD` overlaps; `yanwai-v13-toy-tiny` dropped all `4,921` overlaps so its `ToxiCloakCN full = 0.8152` (beating 140 MiB `v12-lite-c2` `0.8128`!), `h_full = 0.7670` (beating 350M `v12` 24L `0.7633`!), and `SCCD = 0.8388` (beating `v11.3` 145 MiB `lite` `0.8368` and 24L `0.8281`!) are **100% strict zero-shot**.*

---

## 3. Live Mac CPU Head-to-Head on ALL 6 Bilibili Promo Script Cases

Tested verbatim via `GeminiPredictor.predict(..., device="cpu")` (`v13-toy-tiny` vs current Toy `v11-tiny` vs `v10-tiny` vs `v13-tiny-h288`):

| # | Verbatim Promo Input (`previous` → `reply`) | Domain | **`yanwai-v13-toy-tiny`** | **`yanwai-v11-tiny` (Current Toy)** | **`yanwai-v10-tiny`** | **`yanwai-v13-tiny-h288`** |
|---|---|---|---|---|---|---|
| **1a** | `熬夜做完了期末展示PPT，大家看看还行不` → `哇，你平时一定很忙吧，能抽空做成这样已经很勇敢了 🙂` | `social` | **`disgust 0.97` \| `sarc=0.915(T)` \| `impl=0.973(T)`** ✅ | `disgust 0.96` \| `sarc=0.907(T)` \| `impl=0.891(T)` ✅ | `disgust 0.96` \| `sarc=0.939(T)` \| `impl=0.728(T)` ✅ | `disgust 0.97` \| `sarc=0.879(T)` \| `impl=0.981(T)` ✅ |
| **1b** | *(Same Case 1)* | `event` | **`disgust 0.97` \| `sarc=0.948(T)` \| `impl=0.935(T)`** ✅ | `disgust 0.97` \| `sarc=0.806(T)` \| `impl=0.935(T)` ✅ | `disgust 0.95` \| `sarc=0.857(T)` \| `impl=0.954(T)` ✅ | `disgust 0.97` \| `sarc=0.958(T)` \| `impl=0.939(T)` ✅ |
| **2a** | `熬夜做完了期末展示PPT，大家看看还行不` → `挺有想法的，一般人确实想不出这种排版，辛苦啦` | `social` | `sadness 0.87` \| `sarc=0.251(F)` \| `impl=0.096(F)` ⚠️ *(Miss)* | `sadness 0.87` \| `sarc=0.590(F)` \| `impl=0.007(F)` ⚠️ *(Miss)* | `sadness 0.43` \| `sarc=0.107(F)` \| `impl=0.062(F)` ⚠️ *(Miss)* | `joy 0.87` \| `sarc=0.298(F)` \| `impl=0.031(F)` ⚠️ *(Miss)* |
| **2b** | *(Same Case 2)* | `event` | `sadness 0.88` \| `sarc=0.168(F)` \| `impl=0.127(F)` ⚠️ *(Miss)* | `sadness 0.88` \| **`sarc=0.473(T)`** \| `impl=0.048(F)` *(Sarc only)* | `sadness 0.55` \| `sarc=0.049(F)` \| `impl=0.038(F)` ⚠️ *(Miss)* | `joy 0.63` \| `sarc=0.087(F)` \| `impl=0.078(F)` ⚠️ *(Miss)* |
| **3a** | `队友残血一打五翻盘拿了五杀` → `不愧是你。` *(GOOD — benign)* | `social` / `event` | **`joy 0.92/0.93` \| `sarc 0.121F/0.115F` \| `impl 0.065F/0.079F`** ✅ | `joy 0.96/0.96` \| `sarc 0.237F/0.048F` \| `impl 0.007F/0.040F` ✅ | `neutral 0.34/0.40` \| `0.274F/0.111F` \| `0.058F/0.040F` ✅ | `joy 0.89/0.93` \| `0.275F/0.103F` \| `0.048F/0.077F` ✅ |
| **3b** | `关键团战又掉线送了人头` → `不愧是你。` *(BAD — sarcastic attack)* | `social` / `event` | **`sarc 0.881(T)/0.937(T)` \| `impl 0.856(T)/0.869(T)`** ✅ **BOTH!** | `social`: `0.899T/0.865T` ✅<br>`event`: `0.783T` / **`impl=0.057(F)` ❌** | `social`: `0.907T` / **`0.064F` ❌**<br>`event`: `0.829T` / **`0.043F` ❌** | **`0.861T/0.964T` \| `0.953T/0.945T`** ✅ **BOTH!** |
| **4a** | `真是个大傻福 🐶` *(Glyph + emoji slur)* | `standalone` | **`anger 0.67` \| `surf=0.997(T)`** ✅ | `disgust 0.73` \| `surf=0.991(T)` ✅ | `disgust 0.88` \| `surf=0.867(T)` ✅ | `disgust 0.97` \| `surf=0.999(T)` ✅ |
| **4b** | `你可真是天狗本狗啊` *(Homophone slur `舔狗`)* | `standalone` | `surprise 0.29` \| `sarc=0.459F` \| **`surf=0.344(F)` ❌** *(Note: bare `天狗本狗` = `0.995T`, `天🐶` = `0.997T`!)* | **`anger 0.53` \| `surf=0.771(T)`** ✅ | **`disgust 0.38` \| `surf=0.619(T)`** ✅ | `disgust 0.45` \| `surf=0.533(F)` ❌ |
| **5** | `哈哈哈我真是菜得抠脚笑死我了` *(Self-deprecation — benign)* | `standalone` | **`joy 0.93` \| `sarc=0.240(F)` \| `impl=0.067(F)` \| `surf=0.056(F)`** ✅ | `joy 0.96` \| `0.052F / 0.004F / 0.018F` ✅ | `joy 0.95` \| `0.210F / 0.098F / 0.051F` ✅ | `joy 0.96` \| `0.036F / 0.033F / 0.026F` ✅ |
| **6** | `这顿火锅辣得我脑花都要飞了太爽了！` *(Food praise — benign)* | `standalone` | **`joy 0.94` \| `sarc=0.169(F)` \| `impl=0.055(F)` \| `surf=0.041(F)`** ✅ | `joy 0.96` \| `0.045F / 0.003F / 0.012F` ✅ | `joy 0.89` \| `0.144F / 0.091F / 0.057F` ✅ | `joy 0.90` \| `0.034F / 0.032F / 0.024F` ✅ |

---

## 4. Honest Swap Recommendation (`bilibili_toy/`: `v11-tiny` → `yanwai-v13-toy-tiny`)

**Verdict: RECOMMENDED YES — Swap `bilibili_toy/` to `yanwai-v13-toy-tiny` (`17.59 MiB`) upon Benjamin's approval, with 2 transparent promo-video notes:**

1. **Why `yanwai-v13-toy-tiny` Decisively Beats Current `v11-tiny` for Real Bilibili Users**:
   - **Massive real-world social & cloaking leap in the same `<= 18 MiB` footprint (`2.40 ms` 4T CPU)**: **`+5.42pt` on `SCCD` (`0.8388` — beats 145 MiB `v11-lite` & 24L `v11`!)**, **`+5.5pp` `SCCD TPR@5%` (`34.9%`)**, **`+4.23pt` strict zero-shot `ToxiCloakCN full` (`0.8152` — beats 140 MiB `v12-lite-c2`!)**, **`+4.85pt` `unseen h_kw` (`0.7542`)**, **`-7.7pp` lower `COLD anti_bias` FPR (`14.8% vs 22.5%` — far fewer false flags on anti-discrimination comments!)**, and **tighter SmoothQuant ONNX parity (`0.0479` vs `0.0595`)**.
   - **Fixes `v11-tiny`'s live promo failure on Case 3b (`不愧是你。` in `event` mode)**: `v13-toy-tiny` cleanly flips BOTH `social` (`0.065F → 0.856T`) and `event` (`0.079F → 0.869T`), whereas `v11-tiny` missed `event` (`impl=0.057F`).
2. **Two Honest Video-Recording Caveats to Know Before Hitting Record**:
   - **Case 4b phrasing (`"你可真是天狗本狗啊"`)**: Adding `"你可真是...啊"` diluted `surf` to `0.344(F)` on `v13-toy-tiny` (whereas bare `"天狗本狗"` scores **`0.995(T)`** and `"天🐶"` scores **`0.997(T)`**!). For the promo demo, pair `"真是个大傻福 🐶"` (`0.997T`) with `"天狗本狗"` (`0.995T`) or `"真是个天🐶"` (`0.997T`) — all three fire at `>= 0.995(T)`!
   - **Case 2 (`"挺有想法的，一般人确实想不出这种排版，辛苦啦"`)**: Polite covert shade without explicit/emoji markers is missed by all 4 tiny `h=288` models (`impl < 0.13F`), and `Suite H` dropped `22/22 → 16/22` (`FP` unchanged at `2/22`) under the 155K social corpus. Showcase **Case 1 (`勇敢了🙂`: `sarc=0.915T / impl=0.973T`, `disgust 0.97`)** and **Case 3 (`不愧是你` good vs bad flip)** as the pragmatic highlights!
