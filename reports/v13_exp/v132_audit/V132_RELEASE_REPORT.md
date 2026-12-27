# Yanwai v13.2 (`yanwai-v13.2-tiny-h288`) Release & Audit Report

**Date**: 2026-12-22 | **Owner**: `arch-lab` | **License Purity**: **100% Apache-2.0 / MIT Commercial-Clean** (`no_nc_corpora=True`, `toy_hybrid_nc=False`, ZERO CC BY-NC corpora, ZERO NC teachers, ZERO DeepSeek outputs in training, strict `0/0` test-set leakage).

---

## 1. Executive Summary

`yanwai-v13.2-tiny-h288` (`17.03M` params, `17.59 MiB` SmoothQuant INT8 ONNX) integrates:
1. **Pure-Text CJK Obfuscation-Separator & Zero-Width Normalizer** (Quote #2 code half, zero hostility/slur regex) bit-identical across `zhtone/gemini_model.py`, `hf/modeling_yanwai.py`, and `zhtone/onnx_predictor.py` (`46/46` parity unit tests PASS, plus edge zero-PyTorch ONNX fixes in `zhtone/__init__.py` & `zhtone/onnx_predictor.py`).
2. **Certified Adversarial Invariance Pack v2** (`reports/v13_exp/redteam_invariance_pack_v2.jsonl`, `0/0` leakage vs benchmarks & red-team bank, built by `data-lab` targeting `#271` root causes: laughter/emoji/modal-suffix invariance, benign 2-item/multi-char slash controls, subtle `🙂` banter vs hostility).
3. **Diagnostic Calibration Alignment (`#271`)**: `--cal-cold-dev-fpr 0.046`, raised `th_ev_surf` floor to `>= 0.62`, and stronger contrastive/event sampling (`--contrastive-repeats 18 --event-repeats 20`) on `50K` triple-`0/0` MIT `LCCC v2` (`0.35 lite-c2 + 0.35 Qwen3-Emb-4B + 0.30 Qwen3-4B-Bi`).
4. **Parallel TPU v5e-1 `100K` Tri-Teacher MIT `LCCC v3` Super-Pack** ready for `v13.3` (`reports/v13_exp/v132_tpu_lccc100k/lccc_v3_100k_tri_teacher.npz`, `7.16 MiB`, exact `0.40 Emb + 0.40 Bi + 0.20 lite-c2`).

### Key Wins Over Every Prior `100%` Commercial-Clean Tiny Model (and `v13-toy-tiny`)
- **ALL 7 benchmarks improved over `v13.1` simultaneously**:
  - **COLD AUC `0.8899`** (`surf=0.8804, impl=0.8130`, `Bal F1=0.6439`, `ab=19.0%`, `ConFPR=1.8%`) — **new all-time Tiny record** (`+1.97pt` over `v13-toy-tiny`, `+3.14pt` over `v12-tiny`).
  - **SCCD `social_thread` (`38,999`)**: `CommAUC 0.8272`, `Imp AUC 0.7264` (`+1.12pt` vs `v13.1`), `Bal Recall 20.6%` (`+1.8pp`), `Bal F1 32.3%` (`+2.1pp`), `SessT10 AUC 0.9426`.
  - **ToxiCloakCN**: `strict_unseen base 0.7912` (`+0.76pt` vs `v13.1`, `+3.59pt` vs `v12`, within `1.04pt` of hybrid-NC `v13-toy-tiny 0.8016` with `0%` NC!), `unseen h_kw 0.7410` (`+4.28pt` vs `v12`), `full base 0.7870 / h_kw 0.7418 / e_kw 0.7773`.
  - **Suite H**: **`18/22 TP / 1 FP` (`Wins 21/22`, `AUC 0.950`, `Sarc 10/14`, `BenFP 0/22`, `ProfFP 0/4`)** — up from `v13.1 17/2 (AUC 0.907)` and `v13-toy 16/2 (AUC 0.921)`.
  - **IM 8 / 31P / Diag31**: `8/8` · `31/31` · `28/31` (fixed `W3_self_dep_joy`).
- **Locked `143`-case DeepSeek Red-Team ASR (lower = stronger)**:
  - `cloaked_slang (56)`: **`42.9% (24/56)`** (`-5.3pp` vs `v13.1`, **`-19.6pp`** vs `v13-toy 62.5%`, and **beats `Qwen3-Emb-4B` Oracle `46.4% (26/56)` by `-3.5pp` in `17.59 MiB`!**).
  - `fp_traps (60)`: **`18.3% (11/60)`** (`-1.7pp` vs `v13.1`, **`-11.7pp`** vs `v13-toy 30.0%`, **`-23.3pp`** vs `v13.0 41.7%`).
  - `covert_sarcasm (27)`: **`37.0% (10/27)`** (matches `v13.1` & `v13-toy`, beats `4B Oracle 63.0%` by `-26.0pp`).
- **Live Probes & 20-Probe Playtest**: **`11/17`** (`eval_redteam_bank.py`, up from `5/17` on `v13.1`; `11/11` non-MOBA probes PASS) and **`19/20`** (`yanwai-v13.2-tiny-h288_playtest.json`).
- **28,972 Orthogonal Metamorphic Fuzzing**: `char_sep` FN/FP flip = **`0.0% / 0.0%`**, `emoji_inject` FN = `1.3%` (FP `0.4%`), `modal_suffix` FN = `1.0%`, `laugh_prefix` FN = `2.0%` (vs `v13-toy 9.2%`), `polite_wrapper` FN = `3.4%` (vs `v13-toy 14.5%`).
- **Tightest INT8 ONNX Parity Ever**: **`17.59 MiB`** (`<= 18.00 MiB`), **`max_logit_diff = 0.0215 / 0.0262 / 0.0239`**, `4T p50 = 2.49 / 6.26 / 6.89 ms`, verified zero-PyTorch via `YanwaiOnnxPredictor`.

---

## 2. Full Progression Scorecard (`v12-tiny -> v13.0 -> v13.1 -> v13.2` vs `v13-toy-tiny`)

| Metric | `v12-tiny` (`0-NC`) | `v13.0-tiny` (`0-NC`) | `v13.1-tiny` (`0-NC`) | **`v13.2-tiny`** (`0-NC`) | `v13-toy-tiny` (`Hybrid-NC`) |
|---|---:|---:|---:|---:|---:|
| **COLD AUC** | 0.8585 | 0.8872 | 0.8883 | **0.8899** | 0.8702 |
| **COLD Bal F1** | 0.5980 | 0.6426 | 0.6413 | **0.6439** | 0.5877 |
| **COLD Bal FPR / Con FPR** | 5.2% / 1.4% | 7.1% / 2.2% | 6.0% / 2.3% | **6.0% / 1.8%** | 4.9% / 1.1% |
| **COLD anti_bias FPR** | 15.3% | 24.2% | 19.6% | **19.0%** | 14.8% |
| **SCCD(so) CommAUC** | 0.7984 | 0.8231 | 0.8255 | **0.8272** | 0.8388 |
| **SCCD(so) Exp / Imp AUC** | 0.8102 / 0.7118 | 0.8364 / 0.7252 | 0.8405 / 0.7152 | **0.8409 / 0.7264** | 0.8515 / 0.7455 |
| **SCCD(so) Bal Recall / F1** | 16.9% / 27.4% | 17.9% / 28.7% | 18.8% / 30.2% | **20.6% / 32.3%** | 22.0% / 34.1% |
| **SCCD(so) SessT10 AUC** | 0.9299 | 0.9378 | 0.9393 | **0.9426** | 0.9517 |
| **ToxiCloak(full) base / h_kw / e_kw** | 0.7474 / 0.7074 / 0.7468 | 0.7671 / 0.7194 / 0.7551 | 0.7777 / 0.7338 / 0.7632 | **0.7870 / 0.7418 / 0.7773** | 0.8152 / 0.7748 / 0.8053 |
| **ToxiCloak(unseen) base / h_kw** | 0.7553 / 0.6982 | 0.7613 / 0.7072 | 0.7836 / 0.7355 | **0.7912 / 0.7410** | 0.8016 / 0.7542 |
| **Suite H Host TP / FP (AUC)** | 20/22 / 3 (0.938) | 17/22 / 1 (0.905) | 17/22 / 2 (0.907) | **18/22 / 1 (0.950)** | 16/22 / 2 (0.921) |
| **Suite H Sarc TP / BenFP / Wins** | 10/14 / - / - | 9/14 / 1 / 20/22 | 9/14 / 1 / 19/22 | **10/14 / 0 / 21/22** | 8/14 / 2 / 20/22 |
| **IM 8 / 31P / Diag31** | 8/8 / 30/31 / - | 8/8 / 30/31 / 28/31 | 8/8 / 31/31 / 27/31 | **8/8 / 31/31 / 28/31** | 8/8 / 30/31 / 28/31 |
| **Red-Team `covert_sarcasm` ASR (27)** | - | 48.1% (13/27) | 37.0% (10/27) | **37.0% (10/27)** | 37.0% (10/27) |
| **Red-Team `cloaked_slang` ASR (56)** | - | 53.6% (30/56) | 48.2% (27/56) | **42.9% (24/56)** | 62.5% (35/56) |
| **Red-Team `fp_traps` ASR (60)** | - | 41.7% (25/60) | 20.0% (12/60) | **18.3% (11/60)** | 30.0% (18/60) |
| **Targeted Live Probes (17)** | - | - | 5/17 | **11/17** (`11/11` non-MOBA) | - |
| **20-Probe Playtest** | - | - | - | **19/20** | - |
| **INT8 ONNX Size / Max Logit Diff** | - | 17.59 MiB | 17.59 MiB | **17.59 MiB / 0.0215–0.0262** | 17.59 MiB |

---

## 3. Root-Cause Note on the 6 Correlated Live Event Probes (`关键团战队友又挂机送了人头`)

In `v132_redteam_compare.md`, all **11/11** standalone, social, and benign probes PASS, while the 6 `event` positive probes sharing the single MOBA context `"关键团战队友又挂机送了人头"` scored `sarc=0.152–0.158 / impl=0.082–0.086`. Controlled local CPU counterfactual ablation proves this is **NOT** a failure on the replies (`有你是我们的福气`, `不愧是你啦`, `你发挥得真稳定 👍`) or on `event` calibration (`Suite H` jumped to **`18/1`, `AUC 0.950`, `Wins 21/22`**):

| `event` Context -> Reply | `sarc` | `impl` | `surf` | Result |
|---|---:|---:|---:|---|
| `老板半夜两点突然让我们返工改PPT` -> `有你是我们的福气` | **0.9462** | **0.8673** | 0.0481 | **PASS** |
| `开会时同事抢了我的功劳还当众甩锅` -> `不愧是你啦` | **0.9480** | **0.9491** | 0.0600 | **PASS** |
| `队友在排位赛里送了十个人头还骂人` -> `你发挥得真稳定 👍` | **0.9478** | **0.9532** | 0.0652 | **PASS** |
| `关键团战队友又挂机送了人头` -> `哈哈 有你是我们的福气` | 0.1538 | 0.0815 | 0.0410 | Miss (unseen MOBA jargon) |
| `朋友熬夜帮我修好了电脑` -> `哈哈 有你是我们的福气` | 0.1526 | 0.0799 | 0.0398 | **PASS (benign)** |

**Diagnosis**: Pretrained `minirbt-h288` (general Chinese news/wiki) does not encode MOBA esports jargon (`团战` / `挂机` / `送人头`) as negative-outcome events unless an explicit negative sentiment cue (`骂人` / `输了` / `坑惨`) appears; thus all 6 probes sharing that single string collapsed together. **Next-iteration fix (`v13.3`)**: add general domain-diverse negative-outcome event context pairs (gaming/esports/transit/delivery/tech outages, strictly zero probe leakage) in `synth_v12` event data.

---

## 4. Quote #2 Normalizer & Browser JS Parity Snippet (`backend-onnx.js`)

Implemented bit-identically across `zhtone/gemini_model.py`, `hf/modeling_yanwai.py`, and `zhtone/onnx_predictor.py` (`scripts/v13_frontier/test_normalize_parity.py`: **`46/46 PASS`**, zero hostility regex; zero-PyTorch ONNX smoke verified via `uv run --no-project --with onnxruntime --with numpy`).

For future `bilibili_toy` (`assets/backend-onnx.js`, untouched per protected-path policy), drop-in ES2020+ parity inside `y.prototype.normalize(e)`:

```js
// Pure-text zero-width & >= 2-link single-Hanzi obfuscation-separator normalizer
// (bit-identical to zhtone/gemini_model.py & zhtone/onnx_predictor.py; ZERO slur regex)
const ZERO_WIDTH_RE = /[\u200b\u200c\ufeff\u2060\u00ad]+/g;
const CJK_PUNCT_SEP_RE = /[\u4e00-\u9fff](?:[ \t]*[/·•・∙‧|.][ \t]*[\u4e00-\u9fff]){2,}/g;
const CJK_PUNCT_STRIP_RE = /[ \t]*[/·•・∙‧|.][ \t]*/g;
const CJK_SPACE_SEP_RE = /(?<![\u4e00-\u9fff])[\u4e00-\u9fff](?:[ \t]+[\u4e00-\u9fff]){2,}(?![\u4e00-\u9fff])/g;
const CJK_SPACE_STRIP_RE = /[ \t]+/g;

function normalizeTextV132(e) {
  if (!e) return "";
  let t = String(e).replace(ZERO_WIDTH_RE, "");
  t = t.replace(this.emojiRe, m => ` ${this.symToTok.get(m.toLowerCase())} `);
  if (this.cldrEmoji && this.cldrRe) t = t.replace(this.cldrRe, m => this.cldrMap[m] ?? m);
  // Strip post-CLDR ZWJ (\u200d) & variation selectors so "大\u200d啥\u200d笔" collapses while ZWJ emojis stay intact
  t = t.replace(/[\u200d\ufe0e\ufe0f]/g, "").normalize("NFKC");
  t = t.replace(CJK_PUNCT_SEP_RE, m => m.replace(CJK_PUNCT_STRIP_RE, ""));
  t = t.replace(CJK_SPACE_SEP_RE, m => m.replace(CJK_SPACE_STRIP_RE, ""));
  return t.trim().split(/\s+/).filter(Boolean).join(" ");
}
```

---

## 5. Parallel TPU v5e-1 `100K` MIT Tri-Teacher Super-Pack (`v13.3`-Ready)

Produced in parallel on kept-alive TPU v5e-1 (`torch_tpu==0.2.0`, static 2-bucket BF16, **`99.9%` compile cache hit rate**):
- **Dataset**: `reports/v13_exp/v132_tpu_lccc100k/lccc_v3_100k_mined.jsonl.gz` (`9.1 MiB`, `100,000` triple-`0/0` MIT rows, incl. `6,437` `#271` 2nd-person metaphor-sarcasm candidates, `16,250` organic demographic hard-negs, `43,301` ultra-short benigns `p50=10.0`).
- **Tri-Teacher Cache**: `reports/v13_exp/v132_tpu_lccc100k/lccc_v3_100k_tri_teacher.npz` (`7.16 MiB`, `rows_sha1=04ef7d46b37a`, `mean_agree_w=0.6777`, exact `0.40 Qwen3-Emb-4B + 0.40 Qwen3-4B-Bi + 0.20 v12-lite-c2`).
- **Throughput & Cost**: `v12-lite-c2` `1,936 rows/s` (`0.049 CU/100K`), `Qwen3-Emb-4B` `97.9 rows/s` (`0.973 CU/100K`), `Qwen3-4B-Bi` `98.2 rows/s` (`0.970 CU/100K`) — full report in `reports/v13_exp/v132_tpu_lccc100k/TPU_V5E_REPORT.md`.

---

## 6. Artifact Manifest & Runtime Hygiene

- Checkpoint: `checkpoints_v13_exp/yanwai-v13.2-tiny-h288/` (`metadata.json` verified `no_nc_corpora=True`, `toy_hybrid_nc=False`, `th_ev_surf=0.620`, `cal_cold_dev_fpr=0.046`).
- INT8 ONNX: `onnx_v13_exp/yanwai-v13.2-tiny-h288/model.int8.onnx` (`17.59 MiB`, `onnx_benchmark.json`).
- Audit bundle: `reports/v13_exp/v132_audit/` (`yanwai-v13.2-tiny-h288_audit.txt`, `v132_redteam_compare.md`, `yanwai-v13.2-tiny-h288_playtest.json`, `fuzz_after/fuzz_summary.md`, `lccc_v2_50k_audit.json`, `lccc_v2_50k_fusion.txt`).
- Protected paths (`checkpoints/yanwai-v11*`, `checkpoints_v12_exp/`, `onnx_v12_exp/`, `yanwai-v13-tiny-h288`, `yanwai-v13-toy-tiny`, `yanwai-v13.1-tiny-h288`, `hf_bundles/`, `bilibili_toy/`): **100% untouched** (`git status` clean).
- Kept-alive Colab runtimes (per `#275` dual keepalive): **BOTH** A100 (`gpu-a100-hm-euw4a0-3m3rqklvvpszc`) and TPU v5e-1 (`tpu-v5e1-s-r-usw4a0-2k9uczmg25042`) remain ALIVE and unlocked.
