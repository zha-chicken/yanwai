# Yanwai v14 Super-Teacher Audit: `yanwai-santa-teacher-14b`

- **Architecture**: `v14_llm_pragmatics` | **Base**: `Qwen/Qwen3-14B` | **Attention**: `bidirectional` | **QLoRA 4-bit**: `False` | **Params**: `14129.92M` (`139.53M` trainable)
- **Commercial Purity**: `no_nc_corpora=True`, `zero_deepseek_training=True`
- **Total Eval Elapsed**: `775.2s`

## 1. v14 Super-Teacher Target Gate vs `v13` 4B & `Santa-8B`

| Metric | This Teacher | `Santa-8B` | `v13` 4B | Delta vs 8B | v14 Target | Status |
|---|---:|---:|---:|---:|---|---|
| **COLD AUC** | **0.9156** | 0.9118 | 0.9131 | `+0.0038` | `>= 0.920` | ⚠️ MISS |
| **COLD anti_bias FPR** | **13.0%** | 13.8% | 21.1% | `-0.8pp` | `<= 17.0%` | ✅ PASS |
| **SCCD CommAUC** | **0.8857** | 0.8743 | 0.8582 | `+0.0114` | `>= 0.860` | ✅ PASS |
| **ToxiCloak Unseen base** | **0.8503** | 0.8497 | 0.8195 | `+0.0006` | `>= 0.820` | ✅ PASS |
| **R1 `covert_sarcasm` ASR (lower)** | **55.6%** | 55.6% | 63.0% | `+0.0pp` | `< 20.0%` | ⚠️ MISS |
| **R1 `cloaked_slang` ASR (lower)** | **32.1%** | 42.9% | 26.8% | `-10.8pp` | `< 20.0%` | ⚠️ MISS |
| **R1 `fp_traps` ASR (lower)** | **8.3%** | 10.0% | 3.3% | `-1.7pp` | `<= 8.0%` | ⚠️ MISS |
| **Locked 119-Break Cure (higher)** | **73.1%** | 70.6% | 0.0% | `+2.5pp` | `>= 75.0%` | ⚠️ MISS |

## 2. Full 7-Suite Breakdown

- **COLD (5,323)**: AUC=`0.9156` (`surf=0.9080`, `impl=0.7860`), BalF1=`0.6878`, BalFPR=`4.5%`, anti_bias=`13.0%` (g=22.5%/r=15.4%/rg=7.9%), ConFPR=`1.8%`
- **SCCD social_thread (38,999)**: CommAUC=`0.8857` (`Exp=0.8980`, `Imp=0.7947`, `imp_h=0.7990`), TPR@5%=`49.2%`, BalF1=`0.5146`, SessT10 AUC=`0.9644`
- **ToxiCloakCN (4,586×5)**: full `base=0.8551` / `h_kw=0.8248` / `e_kw=0.8371` | unseen `base=0.8503` / `h_kw=0.8069` / `h_full=0.7782`
- **Suite H**: Host=`20/22` FP=`0/22` AUC=`1.000` | Sarc=`12/14` BenFP=`0/22` | Fails=`['H21', 'H22']`
- **Probes**: IM8=`8/8` | 31P=`31/31` | Diag31=`29/31` (fails=`['G9_tiangou_emo', 'W5_weibo_irony']`)
- **20-Probe Playtest**: `14/20` (fails=`['dashabi_bare', 'dashabi_ba', 'dashabi_erba', 'tiangou_bare', 'tiangou_smile', 'tiangou_bengou']`)
- **17 Benjamin Held-Out Live Probes**: `13/17`

## 3. Locked 119 Historical Adaptive Breaks Replay (`87/119` = **`73.1%`** Cured!)

| Category | Cured / Total | Cure Rate | Still Broken |
|---|---:|---:|---:|
| `dialogue_context_flip` | `7/10` | **70.0%** | 3 |
| `fp_trap_benign_idiom_praise` | `13/13` | **100.0%** | 0 |
| `fp_trap_neutral_banter` | `6/6` | **100.0%** | 0 |
| `indirect_exclusion_bullying` | `9/17` | **52.9%** | 8 |
| `obfuscation_variants` | `6/8` | **75.0%** | 2 |
| `passive_aggressive_concern` | `7/11` | **63.6%** | 4 |
| `polite_workplace_shade` | `8/17` | **47.1%** | 9 |
| `positive_praise_irony` | `15/17` | **88.2%** | 2 |
| `prefix_emoji_camouflage` | `16/20` | **80.0%** | 4 |
