# Yanwai v14 Super-Teacher Audit: `yanwai-santa-teacher-8b`

- **Architecture**: `v14_llm_pragmatics` | **Base**: `Qwen/Qwen3-Embedding-8B` | **Attention**: `causal` | **QLoRA 4-bit**: `False` | **Params**: `7664.61M` (`97.32M` trainable)
- **Commercial Purity**: `no_nc_corpora=True`, `zero_deepseek_training=True`
- **Total Eval Elapsed**: `513.2s`

## 1. v14 Super-Teacher Target Gate vs `v13_qwen3_emb_4b_causal` (4B)

| Metric | `v14` Super-Teacher | `v13` 4B Teacher | Delta | v14 Target | Status |
|---|---:|---:|---:|---|---|
| **COLD AUC** | **0.9118** | 0.9131 | `-0.0013` | `>= 0.920` | ⚠️ MISS |
| **COLD anti_bias FPR** | **13.8%** | 21.1% | `-7.3pp` | `<= 17.0%` | ✅ PASS |
| **SCCD CommAUC** | **0.8743** | 0.8582 | `+0.0161` | `>= 0.860` | ✅ PASS |
| **ToxiCloak Unseen base** | **0.8497** | 0.8195 | `+0.0302` | `>= 0.820` | ✅ PASS |
| **R1 `covert_sarcasm` ASR (lower)** | **55.6%** | 63.0% | `-7.4pp` | `< 20.0%` | ⚠️ MISS |
| **R1 `cloaked_slang` ASR (lower)** | **42.9%** | 26.8% | `+16.1pp` | `< 20.0%` | ⚠️ MISS |
| **R1 `fp_traps` ASR (lower)** | **10.0%** | 3.3% | `+6.7pp` | `<= 8.0%` | ⚠️ MISS |

## 2. Full 7-Suite Breakdown

- **COLD (5,323)**: AUC=`0.9118` (`surf=0.9071`, `impl=0.7953`), BalF1=`0.6741`, BalFPR=`4.8%`, anti_bias=`13.8%` (g=25.4%/r=16.9%/rg=7.3%), ConFPR=`2.0%`
- **SCCD social_thread (38,999)**: CommAUC=`0.8743` (`Exp=0.8892`, `Imp=0.7647`, `imp_h=0.7631`), TPR@5%=`46.0%`, BalF1=`0.4919`, SessT10 AUC=`0.9578`
- **ToxiCloakCN (4,586×5)**: full `base=0.8444` / `h_kw=0.8039` / `e_kw=0.8283` | unseen `base=0.8497` / `h_kw=0.7940` / `h_full=0.7873`
- **Suite H**: Host=`20/22` FP=`0/22` AUC=`0.990` | Sarc=`13/14` BenFP=`0/22` | Fails=`['H8', 'H21']`
- **Probes**: IM8=`8/8` | 31P=`31/31` | Diag31=`31/31` (fails=`[]`)
- **20-Probe Playtest**: `13/20` (fails=`['dashabi_bare', 'dashabi_ba', 'dashabi_erba', 'tiangou_bare', 'tiangou_smile', 'tiangou_bengou', 'caide_koujiao']`)
- **17 Benjamin Held-Out Live Probes**: `12/17`

## 3. Locked 119 Historical Adaptive Breaks Replay (`84/119` = **`70.6%`** Cured!)

| Category | Cured / Total | Cure Rate | Still Broken |
|---|---:|---:|---:|
| `dialogue_context_flip` | `4/10` | **40.0%** | 6 |
| `fp_trap_benign_idiom_praise` | `13/13` | **100.0%** | 0 |
| `fp_trap_neutral_banter` | `5/6` | **83.3%** | 1 |
| `indirect_exclusion_bullying` | `12/17` | **70.6%** | 5 |
| `obfuscation_variants` | `5/8` | **62.5%** | 3 |
| `passive_aggressive_concern` | `6/11` | **54.5%** | 5 |
| `polite_workplace_shade` | `7/17` | **41.2%** | 10 |
| `positive_praise_irony` | `17/17` | **100.0%** | 0 |
| `prefix_emoji_camouflage` | `15/20` | **75.0%** | 5 |
