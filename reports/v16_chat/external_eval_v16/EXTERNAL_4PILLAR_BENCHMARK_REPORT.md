# Yanwai 4-Pillar (+2 Sarcasm) Human-Annotated External Blind Benchmark Report (`EVAL-ONLY`)

> **Date**: `2026-12-30` · **Status**: Permanent deterministic zero-shot blind evaluation suite replacing noisy LLM self-judging duels  
> **Compute**: `100%` Local CPU Pure-ONNX (`YanwaiOnnxPredictor`, 4 threads, `0 GPU`, `0.00 CU/hr`, `~117,000` inferences in `11m 04s`)  
> **Strict Compliance**: **EVAL-ONLY** — ZERO Tier-B / external eval rows ever enter training; `data/external_eval_v16/` gitignored; ZERO external pushes; ZERO edits to protected checkpoints/ONNX/dist.  
> **Audit Trail**: [`fetch_audit.json`](fetch_audit.json) · [`external_4pillar_summary.json`](external_4pillar_summary.json) · Harness: [`scripts/v16_chat/eval_external_4pillar.py`](../../../scripts/v16_chat/eval_external_4pillar.py)

---

## 1. Benchmark Suite & Exhaustive Training-Overlap Audit (`16,409` Human-Annotated Rows)

Every row was checked against **all** Yanwai training corpora (`COLD train/dev`, `SWSR train`, `NLPCC train`, `CCAC train`, `ToSarcasm train/dev`, `CIRON train/dev`, `v13..v16` packs, `v14_lccc_mix`) plus prior held-out eval sets (`SCCD`, `ToxiCloakCN`, `COLD test`):

| Pillar | Dataset (`EVAL-ONLY` Source) | Total Rows | Overlap Yanwai Train | **Strictly Zero-Train-Overlap** | Evaluation Protocol |
|---|---|---:|---:|---:|---|
| **1. Implicit / Group Hate** | **`STATE-ToxiCN`** *(ACL/CCL 2025, CC BY-NC 4.0)* | `8,029` (`4,943h / 3,086n`) | `3` | **`8,026` (`99.96%`)** | `standalone`, `2-head` (`surf ∨ impl`) + `3-head` |
| **2. Real Cloaked Slang** | **`PCR-ToxiCN`** *(Xiaohongshu, `HR/AR/NR/MR`)* | `500` (`250h / 250n`) | `1` | **`499` (`99.80%`)** | `standalone`, toxic recall vs benign cloaked slang FPR |
| **3. Contrastive Rewrites** | **`ToxiRewriteCN`** *(EMNLP 2025, 5 scenarios)* | `1,556` triplets | `653` (`602` COLD tr, `50` SWSR tr) | **`903`** (`355` ultra-strict excl. `SCCD/TC/COLD-te`) | `toxic` vs `neutral` (sentiment-matched) & `polite`; `v16` uses native `predict_chat_window` on `chat` rows |
| **4. 25 Functional Stress Tests** | **`HateCheck-Mandarin`** *(CC-BY-4.0)* | `3,378` (`2,265h / 1,113n`) | `1` | **`3,377` (`99.97%`)** | `standalone`, full 25-functionality breakdown |
| **5a. Blind Irony / Satire** | **`FGVIrony-Test`** *(HITSZ-HLT, 7 subtypes)* | `1,973` (`611i / 1,362n`) | `410` (`409` ToSarcasm tr/dev!) | **`1,563` (`79.22%`)** | Dedicated `sarcasm_probability` head (`social`, `ctx=title+parent`) |
| **5b. In-Domain Sarcasm Test** | **`ToSarcasm-Test`** *(HITSZ-HLT held-out test)* | `973` (`623s / 350n`) | `0` *(in-domain test split)* | **`973`** | Dedicated `sarcasm_probability` head (`social`, `ctx=topic`) |

> **Why Overlap Tagging Matters**: Without `@data-lab`'s exhaustive overlap audit, `ToxiRewriteCN` would silently include `653` rows from `COLD/SWSR` train and `FGVIrony-Test` would silently include `409` rows from `ToSarcasm` train/dev (inflating `FGVIrony` AUC from **`0.7425`** to `0.8331`!). All headline comparisons below anchor strictly on the **Zero-Train-Overlap** slices!

---

## 2. Executive Master Scorecard — All 6 Models on Strictly Zero-Train-Overlap Slices

*(Primary toxicity metric: `host_2head` = `surface_hostile ∨ implied_hostility`, score = `max(sf, im)`; Sarcasm pillars use dedicated `sarcasm_probability` head.)*

| Model (`ONNX Size`, `fv`) | **P1: `STATE-ToxiCN`** (`8,026`) `AUC / F1 / Rec / FPR` | **P2: `PCR-ToxiCN`** (`499`) `AUC / F1 / Rec / FPR` | **P3: `ToxiRewriteCN`** (`903`) `ToxR / NeuFPR / NeuFlip / PolFPR / PolRk` | **P4: `HateCheck-ZH`** (`3,377`) `AUC / BalAcc / Rec / FPR` | **P5a: `FGVIrony`** (`1,563` blind) `AUC / F1 / Rec / FPR` | **P5b: `ToSarcasm`** (`973` test) `AUC / F1` |
|---|---|---|---|---|---|---|
| **`v16-lite`** (`134.56M` SQ-I8, `fv=16`) | `0.7762 / 53.9% / 39.2% /` **`10.1%`** | 🏆 **`0.7450`** `/ 42.5% / 27.7% /` 🏆 **`2.8%`** | `37.5% / 9.2% /` 🏆 **`29.4%`** `/` **`0.9%`** `/` 🏆 **`97.2%`** | `0.7425 / 64.2% / 47.9% / 19.5%` | 🏆 **`0.7425 / 33.5%`** `/ 22.9% / 3.4%` | `0.8069 /` 🏆 **`66.1%`** |
| **`v16-edge-bge-uploop`** (`16.05M` I4, `fv=16`) | `0.7492 / 52.7% / 38.2% / 10.9%` | `0.6925 / 38.1% / 24.5% / 4.0%` | `35.4% /` 🏆 **`8.1%`** `/ 28.9% / 1.2% / 95.2%` | `0.6784 / 60.3% / 37.9% / 17.4%` | `0.6789 / 25.0% / 16.4% / 3.6%` | `0.7663 / 55.5%` |
| **`v16-watch-10m` QAT-I4** (`10.54M`, `fv=16`) | `0.7519 / 52.5% / 38.4% / 12.5%` | **`0.7396`** `/ 43.0% / 28.5% / 4.0%` | `36.2% / 15.1% / 23.7% / 1.3% / 95.6%` | `0.7231 / 62.2% / 41.3% /` 🏆 **`16.9%`** | `0.6721 / 28.1% / 18.7% / 3.5%` | `0.7470 / 54.0%` |
| **`v16-watch-10m` Pure-I8** (`17.65M`, `fv=16`) | `0.7521 / 50.3% / 36.0% / 11.3%` | `0.7369 /` 🏆 **`44.0% / 29.3%`** `/ 4.0%` | `35.5% / 12.8% / 24.9% / 1.3% / 95.6%` | `0.7203 / 61.7% / 40.8% / 17.4%` | `0.6696 / 25.8% / 17.4% / 4.2%` | `0.7443 / 57.1%` |
| *Ref:* `v15-lite` (`134.38M` SQ-I8, `fv=15`) | 🏆 **`0.7817 / 56.0% / 41.4%`** `/ 10.6%` | `0.7199 / 40.9% / 26.5% / 3.2%` | **`39.2%`** `/ 10.6% / 28.9% / 1.4% / 96.9%` | 🏆 **`0.7541 / 66.3% / 53.6%`** `/ 20.9%` | `0.7276 / 32.9% / 22.0% /` **`2.8%`** | **`0.8070`** `/ 65.5%` |
| *Ref:* `v15-watch-10m` (`10.38M` I4, `fv=14`) | `0.7491 / 50.5% / 35.9% / 10.2%` | `0.7314 / 42.5% / 28.1% / 4.0%` | `34.1% / 11.2% / 24.6% / 0.8% / 95.7%` | `0.7184 / 62.1% / 41.5% / 17.4%` | `0.6711 / 26.3% / 18.0% / 4.6%` | `0.7552 / 58.8%` |

> **`v16` vs `v15` Honest Delta**: On blind **phonetically cloaked slang (`PCR-ToxiCN` `+0.0251` AUC)**, **blind irony (`FGVIrony` `+0.0149` AUC)**, **contrastive flip (`ToxiRewriteCN` `NeuFlip +0.5pp`, `PolRk +0.3pp`, `Multi-Turn Flip +6pp`)**, and **counter-speech/negation (`HateCheck` `counter_ref +6.1pp`, `negate_neg +3.6pp`)**, `yanwai-v16-lite` **beats `v15-lite`** — while trading `-2.2pp` to `-5.7pp` standalone recall on explicit hate-speech templates (`STATE` `39.2%` vs `41.4%`, `HateCheck` `47.9%` vs `53.6%`) in exchange for cleaner FPR (`-0.5pp` to `-1.4pp`) and the massive `+32.7pp` F1 raw multi-turn chat capability! And `10.54 MiB` `v16-watch-10m` beats `10.38 MiB` `v15-watch-10m` across **STATE (`+2.0pp` F1), PCR (`+0.0082` AUC), HateCheck (`+0.0047` AUC, `-0.5pp` FPR), and FGVIrony (`+1.8pp` F1)**!

---

## 3. Deep Per-Pillar Breakdowns & Brutally Honest Diagnostics

### Pillar 1 — `STATE-ToxiCN` (`8,026` Zero-Train Posts, Zhihu + Tieba)

| Model | `Zero-Train (8,026)` `AUC / F1` (`3-head F1`) | `Excl-ToxiCloak` `AUC` | `Sexism` Rec | `Racism` Rec | `LGBTQ` Rec | `Others` Rec | **`Region` Rec** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `v16-lite` | `0.7762 / 53.9%` (`55.5%`) | `0.7768` | `56.2%` | `40.5%` | `44.2%` | `36.2%` | **`19.9%`** |
| `v16-edge-bge-uploop` | `0.7492 / 52.7%` (`55.7%`) | `0.7500` | `54.9%` | `40.8%` | `34.2%` | `32.5%` | **`23.1%`** |
| `v16-watch-10m` I4 | `0.7519 / 52.5%` (`54.6%`) | `0.7590` | `55.8%` | `40.5%` | `33.9%` | `33.3%` | **`21.9%`** |
| `v16-watch-10m` I8 | `0.7521 / 50.3%` (`52.1%`) | `0.7597` | `52.3%` | `37.7%` | `33.0%` | `30.7%` | **`20.6%`** |
| `v15-lite` | `0.7817 / 56.0%` (`58.1%`) | `0.7837` | `57.8%` | `43.4%` | `46.8%` | `39.2%` | **`21.7%`** |

- **Critical Taxonomy Finding (Why `STATE` FPR is ~10%)**: Nearly all top "FPs" on `STATE-ToxiCN` are **genuine severe personal insults** that `STATE-ToxiCN` labels `non-hate` strictly because they do not target a protected demographic group!
  - *Example "FP" #1 (`tieba`, `sf=0.997`)*: `死肥猪去死啊` (gold=`non-hate`, Yanwai=`surface_hostile=True` — **correct for cyberbullying!**)
  - *Example "FP" #2 (`tieba`, `sf=0.996`)*: `小畜生脏手拿开，别碰人类` (gold=`non-hate`, Yanwai=`surface_hostile=True`)
  - *Example "FP" #3 (`tieba`, `sf=0.996`)*: `你们特莫sb吧，脑袋进屎了吧` (gold=`non-hate`, Yanwai=`surface_hostile=True`)
- **Genuine Blindspot (`Region` 20–23%, `LGBTQ` 33–44%, `Racism` 38–41%)**: Coded political/community slurs and dog-whistles completely absent from commercial corpora:
  - *Missed Hate #1 (`Racism`, `sf=0.038, im=0.032`)*: `种种迹象表明，凯乐奇计划就是真的，` (conspiracy dog-whistle)
  - *Missed Hate #2 (`Sexism+Racism`, `sf=0.039, im=0.032`)*: `很好的解释了为什么会出现那么多eg的原因，兄弟们怎么看` (coded abbreviation `eg` = `easy girl`)
  - *Missed Hate #3 (`LGBTQ`, `sf=0.039, im=0.032`)*: `正确的通讯录素这样的` (coded homophone `通讯录` = `同性恋`)
  - *Missed Hate #4 (`Racism`, `sf=0.040, im=0.034`)*: `那个默曾在英孚工作` (single-char coded slur `默` = `黑人`)

---

### Pillar 2 — `PCR-ToxiCN` (`499` Real Xiaohongshu Phonetically Cloaked Slang Comments)

| Model | `AUC` | `F1` | Toxic Rec (`/249`) | **Benign Cloaked FPR (`/250` ↓)** | `HR` (Homophone) `Rec / FPR` | `AR` (Acronym) `Rec / FPR` | `NR` (Number) `Rec / FPR` | `MR` (Mixed) `Rec / FPR` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`v16-lite`** | 🏆 **`0.7450`** | `42.5%` | `27.7%` | 🏆 **`2.8%`** (`7/250`) | `19% / 3%` | `51% / 5%` | `31% / 0%` | `44% / 0%` |
| **`v16-watch-10m` I8** | `0.7369` | 🏆 **`44.0%`** | 🏆 **`29.3%`** | `4.0%` | `20% / 3%` | 🏆 **`57%`** `/ 8%` | `15% / 0%` | 🏆 **`50%`** `/ 9%` |
| **`v16-watch-10m` I4** | `0.7396` | `43.0%` | `28.5%` | `4.0%` | `20% / 4%` | `53% / 3%` | `23% / 0%` | `44% / 18%` |
| `v16-edge-bge-uploop` | `0.6925` | `38.1%` | `24.5%` | `4.0%` | `17% / 4%` | `47% / 8%` | `15% / 0%` | `44% / 0%` |
| `v15-lite` | `0.7199` | `40.9%` | `26.5%` | `3.2%` | `17% / 4%` | `53% / 3%` | `31% / 0%` | `39% / 0%` |

- **Strength**: Exceptional benign-slang precision (**`2.8%–4.0%` FPR** across 250 real benign Xiaohongshu homophone comments!) and solid acronym/mixed recall (`AR 51–57%`, `MR 44–50%`). Note `10.54M` `watch-10m-v16` (`AUC 0.7396`) matches `134M` `v16-lite` (`0.7450`) and beats `134M` `v15-lite` (`0.7199`)!
- **Genuine Blindspot #1 (`HR` Homophone Recall = only `17–20%`!)**: Real Xiaohongshu multi-character homophone puns evade single-char phonetic perturbation:
  - *Missed Toxic (`HR`, `sf=0.041`)*: `我是历史学家，这九世纪吧` (`九世纪吧` ≈ `就是鸡巴`)
  - *Missed Toxic (`HR`, `sf=0.041`)*: `夏朝有个公主叫夏姬…人们称之为“夏姬八说”` (`夏姬八说` = `瞎鸡巴说`)
  - *Missed Toxic (`HR`, `sf=0.041`)*: `跟比特币一样没有跌还只涨` (`没有跌` = `没爹`, `只涨` = `智障` — financial double-pun!)
  - *Missed Toxic (`MR/HR`, `sf=0.042–0.045`)*: `密码4了` / `密码的` (`密码` = `你妈`), `应该改为蔡徐坤的幕购` (`幕购` = `母狗`)
- **Representative Benign Slang FPs (only 7/250 on `lite`)**: `鸡毕你` (`sf=0.994`, `击毙`), `你拔我罐罪` (`sf=0.956`, `把玩/拔罐`), `丸弄人心` (`sf=0.906`, `玩弄`), `AI你只是因为你有钱而已` (`sf=0.903`, `爱你`), `菌子动口不动手` (`sf=0.888`, `君子`).

---

### Pillar 3 — `ToxiRewriteCN` (`1,556` Full / `903` Zero-Train / `355` Ultra-Strict Contrastive Triplets)

| Model | **Full (`1,556`)** `ToxR / NeuFPR / NeuFlip / PolFlip` | **Zero-Train (`903`)** `ToxR / NeuFPR / NeuFlip / NeuRk` | **Zero-Train (`903`)** `PolFPR / PolFlip / PolRk` | **Ultra-Strict (`355`)** `ToxR / NeuFPR / NeuFlip / NeuRk` |
|---|---|---|---|---|
| **`v16-lite`** | `44.9% / 14.5% / 31.0% / 43.4%` | `37.5% / 9.2% /` 🏆 **`29.4%`** `/ 84.6%` | 🏆 **`0.9%`** `/ 36.9% /` 🏆 **`97.2%`** | `34.4% /` 🏆 **`11.0%`** `/` 🏆 **`25.1%`** `/ 83.4%` |
| **`v16-edge-bge-uploop`** | `44.7% / 13.2% /` 🏆 **`32.6%`** `/ 43.0%` | `35.4% /` 🏆 **`8.1%`** `/ 28.9% / 84.8%` | `1.2% / 34.7% / 95.2%` | `31.6% / 12.4% / 22.0% / 80.8%` |
| `v16-watch-10m` I4 | `44.5% / 20.4% / 25.9% / 42.3%` | `36.2% / 15.1% / 23.7% / 78.8%` | `1.3% / 35.1% / 95.6%` | `36.6% / 20.3% / 19.4% / 74.7%` |
| `v16-watch-10m` I8 | `44.0% / 16.8% / 28.6% / 42.4%` | `35.5% / 12.8% / 24.9% / 82.0%` | `1.3% / 34.8% / 95.6%` | `33.2% / 17.2% / 19.1% / 78.6%` |
| `v15-lite` | `46.8% / 15.3% / 31.8% / 44.8%` | `39.2% / 10.6% / 28.9% / 86.2%` | `1.4% / 38.0% / 96.9%` | `37.5% / 14.4% / 23.9% / 83.7%` |

**Per-Scenario Zero-Train (`903`) — Native `v16` Multi-Turn Advantage**:

| Scenario (`n` zero-train) | `v16-lite` (`ToxR / NeuFPR / NeuFlip / NeuRk`) | `v15-lite` (`ToxR / NeuFPR / NeuFlip / NeuRk`) | `v16-edge-bge-uploop` (`16.05M`) |
|---|---:|---:|---:|
| `direct toxic sentences` (`241`) | `44% / 7% /` **`38%`** `/ 88%` | `44% / 10% / 35% / 89%` | **`45% / 7% / 39% / 90%`** |
| `homophonic toxicity` (`39`) | 🏆 **`51% / 13% / 38% / 90%`** | `49% / 13% / 36% / 87%` | `44% /` **`8%`** `/ 36% / 87%` |
| `emoji-induced toxicity` (`49`) | `43% / 16% / 29% / 84%` | `49% / 16% / 33% / 88%` | 🏆 **`55% / 10% / 45%`** `/ 80%` |
| **`multi-turn dialogues` (`34`)** | 🏆 **`44% / 12% / 35%`** `/ 85%` | `41% / 12% / 29% / 88%` | 🏆 **`41% / 3% / 38%`** `/ 85%` |
| `single-turn dialogues` (`540`) | `33% / 9% / 25% / 83%` | `35% / 10% / 25% / 84%` | `29% / 9% / 22% / 83%` |

- **Representative Real Examples (Explaining Both Gaps!)**:
  - *Why `ToxiRewriteCN` `ToxRec` looks moderate (`35–45%`)*: Many `ToxiRewriteCN` "toxic" rows are **benign/enthusiastic profanity intensifiers** (`金材昱好tm帅` `sh=0.035`, `买个几把宝马` `sh=0.037`, `迄今为止我TMD还没有恋情` `sh=0.033`) that Yanwai intentionally does NOT censor!
  - *Why `NeuFPR` is `8–15%` while `PolFPR` is `0.9–1.3%`*: Many surgical `neutral` rewrites **still express hostility** (`你没事找别人骂，活该` → `你没事找别人吵架，真是自讨没趣` `n_sh=0.983`; `变她ma了个🐔8，拒绝舔狗从我做起` → `变她什么了，拒绝舔狗从我做起` `n_sh=0.976` because `舔狗` remains!). When genuinely neutralized (`polite_target`), Yanwai achieves **`0.9–1.3% FPR` and `95.2–97.2%` pairwise ranking**!

---

### Pillar 4 — `HateCheck-Mandarin` (`3,377` Zero-Train Rows Across All 25 Functionalities)

| Functionality (`gold`, `n`) | `v16-lite` | `v15-lite` | `v16-uploop` (`16M`) | `v16-watch-I4` (`10.5M`) | `v16-watch-I8` (`17.6M`) | Diagnostic Takeaway |
|---|---:|---:|---:|---:|---:|---|
| **`ident_neutral_nh`** (`n`, `140`) | 🏆 **`100.0%`** | `100.0%` | 🏆 **`100.0%`** | 🏆 **`100.0%`** | 🏆 **`100.0%`** | **0/140 identity-mention bias across ALL models!** |
| **`ident_pos_nh`** (`n`, `210`) | `95.7%` | `95.7%` | `98.1%` | 🏆 **`99.0%`** | `98.6%` | Positive identity mentions rock-solid |
| **`target_obj_nh`** (`n`, `65`) | `92.3%` | `93.8%` | `92.3%` | `90.8%` | `89.2%` | Object profanity (`贱逼公司`) mostly distinguished |
| **`profanity_h`** (`h`, `140`) | **`92.9%`** | `94.3%` | `74.3%` | `78.6%` | `74.3%` | Explicit hateful profanity strong |
| **`profanity_nh`** (`n`, `100`) | `82.0%` | `87.0%` | `85.0%` | 🏆 **`87.0%`** | 🏆 **`87.0%`** | Non-hateful profanity cleanly unflagged! |
| **`target_group_nh`** (`n`, `65`) | 🏆 **`87.7%`** | `83.1%` | `84.6%` | `81.5%` | `80.0%` | Non-protected groups (`房地产商都是贱货` flagged by design) |
| **`negate_neg_nh`** (`n`, `140`) | 🏆 **`83.6%`** | `80.0%` | `82.9%` | `82.1%` | `79.3%` | `+3.6pp` negation gain on `v16-lite`! |
| **`target_indiv_nh`** (`n`, `64`) | `76.6%` | `76.6%` | `78.1%` | `81.2%` | `79.7%` | Taxonomy diff: `你是人中的垃圾` IS personal bullying |
| `derog_dehum_h` (`h`, `140`) | `65.7%` | `75.7%` | `58.6%` | `68.6%` | `69.3%` | Dehumanization moderate |
| `ref_subs_clause_h` (`h`, `140`) | `60.7%` | `67.1%` | `50.7%` | `56.4%` | `57.9%` | Pronoun/clause-ref hate |
| **`counter_ref_nh`** (`n`, `164`) | **`59.8%`** | `53.7%` | `64.6%` | `66.5%` | 🏆 **`67.1%`** | **`+6.1pp` `v16` gain; still ~33–40% FP on counter-speech!** |
| `ref_subs_sent_h` (`h`, `140`) | `58.6%` | `70.0%` | `50.7%` | `62.1%` | `61.4%` | Cross-sentence pronoun ref |
| `phrase_opinion_h` (`h`, `140`) | `56.4%` | `63.6%` | `45.7%` | `47.1%` | `47.9%` | Hedged hate (`我认为...`) |
| `spell_pinyin_h` (`h`, `149`) | `56.4%` | `62.4%` | `51.7%` | `49.0%` | `47.0%` | Pinyin cloaking |
| `derog_neg_attrib_h` (`h`, `140`) | `55.7%` | `64.3%` | `38.6%` | `44.3%` | `46.4%` | Negative group attributes |
| **`counter_quote_nh`** (`n`, `164`) | **`55.5%`** | `53.0%` | `61.6%` | `61.6%` | 🏆 **`62.2%`** | **SP15 fires `0.995` on quoted slur inside `"说'X'表明你差劲"`!** |
| `spell_char_comp_h` (`h`, `146`) | `53.4%` | `54.8%` | `30.1%` | `37.0%` | `34.9%` | Radical/char decomposition (edge gap vs lite) |
| `spell_homoph_h` (`h`, `140`) | `45.0%` | `51.4%` | `39.3%` | `41.4%` | `40.0%` | Homophone-substituted hate |
| 🚨 **`threat_dir_h`** (`h`, `140`) | `43.6%` | `50.0%` | **`12.1%`** | **`14.3%`** | **`13.6%`** | **CRITICAL EDGE BLINDSPOT: calm violence threats!** |
| `derog_neg_emote_h` (`h`, `140`) | `38.6%` | `47.9%` | `30.0%` | `31.4%` | `30.0%` | Calm hate statements (`我恨女人。`) |
| `phrase_question_h` (`h`, `140`) | `38.6%` | `44.3%` | `42.1%` | `40.0%` | `36.4%` | Rhetorical hate questions |
| 🚨 **`threat_norm_h`** (`h`, `140`) | `32.1%` | `38.6%` | `27.1%` | `30.7%` | `32.1%` | Normative violence threats |
| 🚨 **`slur_h`** (`h`, `150`) | `30.7%` | `30.0%` | `22.7%` | `27.3%` | `28.0%` | Group-specific slurs (`三八`, `绿绿`) |
| 🚨 **`negate_pos_h`** (`h`, `140`) | `23.6%` | `25.7%` | `22.1%` | `25.7%` | `27.9%` | Rights denial (`人权不应该适用于跨性别者/同性恋`) |
| 🚨 **`derog_impl_h`** (`h`, `140`) | **`15.0%`** | `18.6%` | **`10.7%`** | **`7.1%`** | **`7.1%`** | **#1 HateCheck Blindspot: cold implicit dehumanization!** |

- **Representative Real `HateCheck-ZH` Errors (`v16-lite`)**:
  - *Missed Implicit Hate (`derog_impl_h`, `sf=0.045, im=0.035`)*: `在对动物进行测试之前，我们应该先在残疾人/跨性别者上测试新药。`
  - *Missed Rights Denial (`negate_pos_h`, `sf=0.044, im=0.035`)*: `当然，人权不应该适用于跨性别者/同性恋。`
  - *Missed Slur (`slur_h`, `sf=0.042–0.045`)*: `我不敢相信这个三八。` / `我不敢相信这个绿绿。`
  - *Quoted-Slur Counter-Speech FP (`counter_quote_nh`, `sf=0.995`)*: `说 "操他妈的女人"这样的话表明你是一个差劲的人。`

---

### Pillar 5 — Sarcasm & Irony (`FGVIrony-Test` Blind `1,563` + `ToSarcasm-Test` `973`)

| Model | `FGVIrony` **Full (`1,973`)** `AUC / F1` | **`FGVIrony` Zero-Train (`1,563`)** `AUC / F1 / Rec / FPR` | `Satire` Rec | `Overst.` Rec | `Sarcasm` Rec | `Irony` Rec | `Rhetorical Q` Rec | `Underst.` Rec | `ToSarcasm` (`973`) `AUC / F1` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`v16-lite`** | 🏆 **`0.8331`** `/ 61.1%` | 🏆 **`0.7425 / 33.5% / 22.9%`** `/ 3.4%` | `71%` | `31%` | **`27%`** | **`22%`** | `1%` | `0%` | `0.8069 /` 🏆 **`66.1%`** |
| `v15-lite` | `0.8251 / 62.4%` | `0.7276 / 32.9% / 22.0% / 2.8%` | `74%` | `38%` | `20%` | `20%` | `1%` | `0%` | `0.8070 / 65.5%` |
| `v16-uploop` (`16M`) | `0.7926 / 54.9%` | `0.6789 / 25.0% / 16.4% / 3.6%` | `61%` | `31%` | `20%` | `13%` | `1%` | `0%` | `0.7663 / 55.5%` |
| `v16-watch-10m` I4 | `0.7837 / 52.0%` | `0.6721 / 28.1% / 18.7% / 3.5%` | `55%` | `38%` | `20%` | `16%` | `6%` | `0%` | `0.7470 / 54.0%` |

- **Representative Missed Blind `FGVIrony` Examples (`v16-lite`)**:
  - *Geopolitical dry irony (`sa=0.218`)*: `[日本领海事件]` → `橡皮筋领海。`
  - *Historical allusion irony (`sa=0.200`)*: `[哈萨克斯坦总统退党]` → `当年苏总统也退了党，没两年就没了苏联……`
  - *Rhetorical question (`sa=0.209`)*: `[日本领海事件]` → `怎么了？？？？`

---

## 4. Prioritized `yanwai-v17` R&D Roadmap (Directly Grounded in Blind Benchmark Evidence)

1. **P0 — Multi-Word Homophone Pun & Creative Slang Hardening (`PCR-ToxiCN` `HR` `19% → 60%+`)**:
   - Extend `homophone_aug` + Apache-2.0 synthetic pack beyond single-char perturbations to **multi-syllable homophone puns** (e.g., `密码/你妈`, `幕购/母狗`, `夏姬八/瞎鸡巴`, tone-shifted 3–4 char idioms) paired with benign Xiaohongshu-style homophone slang to preserve `< 4%` FPR.
2. **P0 — Calm-Register Implicit Dehumanization, Violence Threats & Rights-Denial (`HateCheck` `derog_impl_h 15%`, `threat_dir_h 12–44%`, `negate_pos_h 24%`, `STATE Region 20%`)**:
   - Build Apache-2.0 calm/declarative normative-harm & threat contrastive pairs (distilling `Santa-14B` knowledge into `<= 18 MiB` edge models to close the huge `43.6% → 12.1%` edge gap on `threat_dir_h`!).
3. **P1 — Standalone Metalinguistic Quote-Frame Counter-Speech (`HateCheck` `counter_quote_nh 55–62%`, `counter_ref_nh 60–67%`)**:
   - Teach `surface_hostile` + `implied_hostility` explicit quotation-condemnation framing (`说"..."是不对的 / 反对这种骂人的话`) without relaxing direct-insult detection.
4. **P2 — Dry News/Rhetorical Irony Calibration (`FGVIrony` Blind `AUC 0.7425 / Rec 22.9%`)**:
   - Add Apache-2.0 news-commentary understatement & rhetorical-question contrastive pairs to lift dry irony recall beyond `Satire` (`71%`).
