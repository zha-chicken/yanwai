# Yanwai Open-Source Licensing, Base Models & Data Provenance Audit (`v1` → `v18`)

Every pretrained backbone, auxiliary lexical/glyph resource, training corpus, weight license, audited-and-rejected source, and strictly held-out `EVAL-ONLY` external benchmark used in **言外 (Yanwai)** is documented below for complete transparency, academic attribution, and non-redistribution compliance.

> **Commercial-Clean Lineage (`yanwai-v11` `2026-12-16` → `yanwai-santa` `v14` → `yanwai-nextgen` `v15` → `yanwai-v16` `2026-12-30` → `yanwai-v17` `2026-12-31` → `yanwai-v18` `2027-01-01`) — ZERO `CC BY-NC` (`--no-nc-corpora`)**:
> Starting with **`yanwai-v11` (`feature_version=12`)** and maintained strictly through **`yanwai-v18` (`fv=18`)**, **zero rows (`0`)** from any `CC BY-NC*` dataset (`ToxiCN`, `CMMA`, `Comment1000`) and **zero rows (`0`)** of DeepSeek / closed-source LLM generated text enter training, distillation, selection, or calibration. All `v11..v18` releases are built strictly on permissive **Apache-2.0 / MIT** pretrained backbones, permissive/non-NC training corpora (`Apache-2.0` / `MIT` / `CC-BY-4.0`), and **fail-closed 11/11-benchmark `0/0` zero-leakage certified** original Apache-2.0 curricula (`reports/v18_frontier/v18_zero_leakage_audit.json`, `reports/v17_frontier/v17_zero_leakage_audit.json`).

---

## 1. Code, Pretrained Backbones & Auxiliary Resources (100% Permissive Licenses)

| Component | Exact Source / Repo | License | Lineage & Provenance Notes |
| :--- | :--- | :---: | :--- |
| Model architecture, training/eval pipelines, chat-window canonicalizer & IM stream SDK (`zhtone/`, `hf/`, `scripts/`) | [zha-chicken/yanwai](https://github.com/zha-chicken/yanwai) | **Apache-2.0** | Original code written for Yanwai (`feature_version=1..18`, incl. `v18_quote_py_suppress`, `k=5` phonetic `conv5`, `v17_quote_proj`, `zhtone/chat_window.py`, `YanwaiOnnxPredictor`, `YanwaiStreamEngine v4` opt-in grey-zone & `CommunitySlangAdvisor`, QAT-INT4, Fixed-FPR CalGuard; zero regex hostility rules). |
| Original zero-leakage contrastive, multi-turn & blindspot curricula (`zhtone/yanwai_v*_synth.py`, `v14_pragmatics_pack_v2`, `youth_campus_train_pack`, `multiturn_chat_train_pack`, `v17_blindspot_tierA_pack`, `v18_frontier_pack`) | [zha-chicken/yanwai](https://github.com/zha-chicken/yanwai) | **Apache-2.0** | Original synthetic/authored data created for Yanwai; fail-closed certified `0/0` overlap across all `11/11` required held-out benchmarks (`reports/v18_frontier/v18_zero_leakage_audit.json`, `audit_scope="combined_v17_v18"`, `31,067` rows, `hard_leaks=0`, `jac_hits=0`). |
| **LERT** backbones (`12L×256`, `12L×768`, `24L×1024`) | [hfl/chinese-lert-small](https://huggingface.co/hfl/chinese-lert-small) · [chinese-lert-base](https://huggingface.co/hfl/chinese-lert-base) · [chinese-lert-large](https://huggingface.co/hfl/chinese-lert-large) | **Apache-2.0** | HFL linguistic-pretrained encoders powering `yanwai-santa`, `yanwai-nextgen`, `yanwai-v16`, `yanwai-v17`, and **`yanwai-v18`** (`watch-10m`, `lite`). |
| **BGE-small-zh** backbone (`4L×512`, `5L` LLaMA-Pro, `4L→6L` UpLoop) | [BAAI/bge-small-zh-v1.5](https://huggingface.co/BAAI/bge-small-zh-v1.5) | **MIT** | BAAI 4L×512 encoder powering `yanwai-santa-edge2x-bge`, `yanwai-nextgen-edge-bge*`, `yanwai-v16-edge-bge*`, `yanwai-v17-edge-bge*`, and **`yanwai-v18-edge-bge*`**. |
| **Qwen3** offline Super-Teacher backbones (`14B`, `8B`, `4B`) | [Qwen/Qwen3-14B](https://huggingface.co/Qwen/Qwen3-14B) · [Qwen3-Embedding-8B](https://huggingface.co/Qwen/Qwen3-Embedding-8B) · [Qwen3-Embedding-4B](https://huggingface.co/Qwen/Qwen3-Embedding-4B) · [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) | **Apache-2.0** | Alibaba Qwen Team Apache-2.0 backbones fine-tuned exclusively on `0-NC` corpora to generate offline soft KD targets (`yanwai-santa-teacher-{14b,8b}`, `v13` 4B teachers). |
| **HFL Classic** encoders (`RoBERTa-Large`, `MacBERT-Large/Base`, `RBT6`, `RBT4`, `MiniRBT-h288/h256`) | [hfl/chinese-roberta-wwm-ext-large](https://huggingface.co/hfl/chinese-roberta-wwm-ext-large) · [chinese-macbert-large](https://huggingface.co/hfl/chinese-macbert-large) · [chinese-macbert-base](https://huggingface.co/hfl/chinese-macbert-base) · [rbt6](https://huggingface.co/hfl/rbt6) · [rbt4](https://huggingface.co/hfl/rbt4) · [minirbt-h288](https://huggingface.co/hfl/minirbt-h288) · [minirbt-h256](https://huggingface.co/hfl/minirbt-h256) | **Apache-2.0** | Powering `yanwai-v11` (all 5 tiers), `yanwai-santa-{mini,tiny}`, and historical `v1..v10`. |
| Mandarin phonetic lookup buffers (`vocab_init/final/tone_ids`) | [mozillazg/pinyin-data](https://github.com/mozillazg/pinyin-data) | **MIT** | Deterministically compiled into static integer buffers inside `model.safetensors` / ONNX (zero runtime `pypinyin` dependency). |
| Static Hanzi IDS visual glyph buffers (`vocab_glyph_*_ids`, `fv>=12`) | [BabelStone IDS (`IDS.TXT`, Unicode 16.0)](https://www.babelstone.co.uk/CJK/IDS.TXT) | **Public Domain (CC0)** | Decomposes `7,321/7,321` vocab Hanzi (`100%`) into static `(c1, c2, c3, struct)` buffers for zero-regex visual-glyph substitution defense. |
| Chinese Emoji semantic linearization (`zhtone/cldr_emoji_zh.json`) | [Unicode CLDR (`zh`)](https://github.com/unicode-org/cldr) | **Unicode-3.0** | Derived from official Unicode CLDR Chinese short annotations. |

> **Explicitly Disqualified Backbones**: `hfl/chinese-pert-base` (`cc-by-nc-sa-4.0`) and untagged `license: None` HF checkpoints (e.g., `uer/chinese_roberta_L-6_H-512`, `nghuyong/ernie-3.0-mini-zh`) were audited and strictly disqualified from `yanwai-santa`, `yanwai-nextgen`, and `yanwai-v16` (see `reports/v15_nextgen/NEXTGEN_ARCH_FEASIBILITY.md`).

---

## 2. Commercial-Clean Training Corpora (`yanwai-v11` → `yanwai-v18`, ZERO `CC BY-NC`)

All third-party corpora live under `.gitignore`-excluded `data/` (`data/external_tierA_v17/`, `data/external_tierA_v18/`, etc.) and **zero raw third-party corpus text is redistributed** in GitHub, GitHub Releases, or HuggingFace repositories.

### 2.1 Permissive Open-Source & Original Training Sources

| Dataset | Authors / Venue | Source Repository | Upstream License | Role in `v11..v18` |
| :--- | :--- | :--- | :---: | :--- |
| **COLD** (`train`/`dev` only, Confident-Learning denoised) | Deng et al., EMNLP 2022 (Tsinghua CoAI) | [thu-coai/COLDataset](https://github.com/thu-coai/COLDataset) | **Apache-2.0** | Open-domain Chinese offensiveness (`train`/`dev` deduplicated vs all held-out eval suites; `test.csv` **never** touched!) |
| **SWSR** (`8,969` Weibo comments + parent posts) | Jiang et al., WOAH / ACL 2022 | [aggiejiang/SWSR](https://github.com/aggiejiang/SWSR) | **MIT** | Social-thread & standalone abusive/sexist comments (thread-disjoint by `weibo_id`) |
| **CDial-Bias** (`train` only) | Zhou et al., ACL 2022 (Tsinghua CoAI) | [thu-coai/CDial-Bias](https://github.com/thu-coai/CDial-Bias) | **Apache-2.0** | Chinese social-bias & anti-bias counter-speech dialogue grounding (`v13+`) |
| **LCCC** (`69,313`-row balanced dialogue mix + `1,000` multi-turn `v16` dialogues) | Wang et al., NLPCC 2020 (Tsinghua CoAI) | [thu-coai/LCCC](https://github.com/thu-coai/LCCC) | **MIT** | Teacher-distilled open-domain Chinese short & multi-turn dialogue distribution (`v13.1`, `santa`, `nextgen`, `v16`, `v17`) |
| **YiMeng Chinese Logic Sentiment** *(added `v17` Tier-A)* | YiMeng-SYSU | [YiMeng-SYSU/chinese-logic-sentiment-dataset](https://github.com/YiMeng-SYSU/chinese-logic-sentiment-dataset) | **Apache-2.0** | Negative/Positive irony, literal controls, and benign symmetric cloaking anchors (`2,819` rows in `v17`) |
| **ToMBench** *(added `v17` Tier-A)* | Chen et al. | [zhchen18/ToMBench](https://github.com/zhchen18/ToMBench) | **MIT** | Deduplicated irony/sarcasm vs humor/white-lies/intention pragmatic event contrasts (`165` rows in `v17`) |
| **Chinese_Humor_MultiLabeled** *(added `v17` Tier-A)* | SamTseng | [SamTseng/Chinese_Humor_MultiLabeled](https://github.com/SamTseng/Chinese_Humor_MultiLabeled) | **MIT** | Short non-Attack, non-Taboo benign humor negatives (`320` rows in `v17`) |
| **COIG-CQIA** *(added `v17` Tier-A)* | M-A-P | [m-a-p/COIG-CQIA](https://huggingface.co/datasets/m-a-p/COIG-CQIA) | **CC-BY-4.0** | Safety-screened colloquial benign excerpts (`xhs`, `zhihu`, `ruozhiba`, `douban_movie`; `1,225` rows in `v17`) |
| **KdConv** *(added `v17` Tier-A)* | Zhou et al., ACL 2020 (Tsinghua CoAI) | [thu-coai/KdConv](https://github.com/thu-coai/KdConv) | **Apache-2.0** | 4–6 turn native `[MODE_CHAT]` benign dialogues (`film`, `music`, `travel`; `1,800` rows in `v17`) |
| **SocialEval** *(added `v17` Tier-A)* | Tsinghua CoAI | [thu-coai/SocialEval](https://github.com/thu-coai/SocialEval) | **MIT** | 3–6 turn multi-party native `[MODE_CHAT]` benign social-interaction dialogues (`1,000` rows in `v17`) |
| **C3 Crosstalk Human Scripts** *(added `v18` Tier-A)* | FreedomIntelligence | [FreedomIntelligence/crosstalk-generation](https://github.com/FreedomIntelligence/crosstalk-generation) | **Apache-2.0** | Pure human 对口相声 scripts ONLY (`train_pure_text.txt` / `dev_pure_text.txt`, **0 GPT-3 outputs**) converted into 4–6 turn native `[MODE_CHAT]` playful teasing/banter dialogues (`2,153` rows in `v18`) |
| **YYTiffany Cyberbullying (Positive-Only Vetted)** *(added `v18` Tier-A)* | Yang et al., *IPM* 2026 | [YYTiffany/Chinese-multimodal-cyberbullying-dataset](https://github.com/YYTiffany/Chinese-multimodal-cyberbullying-dataset) | **MIT** | **STRICTLY `label==1` positive-only (`0` `label==0` rows!)** vetted by `yanwai-v17-lite >= 0.60` after removing 2020/2024 real-person scandal names (`1,200` rows in `v18`: `1,076` surface + `124` implicit) |
| **PolyGuardMix (`zh`)** *(added `v18` Tier-A)* | ToxicityPrompts / AI2 | [ToxicityPrompts/PolyGuardMix](https://huggingface.co/datasets/ToxicityPrompts/PolyGuardMix) | **CC-BY-4.0** | Strict `cjk_ratio >= 0.80` non-wrapper filter on `8,000` streamed `zh` rows (discarding >95% translated LLM-jailbreak wrappers), keeping `231` natural Chinese rows (`220` benign sensitive + `11` direct harm) in `v18` |
| **Yanwai Original Curricula** (`v14_pragmatics_pack_v2` `33,707` · `youth_campus_train_pack` `10,008` · `multiturn_chat_train_pack` `11,677` + `1K` LCCC · `v17` original `12,056` inside `19,385` · **`v18` original `8,098` inside `11,682`**) | Yanwai Project | [zha-chicken/yanwai](https://github.com/zha-chicken/yanwai) | **Apache-2.0** | Zero-leakage minimal `ctx_flip` pairs, emoji symmetry, youth smartwatch safety, multi-turn chat, `v17` 4-blindspot pack, and **`v18` stacked frontier pack** (`P1` full-clause 3-leg quote attribution `3,000`, `P0-A` fluent fuzzy homophone + clean anchor `2,720`, `P0-B` short calm threat/rights-denial + civic/gaming controls `2,378`) |

> **Strict `YYTiffany` Provenance Policy (`v17` Rejected → `v18` Positive-Only Vetted)**: In `yanwai-v17`, [`YYTiffany/Chinese-multimodal-cyberbullying-dataset`](https://github.com/YYTiffany/Chinese-multimodal-cyberbullying-dataset) (**MIT**, `18,308` rows) was rejected (`0` rows) because its `label==0` split contains `3.01%` (`418` rows) of explicit bystander-vs-bystander abuse. In `yanwai-v18`, **`yytiffany_label0_rows=0` remains strictly enforced in code & certifier**, and only `1,200` scandal-stripped **`label==1` positive-only** rows passing `yanwai-v17-lite >= 0.60` (`reports/v18_frontier/v18_pack_provenance.json`) are ingested.

> **Fail-Closed 11/11-Benchmark `0/0` Zero-Leakage Certification & Explicit Audit Scope (`yanwai-v17` & `yanwai-v18`)**:
> - **`yanwai-v18` (`v18_fail_closed_v2`)**: Verified independently by `scripts/v18_frontier/certify_v18_zero_leakage.py` (wired to fail-closed `V13LeakageIndex(..., strict_required=True)`) → `reports/v18_frontier/v18_zero_leakage_audit.json` (`overall_passed=true`, `all_11_benchmarks_present=true`, `missing_benchmarks=[]`, `v13_missing_required=[]`, **`audit_scope="combined_v17_v18"`**, **`31,067` combined rows** = `11,682` `v18` [`pack_sha256=b5eca50a91a5...`: `10,251` Apache-2.0 + `1,200` MIT + `231` CC-BY-4.0] + `19,385` `v17` [`pack_sha256=0afc743b037e...`], `0` NC rows, `yytiffany_label0_rows=0`, `cross_v17_dups=0`, **`hard_leaks=0`**, **`jac_hits=0`**, **`pinyin_exact6=0`** across all `11/11` required held-out benchmarks / `17` manifest-hashed files + `6,971` duels; any missing/empty benchmark file fails closed with CLI exit code `2`).
> - **`yanwai-v17` (`v17_fail_closed_v2`)**: Verified independently by `scripts/v17_frontier/certify_v17_zero_leakage.py` → `reports/v17_frontier/v17_zero_leakage_audit.json` (`overall_passed=true`, `all_11_benchmarks_present=true`, `audit_scope="new_pack_only"`, `19,385` rows: `15,775` Apache-2.0 + `2,385` MIT + `1,225` CC-BY-4.0, `hard_leaks=0`, `jac_ge_0.55=0`).
> - **Scope & Strict `ToxiRewrite-891` Transparency**: Both audit JSONs certify the new frontier packs with cryptographic `pack_sha256` and `benchmark_manifest` binding; pre-existing base corpora (`COLD`, `SWSR`, `NLPCC`, `CIRON`, `ToSarcasm`, `CCAC`, `v13..v16` packs) are audited separately, and upstream base-corpus overlaps with external `EVAL-ONLY` sets — `653` masked + `12` newly identified `SWSR` verbatim overlaps in `ToxiRewriteCN` (`1,556`), `410` masked (`409` `ToSarcasm` + `1` `LCCC`) in `FGVIrony` (`1,973`), `3` in `STATE-ToxiCN` (`8,029`), `1` in `PCR-ToxiCN` (`500`), and `1` masked + `1` punctuation-variant `COLD` overlap in `HateCheck-Mandarin` (`3,378`) — are transparently tracked and excluded on the zero-train-overlap eval slices (`V18_BENCHMARK_REPORT.md` §4.2 confirms excluding the `12` `SWSR` triplets on strict `ToxiRewrite-891` shifts every `v18` metric by **`<= 0.17pp`**, `0.00pp` inflation!).

### 2.2 Historical Academic Non-NC Corpora (Transparent Disclosure)

The following four established academic Chinese pragmatics/emotion corpora contain **no `CC BY-NC` restriction** in their upstream repositories and are used in base training (`train`/`dev` splits only; zero raw text redistributed). Organizations requiring strictly OSI-SPDX-tagged-only training corpora can reproduce cleanly using our Apache-2.0 training pipeline (`--no-nc-corpora`) with custom corpora:

| Dataset | Authors / Venue | Source Repository | Upstream Terms | Role |
| :--- | :--- | :--- | :---: | :--- |
| **ToSarcasm** (`train`/`dev` only) | Liang et al., CCL 2022 | [HITSZ-HLT/ToSarcasm](https://github.com/HITSZ-HLT/ToSarcasm) | Historical academic (non-NC) | Topic-reply sarcasm (`test` strictly held out) |
| **CIRON** (`train`/`dev` only) | Xiang et al., LREC 2020 | [Christainx/Dataset_Chinese_Ciron](https://github.com/Christainx/Dataset_Chinese_Ciron) | Historical academic (non-NC) | Weibo irony (`test` strictly held out) |
| **CCAC 2024** (topic-disjoint split) | CCAC 2024 Sarcasm Task | [yanjiachu/SarcasmDetection](https://github.com/yanjiachu/SarcasmDetection) | Historical academic (non-NC) | Social topic-reply sarcasm |
| **NLPCC 2013–2014** | NLPCC Shared Task | [DinghaoXi/chinese-sentiment-datasets](https://github.com/DinghaoXi/chinese-sentiment-datasets) | Historical academic (non-NC) | 7-class Chinese Weibo emotion classification |

> **Zero Closed-Source LLM Synthetic Training Data**: Zero DeepSeek, OpenAI, or proprietary LLM API outputs were used to train `yanwai-v11` through `yanwai-v18`. All historical DeepSeek adversarial prompts are strictly sealed in the fail-closed leakage guard (`0/0` overlap certified).

---

## 3. Legacy `CC BY-NC` Research Corpora (Used ONLY in `v1..v10`, Excluded in `v11..v18`)

The following three `CC BY-NC*` corpora were used in legacy **`yanwai-v1` through `yanwai-v10`** (and an internal non-commercial research demo `yanwai-v13-toy-tiny`) and are **completely excluded (`0` rows)** from every official release from `v11` through `v18` via `--no-nc-corpora`:

| Dataset | Authors / Venue | Source Repository | Upstream License | Status in `v11..v18` |
| :--- | :--- | :--- | :---: | :--- |
| **ToxiCN** | Lu et al., ACL 2023 | [DUT-lujunyu/ToxiCN](https://github.com/DUT-lujunyu/ToxiCN) | **CC BY-NC-ND 4.0** | **Excluded (`0` rows)** — makes `ToxiCloakCN` 100% zero-shot |
| **CMMA** | Zhang et al., NeurIPS 2023 | [annoymity2022/Chinese-Dataset](https://github.com/annoymity2022/Chinese-Dataset) | **CC BY-NC 4.0** | **Excluded (`0` rows)** |
| **Comment1000** | SinoSarcasmClassifier authors | [LIUZIPEI-RYUSHIHAI/comment1000](https://github.com/LIUZIPEI-RYUSHIHAI/comment1000) | **CC BY-NC 4.0** | **Excluded (`0` rows)** |

---

## 4. Explicit Release Weight License Matrix (`v1..v10` vs `v11..v18`)

| Release Lineage | Distribution | Code & SDK License | **Published Weights License** | `CC BY-NC` Training Rows | Recommended Usage |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`yanwai-v1` – `yanwai-v10`** *(legacy archived; HF `v8..v10` & local `v10`)* | GitHub Releases · HF Hub (`v8..v10`) | **Apache-2.0** | **`CC BY-NC 4.0`** *(non-commercial)* | Present (`ToxiCN` / `CMMA` / `Comment1000`) | Archived for academic research & reproducibility only; **do not use in commercial products** |
| **`yanwai-v11`** (`5` tiers, `fv=12`) | GitHub Releases · HF Hub (`v11*`) | **Apache-2.0** | **Apache-2.0** | **`0`** | Commercial-clean baseline (`HFL` Apache-2.0 backbones) |
| **`yanwai-santa`** (`9` tiers, `fv=14`) | GitHub Release · HF Hub (`yanwai-santa-*`) | **Apache-2.0** | **Apache-2.0** *(8 repos)* / **MIT** *(`edge2x-bge`)* | **`0`** | Production commercial deployment (`LERT`/`Qwen3`/`RBT6`/`MiniRBT` Apache-2.0; `BGE` MIT) |
| **`yanwai-nextgen`** (`6` models, `fv=15`) | GitHub Release `yanwai-nextgen` | **Apache-2.0** | **Apache-2.0** *(`watch-10m*`, `lite-v15`)* / **MIT** *(`edge-bge*`)* | **`0`** | Production smartwatch & server deployment (`10.38 MiB` QAT-INT4 & `+22 KiB` UpLoop) |
| **`yanwai-v16`** (`4` slots / `5` ONNX, `fv=16`) | GitHub Release `yanwai-v16` | **Apache-2.0** | **Apache-2.0** *(`watch-10m`, `lite`)* / **MIT** *(`edge-bge*`)* | **`0`** | Production native multi-turn speaker-aware chat window deployment (zero LLM summary) |
| **`yanwai-v17`** (`4` slots / `5` ONNX, `fv=17`) | GitHub Release `yanwai-v17` · HF Hub (`yanwai-v17-*`) | **Apache-2.0** | **Apache-2.0** *(`watch-10m`, `lite`)* / **MIT** *(`edge-bge`, `edge-bge-uploop`)* | **`0`** | 4-blindspot surgical upgrade (`HateCheck 16/16` sweep, `91.3% F1` `<=18M` chat record, `11-Bench 0/0`) |
| **`yanwai-v18`** (`4` slots / `5` ONNX, `fv=18`) | GitHub Release `yanwai-v18` · HF Hub (`yanwai-v18-*`) | **Apache-2.0** | **Apache-2.0** *(`watch-10m`, `lite`)* / **MIT** *(`edge-bge`, `edge-bge-uploop`)* | **`0`** | **Latest frontier (`2027-01-01`)** (`HateCheck 0.7953 / 70.2%`, `PCR 0.7513`, `COLD ab 13.02%`, `FGVIrony 0.7029` `<=18M`, `counter_quote 72.0%`, `Stream v4`, `v18_fail_closed_v2`) |

---

## 5. Strictly Held-Out External Benchmarks (`EVAL-ONLY` — NEVER Trained On)

Every benchmark below is **strictly excluded from training, distillation, model selection, and threshold calibration** (`0/0` overlap certified by automated leakage gates). All third-party `EVAL-ONLY` datasets reside under `.gitignore`-excluded `data/` (including `data/external_eval_v16/`) and are **never redistributed**:

### 5.1 Core Zero-Shot & Smartwatch Benchmarks

| Benchmark | Authors / Venue | Source Repository | Upstream License | Evaluation Role |
| :--- | :--- | :--- | :---: | :--- |
| **COLD test** (`5,323` human-annotated rows) | Deng et al., EMNLP 2022 (Tsinghua CoAI) | [thu-coai/COLDataset](https://github.com/thu-coai/COLDataset) | **Apache-2.0** | Strictly held-out offensiveness & `anti_bias` FPR (`test.csv` never touched) |
| **SCCD** (`38,999` comments, `677` sessions) | Yang et al., COLING 2025 (STAIR-BUPT) | [STAIR-BUPT/SCCD](https://github.com/STAIR-BUPT/SCCD) | Academic benchmark | Zero-shot social-thread explicit/implicit cyberbullying & session severity |
| **ToxiCloakCN** (`4,586×5` perturbations) | Xiao et al., EMNLP 2024 (Social-AI-Studio) | [Social-AI-Studio/ToxiCloakCN](https://github.com/Social-AI-Studio/ToxiCloakCN) | Academic benchmark | Strict 100% zero-shot homophone (`h_kw`/`h_full`) & emoji (`e_kw`) cloaking robustness |
| **YOUTH_WATCH_BENCH** (`384` cases, 8 categories) | Yanwai Project (`v15`) | Local held-out eval suite | **Apache-2.0** | Strictly held-out Xiaotiancai smartwatch safety benchmark (`0` overlap vs training) |
| **WATCH_CHAT_BENCH_V16** (`384` raw 3–6 turn windows, `96` pairs) | Yanwai Project (`v16`) | Local held-out eval suite | **Apache-2.0** | Strictly held-out native multi-turn speaker-aware smartwatch chat benchmark (zero LLM summary) |

### 5.2 Extended 4-Pillar + Sarcasm Human-Annotated External Blind Suite (`data/external_eval_v16/`, `EVAL-ONLY`)

Added in `v16` as a permanent deterministic human-annotated replacement for LLM self-judged red-teaming (**strictly `EVAL-ONLY`, never ingested into training**):

| Pillar / Benchmark | Authors / Venue | Source Repository | Upstream License | Evaluation Role (`EVAL-ONLY`) |
| :--- | :--- | :--- | :---: | :--- |
| **STATE-ToxiCN** (`8,029` posts / `9,532` quads) | ACL / CCL 2025 | [shenmeyemeifashengguo/STATE-ToxiCN](https://github.com/shenmeyemeifashengguo/STATE-ToxiCN) | **CC BY-NC 4.0** | Fine-grained target-group (`Region/Racism/Sexism/LGBTQ/Others`) & explicit/implicit hate (`EVAL-ONLY`) |
| **PCR-ToxiCN** (`500` Xiaohongshu comments) | UTSNLPGroup | [HTG13503/PCR-ToxiCN](https://github.com/HTG13503/PCR-ToxiCN) | Academic (`EVAL-ONLY`) | Real-world Xiaohongshu phonetically cloaked toxic vs benign slang (`HR/AR/NR/MR`) |
| **ToxiRewriteCN** (`1,556` contrastive triplets) | PostMindLab, EMNLP 2025 | [PostMindLab/ToxiRewriteCN](https://github.com/PostMindLab/ToxiRewriteCN) | Academic (`EVAL-ONLY`) | Toxic vs sentiment-preserving non-toxic rewrite flip & pairwise ranking (reported full + strictly deduped) |
| **HateCheck-Mandarin** (`3,378` rows, `25` funcs) | Röttger et al. / Rewire | [rewire-online/multilingual-hatecheck](https://github.com/rewire-online/multilingual-hatecheck) | **CC-BY-4.0** | 25 functional tests (counter-speech, quoted slurs, non-hateful profanity, obfuscation) |
| **FGVIrony-Test** (`1,973` rows / `1,563` blind) | HITSZ-HLT | [HITSZ-HLT/FGVIrony](https://github.com/HITSZ-HLT/FGVIrony) | Academic (`EVAL-ONLY`) | Fine-grained irony/satire/rhetorical sarcasm head evaluation (reported full + zero-train-overlap slice) |
| **ToSarcasm-Test** (`973` held-out test split) | Liang et al., CCL 2022 | [HITSZ-HLT/ToSarcasm](https://github.com/HITSZ-HLT/ToSarcasm) | Academic (`EVAL-ONLY`) | Held-out in-domain topic-reply sarcasm test split (`0` train overlap) |

---

## 6. Intended Use, Ethics, Privacy & Known Limitations

- **Intended Use**: Real-time Chinese pragmatic understanding, covert/overt hostility & cyberbullying detection, and privacy-first youth / children's smartwatch community protection (gentle non-punitive cooldown nudges, zero-raw-text parent trend summaries, and opt-in grey-zone / hot-slang sidecar hooks via `YanwaiStreamEngine v4`).
- **Privacy by Architecture**: On-device ONNX models (`10.61 MiB`–`17.74 MiB`) run 100% locally with **zero bytes of raw chat text uploaded to any server**.
- **Probabilistic Signal Only**: Model probabilities reflect linguistic/contextual tendencies and must never be used as sole proof of speaker intent or for automated punitive sanctions without human/contextual review.
- **Known Limitations**: Image-only memes without OCR text, rare non-Mandarin dialectal slang unrepresented in Mandarin pinyin/IDS, multi-turn chat windows exceeding 6 turns without stream aggregation, and residual quoted-slur upstander edge cases on ultra-compact models.
