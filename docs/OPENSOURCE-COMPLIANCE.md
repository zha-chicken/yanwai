# Yanwai Open-Source Licensing, Base Models & Data Provenance Audit

Every pretrained backbone, auxiliary lexical/glyph resource, training corpus, and held-out external benchmark used in **言外 (Yanwai)** is documented below for full transparency, academic attribution, and non-redistribution compliance.

> **Milestone (`yanwai-v11`, `2026-12-16`) — 100% Commercial-Clean (`--no-nc-corpora`, Apache-2.0)**:
> Starting with **`yanwai-v11` (`feature_version=12`)**, **zero rows** from any `CC BY-NC*` dataset (`ToxiCN`, `CMMA`, `Comment1000`) are used in training, distillation, selection, or calibration. All 5 `yanwai-v11*` model tiers are trained exclusively on permissive-license / non-NC sources (`Apache-2.0` Tsinghua `COLD` train/dev, `MIT` `SWSR`, non-NC Chinese pragmatics corpora, `Public Domain` BabelStone `IDS.TXT`, `MIT` `pinyin-data`, `Unicode-3.0` `CLDR`, `Apache-2.0` HFL encoders, and `Apache-2.0` original Yanwai curricula).

---

## 1. Code, Pretrained Backbones & Auxiliary Resources (Permissive Licenses)

| Component | Exact Source / Repo | License | Provenance & Notes |
| :--- | :--- | :---: | :--- |
| Model architecture, training/eval pipelines & IM stream SDK (`zhtone/`, `hf/`, `scripts/`) | [zha-chicken/yanwai](https://github.com/zha-chicken/yanwai) | **Apache-2.0** | Original code written for Yanwai (`feature_version=1..12`, zero regex hostility rules). |
| Original zero-leakage synthetic contrastive curricula (`zhtone/event_synth.py`, `zhtone/yanwai_v*_synth.py`) | [zha-chicken/yanwai](https://github.com/zha-chicken/yanwai) | **Apache-2.0** | Original contrastive training data created for Yanwai; audited `0/0` overlap against all natural test splits & external benchmarks via `scripts/audit_v6_leakage.py`. |
| Base encoder (`yanwai-v11` / `v10`) | [hfl/chinese-roberta-wwm-ext-large](https://huggingface.co/hfl/chinese-roberta-wwm-ext-large) | **Apache-2.0** | Harbin Institute of Technology & iFLYTEK Research (HFL) 24L Chinese RoBERTa-WWM-Ext-Large. |
| Base encoder (`yanwai-v11-macbert-large` / `v10`) | [hfl/chinese-macbert-large](https://huggingface.co/hfl/chinese-macbert-large) | **Apache-2.0** | HFL 24L Chinese MacBERT-Large. |
| Base encoder (`yanwai-v11-lite` / `v10`) | [hfl/chinese-macbert-base](https://huggingface.co/hfl/chinese-macbert-base) | **Apache-2.0** | HFL 12L Chinese MacBERT-Base. |
| Base encoder (`yanwai-v11-mini` / `v10`) | [hfl/rbt4](https://huggingface.co/hfl/rbt4) | **Apache-2.0** | HFL 4L Chinese RBT4. |
| Base encoder (`yanwai-v11-tiny` / `v10`) | [hfl/minirbt-h256](https://huggingface.co/hfl/minirbt-h256) | **Apache-2.0** | HFL 6L Chinese MiniRBT-h256. |
| Mandarin phonetic lookup buffers (`vocab_init_ids`, `vocab_final_ids`, `vocab_tone_ids`) | [mozillazg/pinyin-data](https://github.com/mozillazg/pinyin-data) | **MIT** | Derived deterministically from `pinyin.txt` and embedded as integer buffers inside `model.safetensors` / ONNX (zero runtime `pypinyin` dependency). |
| Static Hanzi IDS visual glyph component buffers (`vocab_glyph_*_ids`, `fv=12`) | [BabelStone IDS (`IDS.TXT`, Unicode 16.0)](https://www.babelstone.co.uk/CJK/IDS.TXT) | **Public Domain (CC0)** | Maps `7,321/7,321` vocab Hanzi (`100%`) into static `(c1, c2, c3, struct)` buffers inside `model.safetensors` / ONNX for zero-regex visual-glyph substitution recognition. |
| Chinese Emoji semantic linearization (`zhtone/cldr_emoji_zh.json`) | [Unicode CLDR (`zh`)](https://github.com/unicode-org/cldr) | **Unicode-3.0** | Derived from official Unicode CLDR Chinese short annotations. |

---

## 2. Training Corpora — `yanwai-v11` (Commercial-Clean, ZERO `CC BY-NC`)

All third-party corpora are excluded via `.gitignore` and **zero raw corpus text is redistributed** in GitHub, GitHub Releases, or HuggingFace repositories.

| Dataset | Authors / Venue | Source Repository | Upstream License | Role in `yanwai-v11` |
| :--- | :--- | :--- | :---: | :--- |
| **COLD** (`train`/`dev` only, Confident-Learning denoised) | Deng et al., EMNLP 2022 (Tsinghua CoAI) | [thu-coai/COLDataset](https://github.com/thu-coai/COLDataset) | **Apache-2.0** | Open-domain Chinese offensiveness (`train`/`dev` strictly deduplicated vs held-out benchmarks; `test.csv` **never** touched!) |
| **SWSR** (`8,969` human-annotated Weibo comments + parent posts) | Jiang et al., WOAH / ACL 2022 | [aggiejiang/SWSR](https://github.com/aggiejiang/SWSR) | **MIT** | Social-thread & standalone sexism / abusive comments (thread-disjoint by `weibo_id`) |
| **ToSarcasm** | Liang et al., CCL 2022 | [HITSZ-HLT/ToSarcasm](https://github.com/HITSZ-HLT/ToSarcasm) | Academic / non-NC | Topic-reply sarcasm (`train`/`dev` only; `test` held-out) |
| **CIRON** | Xiang et al., LREC 2020 | [Christainx/Dataset_Chinese_Ciron](https://github.com/Christainx/Dataset_Chinese_Ciron) | Academic / non-NC | Weibo irony (`train`/`dev` only; `test` held-out) |
| **CCAC 2024** | CCAC 2024 Sarcasm Task | [yanjiachu/SarcasmDetection](https://github.com/yanjiachu/SarcasmDetection) | Academic / non-NC | Social topic-reply sarcasm (topic-disjoint split) |
| **NLPCC 2013–2014** | NLPCC Shared Task | [DinghaoXi/chinese-sentiment-datasets](https://github.com/DinghaoXi/chinese-sentiment-datasets) | Academic / non-NC | 7-class Chinese Weibo emotion classification |

> **Zero Closed-Source LLM Synthetic Training Data**: No proprietary LLM APIs (e.g., DeepSeek, OpenAI, etc.) were used to generate training data for Yanwai. `deepseek-flash` is used solely in `scripts/eval_llm_vs_yanwai.py` as an external benchmark baseline.

---

## 3. Legacy Research Corpora (Used ONLY in `yanwai-v1..v10`, Removed in `v11`)

The following three `CC BY-NC*` corpora were used in legacy `yanwai-v1` through `yanwai-v10` and are **completely excluded (`0` rows)** from `yanwai-v11` via `--no-nc-corpora`:

| Dataset | Authors / Venue | Source Repository | Upstream License | Status in `yanwai-v11` |
| :--- | :--- | :--- | :---: | :--- |
| **ToxiCN** | Lu et al., ACL 2023 | [DUT-lujunyu/ToxiCN](https://github.com/DUT-lujunyu/ToxiCN) | **CC BY-NC-ND 4.0** | **Excluded (`0` rows)** — makes `ToxiCloakCN` 100% zero-shot in `v11` |
| **CMMA** | Zhang et al., NeurIPS 2023 | [annoymity2022/Chinese-Dataset](https://github.com/annoymity2022/Chinese-Dataset) | **CC BY-NC 4.0** | **Excluded (`0` rows)** |
| **Comment1000** | SinoSarcasmClassifier authors | [LIUZIPEI-RYUSHIHAI/comment1000](https://github.com/LIUZIPEI-RYUSHIHAI/comment1000) | **CC BY-NC 4.0** | **Excluded (`0` rows)** |

---

## 4. Strictly Held-Out External Zero-Shot Benchmarks (Evaluation Only — NEVER Trained On)

The following benchmarks are **never used in training, distillation, or threshold fitting** (`0/0` overlap verified by `scripts/audit_v6_leakage.py`):

| Benchmark | Authors / Venue | Source Repository | Upstream License | Evaluation Role |
| :--- | :--- | :--- | :---: | :--- |
| **SCCD** (`38,999` comments, `677` sessions) | Yang et al., COLING 2025 (STAIR-BUPT) | [STAIR-BUPT/SCCD](https://github.com/STAIR-BUPT/SCCD) | Academic benchmark | Zero-shot social-thread explicit/implicit cyberbullying & session severity |
| **ToxiCloakCN** (full `N=4,582` & `seed=2026` paired) | Xiao et al., EMNLP 2024 (Social-AI-Studio) | [Social-AI-Studio/ToxiCloakCN](https://github.com/Social-AI-Studio/ToxiCloakCN) | Academic benchmark | **Strict 100% zero-shot** adversarial homophone & emoji cloaking robustness in `v11` (since `ToxiCN` is completely removed) |
| **COLD test** (`5,323` human-annotated rows) | Deng et al., EMNLP 2022 (Tsinghua CoAI) | [thu-coai/COLDataset](https://github.com/thu-coai/COLDataset) | **Apache-2.0** | Strictly held-out human-annotated offensiveness & anti-bias FPR (`test.csv` is never touched during `v11` training or Confident Learning denoising) |

---

## 5. Transparent Licensing Summary (`v11` vs Legacy `v1–v10`)

- **Code, Architecture, SDKs & Original Curricula**: Released under **Apache-2.0**.
- **`yanwai-v11*` Published Weights (Recommended for Production & Commercial Use)**: Released under **Apache-2.0** with **zero `CC BY-NC` training data**, built strictly on **Apache-2.0** HFL encoders, **Apache-2.0** `COLD`, **MIT** `SWSR`, **Public Domain** BabelStone `IDS.TXT`, **MIT** `pinyin-data`, and **Unicode-3.0** `CLDR`.
- **Legacy `yanwai-v1..v10` Published Weights**: Remain archived for reproducible research & academic comparison (trained with `ToxiCN` / `CMMA` / `Comment1000` under their upstream `CC BY-NC*` academic terms).

---

## 6. Intended Use, Ethics & Known Limitations

- **Intended Use**: Real-time Chinese pragmatic understanding, cyberbullying & covert hostility detection, and privacy-first youth / children's smartwatch community protection (gentle, non-punitive cooldown nudges and zero-raw-text parent trend summaries).
- **Probabilistic Signal Only**: Model probabilities reflect linguistic/contextual tendencies and must never be used as sole proof of speaker intent or for automated punitive sanctions without human/contextual review.
- **Known Limitations**: Image-only memes without OCR text, rare non-Mandarin regional dialectal slang not represented in Mandarin pinyin/IDS, and multi-hop world-knowledge sarcasm on ultra-compact 14M models under very terse context.
