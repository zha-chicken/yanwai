# Yanwai Open-Source Licensing, Base Models & Data Provenance Audit

Every pretrained backbone, auxiliary lexical resource, training corpus, and held-out external benchmark used in **言外 (Yanwai)** is documented below for full transparency, academic attribution, and non-redistribution compliance.

---

## 1. Code, Pretrained Backbones & Auxiliary Resources (Permissive Licenses)

| Component | Exact Source / Repo | License | Provenance & Notes |
| :--- | :--- | :---: | :--- |
| Model architecture, training/eval pipelines & IM stream SDK (`zhtone/`, `hf/`, `scripts/`) | [zha-chicken/yanwai](https://github.com/zha-chicken/yanwai) | **Apache-2.0** | Original code written for Yanwai (`feature_version=1..11`, zero regex hostility rules). |
| Original zero-leakage synthetic contrastive curricula (`zhtone/event_synth.py`, `zhtone/yanwai_v*_synth.py`) | [zha-chicken/yanwai](https://github.com/zha-chicken/yanwai) | **Apache-2.0** | Original contrastive training data created for Yanwai; audited `0/0` overlap against all natural test splits & external benchmarks via `scripts/audit_v6_leakage.py`. |
| Base encoder (`yanwai-v10`) | [hfl/chinese-roberta-wwm-ext-large](https://huggingface.co/hfl/chinese-roberta-wwm-ext-large) | **Apache-2.0** | Harbin Institute of Technology & iFLYTEK Research (HFL) 24L Chinese RoBERTa-WWM-Ext-Large. |
| Base encoder (`yanwai-v10-macbert-large`) | [hfl/chinese-macbert-large](https://huggingface.co/hfl/chinese-macbert-large) | **Apache-2.0** | HFL 24L Chinese MacBERT-Large. |
| Base encoder (`yanwai-v10-lite`) | [hfl/chinese-macbert-base](https://huggingface.co/hfl/chinese-macbert-base) | **Apache-2.0** | HFL 12L Chinese MacBERT-Base. |
| Base encoder (`yanwai-v10-mini`) | [hfl/rbt4](https://huggingface.co/hfl/rbt4) | **Apache-2.0** | HFL 4L Chinese RBT4. |
| Base encoder (`yanwai-v10-tiny`) | [hfl/minirbt-h256](https://huggingface.co/hfl/minirbt-h256) | **Apache-2.0** | HFL 6L Chinese MiniRBT-h256. |
| Mandarin phonetic lookup buffers (`vocab_init_ids`, `vocab_final_ids`, `vocab_tone_ids`) | [mozillazg/pinyin-data](https://github.com/mozillazg/pinyin-data) | **MIT** | Derived deterministically from `pinyin.txt` and stored as integer buffers inside `model.safetensors` / ONNX (zero runtime `pypinyin` dependency). |
| Chinese Emoji semantic linearization (`zhtone/cldr_emoji_zh.json`) | [Unicode CLDR (`zh`)](https://github.com/unicode-org/cldr) | **Unicode-3.0** | Derived from official Unicode CLDR Chinese short annotations. |

---

## 2. Third-Party Academic Training Corpora (Training Only — NEVER Redistributed)

All third-party corpora are excluded via `.gitignore` and **zero raw corpus text is redistributed** in GitHub, GitHub Releases, or HuggingFace repositories. We gratefully credit the original authors:

| Dataset | Authors / Venue | Source Repository | Upstream License / Terms | Role in Yanwai |
| :--- | :--- | :--- | :--- | :--- |
| **ToxiCN** | Lu et al., ACL 2023 | [DUT-lujunyu/ToxiCN](https://github.com/DUT-lujunyu/ToxiCN) | **CC BY-NC-ND 4.0** (academic / non-commercial) | Explicit & implicit Chinese toxicity (`train` split only; `test` strictly held-out) |
| **CMMA** | Zhang et al., NeurIPS 2023 | [annoymity2022/Chinese-Dataset](https://github.com/annoymity2022/Chinese-Dataset) | **CC BY-NC 4.0** (attribution, non-commercial) | Multi-turn dialogue emotion & sarcasm (`train`/`dev` splits only; `test` strictly held-out) |
| **Comment1000** | SinoSarcasmClassifier authors | [LIUZIPEI-RYUSHIHAI/comment1000](https://github.com/LIUZIPEI-RYUSHIHAI/comment1000) | **CC BY-NC 4.0** (attribution, non-commercial) | Standalone Chinese comment sarcasm (test split strictly excluded) |
| **ToSarcasm** | Liang et al., CCL 2022 | [HITSZ-HLT/ToSarcasm](https://github.com/HITSZ-HLT/ToSarcasm) | Academic research corpus | Topic-reply sarcasm (`train`/`dev` only; `test` strictly held-out) |
| **CIRON** | Xiang et al., LREC 2020 | [Christainx/Dataset_Chinese_Ciron](https://github.com/Christainx/Dataset_Chinese_Ciron) | Academic research corpus | Weibo irony (`train`/`dev` only; `test` strictly held-out) |
| **CCAC 2024** | CCAC 2024 Sarcasm Task | [yanjiachu/SarcasmDetection](https://github.com/yanjiachu/SarcasmDetection) | Academic research corpus | Social topic-reply sarcasm (topic-disjoint split) |
| **NLPCC 2013–2014** | NLPCC Shared Task (mirror) | [DinghaoXi/chinese-sentiment-datasets](https://github.com/DinghaoXi/chinese-sentiment-datasets) | Academic research benchmark | 7-class Chinese Weibo emotion classification |

> **No Closed-Source LLM Synthetic Training Data**: No proprietary LLM APIs (e.g., DeepSeek, OpenAI, etc.) were used to generate training data for Yanwai. `deepseek-flash` is used solely in `scripts/eval_llm_vs_yanwai.py` as an external benchmark baseline.

---

## 3. Strictly Held-Out External Zero-Shot Benchmarks (Evaluation Only — NEVER Trained On)

The following datasets are **never used in training, distillation, or threshold fitting** (`0/0` overlap verified by `scripts/audit_v6_leakage.py`):

| Benchmark | Authors / Venue | Source Repository | Upstream License | Evaluation Role |
| :--- | :--- | :--- | :--- | :--- |
| **SCCD** (`38,999` comments, `677` sessions) | Yang et al., COLING 2025 (STAIR-BUPT) | [STAIR-BUPT/SCCD](https://github.com/STAIR-BUPT/SCCD) | Academic research benchmark | Zero-shot social-thread explicit/implicit cyberbullying & session severity |
| **ToxiCloakCN** (strict unseen `N=1,149`) | Xiao et al., EMNLP 2024 (Social-AI-Studio) | [Social-AI-Studio/ToxiCloakCN](https://github.com/Social-AI-Studio/ToxiCloakCN) | Academic research benchmark | Adversarial homophone & emoji cloaking robustness |
| **COLD test** (`5,323` human-annotated rows) | Deng et al., EMNLP 2022 (Tsinghua CoAI) | [thu-coai/COLDataset](https://github.com/thu-coai/COLDataset) | **Apache-2.0** | Zero-shot open-domain offensiveness & anti-bias FPR (`COLD train` is never used) |

---

## 4. Transparent Licensing Notice (Research / Public-Interest vs. Commercial Production)

- **Code, Architecture & Original Curricula**: Released under **Apache-2.0** (freely usable for research, public-interest, and commercial engineering).
- **Published Pre-Trained Checkpoints (`yanwai-v10*`)**: The published weights are released under **Apache-2.0** for our original parameters/code and HFL base weights, **subject to upstream attribution and non-commercial research terms of the academic training corpora listed in Section 2** (`ToxiCN` CC BY-NC-ND 4.0, `CMMA` CC BY-NC 4.0, `Comment1000` CC BY-NC 4.0). No raw third-party text is included in the weights or repository.
- **Path to 100% Commercial-Clean Production Deployment**: Published `yanwai-v10*` weights are ready immediately for **academic research, public-interest youth-safety prototyping, and zero-risk offline evaluation**. For large-scale commercial product deployment, partner teams can either (a) verify/obtain upstream commercial clearance from the respective academic dataset authors, or (b) run our open-source **Apache-2.0** training & distillation scripts directly on the **Apache-2.0** HFL base encoders using their own compliant/desensitized in-house datasets.

---

## 5. Intended Use, Ethics & Known Limitations

- **Intended Use**: Real-time Chinese pragmatic understanding, cyberbullying & covert hostility detection, and privacy-first youth / children's smartwatch community protection (gentle, non-punitive cooldown nudges and zero-raw-text parent trend summaries).
- **Probabilistic Signal Only**: Model probabilities reflect linguistic/contextual tendencies and must never be used as sole proof of speaker intent or for automated punitive sanctions without human/contextual review.
- **Known Limitations**: Visual glyph-similar substitutions with unrelated pronunciation (e.g., component-sharing characters with different pinyin, scheduled for `v11` static IDS glyph encoder), isolated 2-character uncontextualized cloaked slurs on ultra-compact models, image-only memes without text, and non-Mandarin dialectal slang.
