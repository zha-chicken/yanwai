# Yanwai Open-Source Licensing & Data Provenance Audit (HuggingFace Release)

Before publishing Yanwai weights and demos on HuggingFace Hub, every component is audited for clean open-source licensing and non-redistribution compliance.

## 1. Publishable Artifacts (Safe for Public HuggingFace Hub & GitHub)

| Component | License | Provenance / Notes |
| :--- | :--- | :--- |
| Model architecture & inference code (`hf/configuration_yanwai.py`, `hf/modeling_yanwai.py`, `zhtone/`) | **Apache-2.0** | Original code written for Yanwai. |
| Base encoder weights (`hfl/chinese-roberta-wwm-ext-large`, `hfl/chinese-macbert-large`, `hfl/chinese-macbert-base`, `hfl/rbt4`, `hfl/minirbt-h256`) | **Apache-2.0** | Official Harbin Institute of Technology & iFLYTEK Research (HFL) releases. Derivative fine-tuned weights are Apache-2.0 compatible with attribution. |
| Phonetic lookup buffers (`vocab_init_ids`, `vocab_final_ids`, `vocab_tone_ids`) | **MIT** | Derived from `mozillazg/pinyin-data` (`data/pinyin.txt`, MIT License), stored deterministically as integer buffers inside `model.safetensors`. |
| Emoji linearization map (`zhtone/cldr_emoji_zh.json`) | **Unicode-3.0** | Derived from official Unicode CLDR `zh` short annotations. |
| Original zero-leakage synthetic contrastive curricula (`zhtone/event_synth.py`, `zhtone/yanwai_v*_synth.py`) | **Apache-2.0** | Original contrastive training data created for Yanwai; audited 0% overlap against all public test splits and external benchmarks. |
| Fine-tuned model weights (`model.safetensors`) & calibration (`config.json` / `metadata.json`) | **Apache-2.0** | Trained on publicly available academic Chinese NLP benchmarks + original synthetic curricula; **zero raw third-party corpus text is redistributed**. |

## 2. Non-Redistributed Third-Party Academic Corpora (Training / Eval Only — NEVER Uploaded to HF Hub)

The following datasets are used locally for training or strictly held-out evaluation and are **never redistributed** in GitHub Releases or HuggingFace repositories (all excluded via `.gitignore`):
- `ToxiCN`, `CMMA`, `CCAC 2024`, `ToSarcasm`, `CIRON`, `Comment1000`, `NLPCC 2013–2014` (academic research datasets; cite original papers in the Model Card).
- `STAIR-BUPT/SCCD` (COLING 2025) & `Social-AI-Studio/ToxiCloakCN` (EMNLP 2024): **strictly held-out zero-shot external benchmarks** (never used in training or threshold selection).
- Private user blind-test logs: strictly held-out, never committed or published.

## 3. Recommended Attribution & Ethics Statement for HuggingFace Model Card
- Clearly credit HFL (`hfl/chinese-*`), `mozillazg/pinyin-data`, Unicode CLDR, and all academic benchmark authors.
- State intended use: real-time Chinese pragmatic understanding, cyberbullying / covert hostility detection, and youth / smartwatch community protection (non-punitive child-safe nudges & alerts).
- State known limitations: pure-ASCII unseen slang abbreviations (`cnm`/`nmsl` when never encountered as subwords), multi-modal image memes without text, and dialectal idioms outside Mandarin/standard Pinyin.
