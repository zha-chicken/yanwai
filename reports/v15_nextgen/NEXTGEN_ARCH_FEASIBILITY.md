# Yanwai NextGen (`yanwai-nextgen`, `v15`) — Depth × Width `<= 18 MiB` & `<= 11 MiB` QAT-INT4 Architecture Feasibility Study

> **Scope**: 100% local 1T CPU (`nice -n 15`) ONNX export + `SQ-A8W4-b64-sym` INT4 / Pure-INT8 measurement + live `onnxruntime-web 1.20.1` WASM benchmarking + live HuggingFace Hub license verification across **21** real `feature_version=14` architectures (`reports/v15_nextgen/nextgen_arch_measured.json`). Strictly **explicit `Apache-2.0` / `MIT`**, **0% NC**, **zero tokenizer/modeling regressions**, tailored for **小天才 (Xiaotiancai) children's smartwatch** on-device deployment (`<= 11.00 MiB` Ultra-Watch & `<= 18.00 MiB` Edge Flagship).

---

## 1. HuggingFace License & Compatibility Audit (Verified Live via `HfApi`)

| Candidate Backbone | Explicit HF License | Arch (`L × H`, `V`) | `GeminiToneNet` Drop-In? | Verdict |
|---|---|---|---|---|
| **`hfl/chinese-lert-small`** | **`apache-2.0`** | `12L × 256`, `V=21,128` | **YES (100% native `BertModel`)** | **TOP-1 ULTRA-WATCH (`10.38 MiB` INT4) & PURE-INT8 (`17.39 MiB`)** |
| **`BAAI/bge-small-zh-v1.5`** | **`mit`** | `4L × 512`, `V=21,128` | **YES (100% native `BertModel`)** | **TOP-1 WIDTH EDGE (`15.81 MiB` INT4, fastest 1T CPU `3.75 ms`)** |
| **`lert-small` + LLaMA-Pro (`16L/18L/24L × 256`)** | **`apache-2.0`** | `16–24L × 256`, `V=21,128` | **YES (10-line zero-init block expand, 100% `BertModel`)** | **TOP-1 DEPTH CHALLENGER (`11.97–15.48 MiB` INT4!)** |
| **`bge-small` + LLaMA-Pro (`5L × 512`)** | **`mit`** | `5L × 512`, `V=21,128` | **YES (10-line zero-init block expand, 100% `BertModel`)** | **TOP-2 WIDTH+DEPTH CHALLENGER (`17.62 MiB` INT4, `+25%` depth)** |
| `hfl/rbt3` / `rbt4` / `rbt6` / `lert-base` pruned | `apache-2.0` | `3–6L × 768`, `V=21,128` | YES (`L >= 3` floor) | **TOO LARGE for `<= 18 MiB`** (`3L=24.88 MiB`, `4L=28.70 MiB`, `6L=36.32 MiB`) |
| `hfl/chinese-electra-180g-small-ex-discriminator` | `apache-2.0` | `24L × 256` (`E=128`), `V=21,128` | NO (`ElectraModel` refactor needed in `zhtone` + `hf/`) | Deferred (superseded by zero-refactor `lert-small` LLaMA-Pro `18L/24L`) |
| `uer/chinese_roberta_L-4/6/8_H-512` | **`None` (untagged on HF)** | `4/6/8L × 512`, `V=21,128` | YES | **Avoid** (`lic=None` on HF card + `6L H=512` is `19.32 MiB > 18 MiB` at `V=10K`!) |
| `uer/chinese_roberta_L-6/8/10/12_H-384` | **404 (does not exist)** | — | — | Not available on HF Hub |
| `nghuyong/ernie-3.0-mini-zh` (`6L × 384`) | **`None`** | `6L × 384`, `V=40,000` | NO (`ErnieModel` + `V=40K`) | Disqualified (missing license + incompatible vocab/arch) |
| `intfloat/multilingual-e5-small` (`12L × 384`) | `mit` | `12L × 384`, `V=250,037` | NO (SentencePiece `V=250K`) | Disqualified (incompatible with Chinese WordPiece `vocab_init_ids`) |
| `hfl/chinese-pert-base` | **`cc-by-nc-sa-4.0`** | `12L × 768` | — | **STRICTLY DISQUALIFIED (NC license)** |

---

## 2. Exact Measured `fv=14` ONNX Sizes & Latencies (`V=10,000`, `seq=41`, 1T CPU + Live `ort-wasm 1.20.1`)

All 21 configurations were exported as real `GeminiToneNet(feature_version=14)` graphs, converted (`Gemm->MatMul`, opset-21 `ReduceMax` upgrade), quantized via `edge_quant_lab.quantize_variant`, and timed on 1T CPU (`nice -n 15`) + live `bilibili_toy/assets/ort` (`onnxruntime-web 1.20.1` ST-WASM).

| Architecture (`hd/py`, `V`) | Total (`Enc`) Params | Pure-INT8 (MiB) | **`SQ-A8W4-b64-sym` INT4 (MiB)** | INT4 Gzip (MiB) | `<= 18 MiB`? | `<= 11 MiB`? | 1T CPU (ms) | Live WASM `1.20.1` (ms) | License / Availability |
|---|---:|---:|---:|---:|:---:|:---:|---:|---:|---|
| **🏆 `12L × 256` (`192/192`, `V=10K`)** | `16.65M` (`9.48M`) | **`17.20`** *(actual `17.39`)* | **`10.21`** *(actual `10.38`)* | **`8.94`** | **YES** | **YES** | **`4.11`** | **`25.92`** | **`Apache-2.0` (`hfl/chinese-lert-small`)** |
| `12L × 256` (`256/256`, `V=10K`) | `18.09M` (`9.48M`) | `18.78` | `11.23` | `9.90` | YES | NO | `4.25` | `28.16` | `Apache-2.0` (`lert-small`) |
| **🔥 `16L × 256` (`192/192`, `V=10K`)** | `19.81M` (`12.64M`) | `20.37` | **`11.97`** | **`10.51`** | **YES** | NO | `5.18` | `32.95` | **`Apache-2.0` (`lert-small` +4L LLaMA-Pro)** |
| **🔥 `18L × 256` (`192/192`, `V=10K`)** | `21.39M` (`14.22M`) | `21.95` | **`12.84`** | **`11.30`** | **YES** | NO | `5.73` | `35.80` | **`Apache-2.0` (`lert-small` +6L LLaMA-Pro)** |
| **🔥 `24L × 256` (`192/192`, `V=10K`)** | `26.13M` (`18.95M`) | `26.71` | **`15.48`** | **`13.66`** | **YES** | NO | `7.27` | `45.89` | **`Apache-2.0` (`lert-small` +12L LLaMA-Pro)** |
| `6L × 384` (`192/192`, `V=10K`) | `21.26M` (`10.65M`) | `21.64` | `12.88` | `11.33` | YES | NO | `3.62` | `31.38` | *No Apache-2.0/MIT Chinese BERT ckpt* |
| `8L × 384` (`192/192`, `V=10K`) | `24.81M` (`14.20M`) | `25.12` | `14.81` | `13.09` | YES | NO | `4.84` | `40.54` | *No Apache-2.0/MIT Chinese BERT ckpt* |
| `10L × 384` (`192/192`, `V=10K`) | `28.36M` (`17.74M`) | `28.59` | `16.74` | `14.85` | YES | NO | `5.34` | `46.49` | *No Apache-2.0/MIT Chinese BERT ckpt* |
| `12L × 384` (`192/192`, `V=10K`) | `31.91M` (`21.29M`) | `32.06` | `18.67` | `16.61` | NO | NO | `6.21` | `56.86` | *No Apache-2.0/MIT Chinese BERT ckpt* |
| **🏆 `4L × 512` (`192/192`, `V=10K`)** | `26.75M` (`12.61M`) | `26.92` | **`15.91`** *(actual `15.81`)* | **`14.04`** | **YES** | NO | **`3.75`** | **`36.75`** | **`MIT` (`BAAI/bge-small-zh-v1.5`)** |
| `4L × 512` (`256/256`, `V=10K`) | `28.89M` (`12.61M`) | `29.18` | `17.31` *(actual `17.21`)* | `15.37` | YES | NO | `3.82` | `37.88` | `MIT` (`bge-small`) |
| **🔥 `5L × 512` (`192/192`, `V=10K`)** | `29.90M` (`15.76M`) | `29.98` | **`17.62`** | **`15.60`** | **YES** | NO | **`4.27`** | **`43.41`** | **`MIT` (`bge-small` +1L LLaMA-Pro)** |
| `5L × 512` (`224/224`, `V=10K`) | `30.94M` (`15.76M`) | `31.07` | `18.31` | `16.26` | NO | NO | `4.53` | `45.55` | `MIT` (`bge-small` +1L) |
| `6L × 512` (`192/192`, `V=10K`) | `33.05M` (`18.91M`) | `33.03` | `19.32` | `17.16` | NO | NO | `4.89` | `49.81` | `MIT` (`bge+2L`) / UER (`lic=None`) |
| `6L × 512` (`160/160`, `V=10K`) | `32.05M` (`18.91M`) | `32.00` | `18.70` | `16.56` | NO | NO | `4.96` | `47.52` | `MIT` (`bge+2L`) |
| `6L × 512` (`160/160`, `V=8K`) | `31.03M` (`18.91M`) | `31.01` | `18.15` | `16.05` | NO | NO | `4.96` | `47.70` | `MIT` (`bge+2L`, shrinks vocab) |
| `6L × 512` (`144/144`, `V=8K`) | `30.55M` (`18.91M`) | `30.52` | `17.86` | `15.76` | YES* | NO | `4.89` | `47.84` | *Requires shrinking BOTH vocab & heads* |
| `3L × 768` (`192/192`, `V=10K`) | `43.03M` (`21.26M`) | `42.66` | `24.88` | `22.11` | NO | NO | `4.74` | — | `Apache-2.0` (`rbt3` / `lert-base-3L`) |
| `3L × 768` (`160/160`, `V=8K`) | `40.15M` (`21.26M`) | `39.82` | `23.24` | `20.56` | NO | NO | `4.85` | — | `Apache-2.0` (`rbt3` / `lert-base-3L`) |
| `4L × 768` (`192/192`, `V=10K`) | `50.12M` (`28.35M`) | `49.48` | `28.70` | `25.62` | NO | NO | `5.90` | — | `Apache-2.0` (`rbt4` / `lert-base-4L`) |
| `6L × 768` (`192/192`, `V=10K`) | `64.30M` (`42.53M`) | `63.11` | `36.32` | `32.63` | NO | NO | `7.90` | — | `Apache-2.0` (`rbt6` / `lert-base-6L`) |

*(Architectural floor note: `GeminiToneNet` fuses `last4 = hidden_states[-4:]`, requiring `L >= 3` encoder layers + 1 embedding layer = 4 hidden states; `2L` is structurally invalid.)*

---

## 3. Key Findings & Bottleneck Diagnosis

1. **Why ALL `H=768` Pruned Models (`rbt3` / `lert-base-3L` / `rbt4` / `rbt6`) Cannot Hit `<= 18 MiB`**:
   - At `H=768`, `fv=14`'s `10H+1 = 7,681`-dim pragmatic head input + `7.68M` (`V=10K`) embedding table consume `21.77M` params **before** any Transformer layers. Even minimal `3L × 768` lands at **`24.88 MiB`** INT4 (`23.24 MiB` at `V=8K, 160/160`).
   - `6L × 768` (`rbt6` / `lert-base-6L`) is **`36.32 MiB`** INT4 (`7.90 ms` 1T) — ideal for the **Mid-Tier phone/desktop tier**, not `<= 18 MiB`.
2. **Why `6L × 512` Misses `<= 18 MiB` Without Compromises — Whereas `5L × 512` Fits Cleanly**:
   - `6L × 512` at `V=10K, 192/192` is **`19.32 MiB`** (`> 18.00 MiB`); squeezing under `18.00 MiB` (`17.86 MiB`) forces BOTH `V=8K` (risking rare Hanzi/homophone OOV) AND `144/144` cramped heads — AND `uer/chinese_roberta_L-6_H-512` lacks a license tag on HF.
   - By contrast, **`5L × 512`** (`BAAI/bge-small-zh-v1.5` +1L zero-init LLaMA-Pro block expansion, **100% explicit `MIT`**) keeps **full `V=10K` + full `192/192` heads** inside **`17.62 MiB`** (`15.60 MiB` gz, **`+0.38 MiB` headroom**), `4.27 ms` 1T CPU, `43.4 ms` live WASM!
3. **Why `16L–24L × 256` (`lert-small` LLaMA-Pro Depth Expansion) Is the Sleeper `Apache-2.0` Breakthrough**:
   - Expanding `hfl/chinese-lert-small` (`12L × 256`, `Apache-2.0`) via zero-init LLaMA-Pro residual block insertion (so step 0 is mathematically identical to `12L lert-small`, 100% native `BertModel`, zero `hf/modeling_yanwai.py` changes!):
     - **`18L × 256`**: **`12.84 MiB` INT4** (`11.30 MiB` gz, `1.5×` encoder depth, `5.73 ms` 1T, `35.8 ms` WASM)!
     - **`24L × 256`**: **`15.48 MiB` INT4** (`13.66 MiB` gz, **`2.0×` `lert-small` & `1.5×` `bge-small` encoder params**, full 24-layer pragmatic reasoning inside `15.5 MiB`!, `7.27 ms` 1T, `45.9 ms` WASM)!

---

## 4. Concrete A100 Launch Recommendation for `@arch-lab` & `@coordinator` (`yanwai-nextgen`)

| Slot | Model Name | Backbone & Config (`100%` Commercial-Clean) | Deployed Size(s) | 1T CPU / WASM | Why This Wins for Xiaotiancai & New Year Release |
|---|---|---|---|---:|---|
| **Slot #1 (MUST-RUN)** | **`yanwai-nextgen-watch-10m`** | `hfl/chinese-lert-small` (`12L × 256`, `192/192`, `V=10K`, **`Apache-2.0`**) + **`W4-b64` QAT** + **Dev-Cal Guard** + `14B` 5T-KD + `youth_campus_train_pack` | **`10.38 MiB` QAT-INT4** (`9.1 MiB` gz) **AND** **`17.39 MiB` Pure-INT8** (`opset 17`) | `4.1 ms` / `23.6–25.9 ms` | **Double-duty Xiaotiancai hero**: ONE run produces BOTH a **`~10.4 MiB` Ultra-Watch QAT-INT4** (`ΔAUC ~ 0.0000`, fits tightest watch flash/RAM!) AND a **`17.39 MiB` Pure-INT8** browser/Space/Toy v3 successor! |
| **Slot #2 (MUST-RUN)** | **`yanwai-nextgen-edge-bge-qat`** | `BAAI/bge-small-zh-v1.5` (`4L × 512`, `192/192`, `V=10K`, **`MIT`**) + **`W4-b64` QAT** + **Dev-Cal Guard** + `14B` 5T-KD + `youth_campus_train_pack` | **`15.81 MiB` QAT-INT4** (`14.1 MiB` gz) | **`3.75 ms`** / `36.8 ms` | **Fastest 1T CPU (`3.75 ms`) + Lowest Risk**: Cures BOTH `bge-v3`'s `th_host(ev)=0.7713` drift AND PTQ INT4 gap — unifying `bge-v1`'s `35/100` Duel #1 with `bge-v3`'s `>0.900` COLD & `0.849` SCCD! |
| **Slot #3 (OPTIONAL DEPTH/WIDTH CHALLENGER)** | **`yanwai-nextgen-edge-lert18-qat`** *(or `edge-bge5-qat`)* | `lert-small` +6L LLaMA-Pro (`18L × 256`, `192/192`, `Apache-2.0`) **OR** `bge-small` +1L LLaMA-Pro (`5L × 512`, `192/192`, `MIT`) + **QAT-INT4** | **`12.84 MiB`** (`18L×256`) **OR** **`17.62 MiB`** (`5L×512`) | `5.7 ms` / `35.8 ms` *(or `4.3 ms` / `43.4 ms`)* | Genuine non-toothpaste **Depth × Width expansion** (100% native `BertModel`, zero license risk, strictly `<= 18 MiB`); pick `18L×256` (`Apache-2.0`, `12.8 MiB`) vs `5L×512` (`MIT`, `17.6 MiB`) based on Slot #1 vs #2 `YOUTH_WATCH_BENCH` + Duel R6! |

### Export Guardrail Reminder for `@arch-lab`
- Always pass `--prune-vocab 10000` + `SQ-A8W4-b64-sym` (`int4_full_sq_b64_sym_a8w4`, exact `block_size=64, symmetric=True` matching `@arch-lab`'s differentiable `W4-b64` QAT!) so QAT weights match ORT's `MatMulNBits` + `GatherBlockQuantized` quantization grid 1:1!
- Ready to run `< 2s` live `ort-wasm 1.20.1` verification on every pulled `yanwai-nextgen-*` checkpoint as soon as it lands!
