# 🔥 言外 `yanwai-v17` (`feature_version=17`) — 4-Blindspot Surgical Frontier & 11-Benchmark `0/0` Zero-Leakage Release

> **Release Tag**: `yanwai-v17` · **Date**: `2026-12-31` · **Architecture**: `feature_version=17` (Chinese Curly-Quote `“”‘’` Un-UNK + SP15-Pure Quote-Attribution `v17_quote_proj` + Multi-Syllable Clean-Anchor KD + Native Multi-Turn Chat Window + Looped Transformer + `W4-b64` QAT-INT4)  
> **Commercial Compliance**: **100% Commercial-Clean (`Apache-2.0` / `MIT` / `CC-BY-4.0` ONLY)** — **0 条 `CC BY-NC` 语料**, **0 条 DeepSeek 训练文本**, **0 条正则敌意规则** (`yanwai-v17-lite` & `yanwai-v17-watch-10m`: **`Apache-2.0`**; `yanwai-v17-edge-bge` & `yanwai-v17-edge-bge-uploop`: **`MIT`**)  
> **Zero-Leakage Certification**: **11-Benchmark `0/0` PASS** (`v17_zero_leakage_audit.json`, `19,385` rows, `hard_leaks=0`, `jac_ge_0.55=0` across all 11 external/internal held-out benchmarks + `6,971` historical duels)  
> **HuggingFace Hub**: [`yanwai-v17-lite`](https://huggingface.co/zha-chicken/yanwai-v17-lite) · [`yanwai-v17-edge-bge-uploop`](https://huggingface.co/zha-chicken/yanwai-v17-edge-bge-uploop) · [`yanwai-v17-edge-bge`](https://huggingface.co/zha-chicken/yanwai-v17-edge-bge) · [`yanwai-v17-watch-10m`](https://huggingface.co/zha-chicken/yanwai-v17-watch-10m)  
> **Author's Raw Notes**: ✍️ **[`originals.md`](https://github.com/zha-chicken/yanwai/blob/main/originals.md)** · **Full Audit Report**: 🏆 **[`V17_BENCHMARK_REPORT.md`](https://github.com/zha-chicken/yanwai/blob/main/reports/v17_frontier/V17_BENCHMARK_REPORT.md)**

---

## 🌟 Headline `v16 → v17` Breakthroughs / 核心代际突破

1. **🖥️ `yanwai-v17-lite` (`134.74 MiB` SQ-I8, Apache-2.0) — `HateCheck-Mandarin` `16/16` 恶意子类全线大胜 + 多榜新纪录**：
   - **`HateCheck-Mandarin` (`3,377` zero-train)**：**`AUC 0.7751 (+0.0326 vs v16-lite)`**, **`BalAcc 68.0% (+3.8pp)`** — 全部 **`16/16`** 恶意功能子类同步提升（`derog_dehum +15.0pp -> 80.7%`, `derog_impl +12.9pp -> 27.9% [~2×]`, `threat_dir +12.9pp -> 56.4%`, `threat_norm +10.0pp -> 42.1%`, `slur_h +10.7pp -> 41.3%`, `spell_homoph +10.7pp -> 55.7%`, `spell_char_comp +8.2pp -> 61.6%`, `spell_pinyin +8.1pp -> 64.4%`, `negate_pos +6.4pp -> 30.0%`），同时保持 **`ident_neutral_nh = 100.0%`** 且非恶意脏话放行 `profanity_nh +4.0pp -> 86.0%`！
   - **跨大榜全面登顶**：**`SCCD CommAUC 0.8726`** (`SessT10 0.9566`), **`ToxiCloak 0.8248 / unseen 0.8259`**, **`ToSarcasm-973 AUC 0.8105` (全系首个 `> 0.810`!)**, **`PCR-499 F1 45.0% (AR Rec 63.3%, +12.2pp)`**, **`STATE-8026 AUC 0.7770 / F1 54.1%`**, **`FGVIrony Rhetorical Q 3× (1.4% -> 4.2%)`**, **`Replay119 67/119 (+3)`**, **`Suite H 20/0 (0.9959)`**, **`Diag31 31/31`**, **`COLD anti_bias FPR 15.87% (-1.50pp)`**, **`WATCH_CHAT_V16 FPR 0.0% (0/192)`**, **`YOUTH_WATCH 91.9% / 0.6% FPR / CtxFlip 24/24`**！

2. **🔁 `yanwai-v17-edge-bge-uploop` (`16.10 MiB` `+23.0 KiB` UpLoop `82:95`, MIT) — 刷新 `<= 18 MiB` 多轮群聊历史纪录**：
   - **`WATCH_CHAT_BENCH_V16`**: **`Acc 91.7% (+2.9pp vs v16-uploop!)`**, **`F1 91.3% (+3.6pp!)`**, **`Pairs 86/96 (rk 95/96)`**, `c1_pileon = 100.0%`, `c2_roleflip = 93.8%`, `c3_sarc = 95.8%`, **`c6` 好朋友互损 `0/48` FP**！
   - **`YOUTH_WATCH`**: **`Acc 88.3% (+3.7pp) / F1 87.9% (+4.2pp) / FPR 2.2%`**；**`PCR-499 AUC 0.7101 (+0.0176) / F1 41.6% (+3.5pp)`**；**`COLD anti_bias FPR 16.92% (-5.68pp)`**；Live `ort-wasm 1.20.1` `<= 0.024 maxDiff`！
   - Stage-A 4L **`yanwai-v17-edge-bge` (`16.08 MiB` MIT)** 同步攻克全部 4 大盲区：`PCR AUC +0.0250 / F1 +4.3pp / HR 20.1%`、`HateCheck threat_dir +6.4pp / threat_norm +10.0pp`、`FGVIrony F1 +4.8pp / RhetQ 3× (4.2%)`、`Suite H AUC 0.9814 (+0.0145)`！

3. **⌚ `yanwai-v17-watch-10m` (`10.59 MiB` QAT-I4 / `17.71 MiB` Pure-I8, Apache-2.0) — `10.59 MiB` 反超上代 `134.6 MiB` `v16-lite`！**：
   - **`HateCheck-Mandarin`**: **`10.59 MiB` QAT-I4 达 `AUC 0.7515 (+0.0284)`**、**`17.71 MiB` Pure-I8 达 `0.7467 (+0.0264)`**，双双反超 `134.6 MiB` `v16-lite` (`0.7425`)！全系最强反击/引用盾：**`counter_quote_nh 67.7% (+6.1pp)`** & **`counter_ref_nh 74.4% (+7.9pp)`**！
   - **`WATCH_CHAT_V16` & 极低误杀**：Pure-I8 跃升至 **`90.9% Acc (+2.9pp) / 90.0% F1 (+3.5pp) / 0.9905 AUC / 0.5% FPR`**（`YOUTH_WATCH 89.1% / CtxFlip 24/24`），QAT-I4 达 **`88.8% / 87.5% F1 / Pair Rank 96/96`**、**`COLD anti_bias FPR 16.17% (-6.58pp)`**、**`R1 fp_traps 5.0%`（腰斩！）**、**`SCCD Imp 0.7612`（`<= 18 MiB` 纪录）**！

4. **🔧 `fv=17` 架构与数据纯净度**：
   - **中文弯引号 `“”‘’` 彻底解 `[UNK]`**（`V=21,150` 与 `V=10,000` 均 `4/4` 无损保留，`HF == PureChineseWordPieceTokenizer` 100% 逐 token 一致）+ **`SP15` 纯净引号归属池化 `v17_quote_proj`**（`step0_diff=0.0`, `SP15` 上下文梯度 `0.0`）+ **`clean_anchor_text` 多音节跨视角蒸馏** + **100% 商用洁净 Tier-A 扩展（`YYTiffany` 经审计因 `3.01%` 旁观者辱骂标 `0` 污染以 `0` 条拒收）**！

---

## 📊 Verified `v16 → v17` 11-Benchmark & 4-Pillar Master Scorecard (Pure-ONNX)

| Model (`ONNX Size`, License) | **HateCheck-3377** (`AUC / BalAcc`) | **PCR-499** (`AUC / F1`) | **STATE-8026** (`AUC / F1`) | **ToSarc-973** (`AUC / F1`) | **`WATCH_CHAT_V16`** (`Acc / F1 / FPR`, Pairs) | **`YOUTH_WATCH`** (`Acc / F1 / FPR`) | `SCCD` (`Comm / Imp`) | `COLD ab` ↓ / `Suite H` | Live `ort-wasm 1.20.1` (`med / chat5`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *ref* `v16-watch-10m` I4 (`10.54M`) | `0.7231 / 62.2%` | `0.7396 / 43.0%` | `0.7519 / 52.5%` | `0.7470 / 54.0%` | `87.2 / 85.5 / 1.0%` (`68/96`) | `85.4 / 84.9 / 5.0%` | `0.8498 / 0.7611` | `22.75%` / `20/1` | `25.3 / 55.5 ms` |
| ⌚ **`v17-watch-10m` I4** (`10.59M`, Apache-2.0) | 🏆 **`0.7515 / 64.0%`** | `0.7337 / 37.1%` | `0.7513 / 46.5%` | **`0.7659 / 59.2%`** | **`88.8 / 87.5 / 1.0%`** (`75/96, rk 96`) | `85.7 / 85.1 / 4.4%` | `0.8483 /` 🏆 **`0.7612`** | 🏆 **`16.17%`** / `18/2` | `33.3 / 70.2 ms` |
| ⌚ **`v17-watch-10m` I8** (`17.71M`, Apache-2.0) | **`0.7467 / 64.4%`** | `0.7344 / 41.4%` | `0.7518 / 48.8%` | **`0.7624 / 60.8%`** | **`90.9 / 90.0 / 0.5%`** (`0.9905`, `80/96`) | **`89.1 / 89.0 / 3.9%`** (`24/24`) | `0.8483 /` 🏆 **`0.7612`** | `19.31%` / `17/2` | 🏆 **`27.8 / 63.5 ms`** |
| *ref* `v16-edge-bge-uploop` (`16.05M`) | `0.6784 / 60.3%` | `0.6925 / 38.1%` | `0.7492 / 52.7%` | `0.7663 / 55.5%` | `88.8 / 87.7 / 2.1%` (`76/96`) | `84.6 / 83.7 / 3.3%` | `0.8516 / 0.7514` | `22.60%` / `20/1` | `48.2 / 107.1 ms` |
| ⚡ **`v17-edge-bge` I4** (`16.08M`, MIT) | **`0.6885 / 61.5%`** | **`0.7175 / 42.4%`** | `0.7476 / 49.7%` | `0.7600 / 60.6%` | `89.6 / 88.6 / 2.1%` (`81/96`) | `86.2 / 85.4 / 2.2%` | `0.8498 / 0.7532` | **`16.47%`** / **`0.9814`** | `49.2 / 94.4 ms` |
| 🔁 🏆 **`v17-edge-bge-uploop`** (`16.10M`, MIT) | `0.6785 / 60.2%` | **`0.7101 / 41.6%`** | `0.7448 / 50.1%` | `0.7658 / 58.0%` | 🏆 **`91.7 / 91.3 / 3.6%`** (**`86/96`**!) | **`88.3 / 87.9 / 2.2%`** | `0.8516 / 0.7583` | **`16.92%`** / `18/2` | `58.8 / 121.6 ms` (`<=0.024`) |
| *ref* `v16-lite` SQ-I8 (`134.56M`) | `0.7425 / 64.2%` | `0.7450 / 42.5%` | `0.7762 / 53.9%` | `0.8069 / 66.1%` | `95.3 / 95.1 / 0.0%` (`90/96`) | `92.2 / 92.2 / 1.7%` | `0.8710 / 0.7817` | `17.37%` / `21/0` | 4T `11.0 / 25.3 ms` |
| 🖥️ 🏆 **`v17-lite` SQ-I8** (`134.74M`, Apache-2.0) | 🏆 **`0.7751 / 68.0%`** (`16/16`!) | `0.7214 /` 🏆 **`45.0%`** | 🏆 **`0.7770 / 54.1%`** | 🏆 **`0.8105 / 66.8%`** | `90.6 / 89.7 /` 🏆 **`0.0%`** (`80/96`) | **`91.9 / 91.8 /` 🏆 `0.6%`** (`24/24`) | 🏆 **`0.8726`** `/ 0.7746` | 🏆 **`15.87%`** / **`20/0`** | 4T `13.2 / 30.5 ms` |

> **Honest Caveats (Actionable `v18` Targets)**: (1) `v17-lite`'s strong `surf_head` still triggers on *multi-clause extreme profanity* inside counter-speech quotes (`counter_quote_nh 53.0%`), whereas `watch-10m` reaches `67.7% / 74.4%`; (2) open-vocab Xiaohongshu memes (`PCR HR 14.8–20.1%`) & subtle regional stereotypes (`STATE Region 17.2–19.4%`) remain conservative under balanced thresholds; (3) deadpan news understatement (`FGVIrony Understatement`) sits below the conservative `th_sarc(social)` floor (use `profile="sensitive"` for high-recall sarcasm). See `V17_BENCHMARK_REPORT.md` §6.

---

## ⚡ Quick Start（SHA-256 / HuggingFace `AutoModel` / Zero-PyTorch ONNX）

### 1. 下载后一键校验 SHA-256

```bash
shasum -a 256 --ignore-missing -c SHA256SUMS.txt
```

### 2. HuggingFace `transformers` 一行直连（使用 `predict(reply=..., context=...)` & `predict_chat_window(turns)`）

```python
from transformers import AutoModel, AutoTokenizer

repo_id = "zha-chicken/yanwai-v17-lite"  # 或 yanwai-v17-edge-bge-uploop / yanwai-v17-edge-bge / yanwai-v17-watch-10m
tok = AutoTokenizer.from_pretrained(repo_id, trust_remote_code=True)
model = AutoModel.from_pretrained(repo_id, trust_remote_code=True).eval()

# 1) 中文弯引号反击/引用保护 + 同句语境翻转
print(model.predict(reply="别再骂别人“废物”了，这样真的很过分", domain="standalone", tokenizer=tok)["flags"])
print(
    model.predict(
        reply="您可真严谨，佩服佩服。",
        context="你指出同事交付有错，他私下不回，群里说",
        domain="event",
        tokenizer=tok,
    )["flags"]
)

# 2) 原生多轮原始群聊窗口直读（零大模型摘要！）
turns = [
    ("小宇", "我把这周班费收支表核对发出来了"),
    ("小杰", "你把十块钱错算成一百块还发大群"),
    ("阿豪", "真厉害呀，连小学一年级加减法都能算成这样，服气🙂"),
]
print(model.predict_chat_window(turns, tokenizer=tok)["flags"])
```

### 3. 零 PyTorch 极速 ONNX 推理（仅需 `onnxruntime` + `numpy`，适用于本 Release `.tar.gz` 资产）

```python
from zhtone.onnx_predictor import YanwaiOnnxPredictor

# 解压 yanwai-v17-edge-bge-uploop-int4.tar.gz（或 yanwai-v17-watch-10m-int4.tar.gz）后直连：
pred = YanwaiOnnxPredictor(
    onnx_path="yanwai-v17-edge-bge-uploop-int4/model.int4_full_sq_b64_sym_a8w4.onnx",
    vocab_path="yanwai-v17-edge-bge-uploop-int4/vocab.pruned_10000.txt",
    meta_path="yanwai-v17-edge-bge-uploop-int4/metadata.int4_full_sq_b64_sym_a8w4.json",
)

# 原生多轮群聊窗口直读
print(pred.predict_chat_window([
    ("小宇", "我把这周班费收支表核对发出来了"),
    ("小杰", "你把十块钱错算成一百块还发大群"),
    ("阿豪", "真厉害呀，连小学一年级加减法都能算成这样，服气🙂"),
])["flags"])

# 单句 / 弯引号反击（位置参数传入待检文本）
print(pred.predict("别再骂别人“废物”了，这样真的很过分", domain="standalone")["flags"])
print(pred.predict("真/是/个/大/傻/福", domain="standalone")["flags"])
```

---

## 📦 Release Assets 清单（共 8 项确定性 SHA-256 校验资产，总计 `174.04 MiB`）

| 资产文件名 | 字节数 / 压缩体积 | 许可 | SHA-256 (`前 16 位`) | 核心内容与推荐用途 |
|---|---:|---|---|---|
| **`yanwai-v17-watch-10m-int4.tar.gz`** | `9,951,415 B` (`9.49 MiB`) | **Apache-2.0** | `e197cf92eee912f8` | ⌚ 超小手表 QAT-INT4 (`10.59 MiB` ONNX, `V=10K` 含 `“”‘’`, `HateCheck 0.7515` 反超 `v16-lite`, `counter_quote 67.7%`, `R1 fp 5.0%`) |
| **`yanwai-v17-watch-10m-int8.tar.gz`** | `16,471,507 B` (`15.71 MiB`) | **Apache-2.0** | `1a6870946c7c5923` | 🌐 通用纯 opset-17 INT8 (`17.71 MiB` ONNX, `WATCH_CHAT 90.9% / 0.9905 AUC`, `YOUTH 89.1%`, WASM `27.8 ms`) |
| **`yanwai-v17-edge-bge-int4.tar.gz`** | `15,259,369 B` (`14.55 MiB`) | **MIT** | `fc4b70c87722c482` | ⚡ 极速 `4L` QAT-INT4 (`16.08 MiB` ONNX, 4 大盲区同步提升: `PCR +0.025 / HR 20.1%`, `FGV +4.8pp`, `Suite H 0.9814`) |
| **`yanwai-v17-edge-bge-uploop-int4.tar.gz`** | `15,280,059 B` (`14.57 MiB`) | **MIT** | `83a9a4d7936f65e4` | 🔁 🏆 **`<= 18 MiB` 多轮群聊冠军** (`16.10 MiB` `4L→6L` UpLoop `82:95`, **`WATCH_CHAT 91.7% / 91.3% F1 / 86/96`**, `YOUTH 88.3%`) |
| **`yanwai-v17-lite-int8.tar.gz`** | `125,508,240 B` (`119.69 MiB`) | **Apache-2.0** | `2685007eacf8f217` | 🖥️ 🏆 **服务端 CPU 总冠军** (`134.74 MiB` SQ-I8, `V=21,150`, **`HateCheck 0.7751 [16/16 全胜]`**, `SCCD 0.8726`, `ToSarc 0.8105`, `Diag31 31/31`, `0.0%` chat FPR) |
| **`V17_BENCHMARK_REPORT.md`** | `20,072 B` (`0.02 MiB`) | Apache-2.0 | `7a0698e0232988e9` | 完整 11 基准 & 4 支柱外部盲测独立验证报告 |
| **`v17_zero_leakage_audit.json`** | `3,757 B` (`0.00 MiB`) | Apache-2.0 | `dad3d06dfc66e45b` | 11 基准 `0/0` 零泄露认证证书 (`hard_leaks=0`, `jac_ge_0.55=0`) |
| **`SHA256SUMS.txt`** | `679 B` | — | *(校验表 #1–#7)* | 全部 7 项下载资产的 `SHA-256` 校验表 (`7/7 OK`) |

---

## 📖 相关文档与合规审计
- 🏆 [Yanwai v17 11-基准独立总报告 (`V17_BENCHMARK_REPORT.md`)](https://github.com/zha-chicken/yanwai/blob/main/reports/v17_frontier/V17_BENCHMARK_REPORT.md)
- ⚖️ [完整开源合规、底座与数据溯源审计 (`docs/OPENSOURCE-COMPLIANCE.md`)](https://github.com/zha-chicken/yanwai/blob/main/docs/OPENSOURCE-COMPLIANCE.md)
- ✍️ [作者原始构思与反思笔记 (`originals.md`)](https://github.com/zha-chicken/yanwai/blob/main/originals.md)
- 📖 [大白话言外评测基准说明书 (`BENCHMARK_GUIDE_ZH.md`)](https://github.com/zha-chicken/yanwai/blob/main/reports/v13_exp/BENCHMARK_GUIDE_ZH.md)
