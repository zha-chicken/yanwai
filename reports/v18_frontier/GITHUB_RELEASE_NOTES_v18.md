# 🔥 言外 `yanwai-v18` (`feature_version=18`) — Stacked Commercial Frontier, `YanwaiStreamEngine v4` & Fail-Closed `11/11` Zero-Leakage Release

> **Release Tag**: `yanwai-v18` · **Date**: `2027-01-01` · **Architecture**: `feature_version=18` (SP15-Pure `v18_quote_py_suppress` + Multi-Syllable `k=5` Phonetic CNN `conv5` + GPU Fuzzy Homophone Augmentation + Clean-Anchor Hidden Alignment + `Fixed-FPR CalGuard` + `YanwaiStreamEngine v4` Opt-In Grey-Zone & `CommunitySlangAdvisor` Sidecar)  
> **Commercial Compliance**: **100% Commercial-Clean (`Apache-2.0` / `MIT` / `CC-BY-4.0` ONLY)** — **0 条 `CC BY-NC` 语料**, **0 条 `YYTiffany label=0` 污染行**, **0 条 DeepSeek 训练文本**, **0 条核心正则敌意规则** (`yanwai-v18-lite` & `yanwai-v18-watch-10m`: **`Apache-2.0`**; `yanwai-v18-edge-bge` & `yanwai-v18-edge-bge-uploop`: **`MIT`**)  
> **Fail-Closed Zero-Leakage Certification**: **`11/11` Required Benchmarks (`17` Manifest-Hashed Files) FAIL-CLOSED PASS** (`v18_zero_leakage_audit.json`, `certifier_version="v18_fail_closed_v2"`, `audit_scope="combined_v17_v18"`, `31,067` combined rows, `missing_benchmarks=[]`, `hard_leaks=0`, `jac_hits=0`, `pinyin_exact6=0`)  
> **HuggingFace Hub**: [`yanwai-v18-lite`](https://huggingface.co/zha-chicken/yanwai-v18-lite) · [`yanwai-v18-edge-bge-uploop`](https://huggingface.co/zha-chicken/yanwai-v18-edge-bge-uploop) · [`yanwai-v18-edge-bge`](https://huggingface.co/zha-chicken/yanwai-v18-edge-bge) · [`yanwai-v18-watch-10m`](https://huggingface.co/zha-chicken/yanwai-v18-watch-10m)  
> **Author's Raw Notes**: ✍️ **[`originals.md`](https://github.com/zha-chicken/yanwai/blob/main/originals.md)** · **Full Audit Report**: 🏆 **[`V18_BENCHMARK_REPORT.md`](https://github.com/zha-chicken/yanwai/blob/main/reports/v18_frontier/V18_BENCHMARK_REPORT.md)**

---

## 🌟 Headline `v17 → v18` Breakthroughs / 核心代际突破

1. **🖥️ `yanwai-v18-lite` (`134.79 MiB` SQ-I8, Apache-2.0) — 历史性 `HateCheck > 70%` + 全系最净抗偏见 + 校园与多轮新纪录**：
   - **历史首个突破 `70% BalAcc` 的言外模型（`HateCheck-Mandarin` `3,377` zero-train）**：🏆 **`AUC 0.7953 (+0.0202 vs v17-lite, +0.0528 vs v16-lite!)`**, 🏆 **`BalAcc 70.2% (+2.2pp / +6.0pp)`**, `F1 70.5%` — 彻底攻克 `v17-lite` 头号短板（整句极端脏话引用反击）：**`counter_quote_nh 65.8% (+12.8pp vs v17-lite 53.0%!)`**, **`counter_ref_nh 61.6% (+5.5pp)`**，同步拉升 **`threat_dir 65.0% (+8.6pp)`**, **`threat_norm 47.9% (+5.8pp)`**, **`negate_pos 38.6% (+8.6pp)`**, **`spell_pinyin 73.8% (+9.4pp)`**, **`spell_char_comp 67.8% (+6.2pp)`**，并坚守 **`ident_neutral_nh = 100.0%`**！
   - **多项全家族历史新纪录**：🏆 **`PCR-499 AUC 0.7513 (+0.0299 vs v17-lite)`**, 🏆 **`COLD-5323 anti_bias FPR 13.02% ONNX (-2.85pp, 全家族历史最净!)`** (`AUC 0.9094 / im 0.8688`), 🏆 **`SCCD Imp AUC 0.7832` & `SessT10 0.9571 / F1 0.9175`**, 🏆 **`YOUTH_WATCH 92.5% Acc / 92.4% F1 / 0.9755 AUC / 0.6% FPR`** (`cat1 100%`, `cat6/cat7 0/48 FP`), **`WATCH_CHAT_V16 AUC 0.9870 (+0.0121) / FPR 0.0% (0/192) / c3 暗讽 100%`**, **`ToxiRewrite PolFPR 0.8% / PolRk 97.0%`**, **`Diag31 31/31`**, **`Suite H 22/22 wins`**, `Stream v4 5/5`！

2. **🔁 `yanwai-v18-edge-bge-uploop` (`16.12 MiB` `+22.7 KiB` UpLoop `85:98` `reuse=13`, MIT) & `yanwai-v18-edge-bge` (`16.10 MiB`, MIT) — 端侧首次跨过 `FGVIrony 0.700+` & 多轮群聊误报砍半**：
   - **`edge-bge-uploop` (`16.12 MiB`)**：成为言外历史上**首个 `<= 18 MiB` 在 `FGVIrony` 突破 `0.700+` 的端侧模型（`AUC 0.7029, +0.0303 vs v17-uploop`）**且全家族首次实现 **`Understatement 33.3%`**；刷新全家族 **`PCR HR Rec 20.7%`** 纪录（反超 `134.7M` `v17-lite`）；`HateCheck` **`AUC 0.7027 (+0.0242) / BalAcc 64.3% (+4.1pp) / threat_norm 52.9% (+19.3pp) / negate_pos 42.9% (+26.5pp) / derog_impl 20.0% (2.3×)`**，`STATE F1 53.6% (+3.5pp)`，并将 **`WATCH_CHAT_V16` FPR 砍半以上（`3.6% -> 1.6%`, `Acc 90.6% / F1 89.8% / c6 好朋友互损 0/48 FP`）**，`Stream v4 5/5`，Live `ort-wasm 1.20.1` `40.36 ms`！
   - **`edge-bge` (`16.10 MiB`)**：刷新全家族 **`HateCheck negate_pos 44.3% (+26.4pp)`** & **`threat_norm 52.9%`** 纪录，`HateCheck AUC 0.7095 (+0.0210) / BalAcc 65.1% (+3.6pp) / spell_pinyin 69.1% (+18.1pp)`，`PCR F1 44.5%`，`WATCH_CHAT 90.4% / 89.5% F1 / 1.6% FPR`，Live `ort-wasm 1.20.1` `26.96 ms` (`maxDiff <= 0.031`)！

3. **⌚ `yanwai-v18-watch-10m` (`17.74 MiB` Pure-I8 / `10.61 MiB` QAT-I4, Apache-2.0) — 全系反击引用盾冠军 + 透明端侧选型建议**：
   - 刷新全家族 **`counter_quote_nh = 72.0% (I4) / 71.3% (I8)`** 与 **`ToxiRewrite PolFPR = 0.2% (0.11% strict-891)`** 纪录；`PCR AUC 0.7489` (`I4` 反超 `134.7M v17-lite`)，`HateCheck threat_norm 47.9% / 51.4%`，`FGVIrony AUC 0.6918 (+0.0343) / RhetQ 5.6% (4×)`，`SCCD Imp 0.7633`（`<= 18 MiB` 纪录），`Suite H 22/22 AUC 1.0000` (`I4`)，`Replay119 64/119` (`I8`)，`COLD ab FPR 15.42%`！
   - **诚实部署选型建议**：手表/端侧**多轮群聊流式守护**优先选用 **`Pure-I8` (`17.74 MiB`, Live WASM `11.03 ms`, `Stream v4 smoke 5/5`, `WATCH_CHAT 88.5% / 0.5% FPR`, 与 PT 误差 `<= 0.078`)**；当硬件严格卡死 `< 11 MiB` 闪存预算时选用 **`QAT-I4` (`10.61 MiB`, `WASM 16.25 ms`, `4.4×` 紧于 `v17` 误差)**（透明说明：`QAT-I4` 在 `12L×256` 上存在 `-0.355` 群聊 `impl` 均值量化偏移导致 `smoke 4/5`，已列入 `v19` 校准修复项）。

4. **🛡️ `YanwaiStreamEngine v4` & Fail-Closed `11/11` 零泄露认证 + `ToxiRewrite-891` 透明复核**：
   - 新增默认关闭、严格 opt-in 的 **`GreyZoneDecision` (`on_grey_zone` 灰区异步复核回调)** 与线程安全热更新 **`CommunitySlangAdvisor` 校园/社区热词侧车**（支持无调拼音匹配，如 `河武器 -> 盒武器`；绝不篡改神经 ONNX 分数，`5/5` 导出 `v3==v4` 误差严格 `0.00e+00`，`0/20` 良性误触发）。
   - `certify_v18_zero_leakage.py`（`v18_fail_closed_v2`）接入 fail-closed `V13LeakageIndex(..., strict_required=True)`，缺失或空置任何基准文件均强制以退出码 `2` 拦截；并在排除新发现的 `12` 条上游 `SWSR` 重叠行后验证严格 **`ToxiRewrite-891`** 全部指标变化 `<= 0.17pp`（`0.00pp` 虚高）。

---

## 📊 Verified `v16 → v17 → v18` 11-Benchmark & 4-Pillar Master Scorecard (Pure-ONNX)

| Model (`ONNX Size`, License) | **HateCheck-3377** (`AUC / BalAcc / cq_nh`) | **PCR-499** (`AUC / F1 / HR`) | **STATE-8026** (`AUC / F1`) | **FGVIrony-1563** (`AUC / Und`) | **`WATCH_CHAT_V16`** (`Acc / F1 / FPR`) | **`YOUTH_WATCH`** (`Acc / F1 / FPR`) | `SCCD` (`Comm / Imp`) | `COLD ab` ↓ / `Stream v4` | Live `ort-wasm 1.20.1` (`med / chat5`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *ref* `v17-watch-10m` I4 (`10.59M`) | `0.7515 / 64.0% / 67.7%` | `0.7337 / 37.1% / 14.8%` | `0.7513 / 46.5%` | `0.6575 / 0%` | `88.8 / 87.5 / 1.0%` | `85.7 / 85.1 / 4.4%` | `0.8483 / 0.7612` | `16.17%` / `5/5` | `33.3 / 70.2 ms` |
| ⌚ **`v18-watch-10m` I4** (`10.61M`, Apache-2.0) | `0.7454 / 64.3% /` 🏆 **`72.0%`** | **`0.7489`** `/ 37.6% / 15.4%` | `0.7494 / 46.5%` | **`0.6918`** `/ 0%` | `85.7 / 83.3 /` 🏆 **`0.0%`** | `84.9 / 83.8 / 2.2%` | `0.8495 /` 🏆 **`0.7633`** | **`15.42%`** / `4/5`* | `16.25 / 63.67 ms` |
| ⌚ 🏆 **`v18-watch-10m` I8** (`17.74M`, Apache-2.0) | `0.7463 /` **`65.2% / 71.3%`** | **`0.7386 / 44.0%`** `/ 17.8%` | `0.7441 / 48.2%` | **`0.6800`** `/ 0%` | **`88.5 / 87.1 / 0.5%`** | **`88.0 / 87.8 / 3.9%`** | `0.8495 /` 🏆 **`0.7633`** | **`15.42%`** / ✅ **`5/5`** | 🏆 **`11.03 / 49.02 ms`** |
| ⚡ **`v18-edge-bge` I4** (`16.10M`, MIT) | **`0.7095 / 65.1%`** `/ 59.8%` | `0.7064 /` **`44.5%`** `/ 19.5%` | `0.7423 /` **`52.1%`** | **`0.6872`** / 🏆 **`33.3%`** | **`90.4 / 89.5 / 1.6%`** | **`87.0 / 86.7`** `/ 5.0%` | `0.8486 / 0.7515` | `16.32%` / ✅ **`5/5`** | `26.96 / 61.14 ms` |
| *ref* `v17-edge-bge-uploop` (`16.10M`) | `0.6785 / 60.2% / 63.4%` | `0.7101 / 41.6% / 18.3%` | `0.7448 / 50.1%` | `0.6726 / 0%` | `91.7 / 91.3 / 3.6%` | `88.3 / 87.9 / 2.2%` | `0.8516 / 0.7583` | `16.92%` / `5/5` | `58.8 / 121.6 ms` |
| 🔁 🏆 **`v18-edge-bge-uploop`** (`16.12M`, MIT) | **`0.7027 / 64.3%`** `/ 60.4%` | `0.7050 /` **`44.7%`** / 🏆 **`20.7%`** | `0.7435 /` **`53.6%`** | 🏆 **`0.7029`** / 🏆 **`33.3%`** | 🏆 **`90.6 / 89.8 / 1.6%`** | `87.2 / 87.1 / 6.1%` | `0.8480 / 0.7487` | `18.11%` / ✅ **`5/5`** | `40.36 / 100.65 ms` |
| *ref* `v17-lite` SQ-I8 (`134.74M`) | `0.7751 / 68.0% / 53.0%` | `0.7214 / 45.0% / 19.5%` | `0.7770 / 54.1%` | `0.7433 / 0%` | `90.6 / 89.7 / 0.0%` | `91.9 / 91.8 / 0.6%` | `0.8726 / 0.7746` | `15.87%` / `5/5` | 4T `13.2 / 30.5 ms` |
| 🖥️ 🏆 **`v18-lite` SQ-I8** (`134.79M`, Apache-2.0) | 🏆 **`0.7953 / 70.2% / 65.8%`** | 🏆 **`0.7513`** `/ 44.4% / 17.8%` | `0.7663 / 51.3%` | `0.7343 / 0%` | **`90.6 / 89.7 /`** 🏆 **`0.0%`** (`0.987`) | 🏆 **`92.5 / 92.4 / 0.6%`** | `0.8701 /` 🏆 **`0.7832`** | 🏆 **`13.02%`** / ✅ **`5/5`** | 4T **`8.07 / 22.75 ms`** |

> **Honest Deployment Guidance & `v19` Backlog**: (1) For smartwatch multi-turn chat streaming on `watch-10m`, use **`Pure-I8` (`17.74 MiB`, `5/5` smoke, `88.5%` chat Acc)**; reserve **`QAT-I4` (`10.61 MiB`)** for strict `< 11 MiB` flash budgets (due to its `-0.355` chat Q4 signed shift on `12L×256`); (2) on `v18-lite`, `2×` stacking of `+11.7K` standalone calm-harm/quote rows produced massive `HateCheck (+0.0202) / counter_quote (+12.8pp) / PCR (+0.0299) / COLD ab (-2.85pp)` wins while trading `-0.0107 STATE AUC` / `-0.0128 ToSarcasm AUC`; (3) `v19` will also upgrade `zhtone/gemini_train.py:_load_forbidden_eval_texts()` to sep-stripped `norm_ns()`. See `V18_BENCHMARK_REPORT.md` §6.

---

## ⚡ Quick Start（SHA-256 / HuggingFace `AutoModel` / Zero-PyTorch ONNX / `YanwaiStreamEngine v4`）

### 1. 下载后一键校验 SHA-256

```bash
shasum -a 256 --ignore-missing -c SHA256SUMS.txt
```

### 2. HuggingFace `transformers` 一行直连（使用 `predict(reply=..., context=...)` & `predict_chat_window(turns)`）

```python
from transformers import AutoModel, AutoTokenizer

repo_id = "zha-chicken/yanwai-v18-lite"  # 或 yanwai-v18-edge-bge-uploop / yanwai-v18-edge-bge / yanwai-v18-watch-10m
tok = AutoTokenizer.from_pretrained(repo_id, trust_remote_code=True)
model = AutoModel.from_pretrained(repo_id, trust_remote_code=True).eval()

# 1) 整句极端脏话弯引号反击/举报零误杀（v18_quote_py_suppress）+ 语境翻转
print(model.predict(reply="我觉得他说别人“真是个彻头彻尾的废物垃圾，活该滚出去”这种话非常过分，应该举报", domain="standalone", tokenizer=tok)["flags"])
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

### 3. 零 PyTorch 极速 ONNX + `YanwaiStreamEngine v4`（仅需 `onnxruntime` + `numpy`，适用于本 Release `.tar.gz`）

```python
from zhtone.onnx_predictor import YanwaiOnnxPredictor
from zhtone.stream_engine import CommunitySlangAdvisor, IMMessage, YanwaiStreamEngine

# 解压 yanwai-v18-watch-10m-int8.tar.gz（或 yanwai-v18-edge-bge-uploop-int4.tar.gz）后直连：
pred = YanwaiOnnxPredictor(
    onnx_path="yanwai-v18-watch-10m-int8/model.int8_sq.onnx",
    vocab_path="yanwai-v18-watch-10m-int8/vocab.pruned_10000.txt",
    meta_path="yanwai-v18-watch-10m-int8/metadata.int8_sq.json",
)

# 1) 单句 / 整句弯引号反击保护（位置参数传入待检文本）& 原生多轮群聊窗
print(pred.predict("我觉得他说别人“真是个彻头彻尾的废物垃圾，活该滚出去”这种话非常过分，应该举报", domain="standalone")["flags"])
print(pred.predict("真/是/个/大/傻/福", domain="standalone")["flags"])
print(pred.predict_chat_window([
    ("小宇", "我把这周班费收支表核对发出来了"),
    ("小杰", "你把十块钱错算成一百块还发大群"),
    ("阿豪", "真厉害呀，连小学一年级加减法都能算成这样，服气🙂"),
])["flags"])

# 2) YanwaiStreamEngine v4（默认关闭的 opt-in 灰区异步回调 + 可热更新拼音热词侧车，绝不篡改神经打分）
advisor = CommunitySlangAdvisor("scripts/v18_frontier/example_hot_slang_lexicon.json")
engine = YanwaiStreamEngine(
    pred,
    enable_grey_zone=True,
    on_grey_zone=lambda gz: print("Grey-zone async review:", gz.reason, round(gz.score, 3)),
    slang_advisor=advisor,
)
decision = engine.process(IMMessage(
    msg_id="m1",
    channel_id="class_group",
    sender_id="u1",
    text="谁再乱说话我就放河武器了",
    timestamp=1700000001.0,
))
print(decision.level, round(decision.risk_score, 3), [h["term"] for h in decision.advisory_hits])
```

---

## 📦 Release Assets 清单（共 8 项确定性 SHA-256 校验资产，总计 `174.18 MiB`）

| 资产文件名 | 字节数 / 压缩体积 | 许可 | SHA-256 (`前 16 位`) | 核心内容与推荐用途 |
|---|---:|---|---|---|
| **`yanwai-v18-watch-10m-int4.tar.gz`** | `9,969,380 B` (`9.51 MiB`) | **Apache-2.0** | `fd0049707e632ea0` | ⌚ 超小 `<11 MiB` QAT-INT4 (`10.61 MiB` ONNX, `counter_quote 72.0%` 全系第一, `PCR 0.7489`, `Suite H 1.000`, `ToxiRewrite PolFPR 0.2%`) |
| **`yanwai-v18-watch-10m-int8.tar.gz`** | `16,497,957 B` (`15.73 MiB`) | **Apache-2.0** | `e2483a09afa2055f` | 🌐 🏆 **手表多轮流式首选 Pure-INT8** (`17.74 MiB` opset-17, WASM `11.03 ms`, `Stream v4 5/5`, `WATCH_CHAT 88.5% / 0.5% FPR`, `counter_quote 71.3%`) |
| **`yanwai-v18-edge-bge-int4.tar.gz`** | `15,269,639 B` (`14.56 MiB`) | **MIT** | `e6d47233c9076578` | ⚡ 极速 `4L` QAT-INT4 (`16.10 MiB` ONNX, `negate_pos 44.3%` 全系第一, `threat_norm 52.9%`, `WATCH_CHAT 90.4% / 1.6% FPR`, `WASM 26.96 ms`) |
| **`yanwai-v18-edge-bge-uploop-int4.tar.gz`** | `15,289,171 B` (`14.58 MiB`) | **MIT** | `eb93b06acdd57d2e` | 🔁 🏆 **`<= 18 MiB` 语用与多轮端侧旗舰** (`16.12 MiB` UpLoop `85:98`, 首个 `<=18M` **`FGVIrony 0.7029` + `Understatement 33.3%`**, **`PCR HR 20.7%`**, `WATCH_CHAT 90.6% / 1.6% FPR`) |
| **`yanwai-v18-lite-int8.tar.gz`** | `125,571,108 B` (`119.75 MiB`) | **Apache-2.0** | `2d254b398010cb1d` | 🖥️ 🏆 **服务端 CPU 总冠军** (`134.79 MiB` SQ-I8, 首个 **`HateCheck 0.7953 / 70.2% BalAcc`**, **`counter_quote +12.8pp`**, **`PCR 0.7513`**, **`COLD ab 13.02%`**, **`YOUTH 92.5%`**, `0.0%` chat FPR) |
| **`V18_BENCHMARK_REPORT.md`** | `26,965 B` (`0.03 MiB`) | Apache-2.0 | `dd16542cf3cfb20c` | 完整 11 基准、4 支柱外部盲测与严格 `ToxiRewrite-891` 独立验证总报告 |
| **`v18_zero_leakage_audit.json`** | `14,906 B` (`0.01 MiB`) | Apache-2.0 | `870b5dc8bbb5a366` | `v18_fail_closed_v2` `11/11` 必需基准 (`17` 文件) Fail-Closed 零泄露证书 (`31,067` 行 `0/0`) |
| **`SHA256SUMS.txt`** | `679 B` | — | *(校验表 #1–#7)* | 全部 7 项下载资产的 `SHA-256` 校验表 (`7/7 OK`) |

---

## 📖 相关文档与合规审计
- 🏆 [Yanwai v18 11-基准独立总报告 (`V18_BENCHMARK_REPORT.md`)](https://github.com/zha-chicken/yanwai/blob/main/reports/v18_frontier/V18_BENCHMARK_REPORT.md)
- ⚖️ [完整开源合规、底座与数据溯源审计 (`docs/OPENSOURCE-COMPLIANCE.md`)](https://github.com/zha-chicken/yanwai/blob/main/docs/OPENSOURCE-COMPLIANCE.md)
- ✍️ [作者原始构思与反思笔记 (`originals.md`)](https://github.com/zha-chicken/yanwai/blob/main/originals.md)
- 📖 [大白话言外评测基准说明书 (`BENCHMARK_GUIDE_ZH.md`)](https://github.com/zha-chicken/yanwai/blob/main/reports/v13_exp/BENCHMARK_GUIDE_ZH.md)
