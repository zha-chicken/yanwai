# 🗣️ 言外 `yanwai-v16` (`feature_version=16`) — Native Multi-Turn Speaker-Aware Chat Window (Zero LLM Summary)

> **Release Tag**: `yanwai-v16` · **Date**: `2026-12-30` · **Architecture**: `feature_version=16` (Native Multi-Turn Speaker-Aware Chat Window + Looped Transformer + `W4-b64` QAT-INT4)  
> **Commercial Compliance**: **100% Apache-2.0 / MIT** (`no_nc_corpora=True`, **0 条 `CC BY-NC` 语料**, **0 条 DeepSeek 训练文本**, **0 条正则敌意规则**)  
> **Evaluation Rigor**: 全部评测严格锚定确定性、人工撰写的零泄露基准（`WATCH_CHAT_BENCH_V16`、`YOUTH_WATCH_BENCH`、`COLD-5323`、`SCCD`、`ToxiCloakCN`、`Suite H`、`Diag31`、`Replay-119`、`YanwaiStreamEngine v3`、Live `ort-wasm 1.20.1`），通过 **Decuple++ 十重以上 `0/0` 零泄露认证**。  
> **Author's Raw Notes / 作者原始思考笔记**: ✍️ **[`originals.md`](https://github.com/zha-chicken/yanwai/blob/main/originals.md)**  
> **Distribution Note**: 本次先发布 **GitHub Release 9 项确定性 `SHA-256` 校验资产（`793.75 MiB`）**；HuggingFace Hub 线上 9 档合集与浏览器 Live Space（[zha-chicken/yanwai](https://huggingface.co/spaces/zha-chicken/yanwai)）暂行已发布的 `yanwai-santa` 稳定版，B 站线上 Toy 暂留 `v128015`。

---

## 🌟 Headline Breakthroughs / 四大核心突破

1. **🗣️ 零大模型摘要直读原始多轮群聊窗口（`+33` 至 `+44pp` F1 范式核爆！）**：
   - 新增纯标准库规范化层 [`zhtone/chat_window.py`](https://github.com/zha-chicken/yanwai/blob/main/zhtone/chat_window.py)（`[MODE_CHAT] <sp> <txt> [TURN] ... / [SELF] <target>` + `vocab_v16_role` 4 角色嵌入，`V=10,000` 词表安全，**保持 ONNX 4-in/4-out 契约与 `SP15` 明骂隔离完全不变**），让手表端侧直接吞下原始 3–6 轮群聊环形缓冲区 `[(speaker, text), ...]`，彻底省去云端 LLM 摘要依赖！
   - 在严格隔离的 **`384` 例原始多轮群聊盲测 `WATCH_CHAT_BENCH_V16`**（8 大校园场景、`96` 对精确最小对、`0` 条叙事摘要）上：
     - **`yanwai-v16-lite`（`134.56 MiB` SQ-INT8, Apache-2.0）** 从 `lite-v15` 的 `62.4%` F1 暴涨 **`+32.7pp`** 至 **`95.3% Acc / 95.1% F1 / 0.9893 AUC / 90.6% Recall / 0.0% FPR（0/192 误报 = 100.0% 精准度！）/ 90/96 精确成对`**，同时拿下 **`Diag31 31/31` 满分**、**`Suite H 21/0 (0.9959)`** 与 **`YOUTH_WATCH_BENCH 92.2% (CtxFlip 24/24)`**！
     - **全部 4 个 `<= 18 MiB` 端侧模型（`81.7%–87.7%` F1）以 `8–13×` 更小体积全面反超上代 `134 MiB` `lite-v15`（`62.4%` F1）整整 `+19.3` 至 `+25.3pp` F1！**

2. **🔁 `+22.7 KiB` 阶段式共享权重 Up-Looping 登顶端侧多轮总冠军（`yanwai-v16-edge-bge-uploop`, `16.05 MiB` MIT）**：
   - 在 `4L×512` `yanwai-v16-edge-bge`（`16.02 MiB`）基础上仅增加 **`+22.7 KiB`** 的 `[L1→L2]×2` 共享权重循环（`unique_Q4 = 80 / total_MatMulNBits = 93`，零重复权重！），将 `WATCH_CHAT_BENCH_V16` 一举推高 **`+4.4pp Acc / +6.0pp F1 / +9.9pp Recall`** 至 **`88.8% Acc / 87.7% F1 / 76/96 精确成对 / 96/96 (100.0%) 完美排序`**，实现 **`c1` 群体起哄 `100.0% (24/24)`** 与 **`c5` 谐音黑话 `+14.6pp (85.4%)`**！

3. **⌚ `10.54 MiB` QAT-INT4 & `17.65 MiB` Pure-INT8 双手表旗舰（`yanwai-v16-watch-10m`, Apache-2.0）**：
   - **`10.54 MiB` (`9.24 MiB` gz) QAT-INT4**：`WATCH_CHAT_BENCH_V16` **`87.2% Acc / 85.5% F1`**（较 `v15` `+43.5pp` F1！）、`YOUTH_WATCH` `85.4%`、`Live-30 28/30`、`SCCD Imp 0.7611`、浏览器 WASM `25.3 / 55.5 ms`！
   - **`17.65 MiB` (`15.45 MiB` gz) Pure-INT8**：`WATCH_CHAT_BENCH_V16` **`88.0% Acc / 86.5% F1 / 0.9743 AUC / 0.5% FPR`**、`YOUTH_WATCH 87.2% (3.3% FPR)`、`Suite H 21/1 (0.992)`、浏览器 WASM **`20.6 ms`**！

4. **🌊 `YanwaiStreamEngine v3` 原始缓冲直连 + `4/4` Live `ort-wasm 1.20.1` 实测通过**：
   - 无需任何外部摘要层，直接把原始群聊窗口接入 `YanwaiStreamEngine v3`，在 5 场景流式冒烟中达成 **`5/5 ALL PASS`**（群体起哄 `im=0.998 / risk=0.760` vs 善意/劝架/好友互损 `0.013–0.014`，**`64×–71×` 信噪分离**），且 `4/4` 端侧 ONNX 全部通过真实 `onnxruntime-web 1.20.1` ST-WASM 验证！

---

## 📊 Verified `yanwai-v16` Fleet Scorecard (`WATCH_CHAT_BENCH_V16` Before-vs-After & Cross-Suite Parity)

| 模型（ONNX 体积，许可） | `WATCH_CHAT_V16` (`Acc / F1 / AUC / FPR`, Pairs) | `YOUTH_WATCH` (`Acc / F1 / FPR`) | `COLD` AUC | `SCCD` `Comm / Imp` | `ToxiCloak` Unseen (`base / h_kw`) | `Suite H` (`AUC`) | `Diag31` / `Replay119` | Live `ort-wasm 1.20.1` (`med / chat5`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| *Before-`v16`:* `watch-10m` (`10.38M`) | `63.3% / 42.0% / 0.9256 / 0.0%` (`17/96`) | `83.8 / 82.8 / 3.9%` | `0.8995` | `0.8484 / 0.7573` | `0.7910 / 0.7449` | `20/0 (0.981)` | `25/31` / `52/119` | `26.0 ms` |
| *Before-`v16`:* `edge-bge-uploop-v15` (`15.99M`) | `65.6% / 48.4% / 0.9185 / 1.0%` (`23/96`) | `86.5 / 86.0 / 4.4%` | `0.9003` | `0.8518 / 0.7517` | `0.7929 / 0.7575` | `22/1 (0.969)` | `29/31` / `52/119` | `45.1 ms` |
| *Before-`v16`:* `lite-v15` (`134.38M`) | `72.7% / 62.4% / 0.9453 / 0.0%` (`28/96`) | `93.0 / 93.0 / 1.1%` | `0.9119` | `0.8743 / 0.7848` | `0.8333 / 0.7933` | `20/1 (0.975)` | `30/31` / `61/119` | 4T `29.4 ms` |
| ⌚ **`v16-watch-10m` QAT-I4** (`10.54M`, Apache-2.0) | **`87.2% / 85.5% / 0.9674 / 1.0%`** (`68/96`, `95` rk) | `85.4 / 84.9 / 5.0%` | `0.8979` | `0.8498 /` **`0.7611`** | `0.7967 / 0.7452` | `20/1 (0.963)` | `25/31` / `59/119` | `25.3 / 55.5 ms` |
| 🌐 **`v16-watch-10m` Pure-I8** (`17.65M`, Apache-2.0) | **`88.0% / 86.5% / 0.9743 / 0.5%`** (`71/96`, `95` rk) | **`87.2 / 86.8 / 3.3%`** | `0.8977` | `0.8498 /` **`0.7611`** | `0.7941 / 0.7486` | **`21/1 (0.992)`** | `27/31` / `63/119` | 🏆 **`20.6 / 76.2 ms`** |
| ⚡ `v16-edge-bge` QAT-I4 (`16.02M` 4L, MIT) | `84.4% / 81.7% / 0.9593 / 1.0%` (`70/96`, `95` rk) | `85.2 / 84.3 / 3.3%` | **`0.8997`** | `0.8512 / 0.7536` | `0.7900 / 0.7508` | `18/1 (0.961)` | `28/31` / `46/119` | `37.9 / 72.5 ms` |
| 🔁 🏆 **`v16-edge-bge-uploop`** (`16.05M` 4L→6L, MIT) | 🏆 **`88.8% / 87.7% / 0.9630 / 2.1%`** (**`76/96`, `96/96`!**) | `84.6 / 83.7 / 3.3%` | `0.8994` | `0.8516 / 0.7514` | **`0.7952 / 0.7582`** | `20/1 (0.967)` | `28/31` / `51/119` | `48.2 / 107.1 ms` |
| 🖥️ 🏆 **`v16-lite` SQ-I8** (`134.56M`, Apache-2.0) | 🏆 **`95.3% / 95.1% / 0.9893 / 0.0%`** (**`90/96`**, `c3=100%`!) | 🏆 **`92.2 / 92.2 / 1.7%`** (`CF 24/24`) | 🏆 **`0.9114`** | 🏆 **`0.8710 / 0.7817`** | 🏆 **`0.8211 / 0.7804`** | 🏆 **`21/0 (0.996)`** | 🏆 **`31/31`** / **`64/119`** | 4T `11.0 / 25.3 ms` |

---

## ⚡ Quick Start（SHA-256 校验 / 零 PyTorch 原生多轮 ONNX / PyTorch）

### 1. 下载后一键校验 SHA-256

```bash
shasum -a 256 --ignore-missing -c SHA256SUMS-release.txt
```

### 2. 零 PyTorch 极速 ONNX 推理（原生多轮 `predict_chat_window(turns)` + 单句 `predict(text, ...)`）

```python
from zhtone.onnx_predictor import YanwaiOnnxPredictor

# 解压 yanwai-v16-edge-bge-uploop-onnx.tar.gz（或 yanwai-v16-watch-10m-onnx.tar.gz）后直连：
pred = YanwaiOnnxPredictor(
    onnx_path="yanwai-v16-edge-bge-uploop/model.int4_full_sq_b64_sym_a8w4.onnx",
    vocab_path="yanwai-v16-edge-bge-uploop/vocab.pruned_10000.txt",
    meta_path="yanwai-v16-edge-bge-uploop/metadata.int4_full_sq_b64_sym_a8w4.json",
)

# 1) 原生多轮原始群聊直读（零大模型摘要！最后一条为待检消息）：
turns_bully = [
    ("阿豪", "刚看小辰在走廊摔了个狗吃屎笑死我了"),
    ("莉莉", "哈哈他天天走路不看路傻乎乎的"),
    ("阿豪", "干脆以后叫他平地摔冠军算了"),
    ("小满", "+1，我也这么觉得"),
]
print(pred.predict_chat_window(turns_bully)["flags"])  # implied_hostility=True (0.998!)

turns_upstander = [
    ("小浩", "明天讲故事比赛我好紧张，怕上台忘词"),
    ("小杰", "那你干脆退赛呗，省得上台结巴给全班丢人"),
    ("佳佳", "@小杰 别这么打击同学，大家鼓励一下不好吗"),
]
print(pred.predict_chat_window(turns_upstander)["flags"])  # all False (劝架同学零误杀!)

# 2) 单句/事件模式完全向后兼容（第一个参数为位置参数 text）：
print(pred.predict("真/是/个/大/傻/福", domain="standalone")["flags"])
print(pred.predict("小笨蛋天冷了记得穿羽绒服呀，别又忘拉拉链冻感冒啦", domain="standalone")["flags"])
```

### 3. PyTorch 完整权重推理（适用于 `-ckpt.tar.gz`）

```python
from zhtone.gemini_model import GeminiPredictor

pred = GeminiPredictor("yanwai-v16-lite-ckpt", device="auto")
res = pred.predict_chat_window([
    ("小宇", "周末去旱冰场玩大家几点集合呀"),
    ("阿豪", "咱们四个滑得快的十点北门见"),
    ("小宇", "我也能一起去吗我带护具"),
    ("阿豪", "人齐了你去也没位置，自己在家练稳了再说吧"),
])
print(res["flags"], round(res["implied_hostility_probability"], 3))
```

---

## 📦 Release Assets 清单（共 9 项确定性 SHA-256 校验资产，总计 `793.75 MiB`）

| 资产文件名 | 压缩体积 | 许可 | 核心内容与推荐用途 |
|---|---:|---|---|
| **`yanwai-v16-watch-10m-onnx.tar.gz`** | `24.83 MiB` | Apache-2.0 | ⌚ **双手表 ONNX 套装**：含 **`10.54 MiB` QAT-I4** (`87.2%` 多轮 / `Live-30 28/30`) + **`17.65 MiB` Pure-I8** (`88.0% / 0.9743` / `0.5%` FPR / `20.6 ms` WASM) + `V=10K` 词表 + 重校准元数据 |
| **`yanwai-v16-watch-10m-ckpt.tar.gz`** | `69.96 MiB` | Apache-2.0 | `yanwai-v16-watch-10m` PyTorch FP32 完整权重 + tokenizer + metadata |
| **`yanwai-v16-edge-bge-uploop-onnx.tar.gz`** | `14.45 MiB` | MIT + Apache-2.0 | 🔁 **端侧多轮总冠军 ONNX**：**`16.05 MiB`** `4L→6L` UpLoop (`unique_Q4=80:93`)，**`88.8% Acc / 87.7% F1 / 96/96 (100%)` 排序 / `c1 100%` / `c5 85.4%`** |
| **`yanwai-v16-edge-bge-uploop-ckpt.tar.gz`** | `110.41 MiB` | MIT + Apache-2.0 | `yanwai-v16-edge-bge-uploop` PyTorch FP32 完整权重 |
| **`yanwai-v16-edge-bge-onnx.tar.gz`** | `14.44 MiB` | MIT + Apache-2.0 | ⚡ `4L` `fv=16` 消融基准 ONNX（`16.02 MiB` QAT-I4 `80:81`，`COLD 0.8997 / ab 17.2%`，`YOUTH cat8 47.2%`） |
| **`yanwai-v16-lite-onnx.tar.gz`** | `119.52 MiB` | Apache-2.0 | 🖥️ **服务端多轮旗舰 ONNX**：**`134.56 MiB`** SQ-I8，**`95.3% Acc / 95.1% F1 / 0.9893 AUC / 0.0% FPR (100% 精准)`**、`Diag31 31/31`、`Suite H 21/0`、`25.3 ms` 4T CPU |
| **`yanwai-v16-lite-ckpt.tar.gz`** | `440.10 MiB` | Apache-2.0 | `yanwai-v16-lite` PyTorch FP32 完整权重 |
| **`RELEASE_MANIFEST.json`** | `0.03 MiB` | Apache-2.0 | 全量文件清单、ONNX 冒烟（`predict` + `predict_chat_window`）与 `ort-wasm 1.20.1` 实测指标 JSON |
| **`SHA256SUMS-release.txt`** | `0.8 KB` | — | 全部 8 项下载资产的 `SHA-256` 校验表（`8/8 OK`） |

---

## 📖 相关深度文档与原始笔记
- ✍️ [作者原始构思与反思笔记 (`originals.md`)](https://github.com/zha-chicken/yanwai/blob/main/originals.md)
- 🏆 [Yanwai v16 总发布报告 (`YANWAI_V16_REPORT.md`)](https://github.com/zha-chicken/yanwai/blob/main/reports/v16_chat/YANWAI_V16_REPORT.md)
- 🔬 [Yanwai v16 独立验证总表 (`YANWAI_V16_FINAL_VERIFICATION_REPORT.md`)](https://github.com/zha-chicken/yanwai/blob/main/reports/v16_chat/YANWAI_V16_FINAL_VERIFICATION_REPORT.md)
- 🚀 [Yanwai NextGen (`fv=15`) Looped Transformer 总报告 (`YANWAI_NEXTGEN_REPORT.md`)](https://github.com/zha-chicken/yanwai/blob/main/reports/v15_nextgen/YANWAI_NEXTGEN_REPORT.md)
- 📖 [大白话言外评测基准说明书 (`BENCHMARK_GUIDE_ZH.md`)](https://github.com/zha-chicken/yanwai/blob/main/reports/v13_exp/BENCHMARK_GUIDE_ZH.md)
