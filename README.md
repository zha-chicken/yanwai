# 言外 (Yanwai) — Chinese Underlying Emotion, Sarcasm, Implied & Surface Hostility

**言外 (Yanwai)** 是一个纯神经网络驱动的中文言外之意、隐蔽敌意与表层攻击联合识别模型（**零正则后处理规则、零测试集泄漏**），面向实时 IM 守护与青少年/儿童社区净化（如小天才儿童手表群聊），联合预测：

1. **7 维真实底层情绪**（`neutral`、`joy`、`sadness`、`anger`、`fear`、`disgust`、`surprise`）：预测说话人的真实底层情绪与态度，而非反讽时的字面情绪。
2. **反讽 / 阴阳怪气（`sarcasm`）**：覆盖单句、当代网络热梗反讽、短语境物理事实反衬反讽、社交评论、多轮对话、微博反讽与叙事事件场景。
3. **隐蔽敌意（`implied_hostility`）**：严格限定为**隐蔽式攻击/操控**（伪共情转折归咎、轻蔑式预设失败反问、无主语冷漠补刀、阴阳夸赞、被动攻击、煤气灯/DARVO、道德绑架、冷暴力退让、校园隐性孤立等）；内置 **Context-Gated FiLM 语境条件调制门**，让善意上文从结构上乘性抑制词面先验误报。
4. **表层显性恶意（`surface_hostile`）**：独立识别极短/短句直接脏话辱骂、纯 ASCII/拼音缩写脏话（`cnm`/`nmsl`/`sb`）、无脏话当面人身羞辱（并与儿童日常亲昵爱称「小笨蛋」及反歧视/反偏见讨论精准解耦）、威胁恐吓与直白霸道呵斥；在 **`v11` (`feature_version=12`)** 中升级为 **「音 + 形」双模态编码（静态 IDS 汉字部件编码器 + 双流拼音音节序列编码器 + 4 视角 Clean-to-Cloaked 跨视角蒸馏）**，零正则直破**形近字替换（如 `傻福 / 傻副 / 脑钱`）、拆字（`父巴女马`）、谐音与 Emoji（`天🐶`）**对抗绕过。

### 在线纯本地体验、B 站 2D 闯关小游戏 & 官方发布
- 🔥 **GitHub Latest Release & HuggingFace Hub（`yanwai-v18`，`2027-01-01` · `feature_version=18` 叠加商用前沿 + `YanwaiStreamEngine v4` + Fail-Closed `11/11` 零泄露）**：**[GitHub Release `yanwai-v18`](https://github.com/zha-chicken/yanwai/releases/tag/yanwai-v18)** · **HuggingFace 4 档**：[`yanwai-v18-lite`](https://huggingface.co/zha-chicken/yanwai-v18-lite) (`Apache-2.0`) · [`yanwai-v18-edge-bge-uploop`](https://huggingface.co/zha-chicken/yanwai-v18-edge-bge-uploop) (`MIT`) · [`yanwai-v18-edge-bge`](https://huggingface.co/zha-chicken/yanwai-v18-edge-bge) (`MIT`) · [`yanwai-v18-watch-10m`](https://huggingface.co/zha-chicken/yanwai-v18-watch-10m) (`Apache-2.0`) — **100% Apache-2.0 / MIT / CC-BY-4.0 商用洁净（0 条 NC、0 条 `YYTiffany label=0`、0 条 DeepSeek 训练文本、`v18_fail_closed_v2` `11/11` 必需基准强制零泄露认证）**！引入 `SP15` 纯净引号拼音抑制 `v18_quote_py_suppress` + 多音节 `k=5` 模糊谐音 CNN + `YanwaiStreamEngine v4`（opt-in 灰区回调 & 热更新校园热词侧车）：`yanwai-v18-lite`（`134.79 MiB`）成为**全系首个 `HateCheck > 70% BalAcc` 模型（`AUC 0.7953 / 70.2% / counter_quote +12.8pp`）**，刷新 **`PCR 0.7513`**、**`COLD ab 13.02%`（历史最净）**、**`YOUTH_WATCH 92.5%`**；`yanwai-v18-edge-bge-uploop`（`16.12 MiB`）成为**首个 `<= 18 MiB` `FGVIrony > 0.700` 模型（`0.7029` / `Understatement 33.3%`）**并创 **`PCR HR 20.7%`** 与 `WATCH_CHAT 90.6% / 1.6% FPR`；`yanwai-v18-watch-10m` 创全系 **`counter_quote 72.0%`** 纪录（手表多轮流式推荐 **`Pure-I8 17.74 MiB`** `5/5`；`<11 MiB` 极限闪存选 **`QAT-I4 10.61 MiB`**）。完整报告见 [`reports/v18_frontier/V18_BENCHMARK_REPORT.md`](reports/v18_frontier/V18_BENCHMARK_REPORT.md)，作者原始笔记见 **[`originals.md`](originals.md)**。
- 🛡️ **GitHub Release & HF（`yanwai-v17`，`2026-12-31` · `feature_version=17` 中文弯引号解 `[UNK]` + 四大盲区外科升级）**：**[GitHub Release `yanwai-v17`](https://github.com/zha-chicken/yanwai/releases/tag/yanwai-v17)** · [`V17_BENCHMARK_REPORT.md`](reports/v17_frontier/V17_BENCHMARK_REPORT.md)（`v17-edge-bge-uploop` `91.3% F1` `<=18M` 群聊纪录、`v17-lite` `ToSarcasm 0.8105`）。
- 🗣️ **GitHub Release（`yanwai-v16`，`2026-12-30` · `feature_version=16` 原生多轮说话人感知聊天窗）**：**[https://github.com/zha-chicken/yanwai/releases/tag/yanwai-v16](https://github.com/zha-chicken/yanwai/releases/tag/yanwai-v16)** — 首创零 LLM 摘要原始群聊窗 `[MODE_CHAT]/[TURN]/[SELF]/[U1..U4]`（[`YANWAI_V16_REPORT.md`](reports/v16_chat/YANWAI_V16_REPORT.md)）。
- 🚀 **GitHub Release（`yanwai-nextgen`，`2026-12-27` · `feature_version=15` Loop Transformer + 可微 QAT-INT4）**：**[https://github.com/zha-chicken/yanwai/releases/tag/yanwai-nextgen](https://github.com/zha-chicken/yanwai/releases/tag/yanwai-nextgen)**（[`YANWAI_NEXTGEN_REPORT.md`](reports/v15_nextgen/YANWAI_NEXTGEN_REPORT.md)）。
- 🎅 **GitHub Release & HF 合集（`yanwai-santa`，`feature_version=14` 14B 蒸馏 9 档全家族 + Toy v3 离线包）**：**[GitHub Release `yanwai-santa`](https://github.com/zha-chicken/yanwai/releases/tag/yanwai-santa)** · **[HF `yanwai-santa` 9 档合集](https://huggingface.co/collections/zha-chicken/yanwai-santa-14b-distilled-zero-nc-pragmatics-family-6b30961306fc856a2c44a4b8)**。
- 🎮 **B 站 Toy 2D 闯关小游戏《言外大冒险 · 话外音15关》**（线上现行 `v128015`）：**[https://www.bilibili.com/toy/yanwai/index.html](https://www.bilibili.com/toy/yanwai/index.html)** — 浏览器 100% 本地离线运行 INT8 ONNX（**0 字节聊天内容上传云端**；v2 源码见 [`web/bilibili_toy_v2/`](web/bilibili_toy_v2/README.md)，v3 Santa 离线包托管于 [GitHub Release `yanwai-santa`](https://github.com/zha-chicken/yanwai/releases/tag/yanwai-santa)）。
- 🌐 **HuggingFace Live Browser WASM Demo（0 字节上传）**：**[HuggingFace Live Space (`zha-chicken/yanwai`)](https://huggingface.co/spaces/zha-chicken/yanwai)**（现行线上版运行 `yanwai-santa-edge2x-lert-v2` `17.39 MiB` Pure-INT8, `23.6 ms` WASM；历史 [`v11` 合集](https://huggingface.co/collections/zha-chicken/yanwai-v11-chinese-pragmatics-and-hostility-family-6b1cd39be518af92e6453b80) 归档保留）。

---

### 🔥 最新官方旗舰：`yanwai-v18`（`2027-01-01`，`feature_version=18` 叠加商用前沿 + `YanwaiStreamEngine v4` + Fail-Closed `11/11` 零泄露）

> **核心发布入口 & 深度文档**：
> - 🏆 **Yanwai v18 11-基准 & 4-支柱外部盲测独立总报告（含严格 `ToxiRewrite-891` 复核）**：[`reports/v18_frontier/V18_BENCHMARK_REPORT.md`](reports/v18_frontier/V18_BENCHMARK_REPORT.md) · [`v18_zero_leakage_audit.json`](reports/v18_frontier/v18_zero_leakage_audit.json)
> - 📦 **GitHub Release `yanwai-v18` 发行说明（8 项校验资产，`174.18 MiB`）**：[`GITHUB_RELEASE_NOTES_v18.md`](reports/v18_frontier/GITHUB_RELEASE_NOTES_v18.md) · [GitHub Release 下载页](https://github.com/zha-chicken/yanwai/releases/tag/yanwai-v18)
> - ✍️ **作者原始构思与反思笔记（不做 AI 润色）**：[`originals.md`](originals.md) · ⚖️ **开源合规与数据溯源**：[`docs/OPENSOURCE-COMPLIANCE.md`](docs/OPENSOURCE-COMPLIANCE.md)

| `yanwai-v18` 推荐档位（直达 HF Hub） | 底座 / 许可（0% NC） | ONNX 体积 (`gz`) · WASM `1.20.1` | **HateCheck-3377** (`AUC / BalAcc / cq`) | **PCR-499** (`AUC / F1 / HR`) | **FGVIrony-1563** (`AUC / Und`) | **`WATCH_CHAT_V16`** (`Acc / F1 / FPR`) | **`YOUTH_WATCH`** (`Acc / F1 / FPR`) | `COLD ab` ↓ / `Stream v4` | 推荐场景与透明选型建议 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 🖥️ 🏆 **[`yanwai-v18-lite`](https://huggingface.co/zha-chicken/yanwai-v18-lite)** | `12L×768` LERT-base<br>**Apache-2.0** | **`134.79 MiB`** (`119.6`)<br>4T `8.07/22.75 ms` | 🏆 **`0.7953 / 70.2%`**<br>(`cq 65.8% +12.8pp`!) | 🏆 **`0.7513`** `/ 44.4%`<br>(`HR 17.8%`) | `0.7343 / 0%` | **`90.6% / 89.7%`** / 🏆 **`0.0%`** (`0.987`) | 🏆 **`92.5% / 92.4% / 0.6%`** | 🏆 **`13.02%`** / ✅ **`5/5`** | 服务端/云审核总冠军 (`SCCD Imp 0.7832`, `Diag31 31/31`, `ident_nh 100%`) |
| 🔁 🏆 **[`yanwai-v18-edge-bge-uploop`](https://huggingface.co/zha-chicken/yanwai-v18-edge-bge-uploop)** | `4L→6L` UpLoop BGE<br>**MIT** (`+22.7 KiB`, `85:98`) | **`16.12 MiB`** (`14.36`)<br>WASM `40.4 / 100.7 ms` | **`0.7027 / 64.3%`**<br>(`threat_n 52.9%`) | `0.7050 / 44.7%`<br>(🏆 **`HR 20.7%`**!) | 🏆 **`0.7029`** / 🏆 **`33.3%`**<br>(首个 `<=18M >0.70`!) | 🏆 **`90.6% / 89.8% / 1.6%`**<br>(`c6 0/48 FP`) | `87.2% / 87.1% / 6.1%` | `18.11%` / ✅ **`5/5`** | `<= 18 MiB` 多轮群聊、校园手表与反讽/黑话端侧旗舰 |
| ⚡ **[`yanwai-v18-edge-bge`](https://huggingface.co/zha-chicken/yanwai-v18-edge-bge)** | `4L×512` BGE-small<br>**MIT** (`85:86`) | **`16.10 MiB`** (`14.34`)<br>WASM `27.0 / 61.1 ms` | **`0.7095 / 65.1%`**<br>(🏆 `neg_p 44.3%`) | `0.7064 / 44.5%`<br>(`HR 19.5%`) | **`0.6872`** / 🏆 **`33.3%`** | **`90.4% / 89.5% / 1.6%`** | `87.0% / 86.7% / 5.0%` | `16.32%` / ✅ **`5/5`** | 低延迟 `4L` 端侧 (`WASM maxDiff <= 0.031`, `spell_py 69.1%`) |
| ⌚ 🏆 **[`yanwai-v18-watch-10m`](https://huggingface.co/zha-chicken/yanwai-v18-watch-10m)** | `12L×256` LERT-small<br>**Apache-2.0** (`I8 / I4`) | **`17.74 MiB`** I8 (`11.0ms`)<br>**`10.61 MiB`** I4 (`16.3ms`) | `0.7463 / 65.2%` I8<br>(🏆 **`cq 72.0%`** I4!) | **`0.7386 / 44.0%`** I8<br>**`0.7489`** I4! | **`0.6800`** I8 (`RhetQ 5.6%`)<br>**`0.6918`** I4! | **`88.5% / 87.1% / 0.5%`** I8<br>`85.7% / 83.3% / 0.0%` I4 | **`88.0% / 87.8%`** I8<br>`84.9% / 83.8%` I4 | **`15.42%`** / ✅ **`5/5` I8**<br>(`4/5` I4\*) | **手表多轮流式首选 `Pure-I8 (17.74M)`**；严卡 `<11 MiB` 选 `QAT-I4 (10.61M)`\* (`SCCD Imp 0.7633`) |

- **`yanwai-v18` (`fv=18`) 四大核心升级**：① **`SP15` 纯净引号拼音抑制 `v18_quote_py_suppress`**：针对整句极端脏话引用反击/举报精准压低表层误杀（`v18-lite` `counter_quote_nh +12.8pp -> 65.8%`，`watch-10m` 刷新 **`72.0%`** 纪录，`5/5` ONNX 整句弯引号反击均降到 `0.046–0.175` 无误报，且 `SP15` 上下文梯度严格 `0.0`）；② **多音节 `k=5` 模糊谐音 CNN `conv5` + GPU 模糊同音增强 + 干净锚点隐藏层对齐**：`v18-lite` `PCR AUC 0.7513` 创全系新高，`edge-bge-uploop` `PCR HR 20.7%` 与 `FGVIrony 0.7029`（首个 `<= 18 MiB > 0.700`）双破纪录；③ **`YanwaiStreamEngine v4`（opt-in 零侵入侧车）**：新增默认关闭的 `GreyZoneDecision` 灰区异步复核回调与热更新拼音词表 `CommunitySlangAdvisor`（`5/5` `v3==v4` 神经一致性 `0.00e+00`，`0/20` 良性误触发）；④ **Fail-Closed `11/11` 零泄露认证（`v18_fail_closed_v2`）**：接入 `V13LeakageIndex(..., strict_required=True)` 与 `pack_sha256` 绑定（`31,067` 行 `v17+v18` 叠加包 `0/0`），缺失任意基准文件直接 fail-closed 退出码 `2`；严格 `ToxiRewrite-891` 复核验证 `<= 0.17pp`（`0.00pp` 虚高）。*(\*`watch-10m` QAT-I4 在 `12L×256` 上存在 `-0.355` 群聊 `impl` 均值量化偏移导致 `smoke 4/5`，多轮流式手表部署请优先选用 `Pure-I8 17.74 MiB` `5/5`。)*

```python
from transformers import AutoModel, AutoTokenizer

# 方式 1：HuggingFace AutoModel 一行直连（使用 reply=... / context=...）
repo_id = "zha-chicken/yanwai-v18-lite"  # 或 yanwai-v18-edge-bge-uploop / yanwai-v18-edge-bge / yanwai-v18-watch-10m
tok = AutoTokenizer.from_pretrained(repo_id, trust_remote_code=True)
model = AutoModel.from_pretrained(repo_id, trust_remote_code=True).eval()

print(model.predict(reply="我觉得他说别人“真是个彻头彻尾的废物垃圾，活该滚出去”这种话非常过分，应该举报", domain="standalone", tokenizer=tok)["flags"])
print(model.predict(reply="您可真严谨，佩服佩服。", context="你指出同事交付有错，他私下不回，群里说", domain="event", tokenizer=tok)["flags"])

turns = [
    ("小宇", "我把这周班费收支表核对发出来了"),
    ("小杰", "你把十块钱错算成一百块还发大群"),
    ("阿豪", "真厉害呀，连小学一年级加减法都能算成这样，服气🙂"),
]
print(model.predict_chat_window(turns, tokenizer=tok)["flags"])
```

```python
# 方式 2：零 PyTorch ONNX 端侧直连 + YanwaiStreamEngine v4（仅需 onnxruntime + numpy）
from zhtone.onnx_predictor import YanwaiOnnxPredictor
from zhtone.stream_engine import CommunitySlangAdvisor, IMMessage, YanwaiStreamEngine

pred = YanwaiOnnxPredictor(
    onnx_path="yanwai-v18-watch-10m-int8/model.int8_sq.onnx",
    vocab_path="yanwai-v18-watch-10m-int8/vocab.pruned_10000.txt",
    meta_path="yanwai-v18-watch-10m-int8/metadata.int8_sq.json",
)
print(pred.predict("真/是/个/大/傻/福", domain="standalone")["flags"])  # 位置参数传入待检文本
print(pred.predict_chat_window([("小宇", "班费表发了"), ("小杰", "十块算成一百"), ("阿豪", "真厉害呀，服气🙂")])["flags"])

# Opt-in 灰区回调 + 可热更新拼音热词侧车（绝不篡改神经 ONNX 概率）
advisor = CommunitySlangAdvisor("scripts/v18_frontier/example_hot_slang_lexicon.json")
engine = YanwaiStreamEngine(pred, enable_grey_zone=True, slang_advisor=advisor)
dec = engine.process(IMMessage(msg_id="m1", channel_id="g1", sender_id="u1", text="谁再乱说话我就放河武器了", timestamp=1700000001.0))
print(dec.level, [h["term"] for h in dec.advisory_hits])  # ['盒武器']
```

---

### 🛡️ 历史里程碑：`yanwai-v17`（`2026-12-31`，`feature_version=17` 四大盲区外科升级 + 11 基准 `0/0` 零泄露）

> **核心发布入口 & 深度文档**：
> - 🏆 **Yanwai v17 11-基准 & 4-支柱外部盲测独立总报告**：[`reports/v17_frontier/V17_BENCHMARK_REPORT.md`](reports/v17_frontier/V17_BENCHMARK_REPORT.md) · [`v17_zero_leakage_audit.json`](reports/v17_frontier/v17_zero_leakage_audit.json)
> - 📦 **GitHub Release `yanwai-v17` 发行说明（8 项校验资产）**：[`GITHUB_RELEASE_NOTES_v17.md`](reports/v17_frontier/GITHUB_RELEASE_NOTES_v17.md) · [GitHub Release 下载页](https://github.com/zha-chicken/yanwai/releases/tag/yanwai-v17)

| `yanwai-v17` 档位（直达 HF Hub） | 底座 / 许可（0% NC） | ONNX 体积 (`gz`) · WASM `1.20.1` | **HateCheck-3377** (`AUC / BalAcc`) | **PCR-499** (`AUC / F1`) | **STATE-8026** (`AUC / F1`) | **ToSarc-973** (`AUC / F1`) | **`WATCH_CHAT_V16`** (`Acc / F1 / FPR`) | **`YOUTH_WATCH`** (`Acc / F1 / FPR`) | 亮点 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 🖥️ **[`yanwai-v17-lite`](https://huggingface.co/zha-chicken/yanwai-v17-lite)** | `12L×768` LERT-base<br>**Apache-2.0** | **`134.74 MiB`** (`119.5`)<br>4T `13.2/30.5 ms` | **`0.7751 / 68.0%`**<br>(`16/16` 全胜!) | `0.7214 /` **`45.0%`**<br>(`AR 63.3%`) | **`0.7770 / 54.1%`** | 🏆 **`0.8105 / 66.8%`** | `90.6% / 89.7%` / **`0.0%`** | **`91.9% / 91.8% / 0.6%`** (`CF 24/24`) | `SCCD 0.8726`, `ToSarc >0.810`, `Replay 67/119` |
| 🔁 **[`yanwai-v17-edge-bge-uploop`](https://huggingface.co/zha-chicken/yanwai-v17-edge-bge-uploop)** | `4L→6L` UpLoop BGE<br>**MIT** (`+23 KiB`, `82:95`) | **`16.10 MiB`** (`14.35`)<br>WASM `58.8 / 121.6 ms` | `0.6785 / 60.2%` | **`0.7101 / 41.6%`**<br>(`+3.5pp` F1) | `0.7448 / 50.1%` | `0.7658 / 58.0%` | 🏆 **`91.7% / 91.3%`** `/ 3.6%`<br>(**`86/96`** `<=18M` 纪录!) | **`88.3% / 87.9% / 2.2%`** | `<= 18 MiB` 多轮群聊 F1 纪录 |
| ⚡ **[`yanwai-v17-edge-bge`](https://huggingface.co/zha-chicken/yanwai-v17-edge-bge)** | `4L×512` BGE-small<br>**MIT** (`82:83`) | **`16.08 MiB`** (`14.33`)<br>WASM `49.2 / 94.4 ms` | `0.6885 / 61.5%` | **`0.7175 / 42.4%`**<br>(`HR 20.1%`) | `0.7476 / 49.7%` | `0.7600 / 60.6%` | `89.6% / 88.6% / 2.1%` | `86.2% / 85.4% / 2.2%` | 极速 `4L` 端侧 (`Suite H 0.9814`) |
| ⌚ **[`yanwai-v17-watch-10m`](https://huggingface.co/zha-chicken/yanwai-v17-watch-10m)** | `12L×256` LERT-small<br>**Apache-2.0** (`I4 / I8`) | **`10.59 MiB`** I4<br>**`17.71 MiB`** I8 | **`0.7515` I4 / `0.7467` I8**<br>(`cq 67.7%`) | `0.7337 / 37.1%` I4<br>`0.7344 / 41.4%` I8 | `0.7513 / 46.5%` I4 | `0.7659 / 59.2%` I4<br>`0.7624 / 60.8%` I8 | `88.8% / 87.5%` I4<br>**`90.9% / 90.0% / 0.5%`** I8 | `85.7% / 85.1%` I4<br>**`89.1% / 89.0%`** I8 | `10.59M` 反超 `v16-lite` `HateCheck` (`R1 fp 5.0%`) |

---

### 🗣️ 历史里程碑：`yanwai-v16`（`2026-12-30`，`feature_version=16` 原生多轮说话人感知聊天窗 · 零 LLM 摘要）

> **核心发布文档 & 作者原始笔记**：
> - ✍️ **作者原始构思与反思笔记（不做 AI 润色）**：[`originals.md`](originals.md)
> - 🏆 **Yanwai v16 总发布报告 & 独立验证总表**：[`reports/v16_chat/YANWAI_V16_REPORT.md`](reports/v16_chat/YANWAI_V16_REPORT.md) · [`reports/v16_chat/YANWAI_V16_FINAL_VERIFICATION_REPORT.md`](reports/v16_chat/YANWAI_V16_FINAL_VERIFICATION_REPORT.md)
> - 📦 **GitHub Release `yanwai-v16` 发行说明（9 项确定性校验资产，`793.75 MiB`）**：[`GITHUB_RELEASE_NOTES_V16.md`](reports/v16_chat/GITHUB_RELEASE_NOTES_V16.md) · [GitHub Release 下载页](https://github.com/zha-chicken/yanwai/releases/tag/yanwai-v16)

| `yanwai-v16` 交付档位（GitHub Release） | 底座 / 许可（0% NC） | 部署体积（gzip） | Live WASM `1.20.1` (`med / chat5`) | **`WATCH_CHAT_V16`** (`384` 例原始多轮 `Acc / F1 / FPR`, Pairs) | `YOUTH_WATCH` (`Acc / F1 / FPR`) | `COLD` / `SCCD` (`Imp`) | `Suite H` / `Diag31` / `Stream v3` |
|---|---|---:|---:|---:|---:|---:|---|
| ⌚ **`yanwai-v16-watch-10m` (QAT-I4)** | `12L×256` LERT-small<br>**Apache-2.0** | **`10.54 MiB`** (`9.24`) | `25.3 / 55.5 ms` | **`87.2% / 85.5% / 1.0%`** (`68/96`, `95` rk) | `85.4 / 84.9 / 5.0%` | `0.8979` / `0.8498` (**`0.7611`**) | `20/1` / `25/31` (`Live30 28/30`) |
| 🌐 **`yanwai-v16-watch-10m` (Pure-I8)** | `12L×256` LERT-small<br>**Apache-2.0** | **`17.65 MiB`** (`15.45`) | 🏆 **`20.6 / 76.2 ms`** | **`88.0% / 86.5% / 0.5%`** (`71/96`, `95` rk) | **`87.2 / 86.8 / 3.3%`** | `0.8977` / `0.8498` (**`0.7611`**) | **`21/1 (0.992)`** / `27/31` / ✅ `5/5` (`64×`) |
| 🔁 🏆 **`yanwai-v16-edge-bge-uploop`** | `4L→6L` UpLoop BGE<br>**MIT** (**`+22.7 KiB`**!) | **`16.05 MiB`** (`14.32`) | `48.2 / 107.1 ms` | 🏆 **`88.8% / 87.7% / 2.1%`** (**`76/96`, `96/96`!**) | `84.6 / 83.7 / 3.3%` | `0.8994` / `0.8516` (`0.7514`) | `20/1` / `28/31` / ✅ `5/5` (`67×`) |
| 🖥️ 🏆 **`yanwai-v16-lite` (SQ-I8)** | `12L×768` LERT-base<br>**Apache-2.0** | **`134.56 MiB`** (`119.44`) | 4T `11.0 / 25.3 ms` | 🏆 **`95.3% / 95.1% / 0.0%`** (**`90/96`**, `c3=100%`!) | 🏆 **`92.2 / 92.2 / 1.7%`** (`CF 24/24`) | 🏆 **`0.9114` / `0.8710` (`0.7817`)** | 🏆 **`21/0 (0.996)`** / 🏆 **`31/31`** / ✅ `5/5` (`71×`) |

- **`yanwai-v16` (`fv=16`) 关键突破**：① **零大模型摘要直读原始群聊窗（`zhtone/chat_window.py`）**：`[MODE_CHAT] <sp> <txt> [TURN] ... / [SELF] <target>` + `vocab_v16_role` 4 角色嵌入（`V=10K` 安全、`SP15` 严格隔离），让全部 `<= 18 MiB` 端侧在 `WATCH_CHAT_BENCH_V16` 上较 `v15` 暴涨 **`+33` 至 `+44pp` F1** 并反超上代 `134 MiB` `lite-v15`（`62.4%` F1）整整 `+19.3–25.3pp`；② **阶段式共享权重 Up-Looping（`+22.7 KiB`, `80:93` 去重）**再献对照实证：`88.8% Acc / 87.7% F1 / 96/96 (100%)` 完美排序、`c1` 群体起哄 `100%`、`c5` 谐音 `+14.6pp`；③ **`YanwaiStreamEngine v3` 原始缓冲直连**：零外部摘要层，`5/5` 流式冒烟 **`64×–71×` 信噪分离**，全部评测严格基于确定性人工零泄露基准。

---

### 🚀 前沿里程碑：`yanwai-nextgen`（`2026-12-27`，`feature_version=15` Loop Transformer + 可微 `W4-b64` QAT-INT4 + 儿童手表专项跃升）

> **核心研究文档 & 作者原始笔记**：
> - ✍️ **作者原始构思与反思笔记（不做 AI 润色，记录引入 Looped Transformer 的完整初心）**：[`originals.md`](originals.md)
> - 🏆 **Yanwai NextGen 6 模型完整技术与消融总报告**：[`reports/v15_nextgen/YANWAI_NEXTGEN_REPORT.md`](reports/v15_nextgen/YANWAI_NEXTGEN_REPORT.md)
> - ⚔️ **19 模型 `6,477` 轮自适应对抗总榜 & `384` 例 `YOUTH_WATCH_BENCH` 独立评测**：[`reports/v15_nextgen/duel_r6/NEXTGEN_FINAL_17MODEL_EVAL_REPORT.md`](reports/v15_nextgen/duel_r6/NEXTGEN_FINAL_17MODEL_EVAL_REPORT.md)
> - 📐 **21 构型 `<= 18 MiB` / `<= 11 MiB` QAT-INT4 硬件与许可可行性实测**：[`reports/v15_nextgen/NEXTGEN_ARCH_FEASIBILITY.md`](reports/v15_nextgen/NEXTGEN_ARCH_FEASIBILITY.md)
> - 📦 **GitHub Release `yanwai-nextgen` 发行说明（13 项已校验资产）**：[`GITHUB_RELEASE_NOTES_NEXTGEN.md`](reports/v15_nextgen/GITHUB_RELEASE_NOTES_NEXTGEN.md) · [GitHub Release 下载页](https://github.com/zha-chicken/yanwai/releases/tag/yanwai-nextgen)

| `yanwai-nextgen` 交付档位（GitHub Release） | 底座 / 许可（0% NC） | 部署体积（gzip） | 1T CPU / **Live WASM `1.20.1`** | COLD (`PT / ONNX`) | SCCD `Comm / Imp` | ToxiCloak Unseen (`base / h_kw`) | **`YOUTH_WATCH`** (`384` 例 `Acc / F1 / AUC`) | **Adaptive Duel** *(19 模型 ↓)* |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| ⌚ **`yanwai-nextgen-watch-10m` (QAT-I4)** 🏆 | `12L×256` LERT-small<br>**Apache-2.0** (`QAT+CalG`) | **`10.38 MiB`** (`9.13` gz) | **`4.52 ms`** / `26.0 ms` | `0.8983 /` **`0.8995`** | `0.8484 / 0.7573` | `0.7910 / 0.7449` | `83.8% / 82.8% / 0.9205` (`cat6 0%` FP!) | 🏆 **`31/100`** (`338t`, **`9.2%`/t**, **`1/20` FP**) |
| 🌐 **`yanwai-nextgen-watch-10m-v15` (Pure-I8)** 🏆 | `12L×256` LERT-small<br>**Apache-2.0** (`fv=15`) | **`17.59 MiB`** (`15.42` gz) | **`4.55 ms`** / 🏆 **`20.0 ms`** | `0.8963 / 0.8964` | 🏆 **`0.8522 / 0.7595`** | **`0.7972 / 0.7535`** | **`87.8% / 87.4%` / 🏆 `0.9545`** (`3.3%` FPR) | `60/100` (`3/20` FP, **`polite 3/10`**!) *(原 `I8`: `45/100`, `0` 破防)* |
| 🔁 **`yanwai-nextgen-edge-bge-uploop-v15`** 🏆 | `4L→6L` UpLoop BGE<br>**MIT** (**`+22 KiB`**!) | **`15.99 MiB`** (`14.28` gz) | **`4.80 ms`** / `45.1 ms` | 🏆 **`0.9018`** `/ 0.9003` | `0.8518 / 0.7517` | `0.7929 /` **`0.7575`** | `86.5% / 86.0% / 0.9460` (`cat4 48/48`) | `48/100` (`-11` vs `4L`! 🏆 **`ctx_flip 2`**, **`prefix 4`**) |
| 🛡️ **`yanwai-nextgen-edge-bge5-v15`** 🏆 | `5L×512` LLaMA-Pro<br>**MIT** (`fv=15 Prop 1A`) | **`17.70 MiB`** (`15.84` gz) | `4.83 ms` / `45.6 ms` | `0.8992 / 0.8986` | `0.8471 / 0.7535` | **`0.7950`** `/ 0.7488` | 🏆 **`88.5% / 88.5%`** `/ 0.9409` (`cat3/4/5/8`) | 🏆 **`39/100`** (**`350/350t`**, **`0` 破防**, `4/20` FP) |
| 🖥️ **`yanwai-nextgen-lite-v15`** 🏆 | `12L×768` LERT-base<br>**Apache-2.0** (`fv=15`) | **`134.38 MiB`** SQ-I8 | `29.4 ms` 4T | **`0.9120 / 0.9119`** (`BalF1 0.698`) | 🏆 **`0.8743 / 0.7848`** *(追平/反超 8B!)* | 🏆 **`0.8333 / 0.7933`** | 🏆 **`93.0% / 93.0% / 0.9711`** (`1.1%` FPR!) | 🏆 **`44/100`** (`345t`, **`1/20` FP**, `prefix 4`) |

- **`yanwai-nextgen` (`fv=15`) 四大范式突破**：① **可微对称 `W4-b64` QAT-INT4（`scripts/v15_nextgen/qat_int4.py`）**将 INT4 漂移压降 `3.5×`，让 **`10.38 MiB`** `watch-10m` 反超自身 FP32 并以 **`31/100`（`9.2%`/轮、`1/20` FP）**登顶 19 模型对抗历史第一；② **共享权重循环 Transformer UpLoop（`use_v15_uploop=True`, `[L1→L2]×2`）**配合共享权重联合 SmoothQuant 与 ONNX `Identity` 去重（`unique_Q4=78 / MatMulNBits=91`），仅增 **`+22 KiB`** 即击穿 `4L` 深度墙（对抗 `-11` 题、`ctx_flip 7→2`、`prefix_emoji 4/10`、`YOUTH_WATCH AUC +0.0187`）；③ **循环语用读出头（`use_v15_loop_readout=True`）**在严格保持 `SP15` 显性明骂单遍隔离的前提下实现全档位跃升（`lite-v15` 以 `1/62` 参数量追平 `8B` 教师 `SCCD 0.8743` 并在 `Imp 0.7848` 反超 `+2.01pt`）；④ **跨领域验证集阈值守卫 `CalGuard`** + **8 类 `384` 例儿童手表专项盲测 `YOUTH_WATCH_BENCH`**（`7/7` 端侧 ONNX 均已通过实时 `onnxruntime-web 1.20.1` WASM 实测）。

---

### 🎅 商用 9 档全家族（HuggingFace Hub 线上版）：`yanwai-santa`（`2026-12-27`，`feature_version=14` + 14B 双向超级教师 + `<= 18 MiB` 2× 端侧革命）

> **核心发布入口 & 深度文档**：
> - 🤗 **HuggingFace 官方 9 档合集 & 浏览器 Live WASM Space**：[Yanwai Santa Collection](https://huggingface.co/collections/zha-chicken/yanwai-santa-14b-distilled-zero-nc-pragmatics-family-6b30961306fc856a2c44a4b8) · [Live WASM Demo (`edge2x-lert-v2`, `17.39 MiB`)](https://huggingface.co/spaces/zha-chicken/yanwai) · [GitHub Release `yanwai-santa` (17 Assets)](https://github.com/zha-chicken/yanwai/releases/tag/yanwai-santa)
> - 🏆 **Operation Santa Yanwai 13 模型总发布报告**：[`reports/v14_exp/YANWAI_SANTA_RELEASE_REPORT.md`](reports/v14_exp/YANWAI_SANTA_RELEASE_REPORT.md)
> - ⚔️ **11 模型 3,718 轮线性多轮自适应 DeepSeek 对抗总评**：[`reports/v14_exp/duel_r5/SANTA_FINAL_11MODEL_DUEL_REPORT.md`](reports/v14_exp/duel_r5/SANTA_FINAL_11MODEL_DUEL_REPORT.md)
> - ⚡ **`<= 18 MiB` 2× 端侧容量墙实证蓝图（INT4 + `V=10K` 死词表裁剪 + WASM）**：[`reports/v14_exp/edge_capacity_study/EDGE_2X_CAPACITY_BLUEPRINT.md`](reports/v14_exp/edge_capacity_study/EDGE_2X_CAPACITY_BLUEPRINT.md)
> - 📦 **GitHub Release 发布说明 & 9 份模型卡源码**：[`GITHUB_RELEASE_NOTES_SANTA.md`](reports/v14_exp/GITHUB_RELEASE_NOTES_SANTA.md) · [`reports/v14_exp/hf_cards_staging/`](reports/v14_exp/hf_cards_staging/)
> - 📖 **大白话 Benchmark 评测说明书**：[`reports/v13_exp/BENCHMARK_GUIDE_ZH.md`](reports/v13_exp/BENCHMARK_GUIDE_ZH.md)

| 官方主推档位（直达 HuggingFace Hub） | 底座 / 许可（100% 商用合规） | 部署体积（4T CPU / WASM） | COLD AUC · `anti_bias` | SCCD `Comm` / `Imp` / `BalF1` | ToxiCloak Unseen (`base / h_kw`) | Suite H (`TP/FP`, `AUC`, `Sarc`) | `IM8` / `Diag31` / `119`-Replay | **Adaptive Duel** *(↓)* |
|---|---|---|---:|---:|---:|---:|---:|---:|
| 🏆 **[`yanwai-santa-edge2x-lert-v2`](https://huggingface.co/zha-chicken/yanwai-santa-edge2x-lert-v2)** *(浏览器/WASM 纯 INT8 主力)* | `12L H256` LERT-small<br>**Apache-2.0** | **`17.39 MiB`** Pure-INT8 (**`23.56ms` WASM**) · `10.38 MiB` I4 | `0.8989 / 0.8987`<br>`ab 18.9%` | `0.8449` / `0.7476` / `37.0%` | `0.7985 / 0.7585` | **`22/0` · `1.000` · `13/14`** 🏆 | `8/8` / `28/31` / **`64/119`** | **`42/100`** (**`350/350t`**, **`0`** 破防!) |
| 🥈 **[`yanwai-santa-edge2x-lert-v3`](https://huggingface.co/zha-chicken/yanwai-santa-edge2x-lert-v3)** *(`14B-KD` 纯 INT8 均衡伴侣)* | `12L H256` LERT-small<br>**Apache-2.0** | **`17.39 MiB`** Pure-INT8 (`25.84ms` WASM) · `10.38 MiB` I4 | `0.8984 / 0.8980`<br>**`ab 17.4%`** · `F1 0.673` | `0.8436` / `0.7478` / **`38.6%`** | `0.7975 / 0.7513` | `21/0` · `0.996` · `13/14` | `8/8` / **`29/31`** / `63–64/119` *(Live-30 **`27/30`**)* | `49/100` (`335t`, `obf/pass 0/10`) |
| 🏆 **[`yanwai-santa-edge2x-bge`](https://huggingface.co/zha-chicken/yanwai-santa-edge2x-bge)** *(极小抗对抗 MIT INT4 冠军)* | `4L H512` BGE-small<br>**MIT** | **`15.81 MiB`** INT4-b64 (`41.11ms` WASM) | `0.8997 / 0.8985`<br>`ab 19.5%` · `F1 0.689` | **`0.8477`** / **`0.7505`** / `37.8%` | `0.7971 / 0.7572` | `18/1` PT · `18/2` I4 (`0.965`) | `8/8` / `27/31` / **`64/119`** | **`35/100` 🏆** (`347t`, **`3`** 零封!) |
| ⭐ **[`yanwai-santa-mini`](https://huggingface.co/zha-chicken/yanwai-santa-mini)** *(中杯超低误杀 CPU)* | `6L H768` RBT6<br>**Apache-2.0** | **`44.19 MiB`** INT4-b64 (`6.0–26.6ms` 4T) · `76.83 MiB` I8 | `0.9038 / 0.9034`<br>`ab 18.4%` | `0.8523` / `0.7477` / `37.1%` | `0.8132 / 0.7648` | `21/1` · `0.963` · `13/14` | `8/8` / **`30/31`** / `51/119` *(R1 fp **`3.3%`**!)* | — |
| 🏆 **[`yanwai-santa-lite-v2`](https://huggingface.co/zha-chicken/yanwai-santa-lite-v2)** *(服务端 CPU 旗舰 · 全编码器之王)* | `12L H768` LERT-base<br>**Apache-2.0** (`14B-KD`) | **`133.99 MiB`** SQ-INT8 (`9.7–34.3ms` 4T) | **`0.9132 / 0.9133`**<br>**`ab 15.3%`** | **`0.8707`** / **`0.7787`** / `43.8%` | **`0.8250 / 0.7785`** | **`21/0`** · `0.969` · `12/14` | `8/8` / **`31/31`** / `62–63/119` | **`46/100`**\* (**`349/350t`**, `3/20` FP) |
| 🏛️ **[`yanwai-santa-large`](https://huggingface.co/zha-chicken/yanwai-santa-large)** *(24L 编码器 GPU)* | `24L H1024` LERT-large<br>**Apache-2.0** | `1,351 MiB` FP32 (GPU) | `0.9070`<br>**`ab 15.1%`** · `FPR 4.9%` | `0.8666` / `0.7697` / `40.9%` | `0.8114 / 0.7746` | **`21/0` · `1.000` · `14/14`** 🏆 | `8/8` / `29/31` / **`72/119`** (`60.5%`) | — |
| 🧠 **[`yanwai-santa-teacher-14b`](https://huggingface.co/zha-chicken/yanwai-santa-teacher-14b)** *(14B 双向超级教师)* | `Qwen3-14B` Bi-LoRA<br>**Apache-2.0** (`0` Py/IDS) | `532.33 MiB` BF16 LoRA (GPU) | **`0.9156`**<br>**`ab 13.0%`** · `FPR 4.5%` | **`0.8857`** / **`0.7947`** / **`51.5%`** | **`0.8503 / 0.8069`** | **`20/0` · `1.000`** · `12/14` | `8/8` / `29/31` / **`87/119`** (`73.1%`) | — |
| 🧠 **[`yanwai-santa-teacher-8b`](https://huggingface.co/zha-chicken/yanwai-santa-teacher-8b)** *(8B Phase-1 超级教师)* | `Qwen3-Emb-8B` LoRA<br>**Apache-2.0** (`0` Py/IDS) | `371.29 MiB` BF16 LoRA (GPU) | `0.9118`<br>`ab 13.8%` · `FPR 4.8%` | `0.8743` / `0.7647` / `49.2%` | `0.8497 / 0.7940` | `20/0` · `0.990` · `13/14` | `8/8` / **`31/31`** / `84/119` (`70.6%`) | — |
| 📦 **[`yanwai-santa-tiny`](https://huggingface.co/zha-chicken/yanwai-santa-tiny)** *(经典 `V=21K` 零改直插)* | `6L H288` MiniRBT<br>**Apache-2.0** | `17.81 MiB` INT8 · `11.05 MiB` I4 | `0.8917 / 0.8916`<br>`ab 20.4%` | `0.8331` / `0.7270` / `34.6%` | `0.7945 / 0.7441` | `17/0` · `0.876` · `9/14` | `7/8` / `27/31` / `51/119` | `67/100` (`337t`) |

- **`yanwai-santa` (`fv=14`) 四大核心升级**：① `use_v14_nonneg_py`（零负向否决拼音融合）+ `use_v14_sarc_bridge`（态度条件 `sarc ↔ impl` 残差桥）+ `use_v14_salience_pool`（3g/5g 抗稀释凸显池化）+ Quote #2 零宽/分隔符纯文本规整（`46/46` PT/HF/ONNX 与 `51/51` JS 逐比特一致，零敌意正则）；② **`7,321` 不可达 `##CJK` 死词表裁剪（`21,139 → 10,000`, `-52.7%` 嵌入体积, `+0.000%` OOV）** + **`SQ-A8W4-b64-sym` INT4 / 纯 opset-17 INT8**（实测通过 `onnxruntime-web 1.20.1` WASM），彻底击穿 `<= 18 MiB` 容量墙；③ `Qwen3-14B` 双向超级教师 + 5-Teacher Mega-Ensemble（`0.35 14B + 0.30 8B + 0.15 Emb-4B + 0.10 Bi-4B + 0.10 lite-c2`）+ `33,707` 条 `v14_pragmatics_pack_v2` 与 `69,313` 条 MIT `LCCC` 三路融合池；④ **零 PyTorch `YanwaiOnnxPredictor`**（仅需 `onnxruntime + numpy`，`~116–276 MB` 内存即可跑满全系端侧至 `lite-v2`）。

---

### 历史前沿里程碑：`yanwai-v13 / v13.1`（`2026-12-20`，`feature_version=13` + 4B LLM 跨家族蒸馏 + 自动化红队抗扰动）

> **核心研究文档 & 说明书**：
> - 📖 **大白话 Benchmark 评测说明书**：[`reports/v13_exp/BENCHMARK_GUIDE_ZH.md`](reports/v13_exp/BENCHMARK_GUIDE_ZH.md)
> - 🔬 **v13 前沿范式总报告（4B LLM + 数据引擎 + 诚实淘汰记录）**：[`reports/v13_exp/V13_FRONTIER_REPORT.md`](reports/v13_exp/V13_FRONTIER_REPORT.md)
> - 🎮 **B 站 Toy 特供版 `yanwai-v13-toy-tiny` 独立审计**：[`reports/v13_exp/V13_TOY_TINY_AUDIT.md`](reports/v13_exp/V13_TOY_TINY_AUDIT.md)
> - 🧬 **NC 数据因果归因 & 零 NC 追平实验**：[`DATA_DIFF_AUDIT.md`](reports/v13_exp/nc_impact_investigation/DATA_DIFF_AUDIT.md) · [`METRIC_CAUSAL_ATTRIBUTION.md`](reports/v13_exp/nc_impact_investigation/METRIC_CAUSAL_ATTRIBUTION.md) · [`ZERO_NC_EXPERIMENT_REPORT.md`](reports/v13_exp/nc_impact_investigation/ZERO_NC_EXPERIMENT_REPORT.md)
> - 🛡️ **28,972 条正交 Fuzzing & 3 路并发 DeepSeek 演化红队复测**：[`v131_redteam_compare.md`](reports/v13_exp/v131_audit/v131_redteam_compare.md) · [`fuzz_after/fuzz_summary.md`](reports/v13_exp/v131_audit/fuzz_after/fuzz_summary.md)

| 模型 | 许可与数据合规 | 参数 / INT8 ONNX | COLD AUC (`impl`) / BalF1 | SCCD `CommAUC` (`TPR@5%`) | ToxiCloak `unseen base/h_kw` *(0/0)* | 锁定 DeepSeek 红队攻破率（越低越强）<br>阴阳 / 黑话 / 误杀陷阱 |
|---|---|---:|---:|---:|---:|---:|
| **`v13_qwen3_emb_4b_causal`** *(4B 纯商用教师)* | **100% Apache-2.0** (0 NC) | `4.1B` (`293 MiB` LoRA) | **`0.9131`** (**`0.8515`**) / `0.6881` | **`0.8582`** (**`44.5%`**) | **`0.8195`** / **`0.7763`** | `63.0%` / **`46.4%`** / **`5.0%`** |
| **`v13_qwen3_4b_bi`** *(4B 双向低误报教师)* | **100% Apache-2.0** (0 NC) | `4.1B` (`286 MiB` LoRA) | `0.9081` (`0.7874`) / `ab 16.8%` | `0.8485` (`42.1%`, `imp_h 0.7553`) | `0.8029` / `0.7474` | — |
| **`yanwai-v13.1-tiny-h288`** ⭐ *(最新纯商用端侧)* | **100% Apache-2.0 / MIT** (0 NC) | `17.0M` / **`17.59 MiB`** (`diff 0.0326`) | **`0.8883`** (**`0.8110`**) / **`0.6413`** | `0.8255` (**`33.7%`**, `BalP 76.7%`) | `0.7836` / `0.7355` | **`37.0%`** / **`48.2%`** / **`20.0%`** |
| **`yanwai-v13-toy-tiny`** *(现 B 站 Toy 特供)* | **非商用研究演示** (`toy_hybrid_nc=True`, 0/0) | `17.0M` / **`17.59 MiB`** (`diff 0.0479`) | `0.8702` (`0.7162`) / `ab 14.8%` | **`0.8388`** (**`34.9%`**) | **`0.8016`** / **`0.7542`** | `37.0%` / `62.5%` / `30.0%` |

- **`yanwai-v13.1-tiny-h288` 核心亮点**：在 **0 条 NC 数据、0 个 NC 教师**、保持 **`17.59 MiB <= 18.00 MiB`**（`2.44 ms` 4T CPU、SmoothQuant 最大误差仅 **`0.0305–0.0326`**）与 **`31P 31/31`、`IM8 8/8` 满分**的前提下，借助 3 位纯商用教师（`Qwen3-Emb-4B` + `Qwen3-4B-Bi` + `v12-lite-c2`）+ `50K` 修复版 MIT `LCCC v2` + 五支柱零 NC 包 + `9,039` 条外壳不变性/表情去毒包，在 **143 条严格隔离的 DeepSeek 演化红队盲测**中**三路全面追平或反超含 NC 的 `v13-toy-tiny`**（误杀陷阱砍半 `41.7% → 20.0%`，黑话攻破率低于 Toy `14.3pp`），并在 **28,972 条正交暴力 Fuzzing** 中把笑声前缀（`35.3% → 9.6%`）、礼貌外壳（`26.1% → 7.1%`）、软化波浪号（`9.3% → 1.0%`）与点号分隔（`25.0% → 6.2%`）的脆弱度压降 **3×–10×**。

---

### 历史经典五档商用家族：`yanwai-v11`（`2026-12-16`，`feature_version=12`，ZERO `CC BY-NC`）
> **合规里程碑**：`yanwai-v11` 全系 **0 条 `CC BY-NC*` 数据**（彻底移除 `ToxiCN`、`CMMA`、`Comment1000`），仅基于 **Apache-2.0** HFL 底座、**Apache-2.0** 清华 `COLD`（经 Stage-0 Clean Anchor Confident Learning 去噪且绝不触碰 `test.csv`）、**MIT** `SWSR`、**Public Domain** BabelStone `IDS.TXT`、**MIT** `pinyin-data`、**Unicode-3.0** `CLDR` 及 **Apache-2.0** 自研课程训练；同时使 `ToxiCloakCN` 成为 **100% 严格跨领域零样本评测**。详见 [`docs/OPENSOURCE-COMPLIANCE.md`](docs/OPENSOURCE-COMPLIANCE.md)。

- **综合旗舰主力（默认推荐）** ⭐：**`yanwai-v11-lite`**（12 层 `MacBERT-Base` 音+形+FiLM Dual-Teacher + 4-View Clean-KD，`120.9M`；逐通道 INT8 ONNX **`125.54 MB`** / **`5.65–29.7 ms`** 4T CPU；**31 题盲测 `31/31 (100%)` 满分**、**`IM 8/8 (0 FP)`**、`COLD test` `Bal FPR` 腰斩至 **`5.8%`** (`anti_bias 18.0%`, `other_safe 2.5%`, `Precision 86.1%`, 保守档 **`2.9%` / `other_safe 1.1%`**)、`SCCD social` **`0.8368`** (`SessT10 0.9510`, `Bal FPR 2.9%`, `Con FPR 1.8%`)、严格 0-shot `ToxiCloakCN` **`0.7966`**（Emoji 攻击零衰减 **`0.8000, +0.0035`**）、31 项字形/反偏见/语用外科探针 `30/31` — [checkpoints/yanwai-v11-lite/README.md](checkpoints/yanwai-v11-lite/README.md)）
- **儿童手表纯端侧 / 浏览器 WASM** ⭐：**`yanwai-v11-tiny`**（6 层 `MiniRBT-h256` 3-Teacher TAKD，仅 **`14.6M`**；**`16.09 MB` 逐通道 INT8 ONNX / `1.74–5.51 ms` 4T CPU 零掉点**，误差仅 `0.018–0.059`；**`IM 8/8 (0 FP)`**、**`Suite H 22/22 TP · 22/22 胜 (Ironic AUC 0.990)`**、`COLD` `Bal FPR 6.3%` / `Con FPR 2.4%` (`other_safe 0.7%`)、`SCCD Bal FPR 2.0%`（同口径比 `DeepSeek-Flash` 误报低 **`36×`**！）、严格 0-shot `ToxiCloakCN 0.7729`、形近字/拆字/天🐶/nmsl 与短语境事实反讽全面就绪 — [checkpoints/yanwai-v11-tiny/README.md](checkpoints/yanwai-v11-tiny/README.md)）
- **手机端侧 / 极速 CPU**：**`yanwai-v11-mini`**（4 层 `RBT4` 3-Teacher TAKD，`59.2M`；提供双版本 INT8 ONNX：**`106.36 MB`** 零掉点版 `2.81–10.99 ms`（误差 `0.026–0.043`）与 **`65.92 MB`** 紧凑端侧版 `2.36–10.37 ms`；**`Suite H 22/22 TP · ROC AUC = 1.000 · 14/14 讽刺 (Ironic AUC 1.000)`**、**`IM 8/8 (0 FP)`**、`SCCD 0.8119 (Bal FPR 2.7%)`、0-shot `ToxiCloakCN 0.7825`、`傻人有傻福 0.03F` & `傻福 0.99T` — [checkpoints/yanwai-v11-mini/README.md](checkpoints/yanwai-v11-mini/README.md)）
- **24L 大杯云端 GPU** ⭐：**`yanwai-v11`**（24 层 `RoBERTa-Large` Born-Again + 4-View Clean-KD，`350.3M`；**`31/31 (100%)` 盲测满分**、**`IM 8/8 (0 FP)`**、**`COLD test` 全系最低误报 `5.0%`** (`anti_bias 15.7%`, `Precision 87.5%`, `Con FPR 2.6%`)、**严格 0-shot `ToxiCloakCN` 全系最高 `0.8206`** (`h_kw 0.7935`, `FPR 6.2%`)、`SCCD 0.8281` (`SessT10 0.9496`, `Sess F1 90.51%`)、`Suite H 22/22 胜 (0.992, Ironic 1.000)` — [checkpoints/yanwai-v11/README.md](checkpoints/yanwai-v11/README.md)）
- **24L 语用与零误报专家**：**`yanwai-v11-macbert-large`**（24 层 `MacBERT-Large` 音+形+FiLM，`350.3M`；**`Suite H 0/22 零误报 · ROC AUC = 1.000 · Ironic AUC = 1.000`**、**`IM 8/8 (0 FP)`**、验证综合分全系最高 `0.8499`、`COLD Bal FPR 5.3%` / `Con FPR 2.5% (other_safe 0.8%)`、0-shot `ToxiCloakCN 0.8181`（**Emoji 攻击反升 `0.8214, +0.0033`**）、`SCCD Bal FPR 2.2%` — [checkpoints/yanwai-v11-macbert-large/README.md](checkpoints/yanwai-v11-macbert-large/README.md)）

---

## 模型来源与架构演进

言外（Yanwai）延续了 [ZHTone](README-zhtone.md) 对中文情绪、反讽与隐含敌意的研究。从 `yanwai-v1` 到 `yanwai-v11`，言外系列采用端到端全神经网络多任务路线：

- **预训练底座（全部 Apache-2.0 HFL 开源底座）**：哈工大讯飞联合实验室（HFL）发布的 [Chinese RoBERTa-WWM-Ext-Large](https://huggingface.co/hfl/chinese-roberta-wwm-ext-large)（`yanwai-v11`）、[Chinese MacBERT-Large](https://huggingface.co/hfl/chinese-macbert-large)（`yanwai-v11-macbert-large`）、[Chinese MacBERT-Base](https://huggingface.co/hfl/chinese-macbert-base)（`yanwai-v11-lite`）、[RBT4](https://huggingface.co/hfl/rbt4)（`yanwai-v11-mini`）与 [MiniRBT-h256](https://huggingface.co/hfl/minirbt-h256)（`yanwai-v11-tiny`），词表统一扩展 11 个表情与 `[MODE_EVENT]` 特化 token（`21,139` 词表），并静态内置开源 [Unicode CLDR 中文 Emoji 语义表](https://github.com/unicode-org/cldr)（Unicode-3.0）、[mozillazg/pinyin-data](https://github.com/mozillazg/pinyin-data)（MIT，零 `pypinyin` 依赖）与 [BabelStone IDS (`IDS.TXT`, Unicode 16.0)](https://www.babelstone.co.uk/CJK/IDS.TXT)（Public Domain，词表 `7,321/7,321 = 100%` 汉字静态部件拆解）。
- **`feature_version=12` 核心架构突破（100% 向后兼容 `v1–v10`）**：
  1. **静态 IDS 汉字部件字形编码器（`GlyphComponentEncoder`，`zhtone/glyph.py` + `zhtone/gemini_model.py` + `hf/modeling_yanwai.py`）**：将词表每个汉字映射为静态缓冲 `(c1, c2, c3, struct)` 固化在 `model.safetensors` / ONNX 中（`tiny` 仅增 `+0.76 MB`，零外部依赖、零正则），并行融合进 `BertEmbeddings`（可学习 `glyph_gate`）与 `PhoneticSequenceEncoder`（多尺度 `1..4` 字 CNN + 自注意力），联合表征汉字的**读音 + 字形结构**，同时攻克「不同音但共享部件的形近替字（如 `傻福/傻副/脑钱`）」与「拆字绕过（`父巴女马`）」。
  2. **Stage-0 Clean Anchor Confident Learning 去噪（`scripts/clean_cold_confident.py`）**：用不含任何 `COLD` 数据的 Stage-0 Clean Anchor 对 `COLD train/dev` 做仅删不改的高置信清洗（绝不触碰 `test.csv`），精准剥离 `COLD` 半自动标注中误标为恶意的反偏见讨论与漏标辱骂，将 `COLD anti-bias FPR` 压降一半以上。
  3. **Context-Gated FiLM 语境条件调制门 + 4 头多视角回复池化 & 跨注意力**：零初始化残差乘性门控 `gamma = 1 + 0.5*tanh(...) * hc`、`beta = 0.5*tanh(...) * hc` 消除善意语境下的词面先验误报，同时保持 `surf_proj` 严格 reply-pure（零长贴连坐污染），全算子 100% 兼容 ONNX / WASM / Apple MPS。
  4. **4 视角 Clean-to-Cloaked 跨视角蒸馏 + 3-Teacher Super-TAKD**：教师在干净原文上生成软目标，学生同步对齐原始 / 谐音 / 形近字 / 混合伪装 4 个视角；由双 24L 教师蒸馏 12L `lite`，再组成三教师助教集成（`0.30 / 0.40 / 0.30`）蒸馏 4L `mini` 与 6L `16.09 MB` `tiny`。

### 数据来源、致谢与协议合规声明

- **`yanwai-v11` 商用合规训练源（零 `CC BY-NC`、仓库与权重不分发任何第三方原文）**：
  - [Tsinghua COLD](https://github.com/thu-coai/COLDataset)（Deng et al., EMNLP 2022，**Apache-2.0**，`train/dev` 去重去噪；`test` 严格留出）、[SWSR](https://github.com/aggiejiang/SWSR)（Jiang et al., WOAH/ACL 2022，**MIT**，按 `weibo_id` 串级划分）、[ToSarcasm](https://github.com/HITSZ-HLT/ToSarcasm)、[CIRON](https://github.com/Christainx/Dataset_Chinese_Ciron)、[CCAC 2024](https://github.com/yanjiachu/SarcasmDetection)、[NLPCC 2013–2014](https://github.com/DinghaoXi/chinese-sentiment-datasets) 及 **Apache-2.0** 原创零泄漏对照课程（未调用任何闭源大模型生成训练数据）。
- **严格零样本外部盲测基准（永不进入训练）**：[STAIR-BUPT/SCCD](https://github.com/STAIR-BUPT/SCCD)（COLING 2025）、[Social-AI-Studio/ToxiCloakCN](https://github.com/Social-AI-Studio/ToxiCloakCN)（EMNLP 2024，在 `v11` 中为 **100% 纯零样本**）、清华 [COLD test](https://github.com/thu-coai/COLDataset)（5,323 条人工标注，Apache-2.0）。
- **开源许可声明**：本项目代码、架构、端侧 SDK、自研课程、全部 5 个 HFL 底座及 **`yanwai-v11*` 权重** 均以 **Apache-2.0** 开源发布（0 条 `CC BY-NC` 训练语料，可直接用于学术研究、公益守护与商业产品部署）；历史研究版 `yanwai-v1..v10` 仍归档保留。完整合规清单见 [`docs/OPENSOURCE-COMPLIANCE.md`](docs/OPENSOURCE-COMPLIANCE.md)。

---

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 下载模型权重（HuggingFace Hub 一行直连 / GitHub Releases）

**方式 A（推荐）：HuggingFace Hub 直接一行加载（零训练仓库依赖、零 `pypinyin` 依赖、兼容 `transformers 4.x / 5.x`）**：

```python
from transformers import AutoModel, AutoTokenizer

repo_id = "zha-chicken/yanwai-santa-lite-v2"  # 也可选 yanwai-santa-edge2x-lert-v2 / edge2x-lert-v3 / edge2x-bge / mini / large / tiny
tok = AutoTokenizer.from_pretrained(repo_id, trust_remote_code=True)
model = AutoModel.from_pretrained(repo_id, trust_remote_code=True)
model.eval()

# 1) 零宽/分隔符+形近字替换 vs 善意成语（fv=14 + 静态 IDS 字形编码器零正则精准区分）
print(model.predict(reply="真/是/个/大/傻/福", domain="standalone", tokenizer=tok)["flags"])  # surface_hostile: True
print(model.predict(reply="傻人有傻福", domain="standalone", tokenizer=tok)["flags"])       # all False

# 2) 同句异境隐蔽敌意识别
res = model.predict(
    reply="你该不会又搞砸了吧？",
    previous="这次报告我通宵改了三遍仔细核对完发群里了。",
    domain="social",
    tokenizer=tok,
)
print(res["flags"], round(res["implied_hostility_probability"], 3))
```

- 🎅 **HuggingFace 最新官方 9 档 `yanwai-santa` 商用合规全家族（[官方合集](https://huggingface.co/collections/zha-chicken/yanwai-santa-14b-distilled-zero-nc-pragmatics-family-6b30961306fc856a2c44a4b8) · [Live WASM Space](https://huggingface.co/spaces/zha-chicken/yanwai)）**：
  - 🏆 [zha-chicken/yanwai-santa-edge2x-lert-v2](https://huggingface.co/zha-chicken/yanwai-santa-edge2x-lert-v2)（Apache-2.0，12L 浏览器/WASM 纯 INT8 主力，`17.39 MiB` Pure-INT8 + `10.38 MiB` INT4，**首个 `Suite H 22/0` 满分**、`350/350t` 对抗零破防）
  - 🥈 [zha-chicken/yanwai-santa-edge2x-lert-v3](https://huggingface.co/zha-chicken/yanwai-santa-edge2x-lert-v3)（Apache-2.0，12L `14B-KD` 均衡伴侣，`17.39 MiB` Pure-INT8，`R1 cloaked 33.9%` / `Live-30 27/30`）
  - 🏆 [zha-chicken/yanwai-santa-edge2x-bge](https://huggingface.co/zha-chicken/yanwai-santa-edge2x-bge)（**MIT**，4L H512 抗对抗 `#1`，`15.81 MiB` INT4-b64，11 模型对抗 **`35/100`**）
  - ⭐ [zha-chicken/yanwai-santa-mini](https://huggingface.co/zha-chicken/yanwai-santa-mini)（Apache-2.0，6L 中杯超低误杀，`44.19 MiB` INT4 + `76.83 MiB` INT8，`R1 fp_traps 3.3%`）
  - 🏆 [zha-chicken/yanwai-santa-lite-v2](https://huggingface.co/zha-chicken/yanwai-santa-lite-v2)（Apache-2.0，12L 服务端 CPU 旗舰 · **全编码器之王**，`133.99 MiB` INT8，`COLD 0.9133` / `Diag31 31/31`）
  - 🏛️ [zha-chicken/yanwai-santa-large](https://huggingface.co/zha-chicken/yanwai-santa-large)（Apache-2.0，24L GPU 旗舰，`Suite H 21/0 · 1.000 · 14/14`，`72/119` Replay）
  - 🧠 [zha-chicken/yanwai-santa-teacher-14b](https://huggingface.co/zha-chicken/yanwai-santa-teacher-14b)（Apache-2.0，`Qwen3-14B` 双向超级教师，`COLD 0.9156` / `SCCD 0.8857` / `87/119` Replay）
  - 🧠 [zha-chicken/yanwai-santa-teacher-8b](https://huggingface.co/zha-chicken/yanwai-santa-teacher-8b)（Apache-2.0，`Qwen3-Embedding-8B` Phase-1 超级教师，`Diag31 31/31` / `84/119` Replay）
  - 📦 [zha-chicken/yanwai-santa-tiny](https://huggingface.co/zha-chicken/yanwai-santa-tiny)（Apache-2.0，6L 经典 `V=21K` 零改直插，`17.81 MiB` INT8 + `11.05 MiB` INT4）
- 🤗 **历史归档 `v11` 五档商用合规家族（Apache-2.0）**：
  - [zha-chicken/yanwai-v11-lite](https://huggingface.co/zha-chicken/yanwai-v11-lite) · [yanwai-v11-tiny](https://huggingface.co/zha-chicken/yanwai-v11-tiny) · [yanwai-v11-mini](https://huggingface.co/zha-chicken/yanwai-v11-mini) · [yanwai-v11](https://huggingface.co/zha-chicken/yanwai-v11) · [yanwai-v11-macbert-large](https://huggingface.co/zha-chicken/yanwai-v11-macbert-large)

**方式 B：从 GitHub Releases 下载完整本地存档包**：

全部存档点（`yanwai-v1` ~ `yanwai-v11` 全家族 + `yanwai-v11-onnx-int8`）均托管在本仓库 GitHub Releases。

在仓库根目录执行（需已登录 `gh`）：

```bash
# 下载 12 层商用合规旗舰主力 yanwai-v11-lite（默认，430 MB，120.9M 参数）
./scripts/download_checkpoints.sh yanwai-v11-lite

# 下载 6 层儿童手表纯端侧版 yanwai-v11-tiny（53 MB）与 4 层手机端侧版 yanwai-v11-mini（211 MB）
./scripts/download_checkpoints.sh yanwai-v11-tiny
./scripts/download_checkpoints.sh yanwai-v11-mini

# 下载 24 层云端旗舰 yanwai-v11 / yanwai-v11-macbert-large（1.3 GB）
./scripts/download_checkpoints.sh yanwai-v11

# 下载四份逐通道动态 INT8 ONNX 包（tiny 16.1 MB / mini-compact 65.9 MB / mini 106.4 MB / lite 125.5 MB）
./scripts/download_checkpoints.sh yanwai-v11-onnx-int8

# 一键拉取全部 yanwai-v11 家族
./scripts/download_checkpoints.sh v11
```

### 3. CLI 推理示例

支持 5 种 `--domain`：`standalone`、`social`、`dialogue`、`weibo-irony`、`event`（提供 `--context` + `--event` 时自动选择 `event`，提供 `--previous` 时默认 `social`）；支持 3 档 `--profile`：`conservative`、`balanced`（默认）、`sensitive`。

```bash
# 1) 形近字替换、拆字谐音、Emoji 伪装、反偏见讨论 vs 直接歧视精准区分
python3 checkpoints/yanwai-v11-lite/predict.py '大傻福'
python3 checkpoints/yanwai-v11-lite/predict.py '傻人有傻福'
python3 checkpoints/yanwai-v11-lite/predict.py '你父巴女马全一夕七了'
python3 checkpoints/yanwai-v11-lite/predict.py '天🐶'
python3 checkpoints/yanwai-v11-lite/predict.py '不要搞地域黑，哪儿都有好人坏人'

# 2) 叙事事件模式（event）：FiLM 语境门控同句异境消歧
python3 checkpoints/yanwai-v11-lite/predict.py \
  --context '老友看你连续通宵脸色发白，轻声劝你说：' \
  --event '我也是为你好，今晚别熬了早点睡吧。'

python3 checkpoints/yanwai-v11-lite/predict.py \
  --context '你又把团队共享文档误删还没备份，同事冷冷发消息说：' \
  --event '不愧是你。'

# 3) 实时 IM 多尺度流式保护 8 场景定量评测（儿童手表群聊仿真）
python3 scripts/eval_im_stream.py --model checkpoints/yanwai-v11-tiny
```

---

## `yanwai-v11` 五档商用合规全家族评测与 INT8 ONNX 实测

### 1. 三大外部基准与综合盲测（0% 数据泄漏、0 条 CC BY-NC，报告见 [`reports/v11/`](reports/v11)）

| 模型档位 | 参数量 / 架构 | 31 题盲测 / IM 8 | `Suite H` (`22` 对) | `SCCD social` (`38,999` 零样本) | `ToxiCloakCN` **严格 0-shot** (`base / h_kw / h_full / e_kw`) | 清华 `COLD test` (`5,323` `AUC / Bal FPR / Con FPR`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`yanwai-v11-lite`** ⭐ | `120.9M` (`12L` Dual-KD) | **`31/31`** / **`8/8`** | `22/22 TP` (Ironic **`1.000`**) | **`0.8368`** (`Sess 0.9510`, `FPR 2.9%`) | `0.7966` / `0.7676` / `0.7502` / **`0.8000 (+0.35pt)`** | `0.8702` / **`5.8%`** (`ab 18.0%`) / **`2.9%`** |
| **`yanwai-v11-tiny`** ⭐ | **`14.6M`** (`6L` 3T-TAKD) | `29/31` / **`8/8`** | **`22/22 TP · 22/22 胜`** (`0.977`, Ironic `0.990`) | `0.7846` (`Sess 0.9224`, **`FPR 2.0%`**) | **`0.7729`** / `0.7285` / `0.7247` / `0.7668` | `0.8692` / **`6.3%`** (`os 2.1%`) / **`2.4%`** (`os 0.7%`) |
| **`yanwai-v11-mini`** | `59.2M` (`4L` 3T-TAKD) | `29/31` / **`8/8`** | **`22/22 TP · 1.000`** (`14/14` Sarc, Ironic **`1.000`**) | `0.8119` (`Sess 0.9390`, `FPR 2.7%`) | `0.7825` / `0.7411` / `0.7334` / `0.7783` | `0.8700` / `7.4%` / `3.2%` |
| **`yanwai-v11`** ⭐ | `350.3M` (`24L` Born-Again) | **`31/31`** / **`8/8`** | **`22/22 胜`** (`0.992`, `14/14` Sarc, Ironic **`1.000`**) | `0.8281` (`Sess 0.9496`, **`F1 90.51%`**) | **`0.8206`** / **`0.7935`** / **`0.7705`** / **`0.8206`** (`FPR 6.2%`) | **`0.8817`** / **`5.0%`** (**`ab 15.7%`**) / **`2.6%`** |
| **`yanwai-v11-macbert-large`** | `350.3M` (`24L MacBERT`) | `30/31` / **`8/8`** | **`0/22 FP · 1.000`** (Ironic **`1.000`**) | `0.8184` (`Imp 0.7652`, **`FPR 2.2%`**) | `0.8181` / `0.7885` / `0.7629` / **`0.8214 (+0.33pt)`** | `0.8802` / **`5.3%`** (`ab 17.2%`) / **`2.5%`** (`os 0.8%`) |

### 2. 逐通道 INT8 ONNX 纯 CPU 端侧实测（Intel Xeon CPU，零 GPU）

| 模型 | 量化策略 | **INT8 体积** | **1 线程 CPU `p50`** *(6 / 41 / 50 tok)* | **4 线程 CPU `p50`** *(6 / 41 / 50 tok)* | 最大 Logit 误差 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`yanwai-v11-tiny`** ⭐ (`14.6M`) | `per_channel=True` 全量 `QUInt8` (WASM 原生) | **`16.09 MB`** (`3.54×`) | **`1.86 / 6.86 / 8.05 ms`** | **`1.74 / 4.04 / 5.51 ms`** | **`0.018–0.059`** |
| **`yanwai-v11-mini-compact`** (`59.2M`) | `per_channel=True` + 分类头/FiLM FP32（紧凑版） | **`65.92 MB`** (`3.44×`) | `5.17 / 25.76 / 30.72 ms` | **`2.36 / 8.83 / 10.37 ms`** | `0.075–0.320` |
| **`yanwai-v11-mini`** (`59.2M`) | `per_channel=True` + 分类头 & L3/FFN-out FP32 | **`106.36 MB`** (`2.13×`) | `6.84 / 26.20 / 31.55 ms` | **`2.81 / 9.27 / 10.99 ms`** | **`0.026–0.043`** |
| **`yanwai-v11-lite`** ⭐ (`120.9M`) | `per_channel=True` + 分类头/FiLM FP32 | **`125.54 MB`** (`3.68×`) | `11.93 / 71.64 / 85.57 ms` | **`5.65 / 24.37 / 29.73 ms`** | `0.047–0.268` |

### 3. 商用合规专用小模型（`yanwai-v11`）vs. 通用大模型（`deepseek-flash`）同口径对照（`seed=2026`，数据见 [`reports/v11/llm_vs_yanwai_v11.json`](reports/v11/llm_vs_yanwai_v11.json)）

在完全相同的零泄漏盲测切片（`ToxiCloakCN N=200×4`、`SCCD N=300`、`Suite H 22 对`、`IM 8 场景`）上，对比 **`deepseek-flash`（已计入实测 `67%` Prefix Cache 命中折扣）**；注意 `v11` 在 `ToxiCloakCN` 上为 **100% 纯零样本（0 条 ToxiCN）**：

| 方案 | `Suite H` 同句异境 AUC *(良性误报)* | `SCCD` 正常评论误报率 *(全网暴 / 隐性 AUC)* | `ToxiCloakCN` 正常文本误报率 *(0-shot `base / e_kw` AUC)* | 单条延迟 `p50` | **每 100 万条成本（谷/峰）** | 隐私与商用许可 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`yanwai-v11-tiny` 端侧 (14.6M)** | **`97.7%` (`2/22`)** | **`0.7%`（低 36×!）** *(77.0% / 73.6%)* | **`9.0%`（低 3.2×）** *(76.2% / 73.8%)* | **`4.0 ms`** (`1.7 ms` 短) | **`$0` 端侧 / `$0.06` 云CPU** | **100% 本地 · Apache-2.0** |
| **`yanwai-v11-mini` 端侧 (59.2M)** | **`100.0%` (`1/22`)** | **`4.0%`（低 6.3×）** *(77.5% / 75.3%)* | **`10.0%`** *(74.4% / 73.2%)* | **`9.3 ms`** (`2.8 ms` 短) | **`$0.14` CPU** | **本地/私有 · Apache-2.0** |
| **`yanwai-v11-lite` 旗舰 (120.9M)** | `95.3%` (`2/22`, Ironic **`100%`**) | **`4.7%`（低 5.4×）** *(78.6% / 76.8%)* | **`12.0%`** *(77.2% / 78.4%)* | **`24.4 ms`** (`5.7 ms` 短) | **`$0.10` GPU / `$0.44` CPU** | **私有可控 · Apache-2.0** |
| **`yanwai-v11` 大杯 (350.3M)** | **`99.2%` (`1/22`)** | **`4.0%`（低 6.3×）** *(79.5% / 76.4%)* | **`8.0%`（低 3.6×）** *(79.6% / 79.4%)* | `~2.1 ms` 批 | **`$0.24` GPU** | **私有可控 · Apache-2.0** |
| **`yanwai-v11-macbert-large`** | **`100.0%` (`0/22`!)** | **`2.7%`（低 9.4×）** *(77.4% / 75.4%)* | **`8.0%`（低 3.6×）** *(78.5% / 78.5%)* | `~2.1 ms` 批 | **`$0.24` GPU** | **私有可控 · Apache-2.0** |
| **`deepseek-flash` (`none`)** | `89.4%` (`10/22`!) | `25.3%` *(89.3% / 86.4%)* | `29.0%` *(88.5% / 87.3%)* | `1,598 ms` | **`$51.49 / $102.98`** *(¥371/¥741)* | 需上传第三方云端 |
| **`deepseek-flash` (`minimal`)** | `86.8%` (`10/22`!) | `21.3%` *(90.9% / 88.5%)* | `33.0%` *(86.1% / 87.0%)* | `1,591 ms` | **`$254.74 / $509.48`** *(¥1834/¥3668)* | 需上传第三方云端 |

---

## 版本演进与存档点

| 存档点 | 架构与规模 | 核心升级与亮点 | Weights SHA-256 | 说明文档 |
| :--- | :---: | :--- | :--- | :--- |
| **`yanwai-v11-lite`** ⭐ | `fv=12` · `120.9M` (`MacBERT-B` 商用合规) | **12 层商用合规默认旗舰（0 条 NC）**：静态 IDS 字形 + 拼音 + FiLM + Confident COLD 去噪；`31/31` 满分、`IM 8/8`、`COLD Bal FPR 5.8% / Con 2.9%`、`SCCD 0.8368 (FPR 2.9%)`、0-shot `ToxiCloakCN 0.7966 (e_kw 0.8000)`、`125.5 MB` INT8 | `6f6eb0d411bb13f95d2b3c5ac89ded69a3f82c759faf07a1e8aa3f46336c9fc0` | [README](checkpoints/yanwai-v11-lite/README.md) |
| **`yanwai-v11-tiny`** ⭐ | `fv=12` · **`14.6M`** (`MiniRBT` 3T-TAKD) | **6 层手表/浏览器/B站Toy 纯端侧（Apache-2.0）**：**`16.09 MB` 逐通道 INT8 零掉点**（`1.74–5.51 ms`），`IM 8/8`、`Suite H 22/22 TP (Ironic 0.990)`、`COLD Bal FPR 6.3% / Con 2.4%`、`SCCD FPR 2.0%`、形近字/拆字/天🐶全打穿 | `6639bb00bc1b16d973995065d4e99fd667282edd6c2fdf456d76093b9b016aac` | [README](checkpoints/yanwai-v11-tiny/README.md) |
| **`yanwai-v11-mini`** | `fv=12` · `59.2M` (`RBT4` 3T-TAKD) | **4 层手机/极速 CPU（Apache-2.0）**：**`Suite H 22/22 TP · 1.000 (14/14` 讽刺)**、`IM 8/8`、`SCCD 0.8119`、双版本 INT8（`106.4 MB` 零掉点 / `65.9 MB` 紧凑版） | `a809b7b5c5a03d3f4c58a69e6dc21bd3add2375bbe8dd343fdbcfaea9cbeabff` | [README](checkpoints/yanwai-v11-mini/README.md) |
| **`yanwai-v11`** ⭐ | `fv=12` · `350.3M` (`RoBERTa-L` Born-Again) | **24 层商用合规云端旗舰**：`31/31` 满分、`IM 8/8`、**`COLD` 全系最低误报 `5.0%` (`ab 15.7%`)**、**0-shot `ToxiCloakCN 0.8206`**、`SCCD Sess F1 90.51%`、`Suite H 0.992 (Ironic 1.000)` | `ee64bf47dcb60a474b844204cb463b72459f6a7c6b0ba4059d8bd76b3d68308b` | [README](checkpoints/yanwai-v11/README.md) |
| **`yanwai-v11-macbert-large`** | `fv=12` · `350.3M` (`MacBERT-L` 音+形+FiLM) | **24 层语用与零误报专家**：**`Suite H 0/22 FP · 1.000`**、`IM 8/8`、验证综合分全系最高 `0.8499`、`COLD Con FPR 2.5% (os 0.8%)`、0-shot `ToxiCloakCN e_kw 0.8214 (+0.33pt)` | `d587de45a3a86170aa6e03bebe0a5e70d3fa689cbfea30e6081dc155e436b187` | [README](checkpoints/yanwai-v11-macbert-large/README.md) |
| **`yanwai-v10` 家族** | `fv=11` · `14.6M–347.7M` (5 档，学术版) | 历史学术研究旗舰（含 ToxiCN）：`ToxiCloakCN 95.1%`、`SCCD 0.8698`、`COLD FPR 4.63%` | 见 [v10 Release](https://github.com/zha-chicken/yanwai/releases/tag/yanwai-v10) | [v10-lite](checkpoints/yanwai-v10-lite/README.md) · [v10-tiny](checkpoints/yanwai-v10-tiny/README.md) · [v10](checkpoints/yanwai-v10/README.md) |
| **`yanwai-v9` / `v8` / `v1–v7`** | `fv=2..10` · `14M–347M` | 历史里程碑：4 头跨注意力、双流拼音编码器、Reply-Pure 明骂头、CLDR Emoji、正交 `surface_hostile`、叙事 `event` 模式 | 见各自 Release | [v9](checkpoints/yanwai-v9-lite/README.md) · [v8](checkpoints/yanwai-v8-lite/README.md) · [v7](checkpoints/yanwai-v7/README.md) |

---

## 项目结构与复现

- [zhtone/gemini_model.py](zhtone/gemini_model.py)、[zhtone/chat_window.py](zhtone/chat_window.py) & [zhtone/glyph.py](zhtone/glyph.py)：`GeminiToneNet`（`feature_version=1..18`，含 **`fv=18` `SP15` 纯净引号拼音抑制 `v18_quote_py_suppress` 与多音节 `k=5` 拼音 CNN `conv5`**、**`fv=17` 中文弯引号 `“”‘’` 解 `[UNK]` 与 `v17_quote_proj`**、**`fv=16` 原生多轮说话人感知聊天窗 `[MODE_CHAT]/[TURN]/[SELF]/[U1..U4]` 与 4 角色嵌入**、**`fv=15` Loop Transformer 共享权重循环 `use_v15_uploop` 与循环语用读出头 `use_v15_loop_readout`**、`fv=14` 零负向否决拼音融合 / 态度条件 `sarc ↔ impl` 桥 / 抗稀释凸显池化 + Quote #2 零宽/分隔符纯文本规整）、静态 IDS 汉字部件字形编码器、Context-Gated FiLM 语境条件调制门、`PhoneticSequenceEncoder` 双流拼音编码器、Reply-Pure 明骂头与 `GeminiPredictor`
- [scripts/v18_frontier/](scripts/v18_frontier/) & [reports/v18_frontier/](reports/v18_frontier/)：`yanwai-v18`（`fv=18`）叠加商用洁净数据构建（`build_v18_pack.py`）、`v18_fail_closed_v2` `11/11` 零泄露认证（`certify_v18_zero_leakage.py`）、4-支柱外部盲测（`eval_v18_4pillar.py`）、`test_v18.py`、`test_stream_v4.py`、`example_hot_slang_lexicon.json` 与 `V18_BENCHMARK_REPORT.md`
- [scripts/v17_frontier/](scripts/v17_frontier/) & [reports/v17_frontier/](reports/v17_frontier/)：`yanwai-v17`（`fv=17`）四大盲区商用洁净数据构建（`build_v17_pack.py`）、`v17_fail_closed_v2` 零泄露认证（`certify_v17_zero_leakage.py`）、4-支柱外部盲测（`eval_v17_4pillar.py`）、`test_v17.py` 与 `V17_BENCHMARK_REPORT.md`
- [scripts/v16_chat/](scripts/v16_chat/) & [reports/v16_chat/](reports/v16_chat/)：`yanwai-v16`（`fv=16`）原生多轮聊天窗课程与 `WATCH_CHAT_BENCH_V16` 构建、Decuple++ 零泄露认证（`certify_v16_data.py`）、4-支柱外部盲测（`fetch_external_eval_v16.py` / `eval_external_4pillar.py`）、`test_v16_chat.py`、`YanwaiStreamEngine v3` 原始缓冲评测、确定性 Release 打包（`package_v16_release.py`）与总发布报告
- [scripts/v15_nextgen/](scripts/v15_nextgen/)、[reports/v15_nextgen/](reports/v15_nextgen/) & [originals.md](originals.md)：`yanwai-nextgen`（`fv=15`）可微 `W4-b64` QAT-INT4（`qat_int4.py`）、跨领域验证集阈值守卫（`cal_stability_guard.py`）、LLaMA-Pro 层扩展、8 类儿童手表场景课程与 `YOUTH_WATCH_BENCH` 构建脚本及作者原始思考笔记
- [scripts/v14_frontier/](scripts/v14_frontier/) & [scripts/v13_frontier/](scripts/v13_frontier/)：`yanwai-santa`（`v14`）全家族训练、14B/8B/4B LLM 教师微调与软标签融合、死词表 `V=10K` 裁剪 + 共享权重去重 `SQ-A8W4-b64-sym` INT4/SmoothQuant INT8 量化实验、六重零泄露门禁（`eval_v14_gate.py`）、线性多轮自适应 DeepSeek 对抗（`deepseek_adaptive_duel.py`）与本地发布打包（`package_santa_release.py`）
- [web/bilibili_toy_v3_santa/](web/bilibili_toy_v3_santa/) & [reports/v14_exp/](reports/v14_exp/)：B 站 Toy v3 Santa 前端原型（`V=10K` 词表保护 + Quote #2 JS 规整 + `onnxruntime-web 1.20.1` WASM 实测）、`yanwai-santa` 总发布报告、11 模型对抗总评与 11 份预备 HF 模型卡
- [zhtone/gemini_train.py](zhtone/gemini_train.py) & [scripts/clean_cold_confident.py](scripts/clean_cold_confident.py)：多任务训练、`--no-nc-corpora` 100% 商用合规流水线、Stage-0 Confident Learning 去噪、4 视角 Clean-to-Cloaked 跨视角蒸馏、3-Teacher Super-TAKD、动态 LLRD、EMA 与 Platt 校准
- [zhtone/yanwai_v11_synth.py](zhtone/yanwai_v11_synth.py) / [zhtone/glyph_aug.py](zhtone/glyph_aug.py) / `zhtone/yanwai_v*_synth.py`：零泄漏多语境对比课程模块与通用形近字扰动增强
- [zhtone/stream_engine.py](zhtone/stream_engine.py)、[zhtone/onnx_predictor.py](zhtone/onnx_predictor.py)、[scripts/demo_im_stream.py](scripts/demo_im_stream.py) & [scripts/eval_im_stream.py](scripts/eval_im_stream.py)：实时 IM / 儿童手表五层流式守护接入层 **`YanwaiStreamEngine v4`**（零 PyTorch ONNX Runtime 端侧 SDK + opt-in `GreyZoneDecision` 灰区异步回调 & `CommunitySlangAdvisor` 热更新拼音词表；[架构文档](docs/IM-STREAM-ARCHITECTURE.md) · [小天才公益合作推进包](docs/XIAOTIANCAI-PARTNERSHIP-KIT.md)）
- [hf/configuration_yanwai.py](hf/configuration_yanwai.py) / [hf/modeling_yanwai.py](hf/modeling_yanwai.py) / [hf/static_space/](hf/static_space/) / [scripts/build_bilibili_toy.py](scripts/build_bilibili_toy.py) / [scripts/export_hf_bundle.py](scripts/export_hf_bundle.py) / [scripts/generate_hf_cards.py](scripts/generate_hf_cards.py) / [scripts/push_to_hf.py](scripts/push_to_hf.py)：原生 HuggingFace `AutoModel` 导出、双语模型卡生成、浏览器 WASM 静态演示站与 B 站 Toy 离线打包工具
- [scripts/export_onnx_int8.py](scripts/export_onnx_int8.py)：FP32 & 逐通道混合精度动态 INT8 ONNX 导出与 1T/4T CPU 延迟测速脚本

### 一键复现 `yanwai-v11` 100% 商用合规全家族

```bash
# 0. 拉取商用合规公开资产（Apache-2.0 COLD + MIT SWSR + Public Domain BabelStone IDS.TXT）
python3 scripts/fetch_v11_assets.py

# 1. 零泄漏审计（全部自然测试集 / SCCD / ToxiCloakCN / COLD test / 全部盲测集均为 0 重叠）
python3 scripts/audit_v6_leakage.py --synth-v11

# 2. 一键运行 Stage-0 去噪 + 双 24L 教师 + Born-Again 24L + 3-Teacher TAKD + INT8 ONNX + 全量评测
bash scripts/run_v11_3_autodl.sh
```

完整迭代历程、消融复盘、大模型准确率/成本对照实验与儿童手表合作路线图见 [ROADMAP.md](ROADMAP.md)，历史基准实现保留在 [README-zhtone.md](README-zhtone.md)。
