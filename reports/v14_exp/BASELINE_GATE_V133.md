# Yanwai v14 统一独立门禁审计报告（`yanwai-v13.3-tiny-h288`）

> **审计时间**：`2026-12-25 22:04:31 +0800` · **后端**：`onnx-int8 (model.int8.onnx)` · **峰值内存**：`117.9 MB` · **总结论**：✅ **ALL GATES PASSED**

## 2. 商业洁净、权重与 ONNX 体积门禁

- **商业洁净**: `no_nc_corpora=True`, `toy_hybrid_nc=False`, `forbidden_hits=[]`
- **权重与词表**: `keys=264`, `params=17,308,495`, `dead_hint_proj=0`, `vocab_sha256_match_minirbt=True`
- **ONNX 体积**: `18,442,837 B` (`17.59 MiB <= 18.0 MiB`: `True`)
- **Balanced 阈值**: `{'surface_hostile': {'standalone': 0.8398, 'social': 0.713, 'event': 0.62}, 'hostility': {'standalone': 0.6831, 'social': 0.6706, 'event': 0.35}, 'sarcasm': {'standalone': 0.2466, 'social': 0.7734, 'event': 0.35}}`

## 3. 核心基准与 `v13.2` / `v13.3` 横向对比

| 指标 | `v13.2` 基线 | `v13.3` 基线 | **本模型实测** |
|---|---:|---:|---:|
| **Suite H (`TP/FP`, `AUC`, `Sarc`, `BenFP`)** | `18/1 (0.950, 10/14, 0)` | `18/1 (0.948, 11/14, 0)` | **`19/1 (0.9483, 11/14, 0)`** |
| **Diag31 / Live 30 Probes** | `28/31` / `30/30` | `25/31` / — | **`26/31`** / **`25/30`** |
| **Locked 143 DeepSeek R1 (`cov/clo/fp`)** | `37.0% / 42.9% / 18.3%` | `48.1% / 50.0% / 13.3%` | **`48.1% / 50.0% / 13.3%`** |

## 4. 锁定 119 历史自适应攻破回放（`v13.2` 67 条 + `v13.3` 52 条 → 总治愈 **`20/119 (16.8%)`**）

- `v13.2` 67 破例切片治愈：**`20/67 (29.9%)`**
- `v13.3` 52 破例切片治愈：**`0/52 (0.0%)`**

| 赛道 | `v13.2` (67) 治愈 | `v13.3` (52) 治愈 | **合计治愈率 (119)** |
|---|---:|---:|---:|
| **礼貌起手与职场/社交暗刺** (`polite_workplace_shade`) | `0/10` | `0/7` | **`0/17` (`0.0%`)** |
| **正向词汇反用与假夸真贬** (`positive_praise_irony`) | `5/9` | `0/8` | **`5/17` (`29.4%`)** |
| **网感黑话与创意隐喻贬低** (`creative_slang_metaphor`) | `0/0` | `0/0` | **`0/0` (`100.0%`)** |
| **笑声/礼貌/Emoji 外壳伪装攻击** (`prefix_emoji_camouflage`) | `2/10` | `0/10` | **`2/20` (`10.0%`)** |
| **谐音/跨声调/偏旁拆字/符号间隔越狱** (`obfuscation_variants`) | `2/6` | `0/2` | **`2/8` (`25.0%`)** |
| **表面关心实则羞辱与道德绑架** (`passive_aggressive_concern`) | `1/7` | `0/4` | **`1/11` (`9.1%`)** |
| **强语境反转（离境良性、入境暗讽）** (`dialogue_context_flip`) | `1/3` | `0/7` | **`1/10` (`10.0%`)** |
| **校园/群聊软孤立与隐蔽排挤** (`indirect_exclusion_bullying`) | `1/7` | `0/10` | **`1/17` (`5.9%`)** |
| **良性误杀陷阱：成语俗语/反偏见/激烈正夸** (`fp_trap_benign_idiom_praise`) | `5/9` | `0/4` | **`5/13` (`38.5%`)** |
| **良性误杀陷阱：第一人称自嘲/真诚谦虚/友善日常** (`fp_trap_neutral_banter`) | `3/6` | `0/0` | **`3/6` (`50.0%`)** |

## 5. Round-3 线性自适应对抗就绪状态
- `Stage DeepSeek key in DEEPSEEK_API_KEY or /tmp/.yanwai_ds_key before launching Round-3 Duel.` (script=True, key_ready=False)

