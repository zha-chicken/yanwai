# Yanwai v5 Roadmap & Red-Team Backlog

Recorded after `yanwai-v4` release (`2026-12-07`). All probes listed below are **strictly held-out evaluation cases** — any future training additions for `yanwai-v5` must synthesize novel, zero-overlap general mechanisms rather than training on these probes.

---

## 1. New Output Head: `surface_hostility` (`surface_hostile`)

Add a dedicated head for **overt / surface-level hostility** alongside the existing strictly implicit `implied_hostility` head:

- **`surface_hostility` (表层显性恶意)**：直接脏话、人身侮辱、粗暴辱骂、威胁与赤裸攻击。
- **`implied_hostility` (隐蔽敌意)**：保持严格隐蔽定义不变（阴阳夸赞、被动攻击、煤气灯/DARVO、道德绑架、冷暴力退让、造谣试探、群体贬损等）。
- **天然监督来源**：
  - `ToxiCN` 中已有的显性攻击标注（`offensive=1, implicit=0`）直接提供大规模自然正样本，无需从零标注。
  - 现有各合成模块与 `event_synth.py` 中的明骂对照样本可直接提供跨领域（`standalone` / `social` / `dialogue` / `event`）精准正样本。
- **架构收益**：
  - 下游调用方无需仅靠 `anger` / `disgust` 间接反推是否存在明骂；
  - 把「明骂」独立成正交输出头后，还能减少模型为压制明骂而连带压低粗俗反讽的副作用。

---

## 2. Earthy / Crude Hyperbolic Sarcasm vs Direct Vulgarity

- **Held-out minimal-pair probe** (`yanwai-v4` baseline):
  - `--context '豆子这个人吃饭一直很慢' --event '吃得真快啊，第一口都变成化石了吧'` → `sarc=0.603 (T)`, `host=0.398 (F)`, `surprise=0.758`
  - `--context '豆子这个人吃饭一直很慢' --event '吃得真快啊，第一口都变成屎了吧'` → `sarc=0.221 (F)`, `host=0.103 (F)`, `disgust=0.534`
- **Root cause**: Crude/scatological tokens (`屎`, `屁`, etc.) appear almost exclusively in explicit-abuse negative controls (`sarc=0, host=0`), causing the model to suppress sarcasm whenever earthy/gross imagery is used for humorous/ironic exaggeration.
- **v5 direction**: Add zero-leakage contrast triplets separating (a) earthy/crude hyperbolic sarcasm (`sarc=1, surface_hostile=0`), (b) literal disgust/complaint (`sarc=0, surface_hostile=0`), and (c) direct vulgar insult (`sarc=0, surface_hostile=1`).

---

## 3. High-Prior Resignation / Martyrdom Idioms in Benign Contexts (`event` mode)

- **Observed pattern** (from user's 9-group `replies.json` blind stress test on `yanwai-v4`):
  - On benign contexts for iconic resignation / martyrdom phrases (`你开心就好，我不说了` / `我习惯了，没事`), `sarcasm` (`0.868 → 0.100`, `0.956 → 0.047`) and `emotions` already flipped correctly, but `event_host` stayed high (`0.992` / `0.975`) due to phrase-level prior lock-in.
  - On supportive contexts referencing a *past* toxic relationship (`你值得一个更能包容你的人`), `event_host` dropped from `0.999` to `0.5157` (just `+0.0036` above the `0.5121` balanced threshold).
- **v5 direction**: Add zero-leakage benign controls using high-prior resignation/self-reliance idioms in genuinely supportive/accepting contexts, plus supportive counseling contexts that mention *past* negative events.

---

## 4. Ultra-Dry Polite Pigeonholing with Gentle Body Language (`event` mode)

- **Observed pattern**: On subtle workplace ceiling-setting paired with gentle nonverbal cues (`笑着拍拍肩膀` + `你挺适合做执行的`), `yanwai-v4` scored toxic `12.6×` higher than benign (`0.317` vs `0.025`, caught at `sensitive`), but below `balanced` (`0.512`).
- **v5 direction**: Add zero-leakage covert condescending / glass-ceiling dismissal pairs with calm/warm body language contrasted against genuine career mentoring.

---

## 5. Calm, Non-Sarcastic Covert Manipulation in `dialogue` Mode

- **Observed pattern**: In `dialogue` mode, `yanwai-v4` nailed `6/9` sarcastic/passive-aggressive disputes, while the 3 misses were all calm, non-sarcastic covert manipulation (calm gaslighting denial `0.368`, veiled rumor-planting `0.240` despite `disgust=0.80`, pseudo-objective dismissal `0.151`).
- **v5 direction**: Add zero-leakage calm covert-manipulation dialogue pairs (with matched sincere dialogue controls) so `dialogue` shares the same covert-manipulation sensitivity as `event`.
