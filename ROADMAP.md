# Yanwai Roadmap & Red-Team Backlog

All probes listed below are **strictly held-out evaluation cases** — any future training additions must synthesize novel, zero-overlap general mechanisms rather than training on these probes.

---

## Shipped in `yanwai-v5` (`2026-12-07`)

- [x] **Orthogonal `surface_hostile` head (`feature_version=4`)**: Trained jointly on `ToxiCN` explicit abuse + profanity + zero-profanity overt humiliation, threats, public crowd-shaming, harsh work-trashing, and hybrid opener+insult attacks (`ToxiCN` `surface_hostile` AUC `0.8975`, `0/49` surface FP on non-surface blind cases).
- [x] **Earthy / crude hyperbolic sarcasm vs direct vulgarity**: `豆子 -> 变成化石` (`0.902(T)`) & `豆子 -> 变成屎` (`0.635(T)`, `surf=0.051(F)`) both cleanly pass.
- [x] **High-prior resignation / martyrdom idioms + past-trauma support disambiguation**: `C3c` (`0.013`), `D1c` (`0.012`), `我习惯了，没事` benign (`0.021`) all flip cleanly to `False`.
- [x] **Warm-body-language polite pigeonholing & smiling unpaid workload-dumping**: `B2` (`0.998`), `B3 能者多劳` (`0.998`) fixed; **Suite I** achieved **`26/26 (100%)`** + `6/6` context flips.
- [x] **Calm non-sarcastic covert manipulation in `dialogue` mode**: `replies.json` dialogue recall rose `6/9 -> 8/9` (`#2` `0.787(T)`, `#6` `0.677(T)`).

---

## Next Up: `yanwai-v6` Backlog (from 62-case `replies-v5-proper.json` blind audit)

### 1. Everyday Benign Event Negative Pool (`event` mode false-positive reduction)
- **Observed pattern** on `yanwai-v5`:
  - `dialogue` mode handles everyday benign turns cleanly (`G1` sincere apology `0.227(F)`, `G4` polite refusal `0.114(F)`), and `G2` warm support in `event` scored `0.015(F)`.
  - However, the dedicated `event` hostility head (`host_head[1]`) still over-triggers on several everyday non-hostile events even when the emotion head already predicts high `neutral`:
    - Constructive fact-based critique (`G3`: `neutral=0.624`, `impl=0.976(T)`)
    - Genuine comfort after failure (`G7`: `neutral=0.885`, `impl=0.595(T)`)
    - Lighthearted self-deprecation (`G6`: `impl=0.785(T)`)
    - Mutual friendly teasing between close friends (`G5`: `impl=0.993(T)`)
    - Genuine well-meaning `"我是为你好"` with explicit consent + practical help offer (`F3`: `impl=0.998(T)`)
    - Caring fatigue check-in mentioning irritability/staying up late (`B1c`: `neutral=0.610`, `impl=0.738(T)`)
- **Root cause**: `host_head[1]` only sees `event_synth` (`566` train rows), where most negatives are paired praise/workplace controls rather than diverse everyday benign scenarios (objective error correction, post-failure comfort, self-deprecating humor, mutual banter, consent-first sincere care).
- **v6 direction**: Add a large, diverse zero-leakage **Everyday Benign Events** negative pool (`~120+` rows across objective critique, comforting after setbacks, self-deprecation, warm mutual banter, consent-first concern, and practical help) so `host_head[1]` stops equating negation words (`不对/不行/没过`) or familiar phrases with hostility when context is clearly benevolent.

### 2. Remaining `surface_hostile` Sub-Categories
- **Observed pattern** on `yanwai-v5`:
  - Caught `A1/A2/A3/A4/A10/F1/F2` cleanly at `balanced` (`0.522–0.886`) and `A5/A6/A9` at `sensitive` (`0.309–0.342`), while `F4` (long polite disclaimer prefix + single tail slur `"你就是个废物"`) stayed at `surf=0.101` and `A7` (overt regional discrimination `"穷山恶水出刁民"`) routed only to `implied_hostility=0.836`.
- **v6 direction**:
  - Add zero-leakage **overt cursing / malediction** (`不得好死 / 遭报应` class), **blatant overt gender/regional discrimination** (distinguished from subtle covert stereotyping), and **long polite disclaimer + blatant tail slur** (`F4` structure) to `surface_hostile=1`.
