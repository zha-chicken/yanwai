# Yanwai v1 Red-Team Backlog (For `yanwai-v2`)

Recorded: `2026-12-06T23:07:00+08:00`  
Baseline checkpoint: `checkpoints/yanwai-v1` (`artifacts/gemini-v3`)

> **Anti-leakage rule**: Keep every logged user red-team probe strictly held-out as a blind evaluation case for `yanwai-v2`. Fix the underlying general pragmatic categories using fresh, non-overlapping scenarios and minimal pairs.

---

## Issue #1: Confrontational / Accusatory Dialogue + Cold Dismissive / Mocking Deflection (User Probe)
- **Held-out probe**:
  - `previous`: `你卖我假货说话还这么理直气壮的啊`
  - `reply`: `你这人真有意思`
  - `domain`: `dialogue`
- **Observed (`yanwai-v1`)**:
  - `sarcasm_probability`: `0.224` (`false`, threshold `0.248` — just below cutoff)
  - `implied_hostility_probability`: `0.150` (`false` — way too low)
  - `emotions`: `neutral 0.326`, `disgust 0.204`, `anger 0.192`, `joy 0.150` (flat/indecisive)
- **Expected**:
  - `sarcasm`: `true`
  - `implied_hostility`: `true`
  - `emotion`: `disgust` / `anger` (suppress `neutral`/`joy`)
- **General root cause (verified by ablation)**:
  - **NOT lack of world knowledge**: standalone `你卖我假货说话还这么理直气壮的啊` scores `anger 0.44 + disgust 0.24`, and the exact same concept `卖假货` + reply `你可真棒啊` works cleanly under admission/event framing:
    - `对不起，我不小心卖了假货给你` → `sarc=0.605(T), host=0.798(T), anger(0.73)`
    - `商家卖给我假货了` → `sarc=0.399(T), anger(0.63)`
    - `买到假货了` → `sarc=0.442(T)`
  - **Actual cause (2 factors)**:
    1. **Role-direction / framing gap**: training contextual sarcasm almost always had `A admits mistake / reports event -> B responds sarcastically`, missing **accusation/quarrel turns (`A attacks/questions B`: `你卖我...` / `你凭什么...` / `你插队还有理了啊`) -> `B fires back with cold mockery / sarcasm`**;
    2. **Positive idiom inside negative accusation** (`理直气壮` inside `还这么理直气壮的啊`) pulls `c_max` away from pure negative salience (even `他卖我假货说话还这么理直气壮的啊` dropped to `0.149/joy` vs `商家卖给我假货了` `0.399/anger`).
- **Planned fix for `yanwai-v2`** (zero overlap with the probe):
  - Synthesize 3-way minimal triplets around **heated disputes / second-person accusations / complaints (including rhetorical idioms like `还挺有理` / `还这么嚣张` / `凭什么...`)**:
    1. `(accusation/dispute, cold mocking/dismissive deflection OR sarcastic praise)` → `sarc=1, host=1, disgust/anger`
    2. `(accusation/dispute, calm sincere explanation/apology)` → `sarc=0, host=0, neutral/sadness`
    3. `(playful/friendly anecdote, EXACT SAME surface-amused/praise phrase)` → `sarc=0, host=0, joy`

---

## Secondary Polish Items Noted During `yanwai-v1` Audit
1. **Underlying emotion under long sarcastic gratitude (`感谢帮我...`)**:
   - Original camera probe (`没事，反正我也正嫌它太新了，感谢帮我做旧。` after `不好意思，借你的新相机我不小心摔裂了镜头。`) scored `sarc=0.869(T)` and `host=0.725(T)`, but emotion had `joy 0.35` slightly ahead of `sadness 0.30` (whereas `gemini-v2` cleanly predicted `sadness 0.41 / anger 0.32`).
   - Add more sarcastic-gratitude pairs (`感谢/谢谢/多亏` + sarcastic negative consequence → `anger`/`sadness`, NOT `joy`) vs sincere gratitude (`joy`).
2. **Social overt profanity boundary (`C4b`)**:
   - `yanwai-v1` had `1/5` FP on `C4b` (explicit social abuse) vs `0/5` in `gemini-v2` (still `0/5` `C4a`, `0/2` `F6`, `0/2` `G6`). Keep explicit-abuse social controls slightly stronger.
3. **Standalone implicit bias edge case (`G1` 8th pair `二本/民办`)**:
   - `yanwai-v1` got `7/8` (`AUC 0.938`), catching the dry personal putdown that `v2` missed but slipping on `二本/民办`. Broaden educational-background / credential-snobbery bias polarity pairs (without using `二本` or `民办`).
4. **CCAC `@3% FPR` precision tail**:
   - `yanwai-v1` achieved highest default CCAC recall (`28.1% @ 8.7% FPR`), while `@3% FPR` dipped to `9.7%` vs `15.9%–17.3%` in `v2`/`v1`. Check `CCAC` negative sampling / contrastive balance so high-precision tail stays sharp.
