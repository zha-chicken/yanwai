# Reading a short Chinese phrase without a previous turn

“好了好了，这下好了” can signal exasperation at how things turned out. It can also be said with relief. The phrase contains no clear target of hostility. The old CLI sent it through a model calibrated on topic–reply pairs and reported joy at .521, sarcasm at .368 and implied hostility at .039. The v3 CLI now identifies the competing readings and returns **`sarcasm_decision = needs_context`**. Its standalone sarcasm score is .114 and implied hostility is .041. The joy head is unchanged. None of these values settle the intended meaning of this individual phrase.

## What changed

Two trained classifiers reuse the frozen encoder when the input has no previous turn. The classifiers learn coefficients for Chinese character sequences and nine authored wording features, including repeated assent, an outcome, positive wording alongside a setback or a recovery, quoted wording, mock thanks and an indirect put-down. A separate authored explanation identifies a small number of ambiguous constructions, including bare mockable praise. This explanation can ask for context even when a score is below the flag threshold. Giving a previous turn keeps the established social inference path. Explicit v2 modes also remain available.

## Contrasts checked on the saved artifact

The following are authored diagnostic examples. They share constructions with training examples and do not measure performance on fresh human conversation. Extreme scores on crafted cases should not be read as reliable percentages.

| Standalone input | Sarcasm score | Implied-hostility score | What the default did |
|---|---:|---:|---|
| 好了好了，这下好了 | .114 | .041 | Asked for context and raised neither flag |
| 行，行，这回好了，名单找回了。 | .004 | .054 | Left both flags off |
| 行，行，这回好了，名单全没了。 | .999 | .030 | Flagged sarcasm only |
| 以你的水平，能看懂目录就不错了。 | .634 | .722 | Flagged implied hostility only |
| 我们缺个背景板，你来了刚好。 | .595 | .271 | Missed the intended put-down |

The first three recovery/setback pairs in the [26 authored checks](../tests/standalone-cases.json) all changed the sarcastic flag in the intended direction. All 9 reassurance, literal praise and quotation controls raised neither default flag. The model missed the uncued complaint about after-sales service and the indirect background-prop insult. A missing flag is weak evidence.

## Benchmarks with existing human labels

| Test set | Previous default | New default | New sensitive profile |
|---|---|---|---|
| 1,000 standalone Comment1000 replies, sarcasm | 0/419 detected, 0/581 false alarms | **35/419 detected (8.4%), 10/581 false alarms (1.7%)** | 59/419 detected (14.1%), 23/581 false alarms (4.0%) |
| 2,247 ToxiCN posts, implicit hate proxy | 249/374 detected (66.6%), 588/1,873 false alarms (31.4%) | **61/374 detected (16.3%), 60/1,873 false alarms (3.2%)** | 136/374 detected (36.4%), 216/1,873 false alarms (11.5%) |
| 973 ToSarcasm topic–reply pairs, sarcasm | 140/623 detected, 28/350 false alarms | Identical scores and flags | Same as v2 sensitive |

Standalone sarcasm average precision improved from .492 to .569. Its ten-bin calibration error worsened from .038 to .156 on the official test set. Among 850 unique, previously unseen short comments with at most 16 alphanumeric or Chinese characters after normalization, v3 caught 19/358 with 7/492 false alarms. The new standalone hostility score had similar average precision to v2 (.371 versus .368). Its strictly lower false-alarm rate comes with a large loss in recall. No natural test set here has gold labels specifically for indirect interpersonal put-downs. The [JSON report](standalone-v3.json) contains the counts, both profiles, duplicate-excluded results, and all authored cases.

## Reproduction and data boundaries

* The [Comment1000 authors](https://github.com/LIUZIPEI-RYUSHIHAI/comment1000) provide Chinese comments and manual binary sarcasm labels under CC BY-NC 4.0. We used the emoji comments file with the original surface text. We excluded the pure-text file after inspecting examples with visibly different token spacing and preprocessing. No automatic sentiment scores, metadata, prior messages or user identifiers enter the new classifier.
* Before fitting, the training pool excluded normalized text matching the official test file, conflicting labels and duplicates. We then split by normalized text into 3,210 training, 407 calibration and 375 threshold examples. The official test labels did not select coefficients or thresholds. The report also gives a 991-row test slice excluding normalized repeats and any text from this or earlier training/development corpora. Source threads and authors were unavailable for grouping, so this does not establish generalization to new communities.
* For the ToxiCN proxy we kept the inherited training partition of 7,157 posts, with 889 development posts for calibration and a disjoint 902 for thresholds. Each classifier also saw the same 97 authored training contrasts with fourfold weight. Calibration and threshold fitting used natural labels only. The user’s exact phrase was a regression case and had no forced training label.
* Both standalone heads use 5% and 12% empirical false-positive budgets on development negatives for the balanced and sensitive profiles. These are operating choices, not guarantees. Neither the benchmarks nor the authored cases establish the intended meaning of a person’s private message.
