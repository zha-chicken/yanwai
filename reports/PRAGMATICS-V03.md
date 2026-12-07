# ZHTone v0.3 evaluation

The clearest improvement is distinguishing help from ridicule after someone's mistake. When the previous message was “不好意思，我把文件发错版本了。” and the reply offered to withdraw and resend the file, the implied-hostility score fell from **0.621 to 0.020**. The top emotion changed from anger to neutral. The same release flags mock thanks following the deletion of someone else's work.

## Findings from the supplied report

| Default predictions on selected quoted inputs | v0.2.1 | v0.3 |
|---|---:|---:|
| Comforting replies flagged for implied hostility | 4/4 | 0/4 |
| Comforting replies with anger as the leading emotion | 2/4 | 0/4 |
| Standalone indirect put-downs flagged for implied hostility | 0/5 | 5/5 |
| Benign reviews, inclusive statements and advice falsely flagged for hostility | 3/5 | 0/5 |
| Mock-praise examples flagged for sarcasm | 0/6 | 6/6 |
| Mock-praise examples with joy as the leading emotion | 5/6 | 0/6 |
| Overt abuse incorrectly flagged as implicit hostility | 0/2 | 0/2 |

The report described six comforting replies but printed only four complete pairs. The original 350+ inference suite was unavailable. These are fresh runs on the [transcribed inputs](../tests/v021-report.json), not totals for the unavailable suite. Small wording or punctuation differences can affect the scores. These examples informed feature design and were visible during development, so the improvements on them measure repair of known failures.

For “你可真厉害，什么都懂”, appending 🙂 or [微笑] used to flip the leading emotion from disgust to joy. Both now retain the unmarked leading emotion. An ambiguous smile raises the sarcasm score on this construction from 0.618 to 0.862. The score for “谢谢你，真的太开心了” stays at 0.171 with 😊. The literal “不会吧” surprise and anticipatory anxiety examples in the report now lead with surprise and fear respectively. A sarcastic remark can still express genuine joy. None of these outputs establish a speaker's private emotional state.

## Additional language checks

* On [27 separately authored contrasts](../tests/pragmatics-transfer.json), six comforting replies drew zero hostility flags, four of five standalone put-downs were detected, and both put-downs wrapped in reassuring language were flagged. Review of this set exposed a polarity error in “没来得及”. The final model accounts for negated and proposed repairs. This set was therefore used during development.
* On a [fresh 14-case check](../tests/pragmatics-final-check.json) after the final fit, one of four comforting replies still drew a hostility flag. “你先休息，把要买的东西列给我。” was read as neutral but flagged as hostile. One of two new standalone put-downs and one of two mock-praise replies were detected. One of three benign standalone comments drew a false sarcasm flag. The same-reply control following a successful recovery stayed unflagged. These small, author-labeled checks illustrate remaining weaknesses and do not estimate population accuracy.
* Six short, supportive TV replies were selected by reading keyword matches from the CMMA test without viewing scores. In the social route, the prior model flagged one as hostile and ranked anger first on three. v0.3 did neither on any of the six. An intermediate run informed the decision to train on short offers of help. CMMA does not supply an implied-hostility label for this slice, so the judgment that these replies were supportive is qualitative.

## Public benchmarks and false alarms

| Public test and setting | Recall, v0.2.1 → v0.3 | False positives, v0.2.1 → v0.3 |
|---|---:|---:|
| ToSarcasm social topic–reply pairs | 143/623 → 143/623 (23.0% both) | 29/350 → 29/350 (8.3% both) |
| Comment1000 standalone sarcasm | 46/419 → 63/419 (11.0% → 15.0%) | 17/581 → 31/581 (2.9% → 5.3%) |
| ToxiCN standalone implicit hate | 59/374 → 61/374 (15.8% → 16.3%) | 61/1,873 → 65/1,873 (3.3% → 3.5%) |
| CMMA dialogue, sensitive sarcasm | 373/447 → 373/447 (83.4% both) | 2,323/3,514 → 2,315/3,514 (66.1% → 65.9%) |
| Ciron standalone irony | 31/97 → 31/97 (32.0% both) | 40/772 → 40/772 (5.2% both) |

The default social setting meets the requested under-10% false-positive target on this benchmark. Its exact 95% binomial interval is **5.6–11.7%**. The result cannot guarantee a ceiling on new accounts or topics. No representative labeled private-chat corpus was available. The official test was used in earlier releases and was also evaluated on the intermediate candidate. No cutoff was chosen from test labels.

The report's proposed lower cutoffs were evaluated separately on development data. At a social cutoff of 0.75, 30/146 nonsarcastic replies would have been flagged (20.5%). We retained 0.83978 and changed how the model scores specific replies. For standalone comments, a cutoff of 0.40 flagged 63/243 development negatives (25.9%). The selected balanced standalone cutoff of 0.56379 flagged 29/243 (11.9%) on that development sample. The sensitive standalone cutoff is 0.47772.

Emotion macro-F1 was effectively unchanged on the 3,586 held-out NLPCC Weibo sentences (0.43995 → 0.44003) and the 3,961 CMMA dialogue lines (0.21004 → 0.21067). The nine earlier direct anger, disgust and fear probes remained 9/9. The five earlier cold sarcasm cases stayed flagged. Long-context tail preservation and the earlier-turn dialogue probes continued to work. Standalone sarcasm ranking changed little (ROC-AUC 0.646 → 0.647). ToxiCN ranking dipped slightly (0.728 → 0.726). Most of the observed gains concern language patterns under discussion and the standalone decision threshold.

## Implementation and reproduction

The encoder and every earlier trained weight file are byte-identical to v0.2.1. An additional 21 wording and context features feed regularized logistic corrections for two binary outputs and the seven-class emotion distribution. This adds **189 coefficients**, bringing the total to **9,056,934**. Messages without active features retain their score distributions, apart from the targeted handling of ambiguous emoji. The standalone threshold can change their flags. The separate Weibo irony route is unchanged.

The fit used 512 authored training examples plus the existing training folds of ToxiCN, CMMA, ToSarcasm and Comment1000. Of these, 473 authored examples and 266 corpus examples activated at least one correction feature. Other training rows have zero gradients for this layer. None of the three evaluation fixtures' normalized reply/context pairs occur in the authored training supplement. The model still depends on recognizable wording and can miss equivalent phrasing or mishandle a clause that reverses an earlier statement.

[All predictions and metrics](pragmatics-v03.json) · [Training examples](../zhtone/pragmatics_examples.py) · [Training and evaluation commands](../README.md#saved-versions-and-reproduction) · [Frozen v0.3 checkpoint](../artifacts/v0.3)
