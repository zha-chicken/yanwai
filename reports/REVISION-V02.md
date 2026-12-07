# ZHTone v0.2 evaluation

v0.2 improves emotion recognition on held-out Chinese microblog sentences and distinguishes several dismissive replies from sincere agreement. The cautious social setting reduces false alarms substantially at the cost of missing most sarcastic replies. Subtle hostility and emotion in TV dialogue remain weak.

Both checkpoints ran on the same local inputs. The supplied Markdown described 280+ inferences but did not contain every original input. The [report fixtures](../tests/report-probes.json) and [additional authored examples](../tests/revision-transfer.json) are diagnostics. The separate [machine-readable evaluation](revision-v02.json) includes all diagnostic scores, human-labeled benchmarks, confusion matrices, calibration and flag counts.

## Reproducing the reported failures

| Check | v0.1 | v0.2 |
|---|---:|---:|
| Quoted anger, disgust and fear examples with the correct top emotion | 0/9 | 9/9 |
| Standalone sarcastic lines flagged on the selected report examples | 1/9 | 8/9 |
| False sarcasm flags on the three standalone controls | 1/3 | 1/3 |
| Quoted cold or dismissive replies flagged for sarcasm with their negative context | 0/5 | 5/5 |
| Quoted standalone implied-hostility positives flagged | 0/7 | 4/7 |
| False implied-hostility flags on seven standalone controls, including direct abuse | 0/7 | 0/7 |
| Additional authored emotion examples correctly classified | 4/16 | 11/16 |
| Additional same-reply pairs with the benign use unflagged and the sarcastic use flagged | 1/4 | 4/4 |

Given the same reply **“行吧，随便你。”**, v0.1 scored the dinner-choice context at **0.736** and the dismissive “我就是觉得你太敏感了，反正我懒得改。” at **0.417**. v0.2 scored them **0.177** and **0.950**. The leading emotions changed from joy in both cases to neutral and anger respectively. On the nine standalone sarcasm positives, joy was top-ranked six times in v0.1 and once in v0.2. These labels describe plausible readings. A speaker can joke happily or feel something the text does not reveal.

Two caveats matter for these examples. First, their wording and failure categories informed feature design. None of the 48 distinct normalized reply/context inputs in the report fixture exactly matched a row in the 322-example authored training supplement. Second, four soft jabs were tested with reconstructed context because only the topic was supplied. Implied-hostility flags on those four rose from 2/4 to 4/4. That is not a reproduction of the original ten-case category. The model still flags the helpful navy-clothing suggestion as implied hostility, misses three stereotyped put-downs, and can miss dry insults without familiar cues. “这个方案可能还有很大的优化空间” remains below the sarcasm cutoff in isolation.

## Human-labeled emotion tests

| Data | Size | Accuracy, v0.1 → v0.2 | Macro-F1, v0.1 → v0.2 | Calibration error, v0.1 → v0.2 |
|---|---:|---:|---:|---:|
| NLPCC Weibo, held-out posts | 3,586 sentences | .546 → .674 | .238 → .440 | .152 → .048 |
| CMMA TV dialogue, official test | 3,961 utterances | .499 → .512 | .218 → .210 | .078 → .038 |
| CMMA utterances labeled sarcastic | 447 | .349 → .342 | .196 → .179 | .069 → .164 |

The last column is top-label expected calibration error using ten bins. Lower is better. On the 447 sarcastic TV utterances the annotators labeled 55 as joy. The model predicted joy 60 times in v0.1 and 46 in v0.2, but its emotion accuracy declined. Reducing joy alone does not establish better emotion recognition.

| NLPCC emotion | Gold examples | v0.1 F1 | v0.2 F1 |
|---|---:|---:|---:|
| Neutral | 2,537 | .726 | .811 |
| Joy | 253 | .350 | .587 |
| Sadness | 243 | .311 | .392 |
| Anger | 175 | .084 | .418 |
| Fear | 27 | .051 | .281 |
| Disgust | 274 | .035 | .344 |
| Surprise | 77 | .109 | .247 |

Fear has only 27 Weibo test examples. v0.2 correctly identified 9. Neither checkpoint identified any of the 43 fear examples in the CMMA test. Weibo performance should not be transferred directly to private chats or TV scripts.

## Sarcasm and implied-hostility flags

| Dataset and setting | v0.1 false positives | v0.2 false positives | v0.1 recall | v0.2 recall |
|---|---:|---:|---:|---:|
| ToSarcasm social replies, release defaults | 28/350 (8.0%) | 3/350 (0.9%) | 22.5% | 5.0% |
| ToSarcasm, both at the original balanced cutoff | 28/350 (8.0%) | 29/350 (8.3%) | 22.5% | 23.0% |
| Comment1000 standalone sarcasm, defaults | 10/581 (1.7%) | 17/581 (2.9%) | 8.4% | 11.0% |
| Ciron standalone Weibo irony, defaults | 34/772 (4.4%) | 40/772 (5.2%) | 30.9% | 32.0% |
| CMMA dialogue sarcasm, sensitive defaults | 2,144/3,514 (61.0%) | 2,323/3,514 (66.1%) | 76.1% | 83.4% |
| ToxiCN standalone implicit hate, defaults | 60/1,873 (3.2%) | 61/1,873 (3.3%) | 16.3% | 15.8% |

The new social default uses a 0.888 cutoff. It was added after reviewing the balanced comparison. Its numerical value was selected exclusively on 473 development replies with a 1% false-positive budget, where it flagged 1/146 negatives. On the 973 test replies it identified 31/623 positives, with 31 correct out of 34 flags. Because the test has an unusually high sarcasm prevalence, the fraction of flags that are correct is unlikely to transfer to an ordinary chat feed. There is no private-chat benchmark in this release.

The reduction in false flags comes chiefly from using a stricter cutoff. Social ROC-AUC was .719 → .717 and average precision .797 → .799. The balanced profile retained the earlier 0.840 cutoff. The sensitive profile caught 241/623 social positives and flagged 54/350 negatives. Standalone sarcasm calibration error increased from .156 to .164. The model's scores are estimates, especially on short social exchanges. ToxiCN directly labels implicit hate, which covers only part of what a reader might consider an interpersonal slight.

## Emoji, context and model size

* On all four report phrases, appending 😊 changed v0.1 sarcasm by +.21 to +.30. The change was zero in v0.2, while the emotion output could still change. For “谢谢你，真的太开心了”, the score without/with 😊 was .171/.440 in v0.1 and .171/.171 in v0.2. Common emoji and platform tags have separate affective categories. Unsupported supplementary CJK characters are ignored, which can lose information for rare names and words.
* In a reconstructed long-context test, placing “我把生产数据库全删了。” near the front or the end of a long message yielded implied-hostility scores of .612/.205 in v0.1 and .963/.951 in v0.2. The encoder retains both ends within a 128-token budget. Evidence in the middle of very long turns can still be lost.
* In two authored dialogue examples, adding older turns about repeated problems changed sarcasm from .068 to .587 and .059 to .427 in v0.2. The leading emotion changed from neutral to anger in both. The implied-hostility changes were small and went in different directions. These checks establish that history can affect inference. Their size does not establish multi-turn accuracy.
* The local checkpoint grew from 8,935,372 to 9,056,745 parameters (+1.36%). The existing encoder and classifiers are byte-identical to v0.1. The new classifiers and preprocessing include affect cues, character features, evidence of disagreement or a setback in earlier messages, and interactions with sarcasm and hostility scores.

## Training data and verification

The original StructBERT classifier includes “like” and lacks neutral. Its output layer was replaced when the original joint model was built. Loading the actual upstream classifier gave 4/9 on the quoted emotion diagnostics, versus 0/9 with v0.1. The prior CMMA training mix contained 1,610 anger and 821 disgust examples out of 13,788. There was no evidence of a swapped label index. The new emotion classifier uses class weighting and blends its predictions with the older scores using development data.

The [NLPCC 2014 Weibo corpus mirror](https://github.com/DinghaoXi/chinese-sentiment-datasets) supplies labeled training XML. The available official test XML lacks these labels, so this evaluation splits the annotated portion by source post and removes repeated normalized sentences across splits. It yields 31,663 training, 3,788 development and 3,586 test sentences. “Like” is excluded, happiness maps to joy, and non-opinionated sentences map to neutral. Possible exposure during upstream pretraining is unknown. The project also uses CMMA, ToSarcasm, Comment1000 and ToxiCN plus the authored contrasts. Raw social posts are not distributed in the release.

The [reproduction commands](../README.md#saved-versions-and-reproduction) rerun training or evaluation. The [v0.2 snapshot](../artifacts/v0.2) includes the exact inference code and checksums. The frozen launcher and the default CLI produced identical output for the dismissive-reply example. Both releases passed their checksum manifests and all 30 automated tests passed.
