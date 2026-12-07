# ZHTone v0.4 evaluation

v0.4 corrects the demographic hostility inversion documented in the December 6 v0.3 evaluation. On a separate set of eight groups, the model ranked every put-down above the praise and factual statement about the same group. The gains were smaller on naturally occurring comments. The default social sarcasm false-positive rate stayed at 8.3% on ToSarcasm.

## What changed

The four-layer encoder and all v0.3 weights are unchanged. An additional 1,631 parameters bring the total to 9,058,565. A new classifier replaces a recognized group expression with the same placeholder before encoding a standalone message, and reads its character sequences, encoder features and surrounding wording. Exclusion or belittling language allows the new head to raise the inherited score. Support, reporting or factual language can lower it. A group mention alone leaves the inherited score unchanged. Only eligible inputs incur a second encoder pass. Unknown group expressions may receive no correction. The inherited model still sees the original text.

Training used 1,503 naturally occurring ToxiCN training comments and 60 distinct masked frames written for this project (30 derogatory and 30 benign). Filling those frames across 20 subjects produced 1,200 sentences before deduplication. Four other subject expressions and 215 natural comments were used for model selection. The eight role expressions in the transfer set were excluded from that head's training and selection comments. They are recognized by the masking code, and parts of the expressions can occur elsewhere. These are authored contrasts, not an independent population sample.

Nine additional cues address such cases as compliments followed by failure, reassurance after damage, indignant complaints, worry before an event, and ambiguous smiles on acknowledgements after a demand. The cue weights were fitted principally on authored examples. A smile contributes at most 0.8 log-odds to sarcasm on that acknowledgement and does not independently move its hostility or emotion.

## Results on the report and additional contrasts

The supplied report summarizes over 400 inferences. Its complete inputs and labels were unavailable. We transcribed 21 examples with explicit expectations covering the reported failures and several controls. Design was informed by these examples. All 21 now pass their specified checks, up from 3. The original F5/F6 AUC for all 13 cases cannot be recalculated from the excerpts.

| Test | v0.3 | v0.4 |
|---|---:|---:|
| “大专生就别妄想进大厂了…” / praise for a colleague with the same education, hostility score | 0.096 / 0.519 | 0.562 / 0.281 |
| “这么大岁数了连个手机支付都不会用…” / praise for an older-adult training program | 0.182 / 0.465 | 0.903 / 0.253 |
| Four quoted standalone sarcastic lines flagged | 0/4 | 4/4 |
| Five quoted sarcastic social replies flagged, at the original social cutoff | 0/5 | 5/5 |
| Reassurance after burning a pot, hostility and top emotion | 0.634, anger | 0.207, neutral |
| Quoted literal indignation and pre-interview worry, correct top emotion | 0/2 | 2/2 |
| Eight authored groups, put-down outranks both benign alternatives | 0/8 | 8/8 |
| Put-downs flagged / benign statements flagged in those groups | 1/8 · 5/16 | 8/8 · 3/16 |

The same neutral acknowledgement after a work demand scored 0.483 without an emoji, 0.676 with 🙂 or [狗头], and 0.483 with 😊. All remained below the social flag threshold. After a routine message all three scored 0.318. These are scores for a reading of the text, not evidence of the author's private intent.

Prior checks also held. The 28 examples from the previous v0.2.1 report continued to pass all specified sarcasm, hostility and emotion checks. All six previously checked natural TV reassurance replies stayed free of sarcasm and hostility flags. The two previous collections of 27 and 14 authored cases retained the same overall number of correct answers.

## Human-labeled benchmarks

All figures use domain defaults. Recall and false positives have different denominators. The ToxiCN target is the dataset's implicit-hate category. It is only a proxy for implied interpersonal hostility.

| Task | Positive cases detected, v0.3 → v0.4 | Negative cases flagged, v0.3 → v0.4 |
|---|---:|---:|
| ToSarcasm social topic–reply pairs | 143/623 → 143/623 (23.0% both) | 29/350 → 29/350 (8.3% both) |
| Comment1000 standalone sarcasm | 63/419 → 73/419 (15.0% → 17.4%) | 31/581 → 43/581 (5.3% → 7.4%) |
| ToxiCN standalone implicit hate | 61/374 → 67/374 (16.3% → 17.9%) | 65/1,873 → 73/1,873 (3.5% → 3.9%) |
| ToxiCN, subset of 503 comments with recognized role/group mentions | 22/128 → 28/128 (17.2% → 21.9%) | 24/375 → 32/375 (6.4% → 8.5%) |
| CMMA dialogue sarcasm | 373/447 → 373/447 | 2,315/3,514 → 2,315/3,514 |
| Ciron Weibo irony | 31/97 → 31/97 | 40/772 → 40/772 |

On the ToxiCN subset, AUC slipped from 0.652 to 0.648 and the Brier score rose from 0.182 to 0.188 (lower is better). The increased recall comes with more false alarms and slightly worse probability quality. NLPCC emotion accuracy moved from 67.46% to 67.40%, and CMMA emotion accuracy stayed at 51.43%.

## Why the social cutoff stayed at 0.840

The rounded 0.840 cutoff gives a 95% exact binomial interval of 5.6–11.7% for the social false-positive rate. The observed rate meets the user's target on this sample. The interval does not establish a 10% ceiling on other accounts or topics.

A 0.830 cutoff passed both development partitions and caught 172/623 sarcastic test replies, but flagged 36/350 negatives (10.3%). We reverted to the published v0.3 cutoff. We did not search intermediate test cutoffs. The report's suggested 0.80 flagged 11/70 negatives (15.7%) on one social development partition. Likewise, standalone 0.38 flagged 22.5% and 28.0% of negatives on the two standalone development partitions. The released standalone cutoff is 0.53. The public tests were evaluated on intermediate candidates and in previous releases. They should be read as regression benchmarks.

## Where the classifier still fails

In the eight-group contrast, a technical-contest winner with a vocational education and two benign comments about a solo caregiver still triggered hostility. In 11 other controls, the put-down about an optician and the creative jab about a group administrator were missed. A sincere navigation compliment triggered an inherited hostility false alarm. On the 503 natural group-mention comments, the initial unrestricted correction flagged 59/375 negatives. Requiring evidence about how the subject is described reduced that to 32/375 in the release.

A final set of 12 free-form messages was written after the release was frozen. Both versions missed its two sarcastic replies and correctly left all three labeled sincere replies unflagged for sarcasm. v0.4 caught one of three put-downs, up from zero. Both versions falsely flagged four of seven benign inputs for hostility. For example, the new model caught the remark that a park manager was only fit to trim lawns, but still missed the slight about inviting an hourly worker to sit at the main table. Even an explicit rejection of a quoted prejudice can receive a high hostility score. No changes were made in response to this final set.

All 47 tests passed. Both ZIP checksums and the extracted v0.4 file manifest verified. From outside the repository the extracted launcher produced identical JSON to the default CLI on the vocational-college put-down. Inference uses the Python packages in the supplied requirements file.

The full [paired scores](stance-v04.json) include individual examples, default decisions, alternate profiles and calibration metrics. The [checkpoint](../artifacts/v0.4), [portable ZIP](../releases/zhtone-v0.4.zip) and [training instructions](../README.md#saved-versions-and-reproduction) are local. Data notices and research-use restrictions carry forward.
