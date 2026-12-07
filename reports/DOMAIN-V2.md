# Fewer false sarcasm alarms on Chinese social replies

The stricter social default cuts false flags from **287 to 28** on the same 350 nonsarcastic ToSarcasm test replies. It misses **483 of the 623** sarcastic replies. On TV dialogue, additional prior turns improve ranking slightly, but the high-recall setting still produces many false alarms.

## Comparison on the official test splits

| Corpus and setting | False positives / labeled negatives | Detected / labeled positives | Precision | Average precision |
|---|---:|---:|---:|---:|
| ToSarcasm, v1 default | 287/350 (82.0%) | 599/623 (96.1%) | 67.6% | .802 |
| ToSarcasm, v2 social default | **28/350 (8.0%)** | **140/623 (22.5%)** | 83.3% | .797 |
| ToSarcasm, v2 sensitive | 52/350 (14.9%) | 237/623 (38.0%) | 82.0% | .797 |
| CMMA TV, v1 default | 1,935/3,514 (55.1%) | 323/447 (72.3%) | 14.3% | .160 |
| CMMA TV, v2 dialogue default | 2,144/3,514 (61.0%) | 340/447 (76.1%) | 13.7% | .180 |
| CMMA TV, v2 balanced | 1,309/3,514 (37.3%) | 256/447 (57.3%) | 16.4% | .180 |
| Ciron Weibo, v2 standalone irony default | 34/772 (4.4%) | 30/97 (30.9%) | 46.9% | .375 |
| Ciron Weibo, v2 standalone irony sensitive | 60/772 (7.8%) | 36/97 (37.1%) | 37.5% | .375 |

False-positive rate counts flags among labeled negatives. Precision counts correct predictions among flags. The topic-reply test set is 64% sarcastic. Even if the measured sensitivity and false-positive rate transferred unchanged, at 5% sarcasm prevalence only about 13% of flags would be correct.

**Lower social false alarms mainly come from the operating point.** Simply setting new thresholds on the v1 scores using the same development budgets gave 29 false flags and 146 detections in its sensitive profile, comparable with the 28 and 140 of the stricter v2 profile. V2 did not improve ranking on topic replies. Its calibration did improve on this corpus. Ten-bin expected calibration error fell from .354 to .070, and Brier score fell from .328 to .205. Only 25 test replies had topics unseen in the provided training and development splits. The data provide limited evidence for transfer to new topics, platforms or private chats.

Across 2,000 bootstrap samples resampled by topic, the v2 default false-positive rate had a 95% interval of **5.2–10.9%** and recall **18.9–26.3%**. The stricter profile targeted 4% false positives on development negatives. The sensitive profile targeted 8%. Both exceeded their development targets on the held-out topic split.

**TV results depend on the available history.** With just one prior line, v2 average precision was .169 and default recall was 71.6%. With up to three prior lines, average precision reached .180 and ROC AUC reached .626, compared with v1 at .160 and .610. The original CMMA/ToxiCN control had .183 average precision, so the improvement is against the previous deployed checkpoint. At the high-recall setting, v2 found 17 additional sarcastic lines and flagged 209 additional negatives. On the six natural same-reply comparisons across only two reply types, both deployed models ranked the contexts correctly 62.5% of the time after weighting reply types equally.

**Standalone Weibo posts need a separate interpretation.** [Ciron](https://aclanthology.org/2020.lrec-1.701/) labels irony. We mapped ratings 1–2 to negative and 4–5 to positive, excluding rating 3 for insufficient evidence. Of 876 official test posts, 869 had usable labels. Applying the social topic-reply cutoff directly produced zero flags, missing all 97 positive posts. The explicit `weibo-irony` mode uses the same learned weights and a separate probability calibration and cutoff. It outputs `irony_probability`. Its results in the table cannot establish performance on standalone sarcasm.

## Training and evaluation boundaries

* We kept the v1 encoder, emotion head and implied-hostility head frozen. Across all three test sets, the maximum absolute change in those two sets of probabilities was zero on CPU inference. Thus the previous limitations on rare emotions and implicit abuse remain.
* The dialogue classifier used 13,788 CMMA training lines. The social classifier used 2,925 ToSarcasm training replies and 6,963 Ciron training posts with usable ratings. The selected social fit gave equal total loss weight to the two sources. We used no new synthetic labels.
* Candidates used two sets of features, the frozen encoder outputs and hashed character sequences. The dialogue candidates were compared by average precision. The final social selection criterion combined recall at low false-positive rates on development topic replies and Weibo posts with weights .65 and .35. An earlier development experiment showed that selecting on topic replies alone missed every labeled ironic post at the cutoff. All changes to classifiers, calibration and thresholds were made before the v2 test evaluation.
* Within development data, model selection, probability calibration and threshold fitting used different groups. TV groups were conversations, ToSarcasm groups were normalized topics and Ciron groups were normalized posts. Exact duplicate development inputs and pairs seen in that source's v2 training partition were excluded. The inherited v1 weights had previously been selected using development data, including the ToSarcasm development set. The v1 CMMA and ToSarcasm test results were already known from earlier work.
* Both predefined v2 threshold profiles are reported. We chose the stricter one as the social default to reflect the user's false-alarm priority after comparing the results. No cutoff was refit on test labels. The [machine-readable report](domain-v2.json) includes threshold-only controls, confusion counts, calibration, uncertainty intervals, and duplicate-excluded results. One CMMA test input matched an earlier full input. None of the ToSarcasm or Ciron test inputs did in this check.
* Neither social corpus validates an assessment of a person's private motive. Private conversational sarcasm remains unvalidated. The [local audit](../README.md#measure-false-alarms-in-your-own-replies) accepts human-labeled conversations without uploading text.
