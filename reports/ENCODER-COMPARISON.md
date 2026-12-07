# How much encoder tuning helps on unfamiliar Chinese social topics

**Full fine-tuning caught the most sarcasm in both runs at the 10% target on new Weibo topics. For a 3% false-positive budget across both datasets, the most consistent choice was tuning only the final transformer block and using the more conservative cutoff.** All candidates remain research models for social sarcasm. The emotion, hostility and standalone tasks were outside this experiment. The default model and all prior releases are unchanged.

## Data and comparison

Each candidate started with the identical v0.3 neural weights and saw the same 10,252 natural replies from 17 topics. Five separate topics (2,026 replies) selected the epoch, eight (5,301 replies) set the cutoffs, and ten (5,921 replies) measured performance. The final set contained 3,968 sarcastic and 1,953 nonsarcastic replies. Each input was a topic title and a reply. The [CCAC 2024 organizers](https://github.com/pjzj220113/chinese-sarcasm-calculation) describe collecting controversial Sina Weibo posts and comments. We used the 40-topic [public data mirror](https://github.com/yanjiachu/SarcasmDetection/tree/76cb30b08d5e407ba1c5adeced45c416ae4f7122/data). This is a new topic split of the mirror, not the competition's official leaderboard.

Each normalized reply appeared at most once across the experiment. We dropped 61 repeated rows, 19 cross-topic or conflicting rows, and 11 replies matching older project corpora. None of the 40 normalized titles matched a historical ToSarcasm title. The splits separate individual news events; they do not exclude broad subjects such as politics from training. The dataset's high sarcasm prevalence also need not match that of ordinary private conversations.

The head-only candidate updated 164,353 parameters. Training the final block and head updated 954,113. Full training updated 8,864,257, including the input embeddings. Each candidate has **8,864,257 inference parameters**. All candidates used the same 128-token input budget, binary head, four-epoch training budget, topic/class weighting and two matched seeds. We verified which transformer blocks actually changed by comparing tensors. The shipped v0.3 pipeline provided an independent baseline. It retained its original readouts, including the social corrections. We also recalibrated its output by the same rules as the three candidates, without changing its weights.

## What I would use

- **For recall on new CCAC-style topics under 10%, use full tuning.** The primary conservative cutoff caught 956/3,968 sarcastic replies (24.09%) with 129/1,953 false alarms (6.61%). A second run caught 23.46% with 7.01% false alarms. Its advantage over partial tuning is modest; the paired 95% interval for the primary recall difference includes zero. Full tuning's false-positive rate exceeded 10% on three of the ten individual topics.
- **For more headroom under 3% across datasets, use final-block tuning with the conservative cutoff.** On the new topics it caught 309/3,968 sarcastic replies and flagged 23/1,953 negatives (7.79% recall, 1.18% FPR). The repeat gave 6.75% and 1.18%. On the older ToSarcasm test it caught only 14/623 (2.25%), while flagging 10/350 negatives (2.86%). The repeat also flagged 10/350. The exact 95% interval for 10/350 is 1.38–5.19%, so there is no demonstrated universal 3% ceiling. Even on CCAC, one primary test topic reached 3.09%.
- **If a deployment closely resembles CCAC and can tolerate drift**, the less conservative, independently locked cutoff for full tuning caught 28.07% at 8.50% FPR for the 10% target, and 13.05% at 2.56% FPR for the 3% target. At 3%, the repeat exceeded the limit (3.07%). Final-block tuning with the same less conservative policy returned 12.15% recall at 2.25% FPR in the primary run and 10.26% at 2.05% in the repeat. That partial-tuning cutoff reached 4.86% FPR on the older test in the primary run.
- **Keep v0.3 available for the older social domain.** Its unmodified shipped default caught 176/3,968 (4.44%) on CCAC at 112/1,953 false alarms (5.73%). On the historical ToSarcasm official test it caught 143/623 (22.95%) at 29/350 false alarms (8.29%). The CCAC-tuned full model's primary 10% setting gave 16.21% recall and 13.14% FPR there. The frozen candidate's conservative 10% setting did stay inside the cap on both datasets in both runs, with lower recall.

The [design and cutoff rules](ENCODER-TRIAL-DESIGN.md) were written before scoring the test. Each run used a single checkpoint selected on development topics. The seed for the primary comparison was fixed in advance. The following tables include the repeat, both successes and misses, and the consequences of using the same cutoffs on the older dataset.
## Primary operating points on the ten unseen CCAC topics

| Model | Recall at 10% target | False positives | Recall at 3% target | False positives |
|---|---:|---:|---:|---:|
| v0.3 recalibrated | 315/3968 (7.94%) | 173/1953 (8.86%) | 132/3968 (3.33%) | 92/1953 (4.71%) |
| Frozen | 834/3968 (21.02%) | 101/1953 (5.17%) | 301/3968 (7.59%) | 20/1953 (1.02%) |
| Final block | 890/3968 (22.43%) | 114/1953 (5.84%) | 309/3968 (7.79%) | 23/1953 (1.18%) |
| Full | 956/3968 (24.09%) | 129/1953 (6.61%) | 300/3968 (7.56%) | 28/1953 (1.43%) |
| Frozen, repeat | 695/3968 (17.52%) | 73/1953 (3.74%) | 252/3968 (6.35%) | 22/1953 (1.13%) |
| Final block, repeat | 785/3968 (19.78%) | 90/1953 (4.61%) | 268/3968 (6.75%) | 23/1953 (1.18%) |
| Full, repeat | 931/3968 (23.46%) | 137/1953 (7.01%) | 364/3968 (9.17%) | 39/1953 (2.00%) |

## Secondary operating points without the safety margin

| Model | Recall at 10% target | False positives | Recall at 3% target | False positives |
|---|---:|---:|---:|---:|
| v0.3 recalibrated | 405/3968 (10.21%) | 216/1953 (11.06%) | 156/3968 (3.93%) | 107/1953 (5.48%) |
| Frozen | 1047/3968 (26.39%) | 149/1953 (7.63%) | 444/3968 (11.19%) | 43/1953 (2.20%) |
| Final block | 1111/3968 (28.00%) | 162/1953 (8.29%) | 482/3968 (12.15%) | 44/1953 (2.25%) |
| Full | 1114/3968 (28.07%) | 166/1953 (8.50%) | 518/3968 (13.05%) | 50/1953 (2.56%) |
| Frozen, repeat | 959/3968 (24.17%) | 121/1953 (6.20%) | 388/3968 (9.78%) | 39/1953 (2.00%) |
| Final block, repeat | 1002/3968 (25.25%) | 127/1953 (6.50%) | 407/3968 (10.26%) | 40/1953 (2.05%) |
| Full, repeat | 1175/3968 (29.61%) | 188/1953 (9.63%) | 513/3968 (12.93%) | 60/1953 (3.07%) |

## Transfer to the historical ToSarcasm official test

| Model | Recall at 10% target | False positives | Recall at 3% target | False positives |
|---|---:|---:|---:|---:|
| v0.3 recalibrated | 232/623 (37.24%) | 51/350 (14.57%) | 116/623 (18.62%) | 18/350 (5.14%) |
| Frozen | 52/623 (8.35%) | 31/350 (8.86%) | 13/623 (2.09%) | 10/350 (2.86%) |
| Final block | 69/623 (11.08%) | 38/350 (10.86%) | 14/623 (2.25%) | 10/350 (2.86%) |
| Full | 101/623 (16.21%) | 46/350 (13.14%) | 17/623 (2.73%) | 10/350 (2.86%) |
| Frozen, repeat | 48/623 (7.70%) | 32/350 (9.14%) | 13/623 (2.09%) | 11/350 (3.14%) |
| Final block, repeat | 64/623 (10.27%) | 40/350 (11.43%) | 18/623 (2.89%) | 10/350 (2.86%) |
| Full, repeat | 148/623 (23.76%) | 62/350 (17.71%) | 40/623 (6.42%) | 19/350 (5.43%) |

## Topic variation and training stability

The following 95% percentile intervals resample whole test topics. Only ten topics were available. The final columns count topics whose own false-positive rate was at or above its target.

| Primary model | 10% target FPR interval | 3% target FPR interval | Topics over 10% | Topics over 3% | ROC AUC |
|---|---:|---:|---:|---:|---:|
| v0.3 recalibrated | 5.33%–13.02% | 2.38%–7.46% | 3/10 | 7/10 | 0.556 |
| Frozen | 2.14%–8.29% | 0.22%–1.77% | 1/10 | 1/10 | 0.695 |
| Final block | 2.39%–9.39% | 0.42%–1.87% | 2/10 | 1/10 | 0.695 |
| Full | 2.40%–10.85% | 0.15%–2.84% | 3/10 | 1/10 | 0.696 |

Paired changes in recall use the same resampled topics for both models and their separately locked cutoffs. Intervals are in percentage points.

| Primary comparison | 10% target | 3% target |
|---|---:|---:|
| frozen minus v0.3 | +4.93 to +21.63 | +1.00 to +7.55 |
| partial minus v0.3 | +5.72 to +23.78 | +1.04 to +7.96 |
| partial minus frozen | +0.62 to +2.32 | -0.11 to +0.52 |
| full minus v0.3 | +6.95 to +26.04 | +0.59 to +8.08 |
| full minus frozen | +0.97 to +5.72 | -1.49 to +1.77 |
| full minus partial | -0.45 to +4.26 | -1.82 to +1.65 |


## Reproduction and saved checkpoints

The [paired results](encoder-comparison.json) include split fingerprints, calibration counts, cutoffs, checkpoint digests, training traces, per-topic results, and intervals. [All six local checkpoints and test scores](../runs/ccac-encoder-comparison) are saved. Each scoring head produces a raw logit. It is not a calibrated probability of the speaker's intent. No raw posts are included in the results file.

To try the primary final-block model from any directory on this Mac:

```sh
cd "/Users/benjamin/Documents/ChatGPT/model" && \
python3 -m zhtone.encoder_trial_predict '好啊，我最喜欢排队等通知了。' \
  --previous '系统维护延长，所有申请都要重新排队。' \
  --mode partial --budget 3pct --policy guarded
```

To reproduce with the project's existing v0.3 checkpoint and historical source files:

```sh
python3 -m scripts.fetch_ccac_social
./scripts/encoder_trial.command --out runs/ccac-reproduction
python3 -m zhtone.encoder_trial_calibrate --run runs/ccac-reproduction
python3 -m zhtone.encoder_trial_evaluate --run runs/ccac-reproduction --out runs/ccac-reproduction/results.json
python3 -m scripts.encoder_report runs/ccac-reproduction/results.json
```

The [older ToSarcasm benchmark](https://github.com/HITSZ-HLT/ToSarcasm) is useful for detecting distribution shift. Most of its official test topics were present during the historical v0.3 training or development cycle. The JSON also provides a 25-reply subset absent by title from both historical splits, which is too small to establish either false-positive limit.
