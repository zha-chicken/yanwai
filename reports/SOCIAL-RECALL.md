# Social sarcasm recall under a 10% false-positive limit

The shipped [v0.2.1 checkpoint](../artifacts/v0.2.1) keeps all v0.2 weights and sets its existing balanced profile as the default for topic–reply sarcasm. The cutoff falls from 0.888 to 0.83978. The default implied-hostility profile stays balanced. Standalone, dialogue and Weibo irony retain their prior behavior.

## Held-out replies

All rows below use the same 973 human-labeled ToSarcasm topic–reply pairs. The positive class has 623 replies and the negative class has 350. Each false-positive percentage uses only the negative class as its denominator.

| Social setting | Sarcastic replies caught | Recall | False alarms | False-positive rate |
|---|---:|---:|---:|---:|
| v0.2 default, still available with `--profile cautious` | 31/623 | 5.0% | 3/350 | 0.9% |
| **v0.2.1 default** | **143/623** | **23.0%** | **29/350** | **8.3%** |
| Retrained experimental classifier | 223/623 | 35.8% | 40/350 | 11.4% |
| v0.2.1 with `--profile sensitive` | 241/623 | 38.7% | 54/350 | 15.4% |

The shipped default caught 112 additional sarcastic replies at a cost of 26 additional false alarms. Its score arrays for emotion, sarcasm and implied hostility were identical to v0.2 on all 973 test replies. Only the default social sarcasm flag changes. All five cold-context diagnostics from the earlier report still triggered, and both benign context controls stayed below the sarcasm cutoff.

The 8.3% rate satisfies the requested limit on this benchmark. The exact 95% binomial interval is 5.6–11.7%. When resampling whole topics, the 95% interval is 5.6–11.2%. Neither interval establishes a ceiling of 10% on future messages. No exact normalized topic–reply pair in the test matched training or development, but the official splits share news topics. On the 49 replies from 32 topics absent from the training split, the released model caught 5/27 sarcastic replies and flagged 1/22 negatives. That subset is too small to set a threshold.

## Retraining experiment

The experimental classifier used 2,925 labeled training replies. It combines frozen contextual embeddings, hashed reply character sequences, punctuation and parent–reply overlap. The selection included ordinary logistic training and a loss that ranked sarcastic and sincere replies under the same topic. Existing v0.2 scores were retained for recognized conflict/agreement and praise/context contrasts. The selected candidate used ordinary logistic training and a 70% blend in logit space before calibration.

Model selection, probability calibration and cutoff fitting used separate topic-grouped development slices of 256, 244 and 473 replies. At its locked cutoff of 0.83926 the candidate caught 127/327 development positives and flagged 8/146 development negatives. On the official test it raised 40 false alarms, exceeding the limit. The existing balanced setting was the fallback. No candidate cutoff was adjusted using test labels. The historical results on this official test were already known, so the comparison does not constitute a new independent field trial.

The [machine-readable comparison](social-recall.json) includes full confusion counts, calibration, intervals, and diagnostics. To reproduce the experiment from the project root with the pinned ToSarcasm files, use a fresh training output directory.

```sh
./scripts/social_recall.command --out runs/my-social-recall-fit
python3 -m zhtone.social_recall_evaluate --model runs/my-social-recall-fit --released artifacts/v0.2.1 --output runs/my-social-comparison.json
python3 -m unittest discover -s tests -v
```
