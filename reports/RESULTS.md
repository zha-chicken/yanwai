# Held-out evaluation of the Chinese dialogue model

The modified StructBERT caught more labeled implicit attacks and topic-based sarcasm than the control. It still frequently flags sincere messages. **This checkpoint is an experimental reader of wording. Its flags should not be used to judge people.** The machine-readable [evaluation](evaluation.json) includes all thresholds, confusion counts, per-emotion F1, authored challenge outputs and model hashes.

## What changed on the same test sets

Both models have 8,865,289 parameters and use the same pretrained Alibaba encoder. The control uses CMMA and ToxiCN. The enhanced model adds human-labeled topic/comment sarcasm and 412 unique authored examples repeated during training. Each model's sensitive threshold was fitted on separate calibration data. Average precision measures ranking without choosing a threshold.

| Task and held-out sample | Recall, control → enhanced | False-positive rate, control → enhanced | Precision, enhanced | Average precision, control → enhanced |
|---|---:|---:|---:|---:|
| Sarcasm in 3,961 CMMA TV lines | 71.6% → 72.3% | 58.8% → 55.1% | 14.3% | .183 → .160 |
| Sarcasm in 973 ToSarcasm social replies | 87.5% → 96.1% | 82.6% → 82.0% | 67.6% | .664 → .802 |
| Implicit abuse in 2,247 ToxiCN posts | 54.0% → 66.6% | 23.3% → 31.4% | 29.7% | .348 → .368 |

The CMMA recall difference is just three more positives, 323 of 447 versus 320. It does not establish that the modified model ranks TV sarcasm better. On ToxiCN it caught 249 of 374 implicit examples, up from 202. False positives rose from 436 to 588. Within the enhanced model, 25.1% of benign posts, 40.3% of explicit attacks and 43.7% of reporting examples triggered the implicit-hostility flag. An explicit attack is a negative only for the specific question about an *indirect* attack.

The emotion classifier obtained **.218 macro-F1** and **49.9% accuracy** on seven CMMA emotions. An always-neutral classifier would get 72.3% accuracy on this imbalanced set. The enhanced model's F1 was .283 for anger, .081 for sadness and .000 for fear. The model is weak on rare emotions.

## What changing the context did

In the original one-line example, the scores moved in the expected direction. Both messages still crossed the sensitive threshold.

| Previous line before “你可真行。” | Sarcasm score | Implied-hostility score |
|---|---:|---:|
| 我帮你把误删的文件全找回来了。 | .252 | .366 |
| 我把你的毕业论文删了，备份也没了。 | .477 | .710 |

The held-out CMMA set contained only **two distinct replies** with opposite sarcasm labels, distinct preceding messages and different conversations after removing previously seen full inputs. They yielded six comparisons. Averaged equally across reply types, the enhanced model ranked the more sarcastic use higher 62.5% of the time, versus 75.0% for the control and 50.0% with no context. This is too little evidence to claim general ability to read the same words differently.

On eight independently worded **author-written** paired checks the enhanced model ordered six correctly, versus five for the control. It missed the hard-drive recovery and interrupted-sleep pairs. One of three friendly-teasing checks raised both flags. All three nonsarcastic put-down checks also raised both flags. The extra outputs are independent, but their predictions still conflate the two phenomena. These checks have no independent human annotations.

## Calibration and operating points

Calibration used separate development conversations for emotion and sarcasm and separate development posts for implicit hostility. Temperature scaling adjusted the seven emotion logits. Two independent logistic calibrators adjusted the binary logits. The thresholds were then fitted on those same development partitions. No test labels were used.

| Enhanced model benchmark | 10-bin calibration error | Brier score for binary output | Recall in balanced / sensitive mode | False-positive rate in balanced / sensitive mode |
|---|---:|---:|---:|---:|
| CMMA emotion, top-label confidence | .078 | — | — | — |
| CMMA sarcasm | .043 | .101 | 67.6% / 72.3% | 48.9% / 55.1% |
| ToSarcasm sarcasm | .354 | .328 | 94.4% / 96.1% | 76.0% / 82.0% |
| ToxiCN implicit expression | .022 | .125 | 60.4% / 66.6% | 25.8% / 31.4% |

Calibration did not transfer well from TV dialogue to topical social-media sarcasm. Positive prevalence was 11.3% in CMMA test and 64.0% in ToSarcasm test. A low calibration error in one dataset does not establish that the model can confidently interpret an individual message. No independently labeled private-chat sample was available. The [local chat audit](../README.md#check-your-own-chinese-chats) can measure performance on one without sending messages anywhere.

## Reproduction notes

The model was trained for five epochs in a foreground Terminal on Apple MPS. Epoch 5 was selected on development metrics. The final checkpoint was reloaded on CPU for evaluation. CMMA's two IDs without numeric suffixes were retained in transcript order. Six test labels written as `digust` were normalized to `disgust`. Empty rows were discarded. Counts, thresholds, versions and checksums are available in the [checkpoint metadata](../artifacts/zh-tone/metadata.json) and [provenance](../artifacts/zh-tone/provenance.json).
