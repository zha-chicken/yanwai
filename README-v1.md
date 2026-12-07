# Chinese dialogue tone model

Estimate the emotion expressed by a Chinese reply, whether the reply is sarcastic, and whether its wording conveys indirect hostility. All inference runs locally. The optional previous message supplies context. The model cannot determine a person's private intentions.

## Try the trained model

Run from this directory. On the Mac used for training, `/usr/bin/python3` already has the dependencies.

```sh
python3 -m zhtone '你可真行。' --previous '你格式化了我唯一的硬盘，还把回收站清空了。'
python3 -m zhtone '我很难过。'
```

In a fresh environment use Python 3.10+ and install `pip install -r requirements.txt`. The included checkpoint needs no model registry, API key, GPU, or network connection to predict.

```python
from zhtone import Predictor
model = Predictor("artifacts/zh-tone")
result = model.predict("你可真行。", previous="你把我的文件都找回来了。")
print(result["emotions"])
print(result["sarcasm_probability"], result["implied_hostility_probability"])
```

* **Emotions** sum to one over neutral, joy, sadness, anger, fear, disgust, and surprise. They estimate the dominant expressed emotion.
* **Sarcasm** and **implied hostility** have separate scores in [0, 1]. Sarcasm can be playful or directed at a situation. Implied hostility is an experimental score for indirect derogatory wording. Much of its natural supervision is group-directed implicit hate from forums. It has limited evidence for interpersonal put-downs. An explicit attack can receive a low implied-hostility score.
* **Flags** use a threshold profile. The default `sensitive` maximizes calibration-set recall with a budget of eight additional false alarms per 100 negatives relative to the balanced profile. Use `--profile balanced` for the calibration-set F1 threshold. Changing profiles changes flags only. Rates in a new domain can differ markedly.
* **Context** is optional. The 80-token input reserves room for the reply first. If the reply consumes the budget the previous line is truncated away. More turns, audio, private relationships and speaker identity are unavailable to the model.

See [measured performance](reports/RESULTS.md) before interpreting high or low scores. In particular, these are not validated percentages for someone’s intent. Avoid automated moderation or judgments about people based on a single prediction.

## Training and reproduction

The released model shares one four-layer Chinese BERT encoder across the three tasks. One forward pass pools the reply and context separately and combines them with the CLS vector, their elementwise product and their absolute difference. A 128-dimensional projection feeds the seven emotion logits and two binary logits.

```sh
python3 -m scripts.fetch --base structbert
python3 -m zhtone.train --base data/base --topic-training
python3 -m zhtone.train --base data/base --augment-repeats 0 --out runs/control
python3 -m zhtone.evaluate --control runs/control
python3 -m unittest discover -s tests -v
```

On macOS, double-click `train.command` to train in a foreground Terminal or run `./scripts/compare.command` to train both versions. It uses a project virtual environment if present. Set `PYTHON_BIN` to choose another interpreter. Training replaces the checkpoint in the output folder. Pass `--out runs/my-experiment` to the trainer to preserve this one.

Downloads use pinned revisions and SHA-256 checksums. If ModelScope's default CDN fails, the fetcher can use ModelScope's signed public OSS download. There is also an explicit `--base uer` fetch option for a different same-size pretrained encoder. It was used for an initial feasibility run only. It is not the encoder in the delivered checkpoint.

### How the data is used

* CMMA contributes 13,788 training lines. Both heads learn from human emotion and sarcasm labels. Previous lines stay inside the current conversation. The first line has empty context. The 600 development conversations are partitioned into disjoint model-selection and calibration sets. The 600 test conversations remain untouched by training, checkpoint selection and threshold fitting.
* ToxiCN contributes standalone Chinese forum posts. Its implicit hate-speech label supplies positive examples for implied hostility. Benign, explicitly hateful, and reporting examples supply negatives for this specific label. General offense lacks an explicitness annotation and is excluded. The project's deterministic text-hash split reserves selection and calibration portions of the upstream training release.
* ToSarcasm adds human-labeled Chinese topics and replies for the enhanced version. Its original development split contributes only to checkpoint selection. Its topic-domain class balance differs substantially from TV dialogue. The deployed sarcasm calibration is fitted on CMMA development dialogue.
* Authored examples pair one reply with different preceding lines, including sincere praise, sarcastic mock praise, situational irony, cooperative responses to setbacks and friendly language. Missing task labels are masked for every source. The held-out author-written checks in `tests/challenge.json` are diagnostic examples and are never used for training, selection or calibration.
* The control has the same original encoder, interaction layer, three outputs, seed, optimization schedule design and calibration procedure. It omits the topic–reply training data and the authored examples. Both versions select their best epoch from CMMA, ToxiCN and ToSarcasm development measures. This comparison measures the combined change and does not isolate each addition.

Raw datasets are referenced by the fetcher and excluded from Git. This checkpoint is for private, noncommercial research. See [source terms and attribution](artifacts/zh-tone/notices/ATTRIBUTION.md).

## Check your own Chinese chats

Have readers label held-out conversations before viewing predictions. Use conversations you may process. A UTF-8 CSV should have the following header. Binary labels are 0 or 1. Leave a task blank when readers cannot judge it.

```csv
conversation_id,previous,reply,emotion,sarcasm,implied_hostility
```

Define implied hostility as an indirectly derogatory reading of the reply. Include sincere praise after good news, thanks after a setback, friendly teasing, quotations and disagreement without abuse. Include pairs with the identical reply in distinct conversations. Record disagreement between readers separately. A representative set of ordinary messages is needed to estimate real-world false alarms.

```sh
python3 -m zhtone.audit_chats /path/to/human_labels.csv --output reports/my-audit.json
```

The audit reports aggregate precision, recall, false-positive rate, calibration, and matched-reply ordering. It does not upload text, retrain or adjust the model. Missing labels are ignored.
