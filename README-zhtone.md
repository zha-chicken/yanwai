# Chinese emotion, sarcasm and implied hostility

[ZHTone v0.4](artifacts/v0.4) scores Chinese messages offline with 9,058,565 parameters. It returns seven emotion probabilities, a sarcasm score and an implied-hostility score. This release improves detection of put-downs aimed at a group and recognizes more sarcastic standalone comments. On social topic–reply pairs, the default retained 23.0% recall and an 8.3% false-positive rate. [Evaluation and known failures](reports/STANCE-V04.md) · [Portable checkpoint](releases/zhtone-v0.4.zip).

## Try it

From the project directory, run these commands. In a fresh environment install the dependencies from [requirements.txt](artifacts/v0.4/requirements.txt).

```sh
python3 -m zhtone '没事，我帮你撤回重新发一份就行，别着急。' --previous '不好意思，我把文件发错版本了。'
python3 -m zhtone '好了好了，这下好了'
python3 -m zhtone '行吧，随便你。' --previous '今晚吃火锅还是烧烤？我都行'
python3 -m zhtone '行吧，随便你。' --previous '我就是觉得你太敏感了，反正我懒得改。'
python3 -m zhtone '这效率真高。' --previous '系统上线后，办事要多等两个小时。' --profile balanced
```

| Domain | Input | Default sarcasm or irony profile |
|---|---|---|
| `standalone` | A phrase without a previous message. Recognized ambiguous wording such as “好了好了，这下好了” also returns `sarcasm_decision: needs_context`. | Balanced |
| `social` | Parent message or topic in `--previous` and the current reply as the argument. Selected automatically when a parent is supplied. | Balanced |
| `dialogue` | Give the immediately preceding turn in `--previous` and optionally repeat `--earlier` for up to two older lines, oldest first. Evaluated on TV transcripts. | Sensitive |
| `weibo-irony` | A standalone post. Returns `irony_probability`, which measures the broader Weibo irony label. | Balanced |

On the social test, the default balanced setting caught 23.0% of sarcastic replies with an 8.3% false-positive rate. Use `--profile cautious` for a stricter social cutoff. `--profile sensitive` caught 38.7% with a 15.4% false-positive rate. The score is unchanged across profiles. Cautious uses the balanced cutoff for implied hostility. Sensitive dialogue raises many false alarms and is a poor default for ordinary social replies.

```python
from zhtone import Predictor

model = Predictor()
result = model.predict("行吧，随便你。", previous="今晚吃火锅还是烧烤？我都行")
print(result["emotions"], result["sarcasm_probability"], result["flags"])
```

## What changed

v0.4 adds a small classifier that replaces recognized group names with a shared placeholder and evaluates exclusion, support, and factual language around it. A group mention alone leaves the original score unchanged. Other corrections address backhanded praise, reassurance, and ambiguous emoji on acknowledgements after demands. On eight authored groups evaluated separately, the put-down ranked above both benign alternatives for all eight. Three benign statements still triggered a hostility flag. Natural comments show a smaller improvement in recall and more false alarms. The standalone sarcasm cutoff is 0.530. The social cutoff stays at 0.840 because a lower candidate exceeded the 10% false-positive limit on the public benchmark.

v0.3 added 189 fitted coefficients to the frozen v0.2.1 model. They use combinations of wording and context to correct scores for reassurance, practical help, belittling, mock praise, and literal surprise. In v0.3, sarcasm in a standalone comment used a balanced cutoff of 0.564. Its social cutoff was 0.840. These language cues cover only some ways of saying the same thing.

The release keeps the original four-layer StructBERT encoder. A new emotion classifier learns from labeled Weibo sentences, TV dialogue and authored conversational contrasts. It can use the other tone scores and the relationship between the reply and the preceding message. Additional learned weights combine wording cues with context, including agreement after blame, praise after a mistake, constructive feedback and backhanded praise. Known emoji and platform tags are represented separately, and long messages retain tokens from both ends within a 128-token encoder budget. Earlier turns can influence all three outputs in dialogue mode.

Interpret the scores as estimates of how the text reads. Private intent cannot be verified from a message. Joy is possible in playful sarcasm, implied hostility excludes explicit abuse, and a negative flag can still miss a subtle put-down. For ambiguous standalone phrases, read the `sarcasm_decision` field before drawing a conclusion from the scores.

## Saved versions and reproduction

All saved releases include inference code, weights, Python requirements and checksums. Their launchers also work from outside this directory when invoked by absolute path.

```sh
python3 artifacts/v0.4/predict.py '您这情商高得简直能把天聊死。'
python3 artifacts/v0.3/predict.py '行吧，随便你。' --previous '反正我懒得改。'
python3 artifacts/v0.2.1/predict.py '行吧，随便你。' --previous '反正我懒得改。'
python3 artifacts/v0.2/predict.py '我真的受够了！'
python3 artifacts/v0.1/predict.py '我真的受够了！'
(cd artifacts/v0.4 && shasum -a 256 -c SHA256SUMS)
```

To reproduce the training and paired evaluation with the research datasets and saved v0.1 encoder, run the following commands. The first four download the pinned sources.

```sh
python3 -m scripts.fetch --base structbert
python3 -m scripts.fetch_ciron
python3 -m scripts.fetch_comments
python3 -m scripts.fetch_emotions
./scripts/revision.command --out runs/reproduced-v02
python3 -m zhtone.revision_evaluate --model runs/reproduced-v02 --output runs/reproduced-v02-eval.json
./scripts/pragmatics.command --out runs/reproduced-v03
python3 -m zhtone.pragmatics_evaluate --model runs/reproduced-v03 --output runs/reproduced-v03-eval.json
./scripts/stance.command --out runs/reproduced-v04
python3 -m zhtone.stance_evaluate --model runs/reproduced-v04 --output runs/reproduced-v04-eval.json
python3 -m unittest discover -s tests -v
```

The trainer selects MPS on supported Macs. Run the script in Terminal to follow training in the foreground. The [checkpoint metadata](artifacts/v0.4/metadata.json) records the extra parameters and threshold selection in the `stance` section. [Provenance](artifacts/v0.4/provenance.json) and [source notices](artifacts/v0.4/notices/ATTRIBUTION.md) identify the original artifacts. This is a local, noncommercial research model. Historical write-ups remain available for [v0.3](reports/PRAGMATICS-V03.md), [v0.2.1](reports/SOCIAL-RECALL.md), [v0.2](reports/REVISION-V02.md), [v3 / release v0.1](reports/STANDALONE-V3.md), [v2](reports/DOMAIN-V2.md) and [v1](README-v1.md).

## Experimental social sarcasm comparison

The [unseen-topic experiment](reports/ENCODER-COMPARISON.md) compares a frozen encoder, a trainable final transformer block, and full encoder training against the shipped v0.3 model. All three use the same labeled Weibo replies. Training, epoch selection, cutoff calibration, and evaluation use distinct news topics. These are separate research checkpoints for social sarcasm. The normal CLI continues to use v0.4 for all three tasks.

## Measure false alarms in your own replies

Use messages you have permission to process. Have readers label them before seeing predictions. Include literal complaints, sincere praise, friendly teasing, quotations and ambiguous cases. Leave uncertain labels blank. A minimal sarcasm CSV has the header `conversation_id,previous,reply,sarcasm` with labels 0 or 1. Optional fields include `earlier_1`, `earlier_2`, `emotion` and `implied_hostility`.

```sh
python3 -m zhtone.audit_chats /path/to/labeled-replies.csv --domain social --output reports/my-audit.json
```

Omit `--domain` for mixed standalone and contextual input. The command writes aggregate results locally. A representative sample of nonsarcastic replies measures false alarms. Estimating recall also requires positive examples.
