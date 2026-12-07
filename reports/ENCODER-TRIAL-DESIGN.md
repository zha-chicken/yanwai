# Social encoder comparison protocol

The endpoint is sarcasm recall on held-out Weibo news topics at two strict false-positive limits, 10% and 3%. The shipped v0.3 pipeline is the baseline. This experiment changes no production checkpoint. It is specific to sarcasm on social replies.

## Data and partitions

Use the [CCAC 2024 task](https://github.com/pjzj220113/chinese-sarcasm-calculation) and the [pinned public mirror](https://github.com/yanjiachu/SarcasmDetection/tree/76cb30b08d5e407ba1c5adeced45c416ae4f7122/data). Use only the topic title, current reply, and binary sarcasm label. All variants receive the same text, with no annotation-derived input. Use the source topic ID as the group. Sort distinct topic titles by a salted hash, independent of model scores, then assign 17 to training, 5 to epoch selection, 8 to threshold calibration and 10 to final testing. Cross-topic duplicate replies and conflicting duplicates are removed. Drop replies matching normalized text in the older public corpora checked by the loader. Use a single row for within-topic exact duplicates. No CCAC normalized title may be present in the historical ToSarcasm corpus.

The local preprocessing manifest records hash fingerprints and counts. It inspects labels for consistency during deduplication. Held-out scores are not available during fitting or threshold selection. Different news events can still share broad subjects.

## Models and cutoffs

All three candidates start with v0.3's neural weights, including its sarcasm output row. They share one binary head architecture. The frozen candidate trains the head only. Partial training also updates the fourth and final transformer block. Full training updates the embeddings and all four blocks. The stock v0.3 baseline retains its scoring corrections. Its shipped cutoff and both recalibrated cutoffs will be reported.

Each candidate trains for four epochs on the same individual examples, batches and topic/class weights for each matched seed. AdamW uses a head learning rate of 0.00030 and an encoder learning rate of 0.000025. Selection maximizes the mean normalized partial ROC area over 0–3% and 0–10% FPR on selection topics. The first seed (20261206) is the primary comparison. The second (1729) measures sensitivity to training order and dropout. There is no seed selection or ensemble.

The primary cutoff for each limit is the stricter of two thresholds from calibration negatives. One budgets 75% of the allowed false alarms. The other takes the 95th percentile of negative-score cutoffs from 600 whole-topic bootstrap samples at the nominal cap. Ties are excluded at the boundary. As a secondary comparison, also record the lowest rank-based cutoff that stays strictly below the nominal cap on the pooled calibration negatives. Both policies must be fixed before applying them to the test. Candidate cutoffs operate on raw logits. They do not give calibrated probabilities.

## Reporting

Report all arms and both targets, including misses. Give TP/positive and FP/negative denominators, the shipped baseline, topic-cluster intervals, paired differences and individual-topic failures. A pooled rate below a target is an empirical result. A clustered 95% upper endpoint above the target is a reason for caution. Historical ToSarcasm is an additional distribution-shift check using the same cutoffs. Its official test shares most topics with historical v0.3 training and development, so it cannot replace the primary test. Do not use test outcomes to retune cutoffs or replace the release default.
