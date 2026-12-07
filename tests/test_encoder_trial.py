import unittest
from pathlib import Path

import numpy as np

from zhtone.encoder_trial import (
    BASE,
    dataset,
    fields,
    key,
    lock_thresholds,
    low_auc,
    social_net,
    topics_partition,
)
from zhtone.encoder_trial_calibrate import nominal
from zhtone.encoder_trial_evaluate import boot, topic_counts
from zhtone.model import Predictor


class ProtocolTests(unittest.TestCase):
    def test_disjoint_groups_and_dedup(self):
        if not Path("data/ccac-social/train.json").is_file():
            self.skipTest("CCAC files are not installed")
        sets, manifest = dataset()
        self.assertEqual(manifest["source_rows"], 23591)
        seen = set()
        topics = set()
        for p, n in zip(("train", "select", "cal", "test"), (17, 5, 8, 10)):
            _, _, y, g = fields(sets[p])
            rkeys = {key(t) for _, _, t, _ in sets[p]}
            self.assertEqual(len(sets[p]), len(rkeys))
            self.assertFalse(rkeys & seen)
            seen |= rkeys
            self.assertEqual(len(set(g)), n)
            self.assertFalse(set(g) & topics)
            topics.update(g)
            self.assertEqual(set(y), {0, 1})
        ts = {i: str(i) for i in range(40)}
        self.assertEqual(
            topics_partition(ts), topics_partition(dict(reversed(list(ts.items()))))
        )

    def test_tied_thresholds_and_strict_caps(self):
        y = np.array([0] * 100 + [1] * 100)
        s = np.r_[np.arange(100), np.arange(100)]
        g = np.tile(np.arange(10), 20)
        for q, limit in [(0.10, 9), (0.03, 2)]:
            thr = nominal(s, y, q)
            self.assertEqual(int(np.sum(s[y == 0] >= thr)), limit)
        cuts = lock_thresholds(s, y, g)
        for k, q in [("10pct", 0.1), ("3pct", 0.03)]:
            self.assertLess(np.mean(s[y == 0] >= cuts[k]), q)
        self.assertGreaterEqual(cuts["3pct"], cuts["10pct"])
        self.assertGreater(nominal(np.zeros_like(s, dtype=float), y, 0.03), 0)

    def test_area_and_paired_bootstrap(self):
        y = np.array([0, 0, 1, 1, 0, 0, 1, 1])
        s = y.astype(float)
        g = np.repeat([1, 2], 4)
        self.assertAlmostEqual(low_auc(y, s), 1)
        self.assertAlmostEqual(low_auc(y, -s), 0)
        t = topic_counts(g, y, s >= 0.5)
        _, d = boot([t, t])
        self.assertEqual(d, {"recall": [0, 0], "fpr": [0, 0]})

    def test_encoder_trainability(self):
        for mode, expected in [("frozen", 0), ("partial", 1), ("full", 4)]:
            m = social_net(Predictor(BASE), mode)
            self.assertEqual(
                sum(
                    any(p.requires_grad for p in layer.parameters())
                    for layer in m.bert.encoder.layer
                ),
                expected,
            )
            self.assertEqual(
                any(p.requires_grad for p in m.bert.embeddings.parameters()),
                mode == "full",
            )
            self.assertEqual(m.head.out_features, 1)
