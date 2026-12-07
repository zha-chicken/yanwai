import unittest

import numpy as np

from zhtone.model import Predictor
from zhtone.social_recall_train import checked, cutoff
from zhtone.social_replies import features, preserve_context


class SocialTrainingTests(unittest.TestCase):
    def test_cutoff_with_ties(self):
        y = np.r_[np.zeros(150), np.ones(25)]
        p = np.r_[np.repeat(np.linspace(0.1, 0.8, 15), 10), np.repeat(0.88, 25)]
        t = cutoff(y, p)
        self.assertLessEqual(np.mean(p[y == 0] >= t), 0.06)
        self.assertGreater(np.mean(p[y == 1] >= t), 0.9)
        with self.assertRaises(ValueError):
            cutoff(np.zeros(3), np.zeros(3))

    def test_testing_is_separate(self):
        with self.assertRaises(ValueError):
            checked("test")

    def test_features(self):
        d, x = features(["行吧", "行吧"], ["行，行吧", "晚餐吃什么？"])
        self.assertEqual((x[0] - x[1]).nnz, 0)
        self.assertFalse(np.array_equal(d[0], d[1]))
        c = np.zeros((4, 34))
        c[1, 13] = 1
        c[2, 16] = 1
        c[3, 17] = 1
        np.testing.assert_array_equal(preserve_context(c), [False, True, True, False])


class ReleaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.new = Predictor("artifacts/v0.2.1")
        cls.old = Predictor("artifacts/v0.2")

    def test_social_default(self):
        self.assertEqual(
            self.new.thresholds(None, "social"),
            self.old.thresholds("balanced", "social"),
        )
        self.assertLess(
            self.new.thresholds(None, "social")["sarcasm"],
            self.old.thresholds(None, "social")["sarcasm"],
        )
        for p in ["今晚吃火锅还是烧烤？我都行", "我就是觉得你太敏感了，反正我懒得改。"]:
            a = self.old.predict("行吧，随便你。", p)
            b = self.new.predict("行吧，随便你。", p)
            for field in (
                "emotions",
                "sarcasm_probability",
                "implied_hostility_probability",
            ):
                self.assertEqual(a[field], b[field])
            self.assertEqual(
                b["profiles"], {"sarcasm": "balanced", "implied_hostility": "balanced"}
            )
            self.assertEqual(
                a["flags"]["implied_hostility"], b["flags"]["implied_hostility"]
            )
            self.assertEqual(
                self.new.predict("行吧，随便你。", p, profile="cautious")["flags"],
                a["flags"],
            )

    def test_other_domains_unchanged(self):
        for domain, ctx, history in [
            ("standalone", "", ()),
            ("weibo-irony", "", ()),
            ("dialogue", "我把文件弄丢了", ("我之前备份过",)),
        ]:
            args = {
                "reply": "你可真行。",
                "previous": ctx,
                "domain": domain,
                "earlier": history,
            }
            self.assertEqual(self.new.predict(**args), self.old.predict(**args))
