import unittest

import numpy as np

from scripts.fetch_emotions import FILE
from zhtone.data import LABELS
from zhtone.model import Predictor, tokenizer
from zhtone.revision import clean, pack
from zhtone.revision_train import BASE, OUT, weibo


class PackingTests(unittest.TestCase):
    def test_emoji_isolation(self):
        self.assertEqual(clean("谢谢😊"), ("谢谢", ["happy"]))
        self.assertEqual(clean("谢谢🙂"), clean("谢谢[微笑]"))
        self.assertEqual(clean("谢谢[doGe]"), clean("谢谢[狗头]"))
        self.assertEqual(clean("谢谢𠀀"), ("谢谢", []))
        self.assertNotEqual(clean("😊")[0], clean("🎉")[0])
        self.assertEqual(clean("只在[这里]"), ("只在[这里]", []))

    def test_tail_and_boundaries(self):
        tok = tokenizer(BASE)
        p = "甲" * 170 + "数据库全删了"
        r = "这" * 180 + "真棒"
        for older in [(), ("昨天爽约", "上周迟到")]:
            ids, types = pack(tok, [r], [p], [older])[0]
            self.assertLessEqual(len(ids), 128)
            segs = tok.convert_ids_to_tokens(ids)
            self.assertIn("棒", segs[: types.index(1)])
            self.assertIn("删", segs[types.index(1) :])
            self.assertIn("甲", segs[types.index(1) :])
            if older:
                self.assertIn("爽", segs)
            self.assertEqual(len(ids), len(types))

    @unittest.skipUnless(FILE.exists(), "requires NLPCC corpus")
    def test_nlpcc_groups_and_sentences(self):
        from zhtone.phrase_train import key

        s = weibo()
        used = set()
        texts = set()
        for rows in s.values():
            groups = {r.group for r in rows}
            ts = {key(r.reply) for r in rows}
            self.assertFalse(groups & used or ts & texts)
            self.assertEqual({r.emotion for r in rows}, set(range(7)))
            used.update(groups)
            texts.update(ts)


@unittest.skipUnless((OUT / "revision.npz").is_file(), "requires v0.2 checkpoint")
class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = Predictor(OUT)
        cls.old = Predictor(BASE)

    def test_forward_and_symbols(self):
        t = "恭喜你通过考试"
        a, b, c = (self.m.predict(t + s) for s in ("", "😊", "𠀀"))
        self.assertEqual(a["sarcasm_probability"], b["sarcasm_probability"])
        self.assertEqual(a["sarcasm_probability"], c["sarcasm_probability"])
        self.assertNotEqual(a["emotions"], b["emotions"])
        self.assertAlmostEqual(sum(b["emotions"].values()), 1.0)
        self.assertTrue(np.isfinite(list(b["emotions"].values())).all())
        self.assertEqual(
            self.m.predict("好了好了，这下好了")["sarcasm_decision"], "needs_context"
        )

    def test_earlier(self):
        a = self.m.predict("没事，你忙你的吧", "今天有事得晚到。", domain="dialogue")
        b = self.m.predict(
            "没事，你忙你的吧",
            "今天有事得晚到。",
            domain="dialogue",
            earlier=["他又临时取消了会议。"],
        )
        self.assertNotEqual(a["emotions"], b["emotions"])
        self.assertNotEqual(
            a["implied_hostility_probability"], b["implied_hostility_probability"]
        )
        with self.assertRaises(ValueError):
            self.m.predict("好", "前文", domain="social", earlier=["另一个消息"])

    def test_mixed_batch(self):
        rs = ["我好紧张", "我好紧张"]
        ps = ["", "明天要出结果。"]
        a = self.m.probabilities(rs, ps)
        for i, r in enumerate(rs):
            q = self.m.predict(r, ps[i])
            np.testing.assert_allclose(
                [q["emotions"][k] for k in LABELS], a[0][i], atol=1e-5
            )
            self.assertAlmostEqual(q["sarcasm_probability"], a[1][i], places=5)

    def test_regression_probes(self):
        for t, label in (("气死我了！", "anger"), ("真恶心！", "disgust")):
            p = self.m.predict(t)["emotions"]
            self.assertEqual(max(p, key=p.get), label)
        r = "行吧，随便你。"
        a = self.m.predict(r, "今晚吃火锅还是烧烤？我都行")
        b = self.m.predict(r, "我就是觉得你太敏感了，反正我懒得改。")
        self.assertGreater(b["sarcasm_probability"], a["sarcasm_probability"])

    def test_new_default_and_thresholds(self):
        a = self.m.predict("行吧，随便你。", "今晚吃火锅还是烧烤？我都行")
        b = self.m.predict(
            "行吧，随便你。", "今晚吃火锅还是烧烤？我都行", profile="balanced"
        )
        self.assertEqual(
            a["profiles"], {"sarcasm": "cautious", "implied_hostility": "balanced"}
        )
        self.assertEqual(a["sarcasm_probability"], b["sarcasm_probability"])
        self.assertGreater(
            self.m.thresholds(None, "social")["sarcasm"],
            self.m.thresholds("balanced", "social")["sarcasm"],
        )
        with self.assertRaises(ValueError):
            self.m.predict("好", profile="cautious")
