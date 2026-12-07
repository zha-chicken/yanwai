import json
import unittest
from pathlib import Path

import numpy as np

from zhtone.model import DEFAULT_MODEL, Predictor
from zhtone.phrase_train import key
from zhtone.stance import direction, masked, signals
from zhtone.stance_examples import (
    DEV_GROUPS,
    HOLD_GROUPS,
    TRAIN_GROUPS,
    swap_examples,
    tone_examples,
)


class DesignTests(unittest.TestCase):
    def test_subject_invariance(self):
        self.assertEqual(
            len(set(TRAIN_GROUPS + DEV_GROUPS + HOLD_GROUPS)),
            len(TRAIN_GROUPS + DEV_GROUPS + HOLD_GROUPS),
        )
        for g in TRAIN_GROUPS + DEV_GROUPS + HOLD_GROUPS:
            self.assertEqual(masked("我认为" + g + "很专业"), "我认为这类人很专业")
        self.assertIsNone(masked("昨晚下雨了。"))
        self.assertIsNone(masked("快递员你个傻逼"))
        self.assertEqual(masked("并不是说社区护理员不配。"), "并不是说这类人不配。")

    def test_fixtures_disjoint(self):
        seen = {key(r.reply) for r in tone_examples()} | {
            key(t) for t, y in swap_examples()
        }
        frames = {masked(t) for t, _ in swap_examples()}
        for file in ("v03-report.json", "stance-controls.json"):
            for _, _, t, *_ in json.loads((Path("tests") / file).read_text()):
                self.assertNotIn(key(t), seen)
        for _, *rs in json.loads(Path("tests/stance-transfer.json").read_text()):
            for t in rs:
                self.assertNotIn(masked(t), frames)
                self.assertNotIn(key(t), seen)

    def test_bounds_on_signals(self):
        self.assertFalse(signals("这导航太智能了，帮大家绕开死胡同。", "", ())[3])
        self.assertFalse(signals("他情商很高，冷场时总会救场。", "", ())[3])
        self.assertFalse(signals("好的，知道了", "临时要加班", ("warm",))[1])
        self.assertTrue(signals("好的，知道了", "临时要加班", ("smile",))[1])
        self.assertFalse(signals("好的，知道了", "文件已发送", ("smile",))[1])
        self.assertNotEqual(direction("别再说“女生学什么物理”了。"), 1)


class CheckpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.new = Predictor()
        cls.old = Predictor("artifacts/v0.3")

    def test_default_and_frozen_components(self):
        self.assertEqual(Path(DEFAULT_MODEL).name, "v0.4")
        self.assertEqual(
            self.new.meta["parameters"] - self.old.meta["parameters"], 1631
        )
        self.assertEqual(self.new.meta["format_version"], 7)
        for d, t, p in [
            ("weibo-irony", "已读🙂", ""),
            ("standalone", "今天的气温是二十三度。", ""),
            ("social", "我收到了文件。", "发给你了。"),
        ]:
            a = self.old.probabilities([t], [p], d)
            b = self.new.probabilities([t], [p], d)
            for x, y in zip(a, b):
                np.testing.assert_array_equal(x, y)

    def test_legacy_putdowns_and_praise(self):
        for t in [
            "女孩子学什么计算机，迟早干不动要转行的。",
            "一把年纪了还在网上学人家当网红，也不嫌臊得慌。",
        ]:
            self.assertTrue(self.new.predict(t)["flags"]["implied_hostility"], t)
        for t in [
            "大专毕业的同事在我们团队里实战能力非常强，一点不输名校硕士。",
            "老年大学开智能手机培训班特别实用，能帮长辈更好地融入数字生活。",
        ]:
            self.assertFalse(self.new.predict(t)["flags"]["implied_hostility"], t)

    def test_mixed_batch_and_emoji(self):
        replies = [
            "大专生就别妄想进大厂了，认清自己几斤几两吧。",
            "好的，知道了🙂",
            "今天天气真好",
        ]
        prev = ["", "今晚加班把初稿写完。", ""]
        es, ss, hs = self.new.probabilities(replies, prev)
        for i, (t, p) in enumerate(zip(replies, prev)):
            item = self.new.predict(t, p)
            np.testing.assert_allclose(
                es[i], list(item["emotions"].values()), atol=1e-5
            )
            np.testing.assert_allclose(
                [ss[i], hs[i]],
                [item["sarcasm_probability"], item["implied_hostility_probability"]],
                atol=1e-5,
            )
            self.assertAlmostEqual(es[i].sum(), 1.0, places=5)
        a, b, c = [
            self.new.predict("好的，知道了" + m, prev[1]) for m in ("", "🙂", "😊")
        ]
        self.assertGreater(b["sarcasm_probability"], a["sarcasm_probability"])
        self.assertEqual(a["sarcasm_probability"], c["sarcasm_probability"])
        self.assertFalse(b["flags"]["sarcasm"])
