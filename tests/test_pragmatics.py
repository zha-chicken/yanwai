import json
import unittest
from pathlib import Path

import numpy as np

from zhtone.model import Predictor
from zhtone.phrase_train import key
from zhtone.pragmatics import NAMES, cues
from zhtone.pragmatics_examples import examples


class PragmaticTests(unittest.TestCase):
    def test_disjoint_fixtures(self):
        training = {(key(r.previous), key(r.reply)) for r in examples()}
        for f in (
            "v021-report.json",
            "pragmatics-transfer.json",
            "pragmatics-final-check.json",
        ):
            rows = json.loads((Path("tests") / f).read_text())
            self.assertFalse(training & {(key(p), key(r)) for _, p, r, *_ in rows})

    def test_quotation_and_scope(self):
        def names(t, p=""):
            return {k for k, v in zip(NAMES, cues(t, p, [])) if v}

        self.assertNotIn("identity_exclusion", names("别再说“女生学什么物理”了。"))
        self.assertNotIn(
            "support_after_distress",
            names("别自责，以你的能耐也就能抄一下。", "我搞砸了。"),
        )
        self.assertNotIn(
            "mock_praise_context", names("谢谢你。", "文件误删了，后来找回来了。")
        )
        self.assertNotIn("anticipatory_anxiety", names("患者焦虑得睡不着。"))
        self.assertIn(
            "mock_praise_context", names("真稳妥。", "我把预约取消了，没来得及通知你。")
        )
        self.assertNotIn(
            "repaired_praise", names("真稳妥。", "我把预约取消了，没来得及通知你。")
        )
        self.assertIn("hands_on_help", names("我来帮你吧！", "那套工具我搬不动。"))
        self.assertNotIn(
            "hands_on_help", names("我帮你吧，让你付出代价。", "什么意思？")
        )


class InferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.new = Predictor("artifacts/v0.3")
        cls.old = Predictor("artifacts/v0.2.1")

    def test_release(self):
        self.assertEqual(self.new.meta["format_version"], 6)
        self.assertEqual(
            self.new.thresholds(None, "social"), self.old.thresholds(None, "social")
        )
        self.assertLess(
            self.new.thresholds(None, "standalone")["sarcasm"],
            self.old.thresholds(None, "standalone")["sarcasm"],
        )

    def test_same_mistake_different_replies(self):
        p = "我手滑把唯一的工作文档清空了。"
        a = self.new.predict("没关系，我帮你找备份。", p)
        b = self.new.predict("你办事可真是靠谱。", p)
        self.assertFalse(any(a["flags"].values()))
        self.assertTrue(b["flags"]["sarcasm"])
        self.assertNotEqual(max(a["emotions"], key=a["emotions"].get), "anger")
        self.assertNotEqual(max(b["emotions"], key=b["emotions"].get), "joy")

    def test_markers_and_unchanged_route(self):
        for suffix in ("", "🙂", "[微笑]", "[狗头]"):
            e = self.new.predict("你可真厉害，什么都懂" + suffix)["emotions"]
            self.assertNotEqual(max(e, key=e.get), "joy")
        for r, d, p in [
            ("太好了😊", "weibo-irony", ""),
            ("清单已经打印好。", "social", "请确认一下。"),
        ]:
            self.assertEqual(
                self.new.predict(r, p, domain=d), self.old.predict(r, p, domain=d)
            )
        self.assertEqual(
            self.new.predict("好了好了，这下好了")["sarcasm_decision"], "needs_context"
        )

    def test_mixed_batch(self):
        r = ["不会吧，昨晚才说暂停，怎么今天就开放了？", "不用自责，我来联系对方。"]
        ps = ["", "不好意思，地址填错了。"]
        e, s, h = self.new.probabilities(r, ps)
        for i, (t, p) in enumerate(zip(r, ps)):
            a = self.new.predict(t, p)
            np.testing.assert_allclose(e[i], list(a["emotions"].values()), atol=1e-5)
            np.testing.assert_allclose(
                [s[i], h[i]],
                [a["sarcasm_probability"], a["implied_hostility_probability"]],
                atol=1e-5,
            )
