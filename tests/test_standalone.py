import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.fetch import sha
from zhtone.model import Predictor
from zhtone.phrase_examples import examples
from zhtone.phrase_train import comments, key, pools
from zhtone.phrases import wording

V3 = Path("artifacts/zh-tone-v3")


class WordingTests(unittest.TestCase):
    def test_cues(self):
        for t in ("好了好了，这下好了", "好，好，这回可好了", "行啦行啦，这次好了！"):
            self.assertIn("sarcasm", wording(t)["possible_tones"])
        for t in (
            "好啦好啦，不着急。",
            "别说“你也配”这种话。",
            "谢谢你全家专程来帮忙。",
            "就凭你的实力，能赢。",
        ):
            self.assertIsNone(wording(t))
        for t in ("呵呵。", "真有你的！", "你可真行啊。"):
            self.assertEqual(wording(t)["reading"], "ambiguous")
        self.assertIsNone(wording("小朋友呵呵笑着跑过来。"))
        self.assertNotIn(key("好了好了，这下好了"), {key(t) for t, _, _ in examples()})

    @unittest.skipUnless(
        Path("data/comments/emoji_comments.csv").exists(), "requires research data"
    )
    def test_comment_disjoint(self):
        ps = [{key(t) for t, _ in rows} for rows in pools().values()]
        ps.append({key(t) for t, _ in comments("1000_for_test.csv")})
        for i, a in enumerate(ps):
            for b in ps[i + 1 :]:
                self.assertFalse(a & b)


@unittest.skipUnless((V3 / "standalone.npz").exists(), "requires v3")
class InferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = Predictor(V3)
        cls.old = Predictor("artifacts/zh-tone-v2")

    def test_trigger_abstention(self):
        a = self.m.predict("好了好了，这下好了" + chr(160))
        self.assertEqual(a["domain"], "standalone")
        self.assertEqual(a["sarcasm_decision"], "needs_context")
        self.assertFalse(a["flags"]["implied_hostility"])
        self.assertIn("emotion_caveat", a)
        self.assertEqual(
            sha(V3 / "standalone.npz"),
            self.m.meta["standalone_sha256"],
        )

    def test_standalone_contrasts(self):
        a, b = (
            self.m.predict("行，行，这回好了，" + ending)
            for ending in ("名单找回了。", "名单全没了。")
        )
        self.assertLess(a["sarcasm_probability"], b["sarcasm_probability"])
        self.assertFalse(a["flags"]["sarcasm"])
        self.assertTrue(b["flags"]["sarcasm"])
        self.assertFalse(b["flags"]["implied_hostility"])
        self.assertTrue(
            self.m.predict("以你的水平，能看懂目录就不错了。")["flags"][
                "implied_hostility"
            ]
        )
        self.assertFalse(self.m.predict("好好好！我们周六一起去。")["flags"]["sarcasm"])

    def test_routing_and_parity(self):
        t, p = "太好了。", "来了。"
        self.assertEqual(self.m.predict(t, p), self.old.predict(t, p))
        self.assertEqual(
            self.m.predict(t, domain="social"), self.old.predict(t, domain="social")
        )
        domains = ["standalone", "social"]
        batch = self.m.probabilities([t, t], ["", p])
        for i, d in enumerate(domains):
            single = self.m.probabilities([t], [["", p][i]], d)
            for a, b in zip(batch, single):
                np.testing.assert_allclose(a[i], b[0], atol=1e-6)
        with self.assertRaises(ValueError):
            self.old.predict(t, domain="standalone")
        with self.assertRaises(ValueError):
            self.m.predict(t, p, domain="standalone")
        with self.assertRaises(ValueError):
            self.m.predict(t, earlier=["丙"])
        self.assertEqual(
            self.m.predict(t)["sarcasm_probability"],
            self.m.predict(t, profile="sensitive")["sarcasm_probability"],
        )

    def test_audit_routing(self):
        from zhtone.audit_chats import audit

        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "rows.csv"
            f.write_text(
                "conversation_id,reply,previous,sarcasm\nA,好了好了，这下好了,,0\nB,行,出发,0\n"
            )
            r = audit(f, V3)
            self.assertEqual(r["by_domain"]["standalone"]["sarcasm_needs_context"], 1)
            for route, v in r["by_domain"].items():
                self.assertEqual(
                    v["sarcasm"]["default"]["threshold"],
                    self.m.thresholds(None, route)["sarcasm"],
                )
