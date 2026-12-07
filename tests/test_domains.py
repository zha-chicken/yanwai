import tempfile
import unittest
from pathlib import Path

import numpy as np

from zhtone.data import ciron, cmma
from zhtone.domain_train import BUDGET, cap, part, splits
from zhtone.model import DEFAULT_MODEL, Predictor
from zhtone.sarcasm import lexical


class DomainTests(unittest.TestCase):
    def test_threshold_respects_ties(self):
        p = np.array([0.7, 0.7, 0.7, 0.25, 0.7])
        y = np.array([0, 0, 0, 0, 1])
        self.assertGreater(cap(p, y, 0.25), 0.7)
        self.assertGreater(cap(p, y, 0), 0.7)
        self.assertLessEqual(cap(p, y, 0.75), 0.7)

    @unittest.skipUnless(
        (Path(DEFAULT_MODEL) / "sarcasm.npz").exists(), "requires trained readout"
    )
    def test_all_negative_chat_audit(self):
        from zhtone.audit_chats import audit

        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "labels.csv"
            f.write_text(
                "conversation_id,previous,reply,sarcasm\na,收到了吗,谢谢,0\nb,今天放假吗,是的,0\n"
            )
            v = audit(f, DEFAULT_MODEL)["sarcasm"]["default"]
            self.assertEqual(v["fp"] + v["tn"], 2)
            self.assertEqual(v["false_positive_rate"], v["fp"] / 2)
            self.assertNotIn("recall", v)

    def test_lexical_keeps_roles(self):
        a = lexical(["谢谢", "谢谢", "收到"], ["收到", "收到", "谢谢"])
        self.assertEqual((a[0] - a[1]).nnz, 0)
        self.assertGreater((a[0] - a[2]).nnz, 0)

    def test_irony_mapping(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x"
            p.write_text("完全没有\t1\n大概没有\t2\n不确定\t3\n有一点\t4\n很明显\t5\n")
            self.assertEqual([r.sarcasm for r in ciron(p)], [0, 0, 1, 1])

    def test_causal_history(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.csv"
            p.write_text(
                "ConversationID,UtteranceID,Utterance,Emotion,Sarcasm\n"
                + "".join(
                    f"G,G_U_{i},{c},joy,none\n" for i, c in enumerate("甲乙丙丁戊")
                )
                + "B,B_U_1,问,joy,none\n",
                encoding="gb18030",
            )
            rows = cmma(p)
            self.assertEqual(rows[-2].earlier, ("乙", "丙"))
            self.assertEqual(rows[-2].previous, "丁")
            self.assertEqual((rows[-1].previous, rows[-1].earlier), ("", ()))

    @unittest.skipUnless(
        Path("data/raw/ciron-dev.tsv").exists(), "requires corpus files"
    )
    def test_dev_group_separation(self):
        _, va = splits(Path("data/raw"), "social")
        seen = {}
        for r in va:
            group = r.previous if r.source == "tosarcasm" else r.group
            self.assertEqual(seen.setdefault(group, part(r)), part(r))
        self.assertEqual(set(seen.values()), {"op", "cal", "select"})

    @unittest.skipUnless(
        (Path(DEFAULT_MODEL) / "sarcasm.npz").exists(), "requires trained readout"
    )
    def test_released_domains(self):
        from scripts.fetch import sha

        model = Predictor("artifacts/zh-tone-v2")
        old = Predictor("artifacts/zh-tone")
        self.assertEqual(
            sha(Path("artifacts/zh-tone-v2/sarcasm.npz")), model.meta["readout_sha256"]
        )
        for r, p in [("你可真行。", "他帮我找回了文件。"), ("谢谢。", "")]:
            a = old.predict(r, p)
            social = model.predict(r, p)
            dialog = model.predict(r, p, domain="dialogue")
            self.assertEqual(social["domain"], "social")
            self.assertEqual(
                social["profiles"],
                {"sarcasm": "balanced", "implied_hostility": "sensitive"},
            )
            self.assertEqual(
                social["flags"]["implied_hostility"], a["flags"]["implied_hostility"]
            )
            self.assertEqual(social["emotions"], a["emotions"])
            self.assertEqual(
                dialog["implied_hostility_probability"],
                a["implied_hostility_probability"],
            )
            self.assertNotEqual(
                social["sarcasm_probability"], dialog["sarcasm_probability"]
            )
            self.assertEqual(
                social["sarcasm_probability"],
                model.predict(r, p, "balanced")["sarcasm_probability"],
            )
        with self.assertRaises(ValueError):
            model.predict("嗯", domain="social", earlier=["甲"])
        with self.assertRaises(ValueError):
            model.predict("嗯", earlier=["甲"], domain="dialogue")
        with self.assertRaises(ValueError):
            model.predict("嗯", "甲", domain="weibo-irony")
        single = model.predict("嗯", domain="weibo-irony")
        self.assertTrue(0 <= single["irony_probability"] <= 1)
        self.assertNotIn("sarcasm_probability", single)
        for d in ("dialogue", "social"):
            for points in model.meta["sarcasm_domains"][d]["operating_point"].values():
                for k, m in points.items():
                    self.assertLessEqual(m["false_positive_rate"], BUDGET[d][k])
        ds = ["甲", "乙", "丙"]
        f = lambda earlier: model.predict(
            "你可真行。", "太好了。", domain="dialogue", earlier=earlier
        )
        self.assertEqual(f(ds), f(ds[-2:]))
        self.assertNotEqual(f([])["sarcasm_probability"], f(ds)["sarcasm_probability"])
