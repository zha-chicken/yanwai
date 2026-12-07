import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.fetch import verify_data
from zhtone.data import LABELS, Row, cmma, split_data, toxicn
from zhtone.evaluate import matched
from zhtone.examples import augmentation
from zhtone.metrics import binary_metrics, summary, thresholds
from zhtone.model import Predictor, encode, tokenizer


class PipelineTests(unittest.TestCase):
    def test_cmma_boundaries_and_typo(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.csv"
            p.write_text(
                "CoversationID,UtteranceID,Utterance,Emotion,Sarcasm\nC_1,C_1_U_1,甲,joy,none\nC_1,C_1_U_,乙,digust,sarcastic\nC_2,C_2_U_1,丙,neutral,none\n,,,,\n",
                encoding="gb18030",
            )
            rows = cmma(p)
            self.assertEqual([r.previous for r in rows], ["", "甲", ""])
            self.assertEqual(rows[1].emotion, LABELS.index("disgust"))
            self.assertEqual(rows[1].hostility, -1)
            with p.open("a", encoding="gb18030") as f:
                f.write("C_1,C_1_U_1,甲,joy,none\n")
            with self.assertRaises(ValueError):
                cmma(p)

    def test_toxicn_labels(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x"
            p.write_text(
                json.dumps(
                    [
                        {
                            "expression": e,
                            "toxic": int(t > 0),
                            "toxic_type": t,
                            "content": str(i),
                        }
                        for i, (t, e) in enumerate(
                            [(0, 0), (1, 0), (2, 1), (2, 2), (2, 3)]
                        )
                    ]
                )
            )
            rows = toxicn(p)
            self.assertEqual([r.hostility for r in rows], [0, 0, 1, 0])
            self.assertTrue(all(r.sarcasm == r.emotion == -1 for r in rows))

    def test_augmentation_diagnostic_separation(self):
        aug = augmentation()
        keys = {(r.previous, r.reply) for r in aug}
        challenge = json.loads(Path("tests/challenge.json").read_text())
        self.assertFalse(keys & {(p, r) for _, p, r, *_ in challenge})
        self.assertTrue(any(r.sarcasm == 1 and r.hostility == 0 for r in aug))
        self.assertTrue(any(r.sarcasm == 0 and r.hostility == 1 for r in aug))

    @unittest.skipUnless(
        Path("artifacts/zh-tone/metadata.json").is_file(), "requires trained checkpoint"
    )
    def test_private_audit(self):
        from zhtone.audit_chats import audit

        with tempfile.TemporaryDirectory() as q:
            p = Path(q) / "chats.csv"
            p.write_text(
                "conversation_id,previous,reply,emotion,sarcasm,implied_hostility\n"
                "A,一小时才到,真快啊,anger,1,0\nB,转眼就好了,真快啊,joy,0,\n",
                encoding="utf-8",
            )
            result = audit(p, "artifacts/zh-tone")
            self.assertEqual(
                result["same_reply_across_chats"]["opposite_label_pairs"], 1
            )
            self.assertIn("warning", result["hostility"])
            self.assertNotIn("一小时才到", json.dumps(result, ensure_ascii=False))

    def test_thresholds(self):
        p = np.linspace(0.03, 0.88, 35)
        y = np.array([int(i % 3 == 0 or i > 27) for i in range(35)])
        b, s = thresholds(p, y)
        self.assertLessEqual(s, b)
        br, sr = summary(y, p, b), summary(y, p, s)
        self.assertGreaterEqual(sr["recall"], br["recall"])
        self.assertLessEqual(
            sr["false_positive_rate"], br["false_positive_rate"] + 0.080001
        )

    def test_tie_scores(self):
        p = np.repeat(0.4, 10)
        y = np.array([0, 1] * 5)
        m = binary_metrics(y, p, {"balanced": 0.4})
        self.assertAlmostEqual(m["roc_auc"], 0.5)
        self.assertAlmostEqual(m["average_precision"], 0.5)
        rows = [
            Row("甲", "回复", 0, 1, -1, "cmma", "g1", "1"),
            Row("乙", "回复", 0, 0, -1, "cmma", "g2", "2"),
        ]
        self.assertEqual(
            matched(rows, [0.5, 0.5], set())["macro_ranking_accuracy"], 0.5
        )
        self.assertEqual(
            matched(rows, [0.5, 0.5], {("甲", "回复")})["opposite_label_pairs"], 0
        )

    @unittest.skipUnless(
        Path("data/raw/train.csv").is_file(),
        "download for offline corpus integrity checks",
    )
    def test_official_splits(self):
        verify_data(Path("data/raw"))
        s = split_data("data/raw", True)
        self.assertEqual(
            sum(r.source == "cmma" for rows in s.values() for r in rows), 21795
        )
        self.assertEqual(sum(r.source == "cmma" for r in s["test"]), 3961)

    @unittest.skipUnless(
        Path("artifacts/zh-tone/metadata.json").is_file(), "requires trained checkpoint"
    )
    def test_real_prediction(self):
        m = Predictor()
        a = m.predict("你真行。", "我帮你修好了电脑。")
        b = m.predict("你真行。", "我帮你修好了电脑。", "balanced")
        self.assertAlmostEqual(sum(a["emotions"].values()), 1)
        self.assertEqual(len(a["emotions"]), 7)
        for name in [
            "emotions",
            "implied_hostility_probability",
            "sarcasm_probability",
        ]:
            self.assertEqual(a[name], b[name])
        self.assertEqual(a["flags"].keys(), {"sarcasm", "implied_hostility"})
        for name in ["implied_hostility_probability", "sarcasm_probability"]:
            self.assertTrue(0 <= a[name] <= 1)
        self.assertTrue(all(np.isfinite(list(m.predict("嗯")["emotions"].values()))))
        with self.assertRaises(ValueError):
            m.predict("   ")
        with self.assertRaises(ValueError):
            m.predict("好", profile="garbage")

    @unittest.skipUnless(
        Path("artifacts/zh-tone/vocab.txt").is_file(), "requires tokenizer"
    )
    def test_pair_encoding(self):
        t = tokenizer("artifacts/zh-tone")
        for ctx in ["之前的事。", "长" * 500, ""]:
            ids, typ = encode(t, ["短回复"], [ctx], 12)[0]
            self.assertEqual(
                ids[1:4], t("短回复", add_special_tokens=False)["input_ids"]
            )
            self.assertEqual(ids[0], 101)
            self.assertEqual(ids[-1], 102)
            self.assertLessEqual(len(ids), 12)
            self.assertEqual(typ[-1], 1)
        with self.assertRaises(ValueError):
            encode(t, [""], [""])


if __name__ == "__main__":
    unittest.main()
