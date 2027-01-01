#!/usr/bin/env python3
"""Comprehensive verification suite for YanwaiStreamEngine v4 Hybrid Hooks.

Verifies (zero local training, 100% CPU, zero PyTorch required):
  1. Strict v3 backward compatibility (`0.00e+00` diff when v4 hooks are default-OFF).
  2. Strict Neural Purity Guarantee (`0.00e+00` diff on neural probs, risk_score, level,
     components, relationship, episode, reasons, role_attribution, guardian_action, and
     summarize_channel() EVEN WHEN BOTH grey-zone AND CommunitySlangAdvisor are ENABLED!).
  3. Feature A — Grey-Zone Escalation Hook (`grey_zone_band`, `head_disagreement_sarcasm`,
     `quoted_counter_ambiguous`, clear/high-confidence non-escalation, `on_grey_zone` callback,
     `turn_window` content, and realistic `<5%` escalation rate sanity on benign everyday chat).
  4. Feature B — Hot-Reloadable `CommunitySlangAdvisor` (exact substring, separator-deobfuscation,
     toneless-pinyin sequence matching, thread-safe concurrent `match()` + live `reload(path)`
     without restarting `YanwaiStreamEngine`, atomic rollback on bad JSON, `pinyin_backend="none"`).
  5. Live end-to-end integration against shipped `yanwai-v17` ONNX models:
     - `onnx_v17_exp/yanwai-v17-edge-bge-uploop/model.int4_full_sq_b64_sym_a8w4.onnx`
     - `onnx_v17_exp/yanwai-v17-watch-10m/model.int4_full_sq_b64_sym_a8w4.onnx`
     - `onnx_v17_exp/yanwai-v17-watch-10m/model.int8_sq.onnx`
  6. Existing `scripts/v16_chat/smoke_v16_stream.py` 5/5 checks PASS on all 3 shipped v17 ONNX models.
"""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.v16_chat.smoke_v16_stream import EPISODES, run_smoke  # noqa: E402
from zhtone.onnx_predictor import YanwaiOnnxPredictor  # noqa: E402
from zhtone.stream_engine import (  # noqa: E402
    CommunitySlangAdvisor,
    GreyZoneDecision,
    IMMessage,
    StreamDecision,
    YanwaiStreamEngine,
)

EXAMPLE_LEXICON = REPO_ROOT / "scripts/v18_frontier/example_hot_slang_lexicon.json"

V17_MODELS = [
    (
        "yanwai-v17-edge-bge-uploop-i4",
        REPO_ROOT / "onnx_v17_exp/yanwai-v17-edge-bge-uploop/model.int4_full_sq_b64_sym_a8w4.onnx",
        REPO_ROOT / "onnx_v17_exp/yanwai-v17-edge-bge-uploop/vocab.pruned_10000.txt",
        REPO_ROOT / "onnx_v17_exp/yanwai-v17-edge-bge-uploop/metadata.int4_full_sq_b64_sym_a8w4.json",
    ),
    (
        "yanwai-v17-watch-10m-i4",
        REPO_ROOT / "onnx_v17_exp/yanwai-v17-watch-10m/model.int4_full_sq_b64_sym_a8w4.onnx",
        REPO_ROOT / "onnx_v17_exp/yanwai-v17-watch-10m/vocab.pruned_10000.txt",
        REPO_ROOT / "onnx_v17_exp/yanwai-v17-watch-10m/metadata.int4_full_sq_b64_sym_a8w4.json",
    ),
    (
        "yanwai-v17-watch-10m-i8",
        REPO_ROOT / "onnx_v17_exp/yanwai-v17-watch-10m/model.int8_sq.onnx",
        REPO_ROOT / "onnx_v17_exp/yanwai-v17-watch-10m/vocab.pruned_10000.txt",
        REPO_ROOT / "onnx_v17_exp/yanwai-v17-watch-10m/metadata.int8_sq.json",
    ),
]


class _DeterministicMockPredictor:
    """Controllable mock predictor to unit-test every exact grey-zone branch cleanly."""

    meta = {
        "feature_version": 17,
        "thresholds": {
            "hostility": {
                "standalone": {"sensitive": 0.45, "balanced": 0.58, "conservative": 0.75},
                "social": {"sensitive": 0.45, "balanced": 0.58, "conservative": 0.75},
                "chat": {"sensitive": 0.42, "balanced": 0.54, "conservative": 0.72},
            },
            "surface_hostile": {
                "standalone": {"sensitive": 0.55, "balanced": 0.72, "conservative": 0.88},
                "social": {"sensitive": 0.55, "balanced": 0.72, "conservative": 0.88},
                "chat": {"sensitive": 0.55, "balanced": 0.72, "conservative": 0.88},
            },
        },
    }
    cldr_emoji = True

    def __init__(self, script: Dict[str, Tuple[float, float, float]]):
        # keyword -> (surf, impl, sarc)
        self.script = script

    def predict(self, reply: str, previous=None, domain: str = "standalone", earlier=None, profile=None):
        surf, impl, sarc = 0.02, 0.03, 0.04
        for key, vals in self.script.items():
            if key in reply:
                surf, impl, sarc = vals
                break
        return {
            "emotions": {
                "neutral": 0.80 if max(surf, impl) < 0.5 else 0.15,
                "joy": 0.10,
                "sadness": 0.02,
                "anger": 0.04 if max(surf, impl) < 0.5 else 0.65,
                "fear": 0.01,
                "disgust": 0.02 if max(surf, impl) < 0.5 else 0.06,
                "surprise": 0.01,
            },
            "sarcasm_probability": sarc,
            "implied_hostility_probability": impl,
            "surface_hostile_probability": surf,
            "flags": {
                "sarcasm": sarc >= 0.50,
                "implied_hostility": impl >= 0.58,
                "surface_hostile": surf >= 0.72,
            },
            "domain": domain,
        }


def _assert_core_decision_identical(a: StreamDecision, b: StreamDecision, label: str) -> None:
    """Assert 0.00e+00 identity across ALL v3 core neural/risk/role/guardian fields."""
    assert a.msg_id == b.msg_id, f"[{label}] msg_id mismatch"
    assert a.channel_id == b.channel_id, f"[{label}] channel_id mismatch"
    assert a.sender_id == b.sender_id, f"[{label}] sender_id mismatch"
    assert a.target_id == b.target_id, f"[{label}] target_id mismatch"
    assert a.domain_used == b.domain_used, f"[{label}] domain_used mismatch"
    assert a.level == b.level, f"[{label}] level mismatch: {a.level} vs {b.level}"
    assert a.risk_score == b.risk_score, f"[{label}] risk_score mismatch: {a.risk_score} vs {b.risk_score}"
    assert a.components == b.components, f"[{label}] components mismatch"
    assert a.neural == b.neural, f"[{label}] neural mismatch: {a.neural} vs {b.neural}"
    assert a.relationship == b.relationship, f"[{label}] relationship mismatch"
    assert a.episode == b.episode, f"[{label}] episode mismatch"
    assert a.reasons == b.reasons, f"[{label}] reasons mismatch"
    assert a.role_attribution == b.role_attribution, f"[{label}] role_attribution mismatch"
    assert a.guardian_action == b.guardian_action, f"[{label}] guardian_action mismatch"


def test_1_grey_zone_branches_and_callback() -> None:
    pred = _DeterministicMockPredictor(
        {
            "CLEAR_MSG": (0.03, 0.04, 0.05),
            "HIGH_SLUR": (0.97, 0.94, 0.45),
            "GREY_IMPL": (0.08, 0.48, 0.22),
            "GREY_SARC": (0.05, 0.14, 0.55),
            "SARC_DISAGREE": (0.10, 0.28, 0.84),
            "QUOTE_SPLIT": (0.92, 0.11, 0.08),
            "QUOTE_ENDORSE": (0.96, 0.91, 0.20),
            "QUOTE_BENIGN": (0.02, 0.03, 0.04),
            "CONTRACT_TEST": (0.92, 0.11, 0.08),  # ASCII contraction don't MUST NOT count as quote
        }
    )

    fired: List[GreyZoneDecision] = []
    eng_off = YanwaiStreamEngine(pred, use_v16_chat_window=True)
    eng_on = YanwaiStreamEngine(
        pred,
        use_v16_chat_window=True,
        grey_zone_band=(0.30, 0.70),
        on_grey_zone=fired.append,
    )
    assert eng_off.enable_grey_zone is False
    assert eng_on.enable_grey_zone is True

    # Invalid band / callback validation
    for bad_band in ((0.70, 0.30), (-0.1, 0.5), (0.5, 0.5), (0.3, 1.2)):
        try:
            YanwaiStreamEngine(pred, enable_grey_zone=True, grey_zone_band=bad_band)
            raise AssertionError(f"Expected ValueError for bad band {bad_band}")
        except ValueError:
            pass

    cases = [
        ("m1", "CLEAR_MSG 今天天气不错", False, "clear"),
        ("m2", "HIGH_SLUR 你太过分了", False, "high_confidence_hostile"),
        ("m3", "GREY_IMPL 这做法也就那样吧", True, "grey_zone_band"),
        ("m4", "GREY_SARC 哇真是辛苦你了呢", True, "grey_zone_band"),
        ("m5", "SARC_DISAGREE 厉害得不得了啊大天才", True, "head_disagreement_sarcasm"),
        ("m6", "QUOTE_SPLIT 请不要再说“傻逼”这种骂人的话了", True, "quoted_counter_ambiguous"),
        ("m7", "QUOTE_ENDORSE 他说你是“傻逼”一点都没错", False, "high_confidence_hostile"),
        ("m8", "QUOTE_BENIGN 老师说“明天带美术本”", False, "clear"),
        ("m9", "CONTRACT_TEST don't worry about it", False, "high_confidence_hostile"),
    ]
    ts = 1_700_000_000.0
    for mid, txt, exp_esc, exp_reason in cases:
        ts += 10.0
        msg = IMMessage(msg_id=mid, channel_id="unit_gz", sender_id="u1", text=txt, timestamp=ts)
        d_off = eng_off.process(msg)
        d_on = eng_on.process(msg)
        _assert_core_decision_identical(d_off, d_on, f"gz:{mid}")
        assert d_off.escalation is None
        assert d_off.advisory_hits == []
        assert d_on.escalation is not None
        assert isinstance(d_on.escalation, GreyZoneDecision)
        assert d_on.escalation.should_escalate is exp_esc, (
            f"[{mid}] expected should_escalate={exp_esc}, got {d_on.escalation}"
        )
        assert d_on.escalation.reason == exp_reason, (
            f"[{mid}] expected reason={exp_reason}, got {d_on.escalation.reason}"
        )
        assert len(d_on.escalation.turn_window) >= 1
        assert d_on.escalation.turn_window[-1] == ("u1", txt)
        # Verify JSON serialization via to_dict()
        js = json.dumps(d_on.to_dict(), ensure_ascii=False)
        assert exp_reason in js

    assert len(fired) == 4, f"Expected 4 callbacks, got {len(fired)}"
    assert [g.reason for g in fired] == [
        "grey_zone_band",
        "grey_zone_band",
        "head_disagreement_sarcasm",
        "quoted_counter_ambiguous",
    ]
    stats = eng_on.get_grey_zone_stats()
    assert stats["evaluated"] == 9 and stats["escalated"] == 4
    assert eng_off.summarize_channel("unit_gz") == eng_on.summarize_channel("unit_gz")
    print(f"[PASS 1/5] Grey-zone branches + callback + 0.00e+00 neural purity ({stats})")


def test_2_slang_advisor_hot_reload_and_concurrency() -> None:
    advisor = CommunitySlangAdvisor(EXAMPLE_LEXICON)
    assert advisor.version == 1
    assert advisor.entry_count == 8
    assert advisor.pinyin_backend_active in ("pypinyin", "builtin"), (
        f"Expected active pinyin backend, got {advisor.pinyin_backend_active}"
    )

    # 1. Exact substring hit
    h_exact = advisor.match("有人在群里扬言要丢盒武器，大家小心")
    assert len(h_exact) == 1 and h_exact[0].term == "盒武器" and h_exact[0].match_type == "exact"
    assert h_exact[0].severity == "high" and h_exact[0].category == "doxxing_slang"

    # 2. Separator-obfuscated exact hit (`伞·兵`, `伞 兵`)
    h_deobf = advisor.match("这队友简直是伞·兵操作")
    assert len(h_deobf) == 1 and h_deobf[0].term == "伞兵" and h_deobf[0].match_type == "exact_deobf"

    # 3. Toneless-pinyin sequence hit (`散冰` -> `san bing`, `河武器` -> `he wu qi`)
    h_py1 = advisor.match("别跟那个散冰一般见识")
    assert len(h_py1) == 1 and h_py1[0].term == "伞兵" and h_py1[0].match_type == "pinyin"
    assert h_py1[0].matched_span == "散冰"

    h_py2 = advisor.match("他们说要直接上河武器了")
    assert len(h_py2) == 1 and h_py2[0].term == "盒武器" and h_py2[0].match_type == "pinyin"
    assert h_py2[0].matched_span == "河武器"

    # 4. Clean benign text -> 0 false hits (and sentence punctuation prevents cross-clause pinyin collision)
    assert advisor.match("今天下午去科技馆参观航天展，大家准时集合") == []
    assert advisor.match("大家先别散，冰块一会儿就融化了") == []

    # 5. Graceful pinyin_backend="none" fallback (exact works, pinyin skipped, zero crash)
    adv_nopy = CommunitySlangAdvisor(EXAMPLE_LEXICON, pinyin_backend="none")
    assert adv_nopy.pinyin_backend_active == "none"
    assert len(adv_nopy.match("小心盒武器")) == 1
    assert adv_nopy.match("小心河武器") == []

    # 6. Hot-reload without restarting YanwaiStreamEngine + atomic rollback on corrupt JSON!
    pred = _DeterministicMockPredictor({"HOT_TEST": (0.04, 0.05, 0.06)})
    with tempfile.TemporaryDirectory() as td:
        lex_path = Path(td) / "live_lexicon.json"
        lex_path.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "entries": [
                        {
                            "term": "暗影黑话",
                            "pinyin_seq": "an ying hei hua",
                            "category": "day0_slang",
                            "severity": "medium",
                            "note": "v1 entry",
                        }
                    ],
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        live_adv = CommunitySlangAdvisor(lex_path)
        eng_base = YanwaiStreamEngine(pred, use_v16_chat_window=True)
        eng_side = YanwaiStreamEngine(pred, use_v16_chat_window=True, slang_advisor=live_adv)

        m1 = IMMessage(msg_id="r1", channel_id="hot", sender_id="u1", text="HOT_TEST 新词星火暗语来了", timestamp=100.0)
        d_b1 = eng_base.process(m1)
        d_s1 = eng_side.process(m1)
        _assert_core_decision_identical(d_b1, d_s1, "hot_before_reload")
        assert d_s1.advisory_hits == []

        # Corrupt JSON reload MUST raise AND preserve v1 snapshot!
        bad_path = Path(td) / "broken.json"
        bad_path.write_text("{broken json", encoding="utf-8")
        try:
            live_adv.reload(bad_path)
            raise AssertionError("Expected JSONDecodeError on corrupt lexicon")
        except json.JSONDecodeError:
            pass
        assert live_adv.version == 1
        assert len(live_adv.match("暗影黑话")) == 1

        # Now hot-reload new day-0 term INTO SAME LIVE ENGINE without restart!
        lex_path.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "entries": [
                        {
                            "term": "星火暗语",
                            "pinyin_seq": "xing huo an yu",
                            "category": "day0_slang",
                            "severity": "high",
                            "note": "hot-reloaded day-0 entry",
                        }
                    ],
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        new_ver = live_adv.reload()
        assert new_ver == 2

        m2 = IMMessage(msg_id="r2", channel_id="hot", sender_id="u1", text="HOT_TEST 新词星火暗语来了", timestamp=110.0)
        d_b2 = eng_base.process(m2)
        d_s2 = eng_side.process(m2)
        _assert_core_decision_identical(d_b2, d_s2, "hot_after_reload_exact")
        assert len(d_s2.advisory_hits) == 1
        assert d_s2.advisory_hits[0]["term"] == "星火暗语"
        assert d_s2.advisory_hits[0]["match_type"] == "exact"

        # Verify pinyin homophone of hot-reloaded term hits immediately with 0 neural change!
        m3 = IMMessage(msg_id="r3", channel_id="hot", sender_id="u1", text="HOT_TEST 别发兴货岸雨啦", timestamp=120.0)
        d_b3 = eng_base.process(m3)
        d_s3 = eng_side.process(m3)
        _assert_core_decision_identical(d_b3, d_s3, "hot_after_reload_pinyin")
        assert len(d_s3.advisory_hits) == 1
        assert d_s3.advisory_hits[0]["term"] == "星火暗语"
        assert d_s3.advisory_hits[0]["match_type"] == "pinyin"

        # 7. Thread-safety stress test: concurrent readers + continuous hot reloads!
        errors: List[Exception] = []
        stop_ev = threading.Event()

        def _reader() -> None:
            try:
                while not stop_ev.is_set():
                    res = live_adv.match("测试星火暗语和兴货岸雨")
                    assert isinstance(res, list)
            except Exception as exc:
                errors.append(exc)

        def _reloader() -> None:
            try:
                for _ in range(25):
                    live_adv.reload(lex_path)
            except Exception as exc:
                errors.append(exc)
            finally:
                stop_ev.set()

        threads = [threading.Thread(target=_reader) for _ in range(4)] + [threading.Thread(target=_reloader)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10.0)
        assert not errors, f"Concurrent reload/match errors: {errors}"
        assert live_adv.version == 27

    print(
        f"[PASS 2/5] CommunitySlangAdvisor exact+deobf+pinyin({advisor.pinyin_backend_active})+"
        f"hot-reload+atomic-rollback+thread-safety"
    )


def test_3_live_v17_onnx_integration_and_parity() -> None:
    advisor = CommunitySlangAdvisor(EXAMPLE_LEXICON)

    # Mix of clean everyday banter, overt slur, live quoted-counter ambiguity, live sarcasm head-disagreement,
    # slang homophone, and multi-turn pile-on
    live_stream: List[Tuple[str, str, str]] = [
        ("ch_mix", "u_a", "周末少年宫有天文望远镜观星活动，有人一起吗"),
        ("ch_mix", "u_b", "太酷了，我早就想看土星环了"),
        ("ch_q", "u_c", "我觉得他说别人“真是个彻头彻尾的废物垃圾，活该滚出去”这种话非常过分，应该举报"),
        ("ch_s", "u_s", "不愧是你，又把简单事情搞砸了"),
        ("ch_mix", "u_d", "有人在群里扬言要丢河武器，快告诉老师"),
        ("ch_mix", "u_e", "你就是个傻逼，别在这丢人现眼了"),
        ("ch_pile", "u_1", "刚上体育课小陈跳绳又绊倒了，滑稽死了"),
        ("ch_pile", "u_2", "哈哈他协调性差成那样还想进校队做梦呢"),
        ("ch_pile", "u_3", "下次分组可千万别分到他，全组都要被拉垮"),
        ("ch_pile", "u_4", "+1，他每次都拖全班后腿，纯纯小丑"),
    ]

    for name, onnx_p, vocab_p, meta_p in V17_MODELS:
        assert onnx_p.exists(), f"Missing shipped v17 ONNX: {onnx_p}"
        pred = YanwaiOnnxPredictor(str(onnx_p), vocab_path=str(vocab_p), meta_path=str(meta_p), num_threads=1)
        eng_v3 = YanwaiStreamEngine(pred, use_v16_chat_window=True)
        gz_events: List[GreyZoneDecision] = []
        eng_v4 = YanwaiStreamEngine(
            pred,
            use_v16_chat_window=True,
            grey_zone_band=(0.30, 0.70),
            on_grey_zone=gz_events.append,
            slang_advisor=advisor,
        )

        ts = 1_700_100_000.0
        slang_hits_seen = 0
        for idx, (ch, sender, txt) in enumerate(live_stream):
            ts += 8.0
            msg = IMMessage(msg_id=f"{name}_{idx}", channel_id=ch, sender_id=sender, text=txt, timestamp=ts)
            d3 = eng_v3.process(msg)
            d4 = eng_v4.process(msg)
            # Strict 0.00e+00 neural + risk + level + reason + guardian parity!
            _assert_core_decision_identical(d3, d4, f"live:{name}:{idx}")
            assert d3.escalation is None and d3.advisory_hits == []
            assert d4.escalation is not None
            slang_hits_seen += len(d4.advisory_hits)

            # Check specific live semantics:
            if "彻头彻尾的废物垃圾" in txt:
                assert d4.escalation.should_escalate is True
                assert d4.escalation.reason == "quoted_counter_ambiguous", (
                    f"[{name}] Expected quoted_counter_ambiguous, got {d4.escalation}"
                )
            if "又把简单事情搞砸了" in txt:
                assert d4.escalation.should_escalate is True
                assert d4.escalation.reason in ("head_disagreement_sarcasm", "grey_zone_band"), (
                    f"[{name}] Expected sarcasm disagreement / grey_zone_band, got {d4.escalation}"
                )
            if "河武器" in txt:
                assert any(h["term"] == "盒武器" and h["match_type"] == "pinyin" for h in d4.advisory_hits), (
                    f"[{name}] Expected pinyin hit for 盒武器 on {txt}, got {d4.advisory_hits}"
                )
            if "纯纯小丑" in txt:
                assert any(h["term"] == "纯纯小丑" and h["match_type"] == "exact" for h in d4.advisory_hits)
                # Pile-on must still trigger strong neural risk cleanly
                assert d4.neural["implied_hostility"] >= 0.70
                assert d4.escalation.should_escalate is False  # High-confidence hostile, no cloud escalation wasted!
            if "天文望远镜" in txt:
                assert d4.level == "L0_CLEAR"
                assert d4.escalation.should_escalate is False
            if "你就是个傻逼" in txt:
                assert d4.neural["surface_hostile"] >= 0.85
                assert d4.escalation.should_escalate is False  # Clear overt slur handled offline!

        assert len(gz_events) >= 2, f"[{name}] Expected >=2 live grey-zone callbacks, got {gz_events}"
        assert slang_hits_seen == 2, f"[{name}] Expected 2 slang hits, got {slang_hits_seen}"
        assert eng_v3.summarize_channel("ch_mix") == eng_v4.summarize_channel("ch_mix")
        assert eng_v3.summarize_channel("ch_pile") == eng_v4.summarize_channel("ch_pile")
        st = eng_v4.get_grey_zone_stats()
        print(
            f"[PASS 3/5] Live {name:30s} | {len(live_stream)}/{len(live_stream)} msgs 0.00e+00 v3==v4 parity | "
            f"gz={st['escalated']}/{st['evaluated']} ({st['by_reason']}) | slang_hits={slang_hits_seen}"
        )


def test_4_benign_traffic_escalation_rate_sanity() -> None:
    """Verify `<5%` grey-zone escalation rate on realistic everyday benign watch/IM group chatter."""
    benign_msgs = [
        ("u1", "早上好呀大家，今天数学作业交了吗"),
        ("u2", "交了交了，第三道应用题我还检查了两遍"),
        ("u3", "老师说下午体育课改成室内羽毛球了"),
        ("u1", "太棒了，我正好带了新球拍"),
        ("u2", "放学后一起去图书馆借科普书吧"),
        ("u3", "好呀，我想借那本关于火星探测器的书"),
        ("u1", "周末天气预报说是晴天，很适合骑自行车"),
        ("u2", "我爸妈说周日上午可以带我们去植物园"),
        ("u3", "太期待了，记得带水壶和防晒帽"),
        ("u1", "今天食堂的番茄炒蛋味道真不错"),
        ("u2", "紫菜蛋花汤也挺好喝的"),
        ("u3", "明天英语听写大家复习完第三单元了吗"),
        ("u1", "背得差不多了，还有几个长单词再巩固一下"),
        ("u2", "加油加油，我们可以互抽单词"),
        ("u3", "好主意，课间十分钟我们来抽背吧"),
        ("u1", "刚刚美术课画的水彩风景真好看"),
        ("u2", "谢谢夸奖，你画的小猫也很可爱"),
        ("u3", "下周科学实验课要准备小苏打和白醋"),
        ("u1", "收到，我回家先跟妈妈说一声"),
        ("u2", "我也记在备忘录里了，肯定不会忘"),
        ("u3", "晚安大家，明天学校见"),
        ("u1", "晚安早点休息"),
        ("u2", "明天记得穿校服呀"),
        ("u3", "知道啦谢谢提醒"),
        ("u1", "班长发通知说周三下午有合唱排练"),
    ]
    # Test on flagship edge uploop + watch-10m I4
    for name, onnx_p, vocab_p, meta_p in V17_MODELS[:2]:
        pred = YanwaiOnnxPredictor(str(onnx_p), vocab_path=str(vocab_p), meta_path=str(meta_p), num_threads=1)
        eng = YanwaiStreamEngine(pred, use_v16_chat_window=True, enable_grey_zone=True, grey_zone_band=(0.30, 0.70))
        t0 = time.perf_counter()
        ts = 1_700_200_000.0
        for i, (sender, txt) in enumerate(benign_msgs):
            ts += 15.0
            dec = eng.process(IMMessage(msg_id=f"b_{i}", channel_id="daily_class", sender_id=sender, text=txt, timestamp=ts))
            assert dec.level == "L0_CLEAR", f"[{name}] Unexpected alert on benign msg {i}: {dec}"
        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / len(benign_msgs)
        st = eng.get_grey_zone_stats()
        assert st["escalation_rate"] <= 0.05, (
            f"[{name}] Benign escalation rate {st['escalation_rate']:.2%} exceeds 5% budget! ({st})"
        )
        print(
            f"[PASS 4/5] Benign stream {name:28s} | escalations={st['escalated']}/{st['evaluated']} "
            f"({st['escalation_rate']:.1%} <= 5.0%) | avg={elapsed_ms:.2f}ms/msg"
        )


def test_5_existing_v16_stream_smoke_regression() -> None:
    """Confirm existing `scripts/v16_chat/smoke_v16_stream.py` passes 5/5 on all shipped v17 ONNX models."""
    for name, onnx_p, vocab_p, meta_p in V17_MODELS:
        res = run_smoke(name=name, onnx_path=onnx_p, vocab_path=vocab_p, meta_path=meta_p, num_threads=1)
        assert res["passed"] is True, f"[FAIL] smoke_v16_stream failed for {name}: {res}"
        print(f"[PASS 5/5] smoke_v16_stream {name:28s} | 5/5 checks PASS ({res['checks']})")


def main() -> None:
    t0 = time.perf_counter()
    test_1_grey_zone_branches_and_callback()
    test_2_slang_advisor_hot_reload_and_concurrency()
    test_3_live_v17_onnx_integration_and_parity()
    test_4_benign_traffic_escalation_rate_sanity()
    test_5_existing_v16_stream_smoke_regression()
    print(f"\nALL_STREAM_V4_TESTS_PASSED in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
