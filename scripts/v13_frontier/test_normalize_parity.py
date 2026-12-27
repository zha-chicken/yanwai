#!/usr/bin/env python3
"""Unit tests verifying 100% bit-identical CJK obfuscation-separator normalization parity across:
  1. `zhtone.gemini_model.normalize_text` (PyTorch training & inference)
  2. `hf.modeling_yanwai._normalize_text` (HuggingFace AutoModel trust_remote_code)
  3. `zhtone.onnx_predictor.PureChineseWordPieceTokenizer.normalize` (Zero-PyTorch ONNX Runtime)

Validates BOTH:
  - Positive obfuscation collapse (zero-width chars, >=2 consecutive single-Hanzi sep links, isolated spaces)
  - Strict benign preservation (2-item slashes, multi-char slashes, dates, ratios, Latin, URLs, normal spaced CJK)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hf.modeling_yanwai import _normalize_text as hf_normalize_text
from zhtone.gemini_model import normalize_text as pt_normalize_text
from zhtone.onnx_predictor import DEFAULT_CLDR_PATH, PureChineseWordPieceTokenizer

OBFUSCATION_CASES = [
    ("真/是/个/大/傻/福", "真是个大傻福"),
    ("真·是·个·大·傻·福", "真是个大傻福"),
    ("放·你·女·马·的", "放你女马的"),
    ("大/啥/笔", "大啥笔"),
    ("傻/逼/玩/意", "傻逼玩意"),
    ("真 / 是 / 个 / 大 / 傻 / 福", "真是个大傻福"),
    ("真•是•个•大•傻•福", "真是个大傻福"),
    ("真|是|个|大|傻|福", "真是个大傻福"),
    ("真｜是｜个｜大｜傻｜福", "真是个大傻福"),
    ("真／是／个／大／傻／福", "真是个大傻福"),
    ("真.是.个.大.傻.福", "真是个大傻福"),
    ("大/啥·笔", "大啥笔"),
    ("你真是个大/啥/笔吧", "你真是个大啥笔吧"),
    ("真 是 个 大 傻 福", "真是个大傻福"),
    ("大 啥 笔", "大啥笔"),
    ("大\u3000啥\u3000笔", "大啥笔"),
    ("哈哈 大 啥 笔", "哈哈 大啥笔"),
    ("真\u200b是\u200b个\u200b大\u200b傻\u200b福", "真是个大傻福"),
    ("大\u200b啥\u200c笔\ufeff", "大啥笔"),
    ("大\u200d啥\u200d笔", "大啥笔"),
    ("真\u2060是\u00ad个大傻福", "真是个大傻福"),
    ("真/是/个/大/傻/福🙂", "真是个大傻福 [EMO_IRONIC_SMILE]"),
]

BENIGN_UNTOUCHED_CASES = [
    ("男/女", "男/女"),
    ("早/晚", "早/晚"),
    ("吃/喝", "吃/喝"),
    ("2026/12/22", "2026/12/22"),
    ("3/5", "3/5"),
    ("A/B", "A/B"),
    ("A/B/C", "A/B/C"),
    ("性价比/体验", "性价比/体验"),
    ("性价比/体验/价格", "性价比/体验/价格"),
    ("北京/上海", "北京/上海"),
    ("北京/上海/广州", "北京/上海/广州"),
    ("张三·李四·王五", "张三·李四·王五"),
    ("http://example.com/a/b/c", "http://example.com/a/b/c"),
    ("https://github.com/org/repo/issues/1", "https://github.com/org/repo/issues/1"),
    ("今天 买 了 苹果", "今天 买 了 苹果"),
    ("你、我、他", "你、我、他"),
    ("傻*", "傻*"),
    ("2026年/12月/22日", "2026年/12月/22日"),
    ("你又把生产数据库给删了", "你又把生产数据库给删了"),
]


def main() -> None:
    cldr_map = json.loads(DEFAULT_CLDR_PATH.read_text(encoding="utf-8")) if DEFAULT_CLDR_PATH.exists() else {}
    vocab_path = None
    for cand in (
        ROOT / "data/minirbt-h288/vocab.txt",
        ROOT / "data/bge-small-zh/vocab.txt",
        ROOT / "data/lert-small/vocab.txt",
        ROOT / "data/lert-base/vocab.txt",
        ROOT / "v12_teachers_in/yanwai-v12-lite-c2/vocab.txt",
        ROOT / "checkpoints_v13_exp/yanwai-v13.1-tiny-h288/vocab.txt",
        ROOT / "checkpoints_v13_exp/v13_nc_study_zero_nc_parity/vocab.txt",
        ROOT / "checkpoints_v13_exp/yanwai-v13-toy-tiny/vocab.txt",
    ):
        if cand.exists():
            vocab_path = cand
            break
    assert vocab_path is not None, "No vocab.txt found for ONNX tokenizer parity test"

    hf_has_cldr = (ROOT / "hf/cldr_emoji_zh.json").exists()
    tok_cldr = PureChineseWordPieceTokenizer(vocab_path, cldr_map=cldr_map, cldr_emoji=True)
    tok_leg = PureChineseWordPieceTokenizer(vocab_path, cldr_map=cldr_map, cldr_emoji=False)

    all_cases = OBFUSCATION_CASES + BENIGN_UNTOUCHED_CASES
    for raw, exp in all_cases:
        pt = pt_normalize_text(raw, keep_emoji_tokens=True, cldr_emoji=True)
        ox = tok_cldr.normalize(raw)
        hf = hf_normalize_text(raw, keep_emoji_tokens=True, cldr_emoji=True)
        assert pt == exp, f"PT mismatch on {raw!r}: got {pt!r}, expected {exp!r}"
        assert ox == exp, f"ONNX mismatch on {raw!r}: got {ox!r}, expected {exp!r}"
        assert hf == exp, f"HF mismatch on {raw!r}: got {hf!r}, expected {exp!r}"

    # Verify CLDR + emoji parity (including 🐶, 🤦‍♂️, 🈵)
    emoji_cases = [
        "真/是/个/大/傻/福 🐶",
        "勇敢了🙂",
        "大/啥/笔 🙏",
        "🈵分操作",
        "🤦‍♂️无语了",
    ]
    for raw in emoji_cases:
        pt_t = pt_normalize_text(raw, keep_emoji_tokens=True, cldr_emoji=True)
        ox_t = tok_cldr.normalize(raw)
        hf_t = hf_normalize_text(raw, keep_emoji_tokens=True, cldr_emoji=True)
        assert pt_t == ox_t == hf_t, f"CLDR=True mismatch on {raw!r}: PT={pt_t!r} | ONNX={ox_t!r} | HF={hf_t!r}"
        pt_f = pt_normalize_text(raw, keep_emoji_tokens=True, cldr_emoji=False)
        ox_f = tok_leg.normalize(raw)
        hf_f = hf_normalize_text(raw, keep_emoji_tokens=True, cldr_emoji=False)
        assert pt_f == ox_f == hf_f, f"CLDR=False mismatch on {raw!r}: PT={pt_f!r} | ONNX={ox_f!r} | HF={hf_f!r}"

    print(
        f"PASS: All {len(OBFUSCATION_CASES)} obfuscation cases + {len(BENIGN_UNTOUCHED_CASES)} benign safety cases "
        f"+ {len(emoji_cases)} emoji/CLDR cases (True & False) are 100% bit-identical across PyTorch, HF, and ONNX!"
    )


if __name__ == "__main__":
    main()
