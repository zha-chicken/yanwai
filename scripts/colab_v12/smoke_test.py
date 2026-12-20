#!/usr/bin/env python3
"""End-to-end smoke test script executed on a Colab GPU via scripts/colab_v12/runner.py.

Verifies:
  1. All required commercial-clean training & held-out eval datasets exist in data/.
  2. pypinyin, onnx, onnxruntime, and zhtone (GeminiToneNet fv=12) import cleanly.
  3. T4 FP16 shim prevents slow emulated BF16 on SM < 8.0 GPUs.
  4. Real GeminiToneNet (fv=12, phonetic + IDS glyph tables) CUDA forward+backward pass works.
  5. Writes a report to reports/v12_exp/_smoke_test.json and a mock transformers-5.x
     checkpoint (without vocab.txt) to checkpoints_v12_exp/_smoke_test_ckpt/ so
     runner.py's pull-back + pristine vocab.txt restoration is verified end-to-end.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import onnx
import onnxruntime as ort
import pypinyin
import torch
import transformers
from transformers import BertConfig, BertTokenizerFast

from zhtone.gemini_model import GeminiToneNet, SPECIAL_TOKENS_V3, collate_packed, pack_batch_inputs
from zhtone.glyph import build_vocab_glyph_tables
from zhtone.phonetic import build_vocab_phonetic_tables

REQUIRED_DATA_FILES = [
    "data/ids.txt",
    "data/pinyin.txt",
    "data/cldr_zh.xml",
    "data/cold/COLDataset/train.csv",
    "data/cold/COLDataset/dev.csv",
    "data/cold/COLDataset/test.csv",
    "data/swsr/SexComment.csv",
    "data/swsr/SexWeibo.csv",
    "data/nlpcc/weibo.zip",
    "data/ccac-social/train.json",
    "data/raw/to-sarcasm-train.json",
    "data/raw/ciron-train.tsv",
    "data/external_eval/SCCD/comments.csv",
    "data/external_eval/ToxiCloakCN/Datasets/base_data.tsv",
    "checkpoints/yanwai-v10-tiny/vocab.txt",
]


def main() -> int:
    t0 = time.perf_counter()
    if "--minimal" in sys.argv:
        check_files = ["data/ids.txt", "data/pinyin.txt", "data/cldr_zh.xml", "checkpoints/yanwai-v10-tiny/vocab.txt"]
    else:
        check_files = REQUIRED_DATA_FILES
    missing = [p for p in check_files if not (ROOT / p).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing required files on VM: {missing}")

    assert torch.cuda.is_available(), "CUDA not available on Colab GPU VM!"
    dev_name = torch.cuda.get_device_name(0)
    cc = torch.cuda.get_device_capability(0)
    bf16_reported = bool(torch.cuda.is_bf16_supported())
    if cc[0] < 8:
        assert not bf16_reported, (
            f"Expected T4 FP16 shim to report is_bf16_supported()=False on SM {cc}, got True!"
        )

    # Build a real tokenizer via from_pretrained (matching gemini_train.py & transformers 5.x)
    import shutil, tempfile
    with tempfile.TemporaryDirectory() as td:
        shutil.copy2(ROOT / "checkpoints/yanwai-v10-tiny/vocab.txt", Path(td) / "vocab.txt")
        tok = BertTokenizerFast.from_pretrained(td)
    tok.add_special_tokens({"additional_special_tokens": SPECIAL_TOKENS_V3})
    assert len(tok) == 21139, f"Expected 21139 tokens (21128 + 11 special), got {len(tok)}"

    # Tiny 4-layer GeminiToneNet (feature_version=12) with real phonetic + IDS glyph tables
    cfg = BertConfig(
        vocab_size=len(tok),
        hidden_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        intermediate_size=256,
        max_position_embeddings=256,
    )
    net = GeminiToneNet(cfg, head_dim=64, dropout=0.1, feature_version=12)
    i_t, f_t, t_t = build_vocab_phonetic_tables(tok, ROOT / "data/pinyin.txt")
    net.set_phonetic_tables(i_t, f_t, t_t)
    c1_t, c2_t, c3_t, st_t = build_vocab_glyph_tables(tok, ROOT / "data/ids.txt")
    net.set_glyph_tables(c1_t, c2_t, c3_t, st_t)
    net.cuda().train()

    packed = pack_batch_inputs(
        tok,
        ["你可真是个人才，这种方案也就你想得出来。", "今天天气真好，一起去散步吧！"],
        ["同事刚在群里质疑你的方案", ""],
        [(), ()],
        max_len=64,
        is_event=[False, False],
        cldr_emoji=True,
    )
    ids, types, mask, has_ctx = collate_packed(packed, torch.device("cuda"))

    amp_dtype = torch.bfloat16 if bf16_reported else torch.float16
    with torch.amp.autocast("cuda", dtype=amp_dtype):
        out = net(ids, types, mask, has_ctx, return_aux=True)
        loss = sum(v.float().mean() for v in out if isinstance(v, torch.Tensor))
    loss.backward()
    torch.cuda.synchronize()

    # Simulate transformers 5.x save_pretrained() omitting vocab.txt
    ckpt_dir = ROOT / "checkpoints_v12_exp" / "_smoke_test_ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    tok.save_pretrained(str(ckpt_dir))
    cfg.save_pretrained(str(ckpt_dir))
    # Explicitly verify whether transformers 5.x omitted vocab.txt
    vocab_omitted_by_tf5 = not (ckpt_dir / "vocab.txt").exists()
    (ckpt_dir / "metadata.json").write_text(
        json.dumps({"architecture": "GeminiToneNet", "smoke_test": True}, indent=2) + "\n",
        encoding="utf-8",
    )

    report = {
        "status": "ok",
        "device": dev_name,
        "compute_cap": f"{cc[0]}.{cc[1]}",
        "is_bf16_supported_reported": bf16_reported,
        "amp_dtype_used": str(amp_dtype),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "pypinyin": pypinyin.__version__,
        "onnx": onnx.__version__,
        "onnxruntime": ort.__version__,
        "required_data_files_verified": len(REQUIRED_DATA_FILES),
        "vocab_omitted_by_transformers_save": vocab_omitted_by_tf5,
        "loss_val": round(float(loss.item()), 4),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    rep_path = ROOT / "reports" / "v12_exp" / "_smoke_test.json"
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("SMOKE_TEST_PASSED:", json.dumps(report, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
