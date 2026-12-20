#!/usr/bin/env python3
"""Ensure every saved Yanwai checkpoint directory has a valid vocab.txt.

Transformers 5.x omits `vocab.txt` when calling `BertTokenizerFast.save_pretrained()`.
This helper walks one or more root directories, finds checkpoint directories, and
restores pristine `vocab.txt` from `checkpoints/yanwai-v10-tiny/vocab.txt` (when
the checkpoint uses the standard 21,128-token Chinese BERT vocabulary) or reconstructs
it directly from `tokenizer.json` for non-standard vocabularies.

Usage:
    python3 scripts/colab_v12/ensure_vocab.py checkpoints_v12_exp
    python3 scripts/colab_v12/ensure_vocab.py checkpoints_v12_exp artifacts/v12_tmp
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
PRISTINE_VOCAB = REPO_ROOT / "checkpoints" / "yanwai-v10-tiny" / "vocab.txt"
STANDARD_ZH_BERT_VOCAB_SIZE = 21128


def _is_checkpoint_dir(d: Path) -> bool:
    if not d.is_dir():
        return False
    markers = ("model.safetensors", "metadata.json", "tokenizer_config.json", "tokenizer.json")
    return any((d / m).exists() for m in markers) and (
        (d / "tokenizer_config.json").exists()
        or (d / "tokenizer.json").exists()
        or (d / "model.safetensors").exists()
    )


def _extract_vocab_from_tokenizer_json(tok_json_path: Path) -> list[str] | None:
    try:
        data = json.loads(tok_json_path.read_text(encoding="utf-8"))
        vocab_map = data.get("model", {}).get("vocab")
        if isinstance(vocab_map, dict) and vocab_map:
            items = sorted(vocab_map.items(), key=lambda kv: int(kv[1]))
            return [tok for tok, _ in items]
    except Exception:
        return None
    return None


def _is_non_wordpiece_or_adapter_dir(d: Path) -> bool:
    """Return True if `d` is a BPE/SentencePiece LLM/DeBERTa/XLM-R or LoRA adapter dir (must NOT receive BERT vocab.txt)."""
    non_wp_markers = (
        "vocab.json",
        "merges.txt",
        "spm.model",
        "sentencepiece.bpe.model",
        "tokenizer.model",
        "adapter_config.json",
    )
    if any((d / m).exists() for m in non_wp_markers):
        return True
    tok_cfg = d / "tokenizer_config.json"
    if tok_cfg.is_file():
        try:
            tc = json.loads(tok_cfg.read_text(encoding="utf-8"))
            tcls = str(tc.get("tokenizer_class", "")).lower()
            if tcls and any(k in tcls for k in ("qwen", "gpt", "llama", "deberta", "roberta", "xlm", "sentencepiece", "bpe", "t5", "gemma")):
                return True
        except Exception:
            pass
    cfg = d / "config.json"
    if cfg.is_file():
        try:
            c = json.loads(cfg.read_text(encoding="utf-8"))
            mtype = str(c.get("model_type", "")).lower()
            if mtype and mtype not in ("bert", "electra", "albert", "nezha", "roformer"):
                return True
            vsz = c.get("vocab_size")
            if isinstance(vsz, int) and vsz != STANDARD_ZH_BERT_VOCAB_SIZE and vsz > 30000:
                return True
        except Exception:
            pass
    tok_json = d / "tokenizer.json"
    if tok_json.is_file():
        try:
            tj = json.loads(tok_json.read_text(encoding="utf-8"))
            mtype = str(tj.get("model", {}).get("type", "")).lower()
            if mtype and mtype != "wordpiece":
                return True
        except Exception:
            pass
    return False


def ensure_vocab_in_dir(ckpt_dir: Path, pristine_vocab: Path = PRISTINE_VOCAB) -> str | None:
    """Ensure `vocab.txt` exists in WordPiece/BERT `ckpt_dir`. Skips BPE/SPM/LLM/LoRA dirs."""
    vocab_dst = ckpt_dir / "vocab.txt"
    if vocab_dst.exists() and vocab_dst.stat().st_size > 0:
        return None
    if _is_non_wordpiece_or_adapter_dir(ckpt_dir):
        return None

    tok_json = ckpt_dir / "tokenizer.json"
    extracted = _extract_vocab_from_tokenizer_json(tok_json) if tok_json.exists() else None

    use_pristine = False
    if pristine_vocab.exists():
        if extracted is None:
            use_pristine = True
        elif len(extracted) == STANDARD_ZH_BERT_VOCAB_SIZE:
            use_pristine = True

    tmp_dst = ckpt_dir / f".vocab.txt.tmp.{os.getpid()}"
    try:
        if use_pristine:
            shutil.copy2(pristine_vocab, tmp_dst)
            os.replace(tmp_dst, vocab_dst)
            return f"copied pristine vocab.txt ({pristine_vocab.name}) -> {vocab_dst}"

        if extracted:
            tmp_dst.write_text("\n".join(extracted) + "\n", encoding="utf-8")
            os.replace(tmp_dst, vocab_dst)
            return f"reconstructed vocab.txt ({len(extracted)} tokens from tokenizer.json) -> {vocab_dst}"

        if pristine_vocab.exists():
            shutil.copy2(pristine_vocab, tmp_dst)
            os.replace(tmp_dst, vocab_dst)
            return f"fallback copied pristine vocab.txt -> {vocab_dst}"
    finally:
        try:
            if tmp_dst.exists():
                tmp_dst.unlink()
        except OSError:
            pass

    return None


def ensure_vocab_tree(roots: list[Path], pristine_vocab: Path = PRISTINE_VOCAB) -> list[str]:
    actions: list[str] = []
    seen: set[Path] = set()
    for root in roots:
        if not root.exists():
            continue
        candidates = [root] + [p for p in root.rglob("*") if p.is_dir()]
        for d in candidates:
            rp = d.resolve()
            if rp in seen:
                continue
            seen.add(rp)
            if _is_checkpoint_dir(d):
                act = ensure_vocab_in_dir(d, pristine_vocab=pristine_vocab)
                if act:
                    actions.append(act)
    return actions


def main() -> int:
    ap = argparse.ArgumentParser(description="Restore missing vocab.txt in saved checkpoints.")
    ap.add_argument("dirs", nargs="+", help="Checkpoint or parent directories to scan")
    ap.add_argument("--pristine", default=str(PRISTINE_VOCAB), help="Path to pristine reference vocab.txt")
    args = ap.parse_args()

    actions = ensure_vocab_tree([Path(d) for d in args.dirs], pristine_vocab=Path(args.pristine))
    for a in actions:
        print(f"[ensure_vocab] {a}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
