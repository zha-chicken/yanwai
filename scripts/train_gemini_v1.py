"""Entry point to train GeminiToneNet v1 from any working directory."""

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

from zhtone.gemini_train import run

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="data/macbert-base")
    p.add_argument("--init-from", default=None)
    p.add_argument("--out", default="artifacts/gemini-v1")
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--head-dim", type=int, default=384)
    p.add_argument("--feature-version", type=int, default=2)
    p.add_argument("--synth-v3", action="store_true")
    p.add_argument("--synth-v4", action="store_true")
    p.add_argument("--synth-v5", action="store_true")
    p.add_argument("--synth-v6", action="store_true")
    p.add_argument("--synth-v7", action="store_true")
    p.add_argument("--synth-v8", action="store_true")
    p.add_argument("--synth-v9", action="store_true")
    p.add_argument("--synth-v10", action="store_true")
    p.add_argument("--clean-view-kd", action="store_true")
    p.add_argument("--py-aux-weight", type=float, default=0.25)
    p.add_argument("--teachers", nargs="*", default=None)
    p.add_argument("--teacher-weights", nargs="*", type=float, default=None)
    p.add_argument("--kd-alpha", type=float, default=0.35)
    p.add_argument("--kd-temp", type=float, default=2.0)
    p.add_argument("--kd-unlabeled-weight", type=float, default=0.20)
    p.add_argument("--kd-exclude-prefixes", nargs="*", default=None)
    p.add_argument("--llrd", type=float, default=0.0)
    p.add_argument("--ortho-drop", type=float, default=0.0)
    p.add_argument("--ema", type=float, default=0.0)
    p.add_argument("--homo-consist", type=float, default=0.0)
    p.add_argument("--online-homo-p", type=float, default=0.0)
    p.add_argument("--eval-half-epoch", action="store_true")
    p.add_argument("--head-lr-mult", type=float, default=5.0)
    p.add_argument("--weight-decay", type=float, default=0.02)
    p.add_argument("--social-boost", action="store_true")
    p.add_argument("--max-len", type=int, default=160)
    p.add_argument("--cldr-emoji", action="store_true")
    p.add_argument("--ctx-invariance", action="store_true")
    p.add_argument("--homophone-aug", action="store_true")
    p.add_argument("--with-event", action="store_true")
    p.add_argument("--event-repeats", type=int, default=16)
    p.add_argument("--bce-smooth", type=float, default=0.0)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--contrastive-repeats", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto")
    run(p.parse_args())
