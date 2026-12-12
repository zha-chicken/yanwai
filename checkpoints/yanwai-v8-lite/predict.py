"""Run inference with checkpoint yanwai-v8-lite (言外 v8 Lite (12L MacBERT-base, 117.6M, Dual-Teacher KD + fv=9, Website & Low-Cost Cloud Default)) from any working directory."""

import sys
from pathlib import Path

if __name__ == "__main__":
    release = Path(__file__).resolve().parent
    repo = release.parents[1]
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(repo))
    from zhtone import gemini_predict as cli

    cli.DEFAULT_MODEL = str(release)
    cli.main()
