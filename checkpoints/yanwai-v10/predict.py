"""Run inference with checkpoint yanwai-v10 (言外 v10 (24L RoBERTa-large, 347.7M, Born-Again Dual-Teacher + Clean-View KD + fv=11 FiLM)) from any working directory."""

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
