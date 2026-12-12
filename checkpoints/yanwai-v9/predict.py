"""Run inference with checkpoint yanwai-v9 (言外 v9 (24L RoBERTa-large, 346.6M, Born-Again Dual-Teacher KD + fv=10, Cloud GPU Flagship)) from any working directory."""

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
