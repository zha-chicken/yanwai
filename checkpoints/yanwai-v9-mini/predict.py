"""Run inference with checkpoint yanwai-v9-mini (言外 v9 Mini (4L RBT4, 56.6M, Dual-Teacher KD + fv=10, Mobile & Fast CPU Edge)) from any working directory."""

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
