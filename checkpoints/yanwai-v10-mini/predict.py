"""Run inference with checkpoint yanwai-v10-mini (言外 v10 Mini (4L RBT4, 57.1M, 3-Teacher TAKD + fv=11 FiLM, Mobile Fast CPU)) from any working directory."""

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
