"""Run inference with checkpoint yanwai-v10-macbert-large (言外 v10 MacBERT-Large (24L MacBERT-large, 347.7M, fv=11 FiLM, Pragmatics Specialist)) from any working directory."""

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
