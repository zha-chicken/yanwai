"""Run inference with checkpoint yanwai-v10-tiny (言外 v10 Tiny (6L MiniRBT-h256, 14.6M, 3-Teacher TAKD + fv=11 FiLM, 15.33 MB INT8 ONNX)) from any working directory."""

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
