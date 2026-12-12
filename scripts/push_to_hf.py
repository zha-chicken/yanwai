"""Publish the entire yanwai-v8 5-tier model family + live Gradio Space to HuggingFace Hub."""

import argparse
import shutil
import sys
import time
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]
BUNDLES = ROOT / "hf_bundles"

MODEL_ORDER = [
    "yanwai-v8-tiny",
    "yanwai-v8-mini",
    "yanwai-v8-lite",
    "yanwai-v8",
    "yanwai-v8-macbert-large",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--owner", default=None, help="HF username/org (defaults to logged-in user)")
    ap.add_argument("--space-name", default="yanwai")
    ap.add_argument("--skip-space", action="store_true")
    ap.add_argument("--only-static-space", action="store_true", help="Publish only the free in-browser WASM static Space")
    args = ap.parse_args()

    api = HfApi()
    who = api.whoami()
    owner = args.owner or who["name"]
    print(f"Authenticated on HuggingFace Hub as: {owner}", flush=True)

    if args.only_static_space:
        static_dir = BUNDLES / "yanwai-static-space"
        space_id = f"{owner}/{args.space_name}"
        t0 = time.time()
        print(f"\n=== Publishing FREE Static WASM Space: https://huggingface.co/spaces/{space_id} ===", flush=True)
        api.create_repo(
            repo_id=space_id,
            repo_type="space",
            space_sdk="static",
            private=False,
            exist_ok=True,
        )
        api.upload_folder(
            repo_id=space_id,
            repo_type="space",
            folder_path=str(static_dir),
            delete_patterns=["tokenizer.js"],
            commit_message="Upgrade Static Space to Claude Design UI wired to real yanwai-v8-tiny INT8 WASM",
        )
        print(f"  [OK] Uploaded Static Space {space_id} in {time.time()-t0:.1f}s", flush=True)
        return

    # Refresh staged Space files from hf/
    space_dir = BUNDLES / "yanwai-space"
    space_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / "hf" / "app.py", space_dir / "app.py")
    shutil.copy2(ROOT / "hf" / "requirements.txt", space_dir / "requirements.txt")
    shutil.copy2(ROOT / "hf" / "SPACE_README.md", space_dir / "README.md")

    # 1. Upload all 5 model repos (smallest -> largest so Space dependencies are live first!)
    for name in MODEL_ORDER:
        local_dir = BUNDLES / name
        if not local_dir.exists():
            print(f"[SKIP] Missing bundle: {local_dir}", flush=True)
            continue
        repo_id = f"{owner}/{name}"
        t0 = time.time()
        print(f"\n=== Publishing Model: https://huggingface.co/{repo_id} ===", flush=True)
        api.create_repo(repo_id=repo_id, repo_type="model", private=False, exist_ok=True)
        api.upload_folder(
            repo_id=repo_id,
            repo_type="model",
            folder_path=str(local_dir),
            commit_message=f"Publish {name} (feature_version=9, dual-stream phonetic + multi-teacher KD)",
        )
        print(f"  [OK] Uploaded {repo_id} in {time.time()-t0:.1f}s", flush=True)

    # 2. Upload live Gradio Space
    if not args.skip_space:
        space_id = f"{owner}/{args.space_name}"
        t0 = time.time()
        print(f"\n=== Publishing Gradio Space: https://huggingface.co/spaces/{space_id} ===", flush=True)
        api.create_repo(
            repo_id=space_id,
            repo_type="space",
            space_sdk="gradio",
            private=False,
            exist_ok=True,
        )
        api.upload_folder(
            repo_id=space_id,
            repo_type="space",
            folder_path=str(space_dir),
            commit_message="Launch 言外 Yanwai v8 interactive Gradio Space (cloud lite + 14M smartwatch edge)",
        )
        print(f"  [OK] Uploaded Space {space_id} in {time.time()-t0:.1f}s", flush=True)

    print("\n=== ALL HUGGINGFACE REPOS & SPACE PUBLISHED SUCCESSFULLY ===", flush=True)


if __name__ == "__main__":
    main()
