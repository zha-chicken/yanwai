"""Fetch public-domain & MIT/Apache-2.0 assets for Yanwai v11 (commercial-clean).

Assets downloaded locally to `data/` (excluded from git via `.gitignore`):
  1. `data/ids.txt`: BabelStone CJK Ideographic Description Sequences (`IDS.TXT`),
     explicitly Public Domain / Uncopyrighted (Andrew West / Unicode 16.0).
  2. `data/swsr/`: Sina Weibo Sexism Review (`aggiejiang/SWSR`), MIT License.
  3. `data/cmed/`: Chinese Multi-Emotion Dialogue Dataset
     (`Johnson8187/Chinese_Multi-Emotion_Dialogue_Dataset`), MIT License.
"""

from __future__ import annotations

import hashlib
import json
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def http_get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "Yanwai-v11-Fetcher/1.0"})
    with urllib.request.urlopen(req, timeout=45) as resp:
        return resp.read()


def fetch_one(dest: Path, urls: list[str]):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 100:
        h = hashlib.sha256(dest.read_bytes()).hexdigest()[:12]
        print(f"  [cached] {dest.relative_to(ROOT)} ({dest.stat().st_size:,} bytes, sha256={h})", flush=True)
        return
    last_err = None
    for url in urls:
        try:
            raw = http_get(url)
            if len(raw) < 50:
                raise ValueError(f"Empty/short response ({len(raw)} bytes) from {url}")
            dest.write_bytes(raw)
            h = hashlib.sha256(raw).hexdigest()[:12]
            print(f"  [OK] {dest.relative_to(ROOT)} <- {url} ({len(raw):,} bytes, sha256={h})", flush=True)
            return
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"Failed to download {dest} from {urls}: {last_err}")


def fetch_swsr():
    swsr_dir = DATA / "swsr"
    swsr_dir.mkdir(parents=True, exist_ok=True)
    fetch_one(
        swsr_dir / "LICENSE",
        ["https://raw.githubusercontent.com/aggiejiang/SWSR/main/LICENSE"],
    )
    if (swsr_dir / "SexComment.csv").exists() and (swsr_dir / "SexWeibo.csv").exists():
        print("  [cached] data/swsr/{SexComment.csv,SexWeibo.csv}", flush=True)
        return
    tree_url = "https://api.github.com/repos/aggiejiang/SWSR/git/trees/main?recursive=1"
    tree = json.loads(http_get(tree_url).decode("utf-8"))
    paths = [item["path"] for item in tree.get("tree", []) if item.get("type") == "blob"]
    print(f"  [SWSR repo files] {paths}", flush=True)
    for target in ("SexComment.csv", "SexWeibo.csv", "README.md"):
        matches = [p for p in paths if p.endswith(target)]
        if matches:
            rel = matches[0]
            enc = urllib.parse.quote(rel)
            fetch_one(
                swsr_dir / target,
                [f"https://raw.githubusercontent.com/aggiejiang/SWSR/main/{enc}"],
            )


def main():
    fetch_one(
        DATA / "ids.txt",
        ["https://babelstone.co.uk/CJK/IDS.TXT", "https://www.babelstone.co.uk/CJK/IDS.TXT"],
    )
    fetch_swsr()
    fetch_one(
        DATA / "cmed" / "README.md",
        ["https://huggingface.co/datasets/Johnson8187/Chinese_Multi-Emotion_Dialogue_Dataset/resolve/main/README.md"],
    )
    fetch_one(
        DATA / "cmed" / "data.csv",
        ["https://huggingface.co/datasets/Johnson8187/Chinese_Multi-Emotion_Dialogue_Dataset/resolve/main/data.csv"],
    )
    print("ALL_V11_ASSETS_READY", flush=True)


if __name__ == "__main__":
    main()
