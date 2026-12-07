"""Fetch the pinned public CCAC2024 Weibo topic/reply data for local research."""

from pathlib import Path

from .fetch import get, sha

ROOT = Path("data/ccac-social")
REV = "76cb30b08d5e407ba1c5adeced45c416ae4f7122"
URL = f"https://raw.githubusercontent.com/yanjiachu/SarcasmDetection/{REV}/data"
HASHES = {
    "train.json": "ef9690455ec4cae7aa19c59700ea52b540424b0ce41f5db9c2fdcc9320b21bd1",
    "train_topic.json": "785378d6fde031f9c393217de8e30b05aab21b8e1ac935df9f5722542565a781",
}


def verified(name):
    path = ROOT / name
    if sha(path) != HASHES[name]:
        raise ValueError(f"Wrong digest for {path}")
    return path


if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True)
    for name, h in HASHES.items():
        get(ROOT / name, f"{URL}/{name}", h)
