"""Pinned inputs for the standalone sarcasm experiment."""

from pathlib import Path

from .fetch import get, sha

REV = "66427530ad2170d12b86543428f04f7c6fb7fea1"
URL = "https://raw.githubusercontent.com/LIUZIPEI-RYUSHIHAI/comment1000/" + REV
HASHES = {
    "emoji_comments.csv": "c6d9dc2b1a8cc72f8e9c2c55fd747cb54201ee3017c812631425bb7ae26eba0b",
    "1000_for_test.csv": "9f14f2dad4aa2efd5e34399f3dc9cbf2374d616e44c21d209a1ca0c07412e3c2",
    "LICENSE": "8c26ac7468b1502cb196e0ee8a12f360aaa52e088ea3eb6b1499d8c89cbffff9",
}


def verified(name):
    p = Path("data/comments") / name
    if sha(p) != HASHES[name]:
        raise ValueError("Unexpected Comment1000 file " + name)
    return p


if __name__ == "__main__":
    for f, h in HASHES.items():
        get(Path("data/comments") / f, URL + "/" + f, h)
