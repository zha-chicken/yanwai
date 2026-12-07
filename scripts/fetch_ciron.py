"""Download the supplementary Weibo irony corpus. No uploads or dataset redistribution."""

from pathlib import Path

from .fetch import get, sha

URL = "https://raw.githubusercontent.com/Christainx/Dataset_Chinese_Ciron/6e1b3ca6b28508673b3d54cb7c73fb73e81e9058"
HASHES = {
    "train": "c5fa81b742346e9508d051b84b5fe8c0fb280f68d99c27edf3f653525553e76d",
    "dev": "ad3ccde06f6c03e40aaeb66248a2c8321a8b7c20f3620167e009424380509501",
    "test": "e15aec41d84e2d5d8a45168d26b748f789965ac27fb737a027e4fd0bba404eba",
}


def verified(root, split):
    p = root / ("ciron-" + split + ".tsv")
    if sha(p) != HASHES[split]:
        raise ValueError("Unexpected Ciron file " + str(p))
    return p


if __name__ == "__main__":
    for split, h in HASHES.items():
        get(
            Path("data/raw") / ("ciron-" + split + ".tsv"),
            URL + "/" + split + ".tsv",
            h,
        )
