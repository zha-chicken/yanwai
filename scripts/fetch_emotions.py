"""Pinned NLPCC archive mirrored by DinghaoXi. No corpus text is shipped in the model."""

from pathlib import Path
from urllib.parse import quote

from .fetch import get, sha

REV = "c4ebbd47539d90006ea1a0cec893cd61b81bc40a"
URL = (
    "https://raw.githubusercontent.com/DinghaoXi/chinese-sentiment-datasets/"
    + REV
    + "/"
    + quote("NLPcc2013-2014微博文本情感分类数据集.zip")
)
HASH = "1ad0c3f3bc3476b4a0794eaf7a459434aa44f67980703bcacf8e06bd4325cc07"
FILE = Path("data/nlpcc/weibo.zip")


def verified():
    if sha(FILE) != HASH:
        raise ValueError("Unexpected NLPCC archive")
    return FILE


if __name__ == "__main__":
    get(FILE, URL, HASH)
