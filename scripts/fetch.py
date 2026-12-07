"""Fetch only pinned public assets. Existing files must match their hashes."""

import argparse
import hashlib
import os
import subprocess
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

CMMA = "https://raw.githubusercontent.com/annoymity2022/Chinese-Dataset/4a19d5ac438a4d1fdd13fe8918a9885cc08400bc"
TOX = "https://raw.githubusercontent.com/DUT-lujunyu/ToxiCN/91d8f6a449967bd310364544d535d6310e45043b/ToxiCN_ex/ToxiCN/data"
MS = "https://modelscope.ai/models/iic/nlp_structbert_emotion-classification_chinese-tiny/resolve/b22aecbe6e2b195bbd2f86e6606b9baa82050c33"
UER = "https://huggingface.co/uer/chinese_roberta_L-4_H-256/resolve/68d674689f3c9d425e5436149c8acece077187f1"
VOCAB = "45bbac6b341c319adc98a532532882e91a9cefc0329aa57bac9ae761c27b291c"
DATA = {
    "train.csv": (
        CMMA + "/text/train.csv",
        "338253aa9670d284d5002a18283379f4cd17243832b9480d1b38368023b82950",
    ),
    "dev.csv": (
        CMMA + "/text/dev.csv",
        "8a973614275de6be817e412294192e61b3c44b71c6fcb38d819262f344f74c71",
    ),
    "test.csv": (
        CMMA + "/text/test.csv",
        "11e7caeebe39c3c168adbf48dd482629516c5e127a17947ea6803d459a510367",
    ),
    "License-English.txt": (
        CMMA + "/License/License-English.txt",
        "364c4768ff062499ea778abfbf8f76e7d8eb3f3cf08e323108d0a913b4fb8945",
    ),
    "tox-train.json": (
        TOX + "/train.json",
        "1616ce7edef507f972dbd6038f5e0209afde4c391369e7e3fe582e883d35353f",
    ),
    "tox-test.json": (
        TOX + "/test.json",
        "fdb2ea9cdb7560fa182675447e746d69f401e8a28d34d843b53f89cd7c2f450c",
    ),
}
TOPIC = "https://raw.githubusercontent.com/HITSZ-HLT/ToSarcasm/12d67989b3c5938423d12c3007d6d093b9fafbb3/data"
for split, h in {
    "train": "7fb67ed72d4be5dd145c9bae2dd1ac76f5decb9974ff8af581b4737aa0920d06",
    "dev": "473e4526b8bfa743cef08a3487c87e416439e1ac9d24846c4262ed349fe8c7ff",
    "test": "008685e836809aec0cf0116168d50e4642e3f5f8ced3289c118f4acc5b1fae43",
}.items():
    DATA["to-sarcasm-" + split + ".json"] = (TOPIC + "/" + split + ".json", h)
BASES = {
    "structbert": (
        MS,
        {
            "pytorch_model.bin": "54d0823ada04f3e66a54edd7d8067b6ee9054634bca03b7c0ac2257508974cc4",
            "config.json": "8be1c9c0cd4065cda9b4677b7a49c8a10e0f4616a19f5eb56b3384782f643e3c",
            "vocab.txt": VOCAB,
        },
    ),
    "uer": (
        UER,
        {
            "pytorch_model.bin": "c60f6fde023a817b263dab52a4d0767ae139be98971da4a1a070c695ad24612e",
            "config.json": "e0c8ad2f73ad1e93565e972486985a168087adddc998168dca19c4188265b661",
            "vocab.txt": VOCAB,
        },
    ),
}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def get(dst, url, h):
    if dst.is_file() and sha(dst) == h:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    status = subprocess.run(
        [
            "curl",
            "--fail",
            "--location",
            "--retry",
            "1",
            "--connect-timeout",
            "8",
            "--max-time",
            "120",
            "-o",
            str(tmp),
            url,
        ],
        check=False,
    ).returncode
    if status and url == MS + "/pytorch_model.bin":
        # ModelScope can sign the same public blob via a regional OSS endpoint.
        # Use the public HTTPS host only. Never print the short-lived signature.
        import requests

        redirect = requests.get(
            url,
            headers={"x-aliyun-region-id": "ap-southeast-1"},
            allow_redirects=False,
            timeout=15,
        )
        location = urlsplit(redirect.headers.get("Location", ""))
        host = "modelhub-intl-ap-southeast-1.oss-ap-southeast-1"
        if location.hostname != host + "-internal.aliyuncs.com":
            raise RuntimeError("No recognized alternate storage URL")
        public = urlunsplit(
            ("https", host + ".aliyuncs.com", location.path, location.query, "")
        )
        try:
            with requests.get(public, timeout=(10, 90), stream=True) as r:
                if r.status_code != 200:
                    raise RuntimeError(
                        "Public OSS failed with HTTP " + str(r.status_code)
                    )
                with tmp.open("wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
        except requests.RequestException:
            raise RuntimeError("Public OSS download failed") from None
    elif status:
        raise RuntimeError("Transfer failed for " + str(dst))
    if sha(tmp) != h:
        raise ValueError(f"Checksum mismatch: {dst}")
    os.replace(tmp, dst)


def verify_base(p):
    for url, hs in BASES.values():
        if all((p / f).is_file() and sha(p / f) == h for f, h in hs.items()):
            return url
    raise ValueError(f"Unrecognized or incomplete pretrained checkpoint: {p}")


def verify_data(p, include_test=True):
    for f, (_, h) in DATA.items():
        if (include_test or "test" not in f) and sha(p / f) != h:
            raise ValueError(f"Mismatched corpus: {f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base", choices=BASES, default="structbert")
    a = p.parse_args()
    for f, (url, h) in DATA.items():
        get(Path("data/raw") / f, url, h)
    url, files = BASES[a.base]
    d = Path("data/base" if a.base == "structbert" else "data/uer")
    for f, h in files.items():
        get(d / f, url + "/" + f, h)
    print("Verified", verify_base(d))
