"""Snapshot the tested v0.4 checkpoint and its standalone offline runtime."""

import argparse
import json
import shutil
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from scripts.fetch import sha
from zhtone.train import write

ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT / "artifacts/v0.3"


def release(src, dst, archive, evaluation):
    if dst.exists() or archive.exists():
        raise FileExistsError("Choose fresh destinations")
    meta = json.loads((src / "metadata.json").read_text())
    if meta["format_version"] != 7 or meta["stance"]["weights_sha256"] != sha(
        src / "stance.npz"
    ):
        raise ValueError("Invalid correction layer")
    result = json.loads(evaluation.read_text())["v0.4"]
    social = result["benchmarks"]["ToSarcasm"]["default"]
    if (
        result["metadata_sha256"] != sha(src / "metadata.json")
        or result["weights_sha256"] != sha(src / "stance.npz")
        or social["fp"] + social["tn"] != 350
        or social["false_positive_rate"] >= 0.1
    ):
        raise ValueError("Checkpoint has not passed the social false-positive check")
    for line in (PARENT / "SHA256SUMS").read_text().splitlines():
        h, n = line.split("  ", 1)
        if sha(PARENT / n) != h:
            raise ValueError("Saved baseline changed")
    for n in (
        "model.safetensors",
        "revision.npz",
        "pragmatics.npz",
        "standalone.npz",
        "sarcasm.npz",
        "config.json",
        "vocab.txt",
    ):
        if sha(src / n) != sha(PARENT / n):
            raise ValueError(f"Unexpected change to {n}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    archive.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dst.parent) as tmp:
        pkg = Path(tmp) / "v0.4"
        shutil.copytree(src, pkg)
        for n in ("predict.py", "requirements.txt"):
            shutil.copy2(PARENT / n, pkg / n)
        rt = pkg / "runtime/zhtone"
        rt.mkdir(parents=True)
        for n in {p.name for p in (PARENT / "runtime/zhtone").glob("*.py")} | {
            "stance.py"
        }:
            shutil.copy2(ROOT / "zhtone" / n, rt / n)
        info = json.loads((PARENT / "release.json").read_text())
        info.update(
            version="v0.4",
            source_checkpoint="artifacts/v0.3",
            checkpoint_format=7,
            parameters=meta["parameters"],
            change="A group-masked standalone hostility readout and targeted context corrections. Standalone sarcasm recalibrated on development data. The published social cutoff is retained.",
        )
        write(pkg / "release.json", info)
        files = sorted(f for f in pkg.rglob("*") if f.is_file())
        (pkg / "SHA256SUMS").write_text(
            "".join(f"{sha(f)}  {f.relative_to(pkg)}\n" for f in files)
        )
        with tempfile.TemporaryDirectory(dir=archive.parent) as ztmp:
            out = Path(ztmp) / archive.name
            with ZipFile(out, "x", ZIP_DEFLATED, compresslevel=6) as z:
                for f in [*files, pkg / "SHA256SUMS"]:
                    z.write(f, "zhtone-v0.4/" + str(f.relative_to(pkg)))
            with ZipFile(out) as z:
                if z.testzip() is not None:
                    raise ValueError("Archive checksum mismatch")
            pkg.rename(dst)
            out.rename(archive)
    print("Saved", dst, archive, sha(archive))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--out", type=Path, default=ROOT / "artifacts/v0.4")
    p.add_argument("--zip", type=Path, default=ROOT / "releases/zhtone-v0.4.zip")
    p.add_argument("--evaluation", type=Path, default=ROOT / "reports/stance-v04.json")
    a = p.parse_args()
    release(a.model, a.out, a.zip, a.evaluation)
