"""Package the verified v0.2 balanced social profile without changing any weights."""

import argparse
import json
import shutil
import tempfile
from pathlib import Path

from scripts.fetch import sha
from zhtone.train import write

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "artifacts" / "v0.2"
VERSION = "v0.2.1"


def release(dst):
    if dst.exists():
        raise FileExistsError(dst)
    # Verify every file in the archived baseline before copying.
    for line in (SRC / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split("  ", 1)
        if sha(SRC / name) != expected:
            raise ValueError(f"Unexpected baseline file {name}")
    dst.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=dst.parent) as temp:
        pkg = Path(temp) / "release"
        shutil.copytree(SRC, pkg)
        m = json.loads((pkg / "metadata.json").read_text())
        m["default_profiles"]["social"] = "balanced"
        m["default_hostility_profiles"] = {"social": "balanced"}
        write(pkg / "metadata.json", m)
        info = json.loads((pkg / "release.json").read_text())
        info.update(
            version=VERSION,
            source_checkpoint="artifacts/v0.2",
            change="Use the existing balanced social sarcasm cutoff by default; preserve the balanced implied-hostility cutoff.",
        )
        write(pkg / "release.json", info)
        # Only the routing code is different. Keep the archived preprocessing,
        # model implementation and thresholds otherwise compatible.
        for name in ("model.py", "revision.py", "social_replies.py"):
            shutil.copy2(ROOT / "zhtone" / name, pkg / "runtime" / "zhtone" / name)
        files = sorted(
            f for f in pkg.rglob("*") if f.is_file() and f.name != "SHA256SUMS"
        )
        (pkg / "SHA256SUMS").write_text(
            "".join(f"{sha(f)}  {f.relative_to(pkg)}\n" for f in files)
        )
        pkg.rename(dst)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT / "artifacts" / VERSION)
    release(p.parse_args().out)
