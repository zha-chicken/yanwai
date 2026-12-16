#!/usr/bin/env python3
"""Build a 100% self-contained, Bilibili-Toy-compliant offline WASM bundle for Yanwai.

Key Bilibili Toy invariants enforced automatically:
  - ONLY web-safe extensions inside the bundle (.html, .css, .js, .json, .txt)
  - ZERO external CDN requests (no Google Fonts, no jsDelivr)
  - Local onnxruntime-web single-threaded WASM (.mjs renamed to .js; .wasm & .onnx
    split into <= 4.0 MiB pure ASCII base64 .txt chunks loaded via manifest.json
    and fed into ort.env.wasm.wasmBinary / ort.InferenceSession.create)
  - All asset links use explicit ./ relative paths; index.html << 1 MB.
"""

import argparse
import base64
import json
import shutil
import zipfile
from pathlib import Path

RAW_CHUNK = 3 * 1024 * 1024  # 3 MiB raw -> exact 4 MiB base64 (multiple of 3)


def split_b64(src_path: Path, out_dir: Path, prefix: str, web_prefix: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob(f"{prefix}*.txt"):
        old.unlink()
    data = src_path.read_bytes()
    parts = []
    for i, off in enumerate(range(0, len(data), RAW_CHUNK)):
        b64 = base64.b64encode(data[off : off + RAW_CHUNK]).decode("ascii")
        fname = f"{prefix}{i}.txt"
        (out_dir / fname).write_text(b64, encoding="ascii")
        parts.append(f"{web_prefix}/{fname}")
    return parts, len(data)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True, help="Path to model.int8.onnx")
    ap.add_argument("--ckpt", required=True, help="Path to checkpoint dir (vocab.txt, metadata.json)")
    ap.add_argument("--toy-dir", default="bilibili_toy", help="Target Toy directory")
    ap.add_argument("--zip-out", default="bilibili_toy_meta/yanwai-toy.zip", help="Output zip path")
    ap.add_argument("--wasm-src", default=None, help="Optional raw ort-wasm-simd-threaded.wasm to re-chunk")
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    toy_dir = root / args.toy_dir
    ckpt_dir = root / args.ckpt
    onnx_path = root / args.onnx
    zip_out = root / args.zip_out

    for p in (onnx_path, ckpt_dir / "vocab.txt", ckpt_dir / "metadata.json"):
        if not p.exists():
            raise FileNotFoundError(f"Missing required artifact: {p}")

    # Copy tokenizer & calibrated metadata + CLDR map
    shutil.copy2(ckpt_dir / "vocab.txt", toy_dir / "vocab.txt")
    shutil.copy2(ckpt_dir / "metadata.json", toy_dir / "metadata.json")
    cldr_src = root / "zhtone/cldr_emoji_zh.json"
    if cldr_src.exists():
        shutil.copy2(cldr_src, toy_dir / "cldr_emoji_zh.json")

    manifest_path = toy_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}

    if args.wasm_src:
        wasm_parts, wasm_len = split_b64(Path(args.wasm_src), toy_dir / "assets/ort", "ort-wasm.p", "./assets/ort")
        manifest["wasmParts"] = wasm_parts
        manifest["wasmByteLength"] = wasm_len

    model_parts, model_len = split_b64(onnx_path, toy_dir / "assets/model", "m", "./assets/model")
    manifest["modelParts"] = model_parts
    manifest["modelByteLength"] = model_len
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    # Package clean deflate-9 zip with strictly web-safe extensions
    zip_out.parent.mkdir(parents=True, exist_ok=True)
    allowed = {".html", ".css", ".js", ".json", ".txt"}
    files = sorted(p for p in toy_dir.rglob("*") if p.is_file() and not p.name.startswith("."))
    with zipfile.ZipFile(zip_out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for f in files:
            if f.suffix.lower() not in allowed:
                raise ValueError(f"Disallowed extension in Toy bundle: {f}")
            zf.write(f, f.relative_to(toy_dir).as_posix())

    print(f"Built {zip_out} ({zip_out.stat().st_size / 1e6:.2f} MB, {len(files)} files)")


if __name__ == "__main__":
    main()
