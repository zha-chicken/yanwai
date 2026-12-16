#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET="${1:-yanwai-v11-lite}"
GH_BIN="${GH_BIN:-$(command -v gh || echo "$HOME/bin/gh")}"

if [[ ! -x "$GH_BIN" ]]; then
  echo "Error: GitHub CLI (gh) not found. Install gh or set GH_BIN=/path/to/gh." >&2
  exit 1
fi

tag_for() {
  case "$1" in
    yanwai-v1|yanwai-v2|yanwai-v3|yanwai-v4) echo "yanwai-v4" ;;
    yanwai-v5-pre) echo "yanwai-v5-pre" ;;
    yanwai-v5) echo "yanwai-v5" ;;
    yanwai-v6-pre) echo "yanwai-v6-pre" ;;
    yanwai-v6-exp) echo "yanwai-v6-exp" ;;
    yanwai-v6) echo "yanwai-v6" ;;
    yanwai-v7|yanwai-v7-lite|yanwai-v7-macbert-large) echo "yanwai-v7" ;;
    yanwai-v8|yanwai-v8-macbert-large|yanwai-v8-lite|yanwai-v8-mini|yanwai-v8-tiny|yanwai-v8-onnx-int8) echo "yanwai-v8" ;;
    yanwai-v9|yanwai-v9-macbert-large|yanwai-v9-lite|yanwai-v9-mini|yanwai-v9-tiny|yanwai-v9-onnx-int8) echo "yanwai-v9" ;;
    yanwai-v10|yanwai-v10-macbert-large|yanwai-v10-lite|yanwai-v10-mini|yanwai-v10-tiny|yanwai-v10-onnx-int8) echo "yanwai-v10" ;;
    yanwai-v11|yanwai-v11-macbert-large|yanwai-v11-lite|yanwai-v11-mini|yanwai-v11-tiny|yanwai-v11-onnx-int8) echo "yanwai-v11" ;;
    *) return 1 ;;
  esac
}

case "$TARGET" in
  yanwai-v1|yanwai-v2|yanwai-v3|yanwai-v4|yanwai-v5-pre|yanwai-v5|yanwai-v6-pre|yanwai-v6-exp|yanwai-v6|yanwai-v7|yanwai-v7-lite|yanwai-v7-macbert-large|yanwai-v8|yanwai-v8-macbert-large|yanwai-v8-lite|yanwai-v8-mini|yanwai-v8-tiny|yanwai-v8-onnx-int8|yanwai-v9|yanwai-v9-macbert-large|yanwai-v9-lite|yanwai-v9-mini|yanwai-v9-tiny|yanwai-v9-onnx-int8|yanwai-v10|yanwai-v10-macbert-large|yanwai-v10-lite|yanwai-v10-mini|yanwai-v10-tiny|yanwai-v10-onnx-int8|yanwai-v11|yanwai-v11-macbert-large|yanwai-v11-lite|yanwai-v11-mini|yanwai-v11-tiny|yanwai-v11-onnx-int8)
    TARGETS=("$TARGET")
    ;;
  v8)
    TARGETS=(yanwai-v8 yanwai-v8-macbert-large yanwai-v8-lite yanwai-v8-mini yanwai-v8-tiny yanwai-v8-onnx-int8)
    ;;
  v9)
    TARGETS=(yanwai-v9-lite yanwai-v9-tiny yanwai-v9-mini yanwai-v9 yanwai-v9-macbert-large yanwai-v9-onnx-int8)
    ;;
  v10)
    TARGETS=(yanwai-v10-lite yanwai-v10-tiny yanwai-v10-mini yanwai-v10 yanwai-v10-macbert-large yanwai-v10-onnx-int8)
    ;;
  v11)
    TARGETS=(yanwai-v11-lite yanwai-v11-tiny yanwai-v11-mini yanwai-v11 yanwai-v11-macbert-large yanwai-v11-onnx-int8)
    ;;
  all)
    TARGETS=(yanwai-v1 yanwai-v2 yanwai-v3 yanwai-v4 yanwai-v5-pre yanwai-v5 yanwai-v6-pre yanwai-v6-exp yanwai-v6 yanwai-v7 yanwai-v7-lite yanwai-v7-macbert-large yanwai-v8 yanwai-v8-macbert-large yanwai-v8-lite yanwai-v8-mini yanwai-v8-tiny yanwai-v8-onnx-int8 yanwai-v9-lite yanwai-v9-tiny yanwai-v9-mini yanwai-v9 yanwai-v9-macbert-large yanwai-v9-onnx-int8 yanwai-v10-lite yanwai-v10-tiny yanwai-v10-mini yanwai-v10 yanwai-v10-macbert-large yanwai-v10-onnx-int8 yanwai-v11-lite yanwai-v11-tiny yanwai-v11-mini yanwai-v11 yanwai-v11-macbert-large yanwai-v11-onnx-int8)
    ;;
  *)
    echo "Usage: $0 [yanwai-v11-lite|yanwai-v11-tiny|yanwai-v11-mini|yanwai-v11|yanwai-v11-macbert-large|yanwai-v11-onnx-int8|v11|v10|v9|v8|yanwai-v1..v10|all]" >&2
    exit 1
    ;;
esac

TMPDIR="$(mktemp -d)"
trap 'rm -rf "$TMPDIR"' EXIT

cd "$ROOT"

for name in "${TARGETS[@]}"; do
  tag="${YANWAI_RELEASE_TAG:-$(tag_for "$name")}"
  archive="${name}.tar.gz"
  sums="${TMPDIR}/SHA256SUMS-${tag}.txt"
  if [[ ! -f "$sums" ]]; then
    "$GH_BIN" release download "$tag" -p 'SHA256SUMS.txt' -O "$sums" --clobber
  fi
  echo "Downloading ${archive} from release ${tag}..."
  "$GH_BIN" release download "$tag" -p "$archive" -D "$TMPDIR" --clobber
  echo "Verifying SHA-256 for ${archive}..."
  (cd "$TMPDIR" && grep "  ${archive}\$" "$sums" | shasum -a 256 -c -)
  if [[ "$name" == "yanwai-v8-onnx-int8" ]]; then
    echo "Extracting ${archive} into ${ROOT}/onnx_v8..."
    mkdir -p "${ROOT}/onnx_v8"
    tar -xzf "${TMPDIR}/${archive}" -C "${ROOT}/onnx_v8" --strip-components=1
    echo "Ready: ${ROOT}/onnx_v8"
  elif [[ "$name" == "yanwai-v9-onnx-int8" ]]; then
    echo "Extracting ${archive} into ${ROOT}/onnx_v9..."
    mkdir -p "${ROOT}/onnx_v9"
    tar -xzf "${TMPDIR}/${archive}" -C "${ROOT}/onnx_v9" --strip-components=1
    echo "Ready: ${ROOT}/onnx_v9"
  elif [[ "$name" == "yanwai-v10-onnx-int8" ]]; then
    echo "Extracting ${archive} into ${ROOT}/onnx_v10..."
    mkdir -p "${ROOT}/onnx_v10"
    tar -xzf "${TMPDIR}/${archive}" -C "${ROOT}/onnx_v10" --strip-components=1
    echo "Ready: ${ROOT}/onnx_v10"
  elif [[ "$name" == "yanwai-v11-onnx-int8" ]]; then
    echo "Extracting ${archive} into ${ROOT}/onnx_v11..."
    mkdir -p "${ROOT}/onnx_v11"
    tar -xzf "${TMPDIR}/${archive}" -C "${ROOT}/onnx_v11"
    echo "Ready: ${ROOT}/onnx_v11"
  elif [[ "$name" == yanwai-v8* || "$name" == yanwai-v9* || "$name" == yanwai-v10* || "$name" == yanwai-v11* ]]; then
    echo "Extracting ${archive} into ${ROOT}/checkpoints..."
    mkdir -p "${ROOT}/checkpoints"
    tar -xzf "${TMPDIR}/${archive}" -C "${ROOT}/checkpoints"
    echo "Ready: ${ROOT}/checkpoints/${name}"
  else
    echo "Extracting ${archive} into ${ROOT}..."
    tar -xzf "${TMPDIR}/${archive}" -C "$ROOT"
    echo "Ready: ${ROOT}/checkpoints/${name}"
  fi
done
