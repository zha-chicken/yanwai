#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TAG="${YANWAI_RELEASE_TAG:-yanwai-v4}"
TARGET="${1:-yanwai-v4}"
GH_BIN="${GH_BIN:-$(command -v gh || echo "$HOME/bin/gh")}"

if [[ ! -x "$GH_BIN" ]]; then
  echo "Error: GitHub CLI (gh) not found. Install gh or set GH_BIN=/path/to/gh." >&2
  exit 1
fi

case "$TARGET" in
  yanwai-v1|yanwai-v2|yanwai-v3|yanwai-v4)
    TARGETS=("$TARGET")
    ;;
  all)
    TARGETS=(yanwai-v1 yanwai-v2 yanwai-v3 yanwai-v4)
    ;;
  *)
    echo "Usage: $0 [yanwai-v1|yanwai-v2|yanwai-v3|yanwai-v4|all]" >&2
    exit 1
    ;;
esac

TMPDIR="$(mktemp -d)"
trap 'rm -rf "$TMPDIR"' EXIT

cd "$ROOT"
"$GH_BIN" release download "$TAG" -p 'SHA256SUMS.txt' -D "$TMPDIR" --clobber

for name in "${TARGETS[@]}"; do
  archive="${name}.tar.gz"
  echo "Downloading ${archive} from release ${TAG}..."
  "$GH_BIN" release download "$TAG" -p "$archive" -D "$TMPDIR" --clobber
  echo "Verifying SHA-256 for ${archive}..."
  (cd "$TMPDIR" && grep "  ${archive}\$" SHA256SUMS.txt | shasum -a 256 -c -)
  echo "Extracting ${archive} into ${ROOT}..."
  tar -xzf "${TMPDIR}/${archive}" -C "$ROOT"
  echo "Ready: ${ROOT}/checkpoints/${name}"
done
