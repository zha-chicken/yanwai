#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET="${1:-yanwai-v7}"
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
    *) return 1 ;;
  esac
}

case "$TARGET" in
  yanwai-v1|yanwai-v2|yanwai-v3|yanwai-v4|yanwai-v5-pre|yanwai-v5|yanwai-v6-pre|yanwai-v6-exp|yanwai-v6|yanwai-v7|yanwai-v7-lite|yanwai-v7-macbert-large)
    TARGETS=("$TARGET")
    ;;
  all)
    TARGETS=(yanwai-v1 yanwai-v2 yanwai-v3 yanwai-v4 yanwai-v5-pre yanwai-v5 yanwai-v6-pre yanwai-v6-exp yanwai-v6 yanwai-v7 yanwai-v7-lite yanwai-v7-macbert-large)
    ;;
  *)
    echo "Usage: $0 [yanwai-v1|...|yanwai-v6|yanwai-v7|yanwai-v7-lite|yanwai-v7-macbert-large|all]" >&2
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
  echo "Extracting ${archive} into ${ROOT}..."
  tar -xzf "${TMPDIR}/${archive}" -C "$ROOT"
  echo "Ready: ${ROOT}/checkpoints/${name}"
done
