#!/usr/bin/env bash
#
# Optional setup for the four reference systems.
#
# This script is NOT required to start the course. The chapters in course/
# stand on their own; references add grounded implementation detail only when
# the reader wants it (typically: engineer-shaped questions, repeated
# implementation drilling, or explicit "how does X kernel do Y" asks).
#
# Run this script when:
#   - You want to clone all four references at once for offline study, OR
#   - Your AI pair has just offered to clone one and you want to do them all.
#
# Otherwise, ignore it. The course works without it. (The repos are large —
# they hold full ML frameworks; a shallow clone keeps it manageable.)

set -euo pipefail

# --- Configuration ---------------------------------------------------------
# Override any of these via environment variables to point at forks, mirrors,
# or commit-pinned snapshots. Examples:
#   TRITON_REPO=https://github.com/your-fork/triton.git ./setup.sh
#   LIGER_REPO=git@github.com:your-org/Liger-Kernel.git ./setup.sh

TRITON_REPO="${TRITON_REPO:-https://github.com/triton-lang/triton}"
FLASH_ATTENTION_REPO="${FLASH_ATTENTION_REPO:-https://github.com/Dao-AILab/flash-attention}"
LIGER_REPO="${LIGER_REPO:-https://github.com/linkedin/Liger-Kernel}"
UNSLOTH_REPO="${UNSLOTH_REPO:-https://github.com/unslothai/unsloth}"

REFERENCES_DIR="${REFERENCES_DIR:-references}"
CLONE_DEPTH="${CLONE_DEPTH:-1}"    # shallow clone by default; set to 0 for full history

# --- Helpers ---------------------------------------------------------------

clone_if_missing() {
  local name=$1
  local url=$2
  local target="$REFERENCES_DIR/$name"

  if [ -d "$target/.git" ]; then
    echo "[skip] $name — already cloned at $target"
    return 0
  fi

  if [ -d "$target" ] && [ -n "$(ls -A "$target" 2>/dev/null)" ]; then
    echo "[skip] $name — $target exists and is not empty (not a git checkout); leaving alone"
    return 0
  fi

  echo "[clone] $name <- $url"
  if [ "$CLONE_DEPTH" -gt 0 ] 2>/dev/null; then
    git clone --depth="$CLONE_DEPTH" "$url" "$target"
  else
    git clone "$url" "$target"
  fi
}

# --- Main ------------------------------------------------------------------

mkdir -p "$REFERENCES_DIR"

echo "=== Cloning reference systems to $REFERENCES_DIR/ ==="
echo ""

clone_if_missing "triton"          "$TRITON_REPO"
clone_if_missing "flash-attention" "$FLASH_ATTENTION_REPO"
clone_if_missing "liger-kernel"    "$LIGER_REPO"
clone_if_missing "unsloth"         "$UNSLOTH_REPO"

echo ""
echo "=== Done ==="
echo ""

# Report state
present=()
for name in triton flash-attention liger-kernel unsloth; do
  if [ -d "$REFERENCES_DIR/$name/.git" ]; then
    present+=("$name")
  fi
done

if [ ${#present[@]} -gt 0 ]; then
  echo "Reference systems available at $REFERENCES_DIR/:"
  for name in "${present[@]}"; do
    echo "  - $name"
  done
  echo ""
  echo "Your AI pair can now cite source files when you ask implementation questions."
  echo "Tip: the official Triton tutorials live at references/triton/python/tutorials/."
else
  echo "No reference systems were cloned. Check the URLs in setup.sh, or override"
  echo "via env vars (TRITON_REPO, FLASH_ATTENTION_REPO, LIGER_REPO, UNSLOTH_REPO)."
fi
