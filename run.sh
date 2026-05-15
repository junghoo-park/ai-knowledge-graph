#!/usr/bin/env bash
# ai-kg 편의 래퍼: vault 경로·venv·output-dir 고정
# 사용:
#   ./run.sh --mode lint
#   ./run.sh --mode synthesize --dry-run --canary 25
#   ./run.sh --mode synthesize --canary 25
#   ./run.sh --mode synthesize
#   ./run.sh --mode absorb-query --entity kubernetes --query "..."

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VAULT="/Users/a202205003/Documents/Jay's Obsidian"
OUTPUT_DIR="$VAULT/.kg"
PYTHON="$SCRIPT_DIR/.venv/bin/python"

if [[ ! -x "$PYTHON" ]]; then
  echo "error: venv python not found at $PYTHON" >&2
  echo "hint: cd $SCRIPT_DIR && uv sync" >&2
  exit 1
fi

cd "$SCRIPT_DIR"
exec "$PYTHON" generate-graph.py \
  --input "$VAULT" \
  --output-dir "$OUTPUT_DIR" \
  "$@"
