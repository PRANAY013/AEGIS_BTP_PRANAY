#!/usr/bin/env bash
# One-command AEGIS demo: runs the full offline pipeline and opens the report.
set -euo pipefail
cd "$(dirname "$0")/.."

N="${1:-300}"
echo "Running AEGIS end-to-end benchmark (n=$N, offline, deterministic)..."
python3 -m aegis.cli bench --n "$N" --seed 42

REPORT="artifacts/report.html"
echo "Done. Report: $REPORT"
if command -v open >/dev/null 2>&1; then open "$REPORT"          # macOS
elif command -v xdg-open >/dev/null 2>&1; then xdg-open "$REPORT" # Linux
fi
