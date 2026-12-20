#!/usr/bin/env bash
# Runs the benches, nothing beside them, and appends the least of each one's windows, in ns, to bench-history.csv. Then writes
# the table of docs/benchmarks-rust-v-cyrius.md again. A busy host shows as a second column of figures: run it on a quiet one.
#
#   bash scripts/bench-history.sh [rounds]      # 3 unless said
set -euo pipefail
cd "$(dirname "$0")/.."
ROUNDS=${1:-3}
LOG=build/bench-history.log
mkdir -p build && : > "$LOG"
echo "load before: $(cut -d' ' -f1-3 /proc/loadavg)"
for _ in $(seq "$ROUNDS"); do cyrius bench >> "$LOG" 2>&1; done
echo "load after: $(cut -d' ' -f1-3 /proc/loadavg)"
python3 -I -B scripts/bench_table.py . "$(git rev-parse --short HEAD 2> /dev/null || echo none)" "$(git branch --show-current 2> /dev/null || echo none)"
