#!/usr/bin/env bash
# Source of docs/assets/demo.gif: rebuild the committed demo report, then show its table.
# Re-record: asciinema rec --command "bash docs/demo.sh" --cols 110 --rows 16 /tmp/demo.cast && agg --speed 1.5 /tmp/demo.cast docs/assets/demo.gif
set -euo pipefail
say() { printf "\n\033[1;36m$ %s\033[0m\n" "$*"; sleep 1; }
say "qeval report results/demo"
uv run --quiet qeval report results/demo
sleep 1
say "grep rtn-int4 results/demo/report.md"
grep -E "^\| (quant|rtn-int4)" results/demo/report.md | cut -c1-110
sleep 3
