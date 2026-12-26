#!/bin/sh
# Regenerate every measured number. Each step resumes where the last one stopped and runs in
# chunks under the shared machine queue when it is present (../build-queue/heavy.py).
set -u
HEAVY="${HEAVY:-../build-queue/heavy.py}"

run() {
  while :; do
    if [ -f "$HEAVY" ]; then
      python3 "$HEAVY" --name kv-cache-reuse-after-context-edit --max-minutes 8 -- "$@"
    else
      "$@"
    fi
    rc=$?
    [ "$rc" -eq 10 ] || break
  done
  [ "$rc" -eq 0 ] || { echo "step failed ($rc): $*" >&2; exit "$rc"; }
}

run uv run scr sweep --model qwen-0.5b --seeds 0-2 --out results/sweep.jsonl --max-seconds 380
run uv run scr sweep --model qwen-1.5b --seeds 0-1 --positions 0.1,0.5,0.9 --out results/sweep.jsonl --max-seconds 380
run uv run scr agent --model qwen-1.5b --episodes 0-5 --out results/agent.jsonl --max-seconds 150
uv run scr report
