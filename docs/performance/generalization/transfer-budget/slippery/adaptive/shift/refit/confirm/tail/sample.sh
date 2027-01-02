#!/usr/bin/env bash
# Collect paired panels, then compress in order. Each Rust process uses one thread.
set -euo pipefail
binary=$1
directory=$2
mkdir -- "$directory"
test_name=control::metered::risk::shift::correspondence::refit::tail
run_case() {
  "$binary" --exact "$test_name::$1" --ignored --nocapture --test-threads=1
}
run_case diagnose | grep '^replay,' >"$directory/replay.csv"
collect_panel() {
  local first=$1 id
  for ((id = first; id < first + 96; id++)); do
    ARBOLEARN_HISTORY=$id run_case collect | grep '^tail,'
  done >"$directory/panel-$first.csv"
}
pids=()
for first in 800 1000; do
  collect_panel "$first" &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do
  wait "$pid" || status=1
done
((status == 0))
xz -3 --threads=1 -- "$directory"/panel-*.csv
