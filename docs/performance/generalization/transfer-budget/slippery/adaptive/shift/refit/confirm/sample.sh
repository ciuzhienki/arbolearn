#!/usr/bin/env bash
# Collect independent ranges. An error in any range fails the command.
set -euo pipefail
binary=$1
directory=$2
mkdir -- "$directory"
collect_range() {
  local first=$1 id
  for ((id = first; id < first + 48; id++)); do
    ARBOLEARN_HISTORY=$id "$binary" control::metered::risk::shift::correspondence::refit::collect \
      --exact --ignored --nocapture --test-threads=1 | grep '^refit,'
  done | xz -3c >"$directory/panel-$first.csv.xz"
}
pids=()
for first in 400 448 600 648; do
  collect_range "$first" &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do
  wait "$pid" || status=1
done
exit "$status"
