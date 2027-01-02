#!/usr/bin/env bash
# Stage both revisions and check their original input digests before building.
#
# usage: bash crates/bench/compare/partition/repeat.sh [--stage-only]
set -euo pipefail
if (($# > 1)) || [[ $# == 1 && $1 != --stage-only ]]; then
  echo "usage: $0 [--stage-only]" >&2
  exit 2
fi
cd "$(dirname "$0")/../../../.."
study=crates/bench/compare/partition
work=$(mktemp -d)
work=$(realpath "$work")
echo "$work"
python3 -BS scripts/measurements.py sources --pre-split --output "$work/before"
python3 -EsB scripts/data extract --group partition "$work/inputs"
records="$work/inputs/bench/measurements/records/partition"
library="$work/collector"
inventory=crates/bench/measurements/partition.sha256
# Reuse unchanged files from the earlier release. Import only named inputs, even if a later checkout has added other Rust modules.
while read -r _ name; do
  file="$work/before/$name"
  if [[ -f "$records/split/$name" ]]; then
    file="$records/split/$name"
  fi
  install -D -m 644 "$file" "$library/$name"
done <"$inventory"
(
  cd "$library"
  sha256sum --strict --quiet -c "$OLDPWD/$inventory"
  python3 -BS "$study/build.py" stage "$work/before" "$work/packet1"
  for source in crates/mdp/src/solve.rs crates/mdp/src/solve/_fixed.rs; do
    cp "$records/initial/$source" "$source"
  done
  sha256sum --strict --quiet -c "$OLDPWD/$study/initial.sha256"
  python3 -BS "$study/build.py" stage "$work/before" "$work/packet0"
)
(cd "$work" && sha256sum --strict --quiet -c "$OLDPWD/$study/packets.sha256")
if (($# == 0)); then
  cpu=$(python3 -BS -c 'import os; print(min(os.sched_getaffinity(0)))')
  for panel in 0 1; do
    tools="$work/tools$panel"
    python3 -BS "$work/packet$panel/build.py" compile "$tools"
    python3 -BS "$tools/build.py" measure --cpu "$cpu" --panel "$panel" "$work/panel$panel"
  done
fi
