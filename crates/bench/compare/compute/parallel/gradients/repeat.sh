#!/usr/bin/env bash
# Repeat data collection or fitting in a separate experiment directory.
#
# usage: bash repeat.sh menus|fit|holdout WORK
set -euo pipefail
if (($# != 2)); then
  echo "usage: bash repeat.sh menus|fit|holdout WORK" >&2
  exit 2
fi
cd -P "$(dirname "$0")/../../../../../.."
p=crates/bench/compare/compute/parallel
g=$p/gradients
s=$g/student
w=$(realpath -e "$2")
r=$w/records
jobs=${ARBOLEARN_REVIEW_JOBS:-2}
if [[ ! $jobs =~ ^[1-9][0-9]*$ ]]; then
  echo "Supply a positive ARBOLEARN_REVIEW_JOBS" >&2
  exit 2
fi

case $1 in
fit)
  python3 -BS "$s/build.py" "$w/build"
  python3 -BS "$s/fit.py" --records "$r" --build "$w/build" --output "$r/student" --jobs "$jobs"
  python3 -BS "$s/freeze.py" --records "$r" --build "$w/build" --output "$w/fresh"
  exit
  ;;
menus | holdout)
  model=$(realpath -e "${KATAGO_MODEL:?Select the b6c96 model first}")
  echo "178ea3ee8ad293b2e1b776e5dc553d980dd3907ad15930885767e03eda1dd733  $model" | sha256sum --strict -c -
  binary=$(command -v katago)
  service=(nice -n 15 taskset -c 4-6 python3 -BS)
  ;;
*)
  echo "Choose menus, fit or holdout" >&2
  exit 2
  ;;
esac

if [[ $1 == menus ]]; then
  mkdir "$w/keys" "$w/input"
  "${service[@]}" "$p/boards/calibrate.py" "$model" "$w/engine"
  names=(validation a0 a1 b0 b1)
  reader=$g
  command=("$g/collect.py" --records "$r")
else
  names=(test0 test1)
  reader=$w/fresh/gradients/student
  command=("$reader/holdout.py" --student "$r/student")
fi
python3 -BS - "$reader/reveal.txt" "$w/keys" "${names[@]}" <<'PY'
import sys
from pathlib import Path
for group, key in zip(sys.argv[3:], Path(sys.argv[1]).read_text().splitlines(), strict=True):
    with (Path(sys.argv[2]) / (group + ".bin")).open("xb") as handle:
        handle.write(bytes.fromhex(key))
PY
for group in "${names[@]}"; do
  "${service[@]}" "${command[@]}" --group "$group" --key "$w/keys/$group.bin" \
    --binary "$binary" --model "$model" --tuning "$w/engine/data/opencltuning/"*.txt --work "$w/engine"
  if [[ $1 == menus ]]; then
    python3 -BS "$g/records.py" --records "$r" --group "$group" --device "$w/input/$group.jsonl"
  fi
done
if [[ $1 == holdout ]]; then
  python3 -BS "$reader/evaluate.py" --records "$r" --output "$w/student-tables"
  python3 -BS "$reader/ranking.py" --records "$r" >"$w/ranking.tsv"
fi
