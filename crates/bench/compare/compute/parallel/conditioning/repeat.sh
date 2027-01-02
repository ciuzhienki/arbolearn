#!/usr/bin/env bash
# Collect new service records, time the readers, and reconstruct the two panels.
#
# usage: bash repeat.sh WORK
set -euo pipefail
if (($# != 1)); then
  echo "usage: bash repeat.sh WORK" >&2
  exit 2
fi

cd -P "$(dirname "$0")/../../../../../.."
d=crates/bench/compare/compute/parallel/conditioning
work=$(realpath -e "$1")
model=$(realpath -e "${KATAGO_MODEL:?Set KATAGO_MODEL to the b6c96 checkpoint}")
jobs=${ARBOLEARN_REVIEW_JOBS:-4}
echo "178ea3ee8ad293b2e1b776e5dc553d980dd3907ad15930885767e03eda1dd733  $model" | sha256sum --strict -c -
(cd "$d" && sha256sum --strict --quiet -c scoring.sha256)
if [[ -n ${KATAGO_TUNING:-} ]]; then
  tuning=("$KATAGO_TUNING")
else
  nice -n 15 taskset -c 4-6 python3 -BS "$d/../boards/calibrate.py" "$model" "$work/setup"
  tuning=("$work/setup/data/opencltuning/"*.txt)
fi
if [[ ${#tuning[@]} != 1 || ! -f ${tuning[0]} ]]; then
  echo "Expected a single OpenCL tuning file" >&2
  exit 2
fi
service=(nice -n 15 taskset -c 4-6 python3 -BS "$d/panels.py" --records "$work/records"
  --model "$model" --tuning "${tuning[0]}" --work "$work/engine")
"${service[@]}" validation
nice -n 15 taskset -c 5 python3 -BS "$d/study.py" --records "$work/records" --work "$work/clock" --measure
"${service[@]}" a0 a1 b0 b1
nice -n 15 python3 -BS "$d/study.py" --jobs "$jobs" --records "$work/records" --work "$work/scores"
