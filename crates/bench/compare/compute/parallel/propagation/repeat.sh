#!/usr/bin/env bash
# Regenerate the two registered CUDA comparisons and the stress cases in a new directory.
set -euo pipefail

if (($# != 1)); then
  echo "usage: bash repeat.sh <new-output-directory>" >&2
  exit 2
fi
mkdir -- "$1"
work=$(cd -P "$1" && pwd)
cd -P "$(dirname "$0")"
for part in . compact accelerator stress; do
  (cd "$part" && sha256sum --strict --quiet -c sources.sha256)
done
export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-"$work/target"}
export CARGO_INCREMENTAL=0 CARGO_PROFILE_RELEASE_DEBUG=0 CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16
mkdir "$work/records"
python3 -BS compact/build_scalar.py "$work/staged" --original
python3 -BS collect.py "$work/staged/propagation" "$work/records/staged"
python3 -BS compact/build_scalar.py "$work/scalar"
python3 -BS compact/collect_scalar.py "$work/scalar/propagation" "$work/records/scalar"
python3 -BS stress/compare.py --build "$work/checks"
python3 -BS stress/compare.py --run "$work/checks/propagation" --records "$work/records/stress"
python3 -BS review.py --records "$work/records" --output "$work/summary"
