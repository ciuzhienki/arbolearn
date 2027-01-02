#!/usr/bin/env bash
# Exercise the kernels with the host simulator or collect a new hardware run.
#
# usage: bash kernels.sh cpu|gpu WORK
set -euo pipefail
if (($# != 2)) || [[ $1 != cpu && $1 != gpu ]]; then
  echo "usage: bash kernels.sh cpu|gpu WORK" >&2
  exit 2
fi
cd -P "$(dirname "$0")/../../../../../.."
p=crates/bench/compare/compute/parallel
k=$p/blocks/kernel
d=$p/gradients/device
e=$d/delivery
a=$p/gradients/bounded
w=$(realpath -e "$2")
z=$w/kernels-$1
mkdir "$z"
v=()
served=()
if [[ $1 == gpu || -d $w/input ]]; then
  for group in validation a0 a1 b0 b1; do
    test -s "$w/input/$group.jsonl"
  done
  v=(--validation "$w/input/validation.jsonl")
  served=(--inputs "$w/input")
fi
if [[ $1 == gpu ]]; then
  export CUDA_CACHE_PATH=$z/jit
  mkdir "$CUDA_CACHE_PATH" "$z/device"
fi
sed '/^#define ENTRY/,$d' "$k/block_sim.cpp" >"$z/host.hpp"
sed 's/#include "anchor.cu"/#include "shared.cu"/' "$a/joint.cpp" >"$z/shared.cpp"
flags=(-std=c++17 -O3 -ffp-contract=off -fPIC -shared -Wall -Wextra -Werror
  -Wno-unknown-pragmas -I"$z" -I"$k")
g++ "${flags[@]}" "$d/host.cpp" -o "$z/fixed.so"
g++ "${flags[@]}" -DPOOLED_TICKETS "$d/host.cpp" -o "$z/pooled.so"
g++ "${flags[@]}" -DPOOLED_TICKETS -fopenmp "$e/bridge.cpp" -o "$z/feed.so"
g++ "${flags[@]}" -I"$a" "$a/joint.cpp" -o "$z/joint.so"
g++ "${flags[@]}" -I"$a" "$z/shared.cpp" -o "$z/shared.so"
resident=(nice -n 15 taskset -c 10-11 python3 -BS)
delivery=(nice -n 15 taskset -c 10-13 python3 -BS)
for layout in fixed pooled; do
  args=()
  if [[ $layout == pooled ]]; then args+=(--pooled); fi
  if [[ $1 == gpu ]]; then args+=(--records "$z/device/$layout"); fi
  "${resident[@]}" "$d/capture.py" "$1" --library "$z/$layout.so" "${v[@]}" "${args[@]}"
done
if [[ $1 == gpu ]]; then
  python3 -BS "$d/review.py" --records "$z/device" "${v[@]}" --output "$z/schedules"
fi
export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE OMP_PLACES=threads
export OMP_PROC_BIND=close OMP_WAIT_POLICY=PASSIVE
args=()
if [[ $1 == gpu ]]; then args+=(--records "$z/delivery"); fi
"${delivery[@]}" "$e/trial.py" --library "$z/feed.so" "${v[@]}" "${args[@]}"
if [[ $1 == gpu ]]; then
  python3 -BS "$e/audit.py" --records "$z/delivery" "${v[@]}" --output "$z/transfers"
  "${delivery[@]}" "$e/flow.py" --library "$z/feed.so" --record "$z/flow.json" --output "$z/flow.tsv"
fi
for name in joint shared; do
  args=()
  if [[ $1 == gpu ]]; then args+=(--records "$z/$name"); fi
  "${resident[@]}" "$a/$name.py" --library "$z/$name.so" "${served[@]}" "${args[@]}"
  if [[ $1 == gpu ]]; then
    if [[ $name == shared ]]; then args+=(--shared); fi
    python3 -BS "$a/audit.py" "${served[@]}" "${args[@]}" --output "$z/$name-tables"
  fi
done
