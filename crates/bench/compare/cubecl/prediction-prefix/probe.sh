#!/usr/bin/env bash
# Stage a disposable source tree. GPU work requires the explicit --run switch.
set -euo pipefail
phases=(pilot four)
if [[ ${1:-} == --wide || ${1:-} == --window ]]; then
  phases=("${1#--}")
  shift
fi
case ${2:-} in
'' | --run) ;;
*)
  echo 'usage: bash probe.sh [--wide | --window] NEW_DIR [--run]' >&2; exit 2
  ;;
esac
study=$(cd "$(dirname "$0")" && pwd)
gradient=$PWD/crates/bench/compare/cubecl/gradient-roots
mkdir "${1:?expected a new output directory}"
out=$(cd "$1" && pwd)
sources=(burn/src/{_capture{,/predict},_cube,_inference,_network,_residual}.rs)
filters=(_capture::predict::tests _capture::tests)
if [[ ${phases[0]} != pilot ]]; then
  features=$(PYTHONPATH="$PWD/crates/bench/compare/cubecl/workspace" python3 -BS - "$out/src" <<'PY'
from pathlib import Path
import sys
from prepare import FEATURES, copy_source
work = Path(sys.argv[1])
work.mkdir()
copy_source(work)
print(FEATURES)
PY
  )
  models=(odd wide board)
  smoke_model=board
else
  python3 -BS "$gradient/stage.py" "$out/src"
  features=$(cat "$out/src/features.txt"),profile-root-gradient
  models=(lake cliff residual)
  smoke_model=cliff
  filters+=(dqn::_replay::roots::tests)
  sources+=(burn/src/dqn/_replay/roots.rs)
fi
bash "$study/restore.sh" "$out/src"
unset CUDA_LAUNCH_BLOCKING CUBECL_TRACE_GUARDS CUBECL_ENVIRONMENT
unset MCTS_PREFIX_FIRST MCTS_PREFIX_MODEL MCTS_PREFIX_TRACE MCTS_PREFIX_ROTATE
export CARGO_TARGET_DIR="$out/build" CARGO_INCREMENTAL=0 CUDARC_CUDA_VERSION=13000
export MCTS_TEST_CUDA=1 RAYON_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
test_name=_inference::prefix_probe::compare_captured_prefix
for phase in "${phases[@]}"; do
  dest=$out/$phase
  mkdir "$dest"
  if [[ $phase == pilot ]]; then
    patches=("$gradient/packed" "$study/predict-prefix" "$study/predict-probe" "$study/packed-independent")
    driver=(measure.py)
    count=10
    checks=15
    source_id=c216e4ec7df7dbdcbe6e66375b48b4313a6cc7b7d5c8b69ba984ff51f4c676ae
    arms=(dense prefix)
  elif [[ $phase == four ]]; then
    patches=("$study/predict-four")
    driver=(four.py)
    count=12
    checks=16
    source_id=e50c9b36ec3cc5e8e343cd052ee3fddf548292189813a1b46f9903a93c8a902b
    arms=(dense write prefix transaction)
  else
    patches=("$study/wide-capture" "$study/wide-probe")
    driver=(wide.py)
    count=12
    checks=9
    source_id=89837bc3a41c1aab8eebedfcfef7c11730f1d17976f1685b4a6705da2af2b34c
    arms=(dense write transaction)
    if [[ $phase == window ]]; then
      patches+=("$study/window")
      driver+=(--window)
      checks=10
      source_id=1d7f1b486f4b7d3b16c33a650d07811199c44f2707f92829a96b397261fe34e8
      arms=(full narrow aligned)
    fi
  fi
  for candidate in "${patches[@]}"; do
    patch -d "$out/src" --batch --forward --fuzz=0 -p1 -i "$candidate.patch"
  done
  (
    cd "$out/src"
    sha256sum "${sources[@]}"
  ) >"$dest/sources.sha256"
  echo "$source_id  $dest/sources.sha256" | sha256sum --check --quiet -
  [[ ${2:-} == --run ]] || continue
  (
    cd "$out/src"
    cargo test --release --locked --offline --manifest-path burn/Cargo.toml \
      --no-default-features --features "$features" --lib --no-run --message-format=json
  ) >"$dest/build.jsonl"
  binary=$(python3 -BS -c '
import json, sys
[path] = [v["executable"] for v in map(json.loads, sys.stdin) if v.get("executable")]
print(path)' <"$dest/build.jsonl")
  cp "$binary" "$dest/test-bin"
  binary=$dest/test-bin
  "$binary" "${filters[@]}" \
    --test-threads=1 | tee "$dest/check.log"
  grep -F "test result: ok. $checks passed;" "$dest/check.log"
  smoke=("$binary" --ignored --nocapture --test-threads=1 --exact "$test_name")
  if [[ $phase == pilot ]]; then
    "${smoke[@]}" >"$dest/smoke-a.log"
    MCTS_PREFIX_FIRST=1 "${smoke[@]}" >"$dest/smoke-b.log"
  else
    MCTS_PREFIX_TRACE="${arms[0]}" MCTS_PREFIX_MODEL=$smoke_model "${smoke[@]}" >"$dest/smoke-$smoke_model.log"
  fi
  driver[0]="$study/${driver[0]}"
  python3 -BS "${driver[@]}" "$binary" "$dest/measure" "$count"
  mkdir "$dest/nsys"
  for model in "${models[@]}"; do
    for arm in "${arms[@]}"; do
      MCTS_PREFIX_MODEL=$model MCTS_PREFIX_TRACE=$arm \
        nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx \
        --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop \
        --export=sqlite -o "$dest/nsys/$model-$arm" "$binary" \
        --ignored --nocapture --test-threads=1 --exact "$test_name" | tee "$dest/nsys/$model-$arm.log"
    done
  done
done
