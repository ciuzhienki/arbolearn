#!/usr/bin/env bash
# Stage sources by default. Only the explicit --run option requires CUDA.
set -euo pipefail
if [[ $# != 1 && ($# != 2 || $2 != --run) ]]; then
  echo 'usage: bash probe.sh NEW_DIRECTORY [--run]' >&2
  exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
gradient="$PWD/crates/bench/compare/cubecl/gradient-roots"
prefix="$PWD/crates/bench/compare/cubecl/prediction-prefix"
mkdir "$1"
out=$(cd "$1" && pwd)
python3 -BS "$gradient/stage.py" "$out/src"
bash "$prefix/restore.sh" "$out/src"
dst="$out/reports"
mkdir "$dst"
cd "$out/src"
for change in "$here/restore" "$gradient/packed" "$prefix/predict-prefix" "$prefix/packed-independent" "$here/single"; do
  patch --batch --forward --fuzz=0 -p1 -i "$change.patch"
done
sha256sum --quiet -c "$here/single.sha256"
cp "$here/single.sha256" "$dst/source.sha256"
[[ ${2:-} == --run ]] || exit 0

unset CUDA_LAUNCH_BLOCKING JAX_DISABLE_JIT CUBECL_TRACE_GUARDS CUBECL_ENVIRONMENT
export CARGO_NET_OFFLINE=true MCTS_TEST_CUDA=1 CARGO_TARGET_DIR="$out/build"
export CARGO_INCREMENTAL=0 CUDARC_CUDA_VERSION=13000
export RAYON_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
driver=bench/compare/training
candidate="$out/q-one-single"
args=(--release --locked --offline --manifest-path burn/Cargo.toml --no-default-features)
features=$(cat features.txt)
python3 -BS -m unittest discover -s bench/compare/tests/q_control -p test_control_dispatch.py
tests=("${args[@]}" --features "$features,profile-single-gradient")
cargo test "${tests[@]}" --lib -- dqn::_replay::roots::tests _cube::refresh::tests::prefix_slots \
  --test-threads=1 | tee "$out/tests.log"
grep -Fq 'ordered_schedule_is_strict_and_recovers_after_late_failure ... ok' "$out/tests.log"
grep -Fq 'whole_schedule_falls_back_before_recording_and_rejects_shape_changes ... ok' "$out/tests.log"
cargo test "${tests[@]}" --example q_control -- --test-threads=1
for arm in single dual off; do
  case "$arm" in
  single) tag="$features,profile-single-gradient" ;;
  dual) tag="$features,profile-root-gradient" ;;
  off) tag="$features" ;;
  esac
  cargo build "${args[@]}" --features "$tag" --example q_control
  cp "$CARGO_TARGET_DIR/release/examples/q_control" "$out/q-one-$arm"
done
sha256sum "$out"/q-one-{off,dual,single} >"$dst/versions.sha256"

fit=(--workers 2 --boundary fit --inference graph --engine gradient)
base=(--steps 35 --group-steps 35 --batch 17 --hidden 31 --seed 41)
status=0
function single_pair {
  local label=$1 baseline=$2 code=0
  shift 2
  local file="$dst/$label.json"
  test ! -e "$file"
  python3 -B "$driver/control.py" "$candidate" --reference "$out/q-one-$baseline" --cuda \
    "${fit[@]}" --first-operation train --precondition-with-training --warmup 3 --warmup-ms 500 \
    --repeat 51 --infer-repeat 101 --fresh-pairs --max-clock-spread 0.05 --isolate-workers \
    --diagnostics --check-trace --json "$file" "$@" || code=$?
  if ((code > 1)); then exit "$code"; fi
  test -s "$file"
  if ((code)); then status=$code; fi
}
for arm in off dual single; do
  "$out/q-one-$arm" --memory \
    '{"engine":"gradient","inference":"graph","task":"lake","method":"double","seed":41,"steps":35,"group_steps":35,"batch":17,"hidden":31,"sync":8}' \
    >"$dst/memory-$arm.json"
done
python3 -B "$driver/control.py" "$candidate" --reference "$out/q-one-off" \
  --reference-engine burn --cuda "${fit[@]}" --task lake cliff inventory --method dqn double returns \
  --steps 12 --batch 1 --hidden 33 --group-steps 3 --sync 4 --seed 9113 --isolate-workers \
  --warmup 1 --warmup-ms 0 --blocks 1 --repeat 3 --check-trace --json "$dst/semantic.json"
single_pair pilot dual --method double --sync 8 "${base[@]}" --task lake --blocks 2 --order-seed 71307
python3 -B "$driver/control_profile.py" --program "$candidate" --output "$out/trace" \
  --task lake --method double --sync 8 --warmup 24 --repeat 3 "${fit[@]}" "${base[@]}" \
  >"$dst/trace-double-8.json"
for peer in dual off; do
  single_pair "main-$peer" "$peer" --gate --method double --sync 8 "${base[@]}" \
    --task lake cliff inventory --blocks 10 --order-seed 71307
done
single_pair check-dqn-off off --gate --method dqn --sync 7 --steps 32 --group-steps 8 \
  --batch 128 --hidden 127 --seed 9109 --task cliff inventory --blocks 10 --order-seed 71309
python3 -BS "$here/review.py" "$dst" --write "$out/tables"
exit "$status"
