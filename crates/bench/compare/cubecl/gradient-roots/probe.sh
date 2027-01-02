#!/usr/bin/env bash
# Run the staged A16 experiment with prebuilt binaries.
set -euo pipefail
out=$(cd "${1:?expected work directory}" && pwd)
unset CUDA_LAUNCH_BLOCKING JAX_DISABLE_JIT CUBECL_TRACE_GUARDS CUBECL_ENVIRONMENT
probe_dir=$(cd "$(dirname "$0")" && pwd)
cd "$out/src"
for arm in off dense packed; do test -x "$out/q-$arm"; done
driver=bench/compare/training
fit=(--workers 2 --boundary fit --inference graph --engine gradient)
base=(--steps 35 --group-steps 35 --batch 17 --hidden 31 --seed 41)
status=0
function roots_pair {
  local label=$1
  shift
  local file="$dst/$label.json" code=0
  test ! -e "$file"
  python3 -B "$driver/control.py" "$out/q-$layout" \
    --reference "$out/q-off" --cuda "${fit[@]}" --first-operation train \
    --precondition-with-training --warmup 3 --warmup-ms 500 --repeat 51 --infer-repeat 101 \
    --fresh-pairs --max-clock-spread 0.05 --isolate-workers --diagnostics --gate \
    --json "$file" "$@" || code=$?
  if ((code > 1)); then exit "$code"; fi
  test -s "$file"
  if ((code)); then status=$code; fi
}
function roots_trace {
  local sync=$1 method=$2 arm label prefix
  for arm in off on; do
    label="trace-$method-$sync-$arm"
    prefix="$out/$layout-$label"
    test ! -e "$dst/$label.json"
    python3 -B "$driver/control_profile.py" --program "${programs[$arm]}" \
      --output "$prefix" --task lake --method "$method" --sync "$sync" \
      --warmup 24 --repeat 3 "${fit[@]}" "${base[@]}" >"$dst/$label.json"
    python3 -BS "$probe_dir/inspect_trace.py" "$prefix" "$dst/$label.json" \
      >"$dst/$label.detail.json"
  done
}
for layout in dense packed; do
  dst="$out/$layout"
  mkdir "$dst"
  declare -A programs=([off]="$out/q-off" [on]="$out/q-$layout")
  roots_trace 8 double
  for arm in off on; do
    file="$dst/memory-$arm.json"
    test ! -e "$file"
    "${programs[$arm]}" --memory \
      '{"engine":"gradient","inference":"graph","task":"lake","method":"double","seed":41,"steps":35,"group_steps":35,"batch":17,"hidden":31,"sync":8}' >"$file"
  done

  roots_trace 36 double
  roots_trace 1 double
  roots_trace 8 dqn
  roots_trace 8 returns
  python3 -B "$driver/control.py" "$out/q-$layout" --reference "$out/q-off" \
    --reference-engine burn --cuda "${fit[@]}" --task lake cliff inventory \
    --method dqn double returns --steps 12 --batch 1 --hidden 33 --group-steps 3 \
    --sync 4 --seed 9113 --isolate-workers --warmup 1 --warmup-ms 0 --blocks 1 \
    --repeat 3 --check-trace --json "$dst/semantic.json"
  roots_pair main --method double --sync 8 "${base[@]}" --task lake cliff inventory \
    --blocks 10 --order-seed 71307
  for sync in 1 36; do
    roots_pair "edge-$sync" --method double --sync "$sync" "${base[@]}" --task lake \
      --blocks 8 --order-seed 71307
  done
  roots_pair check-dqn --method dqn --sync 7 --steps 32 --group-steps 8 \
    --batch 128 --hidden 127 --seed 9109 --task cliff inventory --blocks 10 --order-seed 71309
done
python3 -BS "$probe_dir/tables.py" "$out/dense" "$out/packed" --write "$out/tables"
exit "$status"
