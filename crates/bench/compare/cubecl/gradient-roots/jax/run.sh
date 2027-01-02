#!/usr/bin/env bash
# Call from the staged source tree. Each invocation measures one panel.
set -euo pipefail
bin=$(cd "${1:?directory with q-roots-off and q-packed-on}" && pwd)
mkdir -p "${2:?fresh report directory}"
dst=$(cd "$2" && pwd)
trial=${3:?main, dqn, static, step, rolling-main, rolling-dqn, rolling-static or rolling-unroll}
arm=${4:?off or packed}
unset CUDA_LAUNCH_BLOCKING JAX_DISABLE_JIT CUBECL_TRACE_GUARDS CUBECL_ENVIRONMENT
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=2
case "$arm" in
off) program="$bin/q-roots-off" ;;
packed) program="$bin/q-packed-on" ;;
*) exit 2 ;;
esac
test -x "$program"
base=(--engine gradient --boundary fit --inference graph --workers 2)
small=(--method double --steps 35 --batch 17 --hidden 31 --sync 8 --seed 41)
launcher=(python3 -B)
scan=(--jax-controls --no-jax-compact --jax-unroll)
case "$trial" in
main | rolling-main | rolling-static)
  tasks=(lake cliff inventory)
  spec=("${small[@]}" --group-steps 35)
  peer=("${scan[@]}" 1)
  if [[ $trial == rolling-static ]]; then
    launcher+=("$(dirname "$0")/single.py")
    peer=(--jax-static --jax-compact)
  fi
  seed=71307
  ;;
dqn | rolling-dqn | rolling-unroll)
  tasks=(cliff inventory)
  spec=(--method dqn --steps 32 --batch 128 --hidden 127 --sync 7 --seed 9109 --group-steps 8)
  unroll=1
  if [[ $trial == rolling-unroll ]]; then unroll=8; fi
  peer=("${scan[@]}" "$unroll")
  seed=71309
  ;;
static | step)
  task=${5:?one of lake, cliff, inventory}
  tasks=("$task")
  spec=("${small[@]}")
  peer=(--jax-static --jax-compact)
  if [[ $trial == step ]]; then
    base=(--engine gradient --boundary step --inference graph --workers 2)
    peer=(--no-jax-compact)
  fi
  trial="$trial-$task"
  seed=71307
  ;;
*) exit 2 ;;
esac
if [[ $trial == rolling-* ]]; then
  base=(--engine rolling --boundary fit --inference graph --workers 2)
  tasks=("${tasks[0]}")
fi
driver=bench/compare/training
name="$trial-$arm"
file="$dst/$name.json"
test ! -e "$file"
code=0
"${launcher[@]}" "$driver/control.py" "$program" --cuda "${base[@]}" "${spec[@]}" \
  --task "${tasks[@]}" --jax-powi "${peer[@]}" --first-operation train \
  --precondition-with-training --warmup 3 --warmup-ms 500 --repeat 51 --infer-repeat 101 \
  --blocks 10 --order-seed "$seed" --fresh-pairs --max-clock-spread 0.05 \
  --isolate-workers --diagnostics --gate --json "$file" || code=$?
if [[ -s $file ]]; then
  python3 -BS "$driver/control_evidence.py" --margin 0.05 "$file" >"$dst/$name.csv"
fi
if ((code)); then exit "$code"; fi
test -s "$file"
