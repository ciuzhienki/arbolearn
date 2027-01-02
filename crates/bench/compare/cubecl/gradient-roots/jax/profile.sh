#!/usr/bin/env bash
# Run after timing in separate workers, on the same device.
set -euo pipefail
bin=$(cd "${1:?directory with q-roots-off and q-packed-on}" && pwd)
mkdir -p "${2:?report directory}"
dst=$(cd "$2" && pwd)
unset CUDA_LAUNCH_BLOCKING JAX_DISABLE_JIT CUBECL_TRACE_GUARDS CUBECL_ENVIRONMENT
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=2
base=(--engine gradient --boundary fit --inference graph --workers 2)
launcher=(python3 -B)
scan=(--jax --jax-powi --jax-controls --no-jax-compact --jax-unroll 1)
case "${3:?main, dqn, rolling-main, rolling-dqn, rolling-static or rolling-unroll}" in
main | rolling-main | rolling-static) spec=(--task lake --method double --steps 35 --batch 17 --hidden 31 --sync 8 --seed 41 --group-steps 35) ;;
dqn | rolling-dqn | rolling-unroll) spec=(--task cliff --method dqn --steps 32 --batch 128 --hidden 127 --sync 7 --seed 9109 --group-steps 8) ;;
*) exit 2 ;;
esac
driver=bench/compare/training/control_profile.py
sides=(off packed jax)
probes=(trace memory compile)
if [[ $3 == rolling-* ]]; then
  base=(--engine rolling --boundary fit --inference graph --workers 2)
  sides=(packed jax)
  probes=(trace)
  if [[ $3 == rolling-static ]]; then
    launcher+=("$(dirname "$0")/single.py")
    scan=(--jax --jax-powi --jax-static --jax-compact)
  elif [[ $3 == rolling-unroll ]]; then
    scan=(--jax --jax-powi --jax-controls --no-jax-compact --jax-unroll 8)
  fi
fi
for side in "${sides[@]}"; do
  program="$bin/q-packed-on"
  opts=()
  if [[ $side == off ]]; then program="$bin/q-roots-off"; fi
  if [[ $side == jax ]]; then opts=("${scan[@]}"); fi
  for probe in "${probes[@]}"; do
    case "$probe" in
    trace) mode=(--repeat 3 --warmup 24) ;;
    memory) mode=(--memory --repeat 17 --memory-blocks 3 --warmup 4) ;;
    compile)
      if [[ $side != jax ]]; then continue; fi
      mode=(--compilations --repeat 3 --warmup 3)
      ;;
    esac
    label="$probe-$3-$side"
    file="$dst/$label.json"
    test ! -e "$file"
    "${launcher[@]}" "$driver" --program "$program" --output "$bin/rj-$label" \
      "${base[@]}" "${spec[@]}" "${opts[@]}" "${mode[@]}" >"$file"
    test -s "$file"
    echo "$label"
  done
done
