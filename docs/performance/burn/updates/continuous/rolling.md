# Recording an Update Group

The [gradient replay](recheck.md) in Burn still left Adam and target updates to the host. On [HW5](../../../../../crates/bench/measurements/hardware.md), [recording the complete group](../../../../../crates/burn/bench/q_control/rolling.rs) took **12 CUDA launch calls for three 35-step fits**. The gradient recording took 1,133 calls and eager execution took 2,394. All three used the same Rust executable. The [original one-CPU delay](../../../burn.md#why-the-original-run-was-so-slow) also involved contention between the host and the device service. The measurements here used two logical CPUs.

See the [paired timings and policy checks](timing.md) for the effect of combining initialization and the scan in a single JAX compilation.

## What the Graph Owns

The `profile-rolling` experiment uses the Burn network, automatic differentiation, selected Huber loss, root selection, and [grouped Adam update](../../../../../crates/burn/src/_adam/cube.rs). A recording owns private online and target parameters and both moment arrays. The first replay of a fit starts from resident weights with fresh moments. Later groups retain the updated parameters, target, moments, and schedule position. Even the last group must pass the [finite update checks](../safety.md) before the caller can read weights.

The host prepares batches and four scalar controls per update. Both workers prepare their own learning rates, bias corrections, scaled epsilon, and target copy flags. The [JAX worker](../../../../../crates/bench/compare/training/control_jax.py) donates the live state when it can. Each worker waits for the updated state and returns every loss after each group. During a fit, all inputs stay on the GPU. Setup includes preparation and recording for Rust. The first JAX fit includes compilation.

This feature serves a fixed collection of resident batches with the same row count. Different groups can contain different observations, legal action lists, discounts, and targets. A closed edge contributes its immediate reward. Selection respects the original legal order even for ties. The [tests](../../../../../crates/burn/bench/q_control/rolling/tests.rs) cover DQN, Double DQN, fixed returns, target refresh across group boundaries, failed calls, and restarts. Recording requires a group width that divides the fit. It cannot resume an external optimizer or change network topology during replay.

## Launches and Transfers

The [profile totals](../../../../../crates/bench/measurements/samples.md) (`rolling-traces.csv`) cover three warm lake fits per trace using seed 41, 17 rows, 31 hidden units, Double DQN, and a target refresh every eight updates. The Rust build used Burn 0.22.1 and CubeCL 0.11.4. The other worker used JAX 0.12.2. The GPU driver was 580.82.07.

| Execution | Group Width | Host Launches | Graph Launches | Synchronization Calls | Device Kernels | Loss Copies |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 35 | 2,394 | 0 | 7 | 2,394 | 3 |
| Recorded gradient | 35 | 1,133 | 105 | 7 | 2,603 | 105 |
| Recorded updates | 35 | 12 | 3 | 4 | 2,322 | 3 |
| JAX scan | 35 | 114 | 108 | 13 | 2,643 | 3 |
| Recorded updates | 7 | 60 | 15 | 16 | 2,370 | 15 |
| JAX scan | 7 | 138 | 108 | 49 | 2,667 | 15 |

* The width of the eager fit is its host observation boundary. The gradient recording issued one small loss copy per update. Each trace returned 420 bytes in total and uploaded zero bytes. The scans copied 15,744 and 15,792 bytes between device buffers at widths 35 and 7.
* Each recorded group used three refresh kernels and one graph launch. The graph ran 105 optimizer updates over the three fits. Dense successor evaluation used more matrix products than the original gradient recording. At width 35 the profiler counted 945 matching matrix kernels versus 525. A lower launch count can coexist with more device work.
* The [input columns](../../../../../crates/burn/bench/q_control/rolling/columns.rs) preserve device alignment between views. A view can have padding beyond its final logical element. The [matrix check](../../../../../crates/burn/src/_cube/blas.rs) validates the entire addressed range, including the offset and pitch. Requiring the view to end exactly at the allocation boundary had caused fallback to a different matrix implementation.
* No trace recorded a CUDA allocation or module call after warmup. Separate compiler logs at width 7 recorded one JAX compilation in setup, one for inference, two for the first fit, and none during warmup or the measured repeats. Driver traces cannot exclude allocations inside a memory pool.
* Profiling runs sampled different GPU clocks. Use these traces for counts. Node traces distinguish idle gaps from busy time. A separate whole-graph trace includes those gaps inside each interval. The table leaves the busy and idle fields empty for that mode.

## Replay the Profiles

Use Bash from the project root with CUDA, the CUDA math libraries, Nsight Systems, and the [comparison dependencies](../../../burn.md#reproduce-the-fit) installed. The executable and worker digests in this run start with `4c64490da3ef` and `0344284772ad`. Use a disposable copy to [restore the independent Adam update](../../../../../crates/bench/compare/burn/before-shared-adam.patch) and then [the earlier group initialization](../../../../../crates/bench/compare/burn/separate-init.patch). Check the worker digest before profiling. Later builds can change the executable digest. The `sgemm` symbol filter describes this HW5. Inspect the recorded symbols before using the count on other devices.

```bash
out=$(mktemp -d)
old="$out/earlier"
bench="$old/bench/compare/training"
mkdir -p "$bench"
cp crates/bench/compare/training/*.py "$bench/"
patch -d "$old" -p1 --fuzz=0 < crates/bench/compare/burn/before-shared-adam.patch
patch -d "$old" -p1 --fuzz=0 < crates/bench/compare/burn/separate-init.patch
sha256sum "$bench/control_jax.py"
export PYTHONPATH="$PWD/device/bench:$PWD/crates/bench/compare/python${PYTHONPATH:+:$PYTHONPATH}"
features=profile-rolling,resident,cube-lt,mlp-plan
cargo build --manifest-path crates/burn/Cargo.toml --release --locked --no-default-features \
  --features "$features" --example q_control
bin=crates/burn/target/release/examples/q_control
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false
export RAYON_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
fit=(--workers 2 --method double --steps 35 --sync 8 --batch 17 --hidden 31 \
     --boundary fit --inference graph --seed 41)
profile_control() {
  local name="$out/prof-$1"
  shift
  python3 -B "$bench/control_profile.py" --program "$bin" --output "$name" \
    "${fit[@]}" --task lake --repeat 3 "$@" > "$name.json"
}
for k in 35 7; do
  group=(--engine rolling --group-steps "$k" --sample-clocks --warmup 24)
  profile_control "rb29-$k" "${group[@]}" --gemm-symbol sgemm
  profile_control "rg29-$k" "${group[@]}" --whole-graph
  profile_control "jx29-$k" "${group[@]}" --jax --jax-powi --jax-controls
done
profile_control compile29-7 --engine rolling --group-steps 7 --warmup 24 \
  --jax --jax-powi --jax-controls --compilations
profile_control gb29-35 --engine gradient --group-steps 35 --sample-clocks --warmup 8
profile_control eager29 --engine burn --sample-clocks --warmup 8
python3 -BS "$bench/control_gaps.py" --gemm-symbol sgemm \
  "$out"/prof-{eager29,gb29-35,rb29-35,rg29-35,jx29-35,rb29-7,rg29-7,jx29-7,compile29-7}.json \
  > "$out/rolling-traces.csv"
```
