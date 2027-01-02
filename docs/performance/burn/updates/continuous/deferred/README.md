# Reading Losses at the End of a Fit

On [HW5](../../../../../../crates/bench/measurements/hardware.md), the [recorded Burn learner](../rolling.md) and JAX both had lower median fit times on Inventory when they waited for losses once per fit. Burn took **2.444 ms** with one wait and **3.487 ms** with five. JAX took **3.249 ms** and **4.950 ms**. The two runs used the same data and initial weights but different process orders. The timings describe this session. The experiment paired Burn with JAX within each run and did not pair the two wait schedules.

## What Changes

Each fit starts from resident online and target weights with empty Adam moments. Each worker prepares the same samples, legal actions, and update controls before timing. The workers use single precision, checked gradients, a learning rate of 0.004, and a discount of 0.95. The optimizer and target refresh schedule continue across groups.

* With the default schedule, both workers wait for the updated state and read the loss vector after each group.
* With `--defer-losses`, [Burn](../../../../../../crates/burn/src/_capture/groups.rs) saves the previous group's losses during the next input refresh. It submits one graph per group and reads all loss buffers together at the end. [JAX](../../../../../../crates/bench/compare/training/control_jax.py) keeps the same compiled scan per group, donates the live optimizer state, and retains each loss vector until it submits the last group. Both workers wait for completion and check all losses before returning. A failed fit can therefore run later groups before reporting the failure.

The fit timer includes the reset, every update, and the host read of all losses. Model export, scoring, and preparation fall outside it. Inference uses the initial network and resident inputs. Its timer includes dispatch and the return of dense Q values to the host.

## Measurements

The x86-64 host used HW5 and driver 580.82.07. The reports list CPU affinity 0 and 1 and two workers. The build used Burn 0.22.1 and CubeCL 0.11.4. The reference used JAX 0.12.2.

Each row in the [timing table](../../../../../../crates/bench/measurements/samples.md) (`timing.csv`) pools 12 fresh process pairs. The two processes ran separately, with each framework going first six times. Each worker measured training first. It made five warmup calls per operation and ran at least 2,200 ms of extra training before each measured block. Each block contained 73 fits or 141 inference calls. Setup includes graph recording on the Rust side. The first JAX fit includes compilation. Median setup times across the four runs ranged from 658 to 969 ms for Burn and 536 to 553 ms for JAX.

The table gives **Burn / JAX**. Fit times use milliseconds and inference times use microseconds. Throughput divides transitions per fit by the pooled median fit time. Inventory and Lake used 35 Double DQN updates in groups of seven, 17 rows per update, 31 hidden units, and target refresh every eight steps. Long Lake used 128 DQN updates in groups of 32, five rows, 61 hidden units, and refresh every 13 steps.

| Task | Wait After | Fit Median | Fit P95 | Transitions per Second | Inference Median | Inference P95 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Inventory | Group | 3.487 / 4.950 | 4.269 / 6.164 | 170,629 / 120,195 | 37.3 / 427.3 | 58.0 / 518.3 |
| Inventory | Fit | 2.444 / 3.249 | 3.167 / 4.349 | 243,466 / 183,124 | 37.6 / 431.2 | 55.5 / 521.1 |
| Lake | Fit | 2.410 / 3.356 | 3.088 / 4.284 | 246,932 / 177,298 | 37.1 / 450.9 | 55.1 / 549.6 |
| Long Lake | Fit | 5.492 / 6.505 | 5.575 / 6.760 | 116,533 / 98,383 | 36.9 / 444.2 | 54.4 / 532.7 |

The [memory readings](../../../../../../crates/bench/measurements/samples.md) (`memory.csv`) cover all 12 pairs per run. Peak host RSS reached 354 MiB for Burn and 776 to 779 MiB for JAX, rounded to the nearest MiB. GPU residency after both operations was 138 to 142 MiB and 376 MiB respectively. These readings include the runtime and can miss temporary device allocations.

The workers compared the complete loss traces and Q values from each measured block and separately checked online and target weights. Maximum absolute differences across these runs were at most 1.20 × 10⁻⁷ for Q and loss and 1.50 × 10⁻⁷ for weights. The greedy policies, average returns, and starting returns agreed. Each configuration used one seed, which limits conclusions about learning quality.

## Evidence and Limits

The [evidence table](../../../../../../crates/bench/measurements/samples.md) (`evidence.csv`) divides each Burn statistic by its JAX peer. The paired estimate takes the median of the 12 ratios. The [sign intervals](../../../../../../crates/device/bench/_regression/paired.py) cover a 95% family of four metrics per run. To meet the 5% slowdown margin, the upper bound, pooled ratio, and every pooled ratio after dropping one pair must all be at most 1.05.

**Fifteen of 16 comparisons met this criterion.** Inventory with deferred losses left the training P95 open. Its paired ratio was 0.769 with an interval of 0.435 to 1.088. The pooled ratio was 0.728 and the largest ratio after dropping a pair was 0.776. In [pairs 5 and 12](../../../../../../crates/bench/measurements/index.md#burn-continuous), the Burn P95 exceeded the JAX P95 by 31% and 9%. Rust threads spent about 41% of CPU demand waiting while runnable in both pairs. Two other pairs had similar wait shares and lower Burn P95s. All pairs remain in the analysis.

All [endpoint readings](../../../../../../crates/bench/measurements/samples.md) (`clocks.csv`) for these four runs were 1,590 MHz. Endpoints cannot rule out changes within a block. The additional single-row Cliff trial (`p49tiny`) failed the 5% clock limit in all 12 training pairs and all 12 inference pairs. Burn recorded 1,590 MHz. JAX recorded 945 to 1,170 MHz in training and 885 to 1,140 MHz in inference. The archive keeps this trial only for clock diagnostics.

## CUDA Calls

The [Nsight Systems counts](../../../../../../crates/bench/measurements/samples.md) (`traces.csv`) cover three warm Lake fits after 24 warmups. Graph launches form part of the host launch count. Each trace includes one context synchronization. The other synchronization calls were `cuEventSynchronize` for Burn and `cuStreamWaitEvent` for JAX. A stream dependency does not imply a host wait.

| Worker | Wait After | Host Launches | Graph Launches | Synchronization Calls | Device Kernels | Loss Copies |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Burn | Group | 60 | 15 | 16 | 2,370 | 15 |
| Burn | Fit | 60 | 15 | 4 | 2,370 | 15 |
| JAX | Group | 138 | 108 | 49 | 2,667 | 15 |
| JAX | Fit | 138 | 108 | 39 | 2,667 | 15 |

Each trace uploaded zero bytes and returned 420 bytes of losses in 15 copies. Burn still used 45 refresh kernels. JAX copied 15,792 bytes between device buffers in both traces. No trace recorded driver allocation or module calls. Each trace had only one or two clock readings, ranging from 690 to 1,050 MHz across traces. Use the traces for counts only.

## Reproduce the Runs

Use Bash at the project root with the [CUDA and comparison dependencies](../../../../burn.md#reproduce-the-fit), Nsight Systems, and a populated Cargo cache. Apply the [earlier worker patch](../../../../../../crates/bench/compare/burn/before-shared-adam.patch) in a disposable directory. The recorded Rust binary digest starts with `a14210c113a1`. Rebuilding can change it. The `sgemm` filter describes kernel names on this HW5.

```bash
set -e
out=$(mktemp -d)
old="$out/earlier"
bench="$old/bench/compare/training"
mkdir -p "$bench"
cp crates/bench/compare/training/*.py "$bench/"
patch -d "$old" -p1 --fuzz=0 < crates/bench/compare/burn/before-shared-adam.patch
worker=1103890405010df59fe1c06a5a547f26cd855283553f447269a45ee63872c8cd
printf '%s  %s\n' "$worker" "$bench/control_jax.py" | sha256sum --check -
export PYTHONPATH="$bench:$PWD/crates/bench/compare/python:$PWD/crates/device/bench${PYTHONPATH:+:$PYTHONPATH}"
export CARGO_BUILD_JOBS=1 CARGO_INCREMENTAL=0 JAX_PLATFORMS=cuda
export RAYON_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false ARBOLEARN_TEST_CUDA=1
features=profile-graph,resident,cube-adam,cube-root,cube-loss,cube-lt,mlp-plan,profile-rolling
cargo build --manifest-path crates/burn/Cargo.toml --release --locked --offline \
  --no-default-features --features "$features" --example q_control --target-dir "$out/target"
bin="$out/target/release/examples/q_control"
base=(--workers 2 --engine rolling --boundary fit --inference graph)
primary=(--method double --steps 35 --sync 8 --batch 17 --hidden 31 --group-steps 7 --seed 41)
measure_control() {
  local id=$1 order=$2
  shift 2
  if ! python3 -B "$bench/control.py" "$bin" "${base[@]}" --cuda --first-operation train \
    --jax-powi --jax-controls --precondition-with-training --warmup-ms 2200 --warmup 5 \
    --repeat 73 --infer-repeat 141 --blocks 12 --order-seed "$order" --max-clock-spread 0.05 \
    --diagnostics --gate --isolate-workers --check-trace --json "$out/$id.json" "$@"
  then
    test -s "$out/$id.json" || return 1
    echo "Review $id before comparing times"
  fi
}
measure_control p47delay 230617 "${primary[@]}" --task inventory --defer-losses
measure_control p47immediate 230618 "${primary[@]}" --task inventory
measure_control p49lake 103107 "${primary[@]}" --task lake --defer-losses
measure_control p49long 103108 --method dqn --steps 128 --sync 13 --batch 5 --hidden 61 \
  --group-steps 32 --seed 199 --task lake --defer-losses
measure_control p49tiny 103109 --method double --steps 24 --sync 5 --batch 1 --hidden 7 \
  --group-steps 6 --seed 73 --task cliff --defer-losses
profile_control() {
  local name="$out/prof-$1"
  shift
  python3 -B "$bench/control_profile.py" --program "$bin" --output "$name" \
    "${base[@]}" "${primary[@]}" --task lake --warmup 24 --repeat 3 --sample-clocks "$@" \
    > "$name.json"
}
profile_control rb47-g7 --gemm-symbol sgemm
profile_control rb47-d7 --gemm-symbol sgemm --defer-losses
profile_control jx47-g7 --jax --jax-powi --jax-controls
profile_control jx47-d7 --jax --jax-powi --jax-controls --defer-losses
```

Regenerate the tables with the standard library. The extra Inventory check requires both reports to share the samples and starting weights. Keep rejected reports for the clock check.

```bash
reports=("$out"/{p47delay,p47immediate,p49lake,p49long}.json)
conditions=crates/bench/compare/cubecl/conditions.py
python3 -BS "$bench/control_table.py" --phase deferred --same-workloads \
  "$out"/{p47delay,p47immediate}.json > /dev/null
python3 -BS "$bench/control_table.py" --phase deferred "${reports[@]}" > "$out/timing.csv"
python3 -BS "$bench/control_table.py" --phase deferred --memory "${reports[@]}" > "$out/memory.csv"
python3 -BS "$bench/control_evidence.py" --margin 0.05 "${reports[@]}" > "$out/evidence.csv"
python3 -BS "$conditions" --clocks-only "${reports[@]}" "$out/p49tiny.json" > "$out/clocks.csv"
python3 -BS "$conditions" "$out/p47delay.json" > "$out/inventory.csv"
python3 -BS "$bench/control_gaps.py" --gemm-symbol sgemm \
  "$out"/prof-{rb47-g7,jx47-g7,rb47-d7,jx47-d7}.json > "$out/traces.csv"
```
