# Training across Group Boundaries

On [HW5](../../../../../crates/bench/measurements/hardware.md), we returned losses every 7 or 35 updates. Both schedules transferred 140 bytes per fit to the host. **Only two of eight pilot training pairs passed the clock check.** Both used one group of 35 and shared warmup. The pilot cannot establish how group size changes relative speed.

The [recorded update group](rolling.md) also captures the optimizer and target refresh. Its timing and profiling comparisons use matching controls in the JAX scan. A [follow-up on deferred losses](deferred/README.md) keeps the groups but moves the host read to the end of the fit.

The [supervised fit measurements](student/README.md) test the same recording mechanism on a second objective and two network families. They also show why matching sampled clock rates alone cannot rule out drift.

The [residual network study](residual/README.md) adds spatial filters and two dense heads. It measures how convolution choices affect each training group, including the backward pass.

The pilot timings and accuracy checks used the original JAX worker (A). The later worker uses [buffer donation (D)](#jax-buffer-donation) for this workload. The [three-task comparison](recheck.md) measured D with and without a profiler.

The [timer](../../../../../crates/burn/bench/q_control.rs) includes one initialization per fit from resident weights and 35 prepared batches. `--group-steps` must divide `--steps`. [Burn](../../../../../crates/burn/bench/q_control/gradient.rs) clones the learner and reuses the recorded gradient. [JAX](../../../../../crates/bench/compare/training/control_jax.py) groups batches before device placement and compiles initialization separately, even for one group. Both return every loss and wait for updated state after each group. Adam moments and the target clock persist until the next fit starts fresh.

We used lake, Double DQN, seed 41, 17 rows, and 31 hidden units. Target copies at updates 8, 16, 24, and 32 all fall inside groups. A [separate test](../../../../../crates/burn/bench/q_control/tests.rs) places a copy at a group boundary. Across both widths and warmup modes, absolute differences stayed below `7.46e-8` for losses and `4.20e-7` for final online and target weights.

## Transfers and Compilation

The [pilot profile totals](../../../../../crates/bench/measurements/samples.md) (`profiles.csv`) cover three fits after 56 warmups. Each trace recorded zero host uploads and 420 bytes of losses. Burn issued [one copy per loss](../losses.md). JAX issued one per group. The event column counts `cuEventSynchronize` calls. Other ways to wait do not appear there.

| Engine | Updates per Group | Copies to Host | Event Calls | Graph Launches | Kernels |
| --- | ---: | ---: | ---: | ---: | ---: |
| Burn | 7 | 105 | 30 | 105 | 2603 |
| Burn | 35 | 105 | 6 | 105 | 2603 |
| JAX | 7 | 15 | 0 | 123 | 2772 |
| JAX | 35 | 3 | 0 | 111 | 2748 |

In separate runs at each width, JAX 0.12.2 logged one compilation during setup, one during inference, two during the first fit, and none during four more warmups or three repeats. The [profiler](../../../../../crates/bench/compare/training/control_profile.py) rejects CubeCL compiler logging during graph capture. Zero module calls in the warm Burn traces cannot rule out recompilation.

## Timing and Clocks

The [eight pairs](../../../../../crates/bench/measurements/index.md#burn-continuous) used two logical CPUs and fresh processes in alternating order. Each worker ran five warmups and 64 timed fits. Before each block, isolated workers ran at least 1.7 seconds of extra training. In shared runs JAX supplied that training for both workers.

Only `c15-35-shared` kept four SM clock readings per pair within 5%. All eight endpoints read 1590 MHz. The paired medians were 19.44 and 19.54 ms for Burn, 2.92 and 2.95 ms for JAX. Runnable wait accounted for 54.6% and 15.8% of JAX thread demand. Endpoint clocks miss changes within a block. These two observations cannot support a performance gate.

## JAX Buffer Donation

Donation lets a compiled scan reuse its input buffers for the next state. The [eight profiles](../../../../../crates/bench/measurements/samples.md) (`donation.csv`) use the same batches and initial weights. Each row combines device-to-device (D2D) traffic from three fits after 56 warmups with a separate compiler log. The compiler recorded no new compilations during warmup or repeats.

| Variant | Groups That Donate State | D2D Bytes at Width 7 | D2D Bytes at Width 35 |
| --- | --- | ---: | ---: |
| A | None | 172,992 | 47,184 |
| B | All after the first | 47,232 | 47,184 |
| C | All if the fit has multiple groups | 15,792 | 47,184 |
| D | All, including a single group | 15,792 | 15,744 |

At width 7, B raised the first fit's compilation count from two to three. The GPU recorded 40.98 ms idle across the three fits, up from 20.66 ms for A. The sampled clocks differed. C and D create a private copy of each state array inside the timed initializer. The first and later groups can then use one compiled scan. D keeps this setup at both widths. The [worker test](../../../../../crates/bench/compare/tests/q_control/test_control_groups.py) checks that donated buffers are distinct and that a fresh fit can reuse the original weights and replay. The worker skips donation when the target refreshes every step or never refreshes during a fit.

Changing from width 35 to 7 adds 12 group boundaries across three fits. In A the extra traffic per boundary matched one complete state, 10,484 bytes for two 655-parameter models, two Adam moment trees, and the update counter. In D the difference was 4 bytes per boundary. At each width all variants kept the same kernel count, host reads, and GPU stream waits.

**A 90.9% reduction in D2D bytes at width 7 does not establish a speedup.** At width 35, A and D each recorded a single clock sample at 1155 MHz. D transferred fewer bytes while the GPU span rose from 14.76 to 15.04 ms. Each configuration has only one profiled range. Measure latency separately with fresh process pairs and the profiler off.

## Repeat the Measurements

Set `bin` to the [CUDA control example](../../../../../crates/bench/compare/cubecl/README.md#use-the-public-cuda-service-with-unmodified-dependencies) built with `cube-lt`. From the repository root, run the current D configuration in Bash. The measured D worker predates the [profiling helper split](../../../../../crates/bench/compare/training/control_profiling.py), so expect a different worker digest. To compare A in a disposable checkout, set `donate = False` in the grouped branch of `trainer` and repeat with a fresh output directory.

```bash
out=$(mktemp -d)
for width in 7 35; do
  run=(python3 crates/bench/compare/training/control_profile.py --program "$bin" --jax
       --workers 2 --task lake --method double --seed 41 --engine gradient
       --inference graph --boundary fit --group-steps "$width" --steps 35
       --sync 8 --batch 17 --hidden 31 --repeat 3 --jax-unroll 1)
  "${run[@]}" --warmup 56 --sample-clocks --output "$out/trace$width" > "$out/trace$width.json"
  "${run[@]}" --warmup 4 --compilations --output "$out/log$width" > "$out/log$width.json"
done
```

The pilot used executable `5b474c57fc3e`, JAX worker `9efc293b54f9`, and workload `019d55db2fd0` (SHA-256 prefixes). To rebuild `profiles.csv` and `pairs.csv` from the original reports, set `profiles` and `timings` to the report directories and run the exporters in Bash.

```bash
python3 crates/bench/compare/training/control_gaps.py --gemm-symbol 'volta_sgemm_,gemmSN_' \
  "$profiles"/prof-{gr7,gr35,gj7,gj35,cj7,cj35}.json > profiles.csv
python3 crates/bench/compare/cubecl/conditions.py \
  "$timings"/c15-{7,35}-{isolated,shared}.json > pairs.csv
```
