# Where the Time Goes in a Burn Fit

In the [original HW5 runs](#why-the-original-run-was-so-slow), eager Burn took about **125 times as long as JAX** for a warm 35-step Double DQN fit. This compares median elapsed times measured by the workers. It excludes setup and the first call. Each GPU worker had **one logical CPU**, so the CubeCL device service shared a CPU with its producer. Later experiments point to contention during submission as a major source of delay. Dispatching many small kernels and running matrix products also cost time.

On an NVIDIA A16, [changing only how the device queue waits](burn/profiling/a16-wait/README.md) cut the one-CPU eager median from 104.04 to 14.44 ms. The two-CPU medians stayed near 13.73 ms. [Whole-fit CUDA Graphs](burn/profiling/a16-static/README.md) then took 21--28% less time than static JAX on three replays, with higher sampled GPU memory. The [residual network comparison](burn/updates/continuous/residual/a16/README.md) covers four other records and investigates a growing weight difference.

In [240 additional pairs on the A16](burn/profiling/a16-workspace/README.md), using `cuBLASLt` without scratch saved 6 MiB against the original Rust build. At an irregular width, two of three tasks took about 4% longer to train. The default path remains unchanged. The [shape comparisons](burn/profiling/a16-workspace/portability.md) include batch one, rolling fits and static JAX.

[Changing how CubeCL grows the buffer pool](burn/profiling/a16-pool/README.md) saved 12 MiB in each of 90 paired GPU trials. The smaller pages can reject a valid guarded allocation on CPU, so the [timing comparison](burn/profiling/a16-pool/timing.md) applies to the experiment only.

[Grouping live Adam updates](burn/profiling/a16-live-adam/README.md) reduced optimizer launches from 420 to 105 across three fits. Only Inventory showed a clear reduction in both median and P95 fit time. The other two tasks still spent much of their time between device operations. The [module loader checks](burn/profiling/a16-loader/README.md) separate a driver rejecting PTX from two precision assumptions in the tests. These failures occurred outside the timing of warm fits. [Capturing the root estimate with the gradient](burn/profiling/a16-gradient-roots/README.md) cut median training time by about 23% across three Double DQN tasks at a cost of 14 MiB of GPU memory.

The [data](../../crates/bench/measurements/samples.md) (`burn/ab.csv`) cover the three original tasks, runs with different CPU allowances, and controlled changes to the same learner. Each fit starts from identical weights with a fresh optimizer. [Matching the compiled update group](burn/profiling/a16-gradient-roots/jax/README.md) changes which worker finishes first on the same device. [Resuming a trained learner](burn/profiling/a16-live-groups/README.md) exposes a remaining speed gap on Lake and a single ReLU derivative that amplified rounding errors in one reproduced Cliff trajectory. Both studies use fixed replay. On the A16, the [published Burn optimizer](burn/profiling/a16-live-groups/published/README.md) preserved both Rust trajectories. JAX had 7.5% lower paired median group latency on Lake and failed the numerical check in nine of 12 Cliff processes. The [separate GPU memory samples](burn/profiling/a16-live-groups/published/README.md#whole-device-memory-in-separate-runs) cover the full worker lifetime. These continuing CUDA Graph runs cannot establish the current eager Burn gap on [HW5](../../crates/bench/measurements/hardware.md).

See the [controlled changes to the same Burn graph](burn/dispatch.md) for the activation, mean, and gradient checks. The [first public CUDA service tests](#what-remains-after-using-the-public-cuda-service) found two regressions in 35-step training alongside much faster short predictions. A [transfer comparison](burn/profiling/a16-prediction-prefix/README.md) separates short uploads from reads with a Burn transaction. For independent rows, private graphs now [transfer the live rows](burn/profiling/a16-prediction-prefix/window/) of a short final block. The [CPU crossover](#how-many-fits-amortize-the-first-compilation) depends on how many times a process reuses a compiled fit.

[Grouping the optimizer updates](burn/updates/adam.md) removes three launches per training step in the recorded two-layer example. [Tracing the gradients and the JAX scan](burn/updates/adjoints.md) helps explain why fewer launches can still cost more device time. [Sharing the online projection](burn/updates/joint.md) closed the measured wide training gap on HW5. Its [action probe](burn/updates/ties.md) exposes a limit near ties. [Adam checks](burn/updates/safety.md) prevent a finite loss from hiding an overflowing update.

The [recorded update group](burn/updates/continuous/rolling.md) keeps the optimizer and target on the device between groups of different batches. On HW5, three fits of 35 updates each needed 12 host launches including input refreshes, down from 2,394 for eager execution of the same build. For labelled updates, [one loss read per window](../../crates/bench/compare/cubecl/optimizer-state/published/labelled/timing/window/profile/README.md) reduced event waits from five to two on A16. [Longer runs](../../crates/bench/compare/cubecl/optimizer-state/published/labelled/timing/jax/README.md) report continuing Adam state, tail latency, and where the models diverged.

On [one Arm CPU and one x86 CPU](burn/cpu/boundary.md) JAX won all three full fits against ordinary Burn. Returning a loss after each update reversed the result. The fixed Rust plan also beat the compiled JAX scan on these inputs. On T4 the [64-step fixed replay](../../crates/bench/compare/training/turing/README.md) ran faster with `cube-lt` than with the stock Rust graph or the tuned JAX scan. Check the loaded libraries and batch shape. The [precision study](../../crates/bench/compare/training/turing/study/accuracy_results.md) compares `adam-bias-f64` with double precision on HW4.

A [fixed target prototype](../../crates/bench/compare/training/targets/README.md) saved 13% to 14% of warm Double DQN fit time across two sizes on T4. Setup took longer. On HW4 one confirmation missed its speed threshold. See the [projection controls](../../crates/bench/compare/training/targets/rounding.md) for the effect of exact matrix dimensions. Two [changes to graph storage](burn/cpu/autodiff.md) test the cost of host allocations. A [six-case reproducer](burn/aliases.md) isolates a failure in how Burn tracks leaves after merging graphs. The benchmark and library use the published dependency.

## Reproduce the Fit

Run in the repository root. The example accepts a JSON specification, generates the data, performs the fit, and evaluates the policy in Rust. The comparison tools are optional.

```sh
manifest=crates/burn/Cargo.toml
cargo run --locked --release --manifest-path "$manifest" --features cpu-fast \
    --example q_control -- '{"steps":12,"batch":17,"hidden":31}'
```

The comparison needs NumPy and a matching JAX installation in the invoking Python environment. JAX timing, profiling, and drift checks require JIT compilation. Leave `JAX_DISABLE_JIT` unset or set it to `0`. To compare two Rust builds, pass the second executable with `--reference`. This mode needs no JAX. The example below assumes Cargo's default target directory for the standalone Burn package.

```sh
bench=crates/bench/compare/training
bin=crates/burn/target/release/examples/q_control
cargo build --release --locked --manifest-path "$manifest" --example q_control \
    --no-default-features --features profile-graph,resident,cube-adam,cube-root,cube-loss
python3 "$bench/control.py" "$bin" --cuda --workers 2 --task lake \
    --steps 12 --check-trace --diagnostics --json /tmp/eager.json
python3 "$bench/control.py" "$bin" --cuda --workers 2 --task lake \
    --engine graph --inference graph --steps 12 --check-trace --json /tmp/graph.json
```

The examples above use shorter fits than the original comparison. Use `--workers 1` to restrict both workers to one CPU. CPU runs default to one CPU. GPU runs inherit the available affinity mask. Record the actual mask, thread settings, device, release flags, binary identifiers, setup cost, and first call alongside the warm measurements. CUDA workers and profiles use a CubeCL environment named with the binary digest. Set a fresh `CUBECL_ENVIRONMENT` prefix to start with empty CubeCL caches. The driver can still reuse cached code. The selected path must run on the requested device. A failed graph capture fails the experiment.

### Compare the Same Observable Work

* The [Rust generator](../../crates/burn/bench/q_control/problem.rs) supplies the same legal moves in the same order, batches, rewards, discounts, initial parameters, target refresh interval, and learning rate. The [JAX worker](../../crates/bench/compare/training/control_jax.py) implements the math separately in float32. Both workers use the same Adam equations, epsilon, and unit Huber threshold. The [rounding experiment](#which-differences-affect-the-policy) measures sensitivity to how they evaluate powers.
* `--boundary fit` keeps the prepared examples on the device. A fit starts with a fresh optimizer, takes one update per batch, and returns every loss to host memory. Scoring and weight export are outside the timer. Eager Burn issues the operations individually. `--engine graph` captures the Burn operations for the entire fit. JAX normally runs `jit(scan)` over that fit. Compare graph replay with the compiled JAX fit to study a fixed workload. `--jax-unroll 3` and `--jax-unroll 0` test partial and full expansion.
* `--boundary step` uses incremental Burn and a compiled JAX step. Both must return one host loss after each step. The `--sync` option controls when to refresh the delayed target. Step mode packs live successors on both sides by default. Use `--no-jax-compact` to measure a dense JAX step. For a scan, the default is dense. `--jax-compact` keeps the largest live batch as the fixed scan shape. Neither option changes rewards or the order of updates.
* `--jax-static` builds a single explicit JIT for the ordered tuple of batches. Like a graph, it specializes on the live count at each step and on which updates refresh the target. Tensors remain dynamic JIT inputs. Compare its first fit as well as warm latency. `--no-jax-compact` disables packing for this mode too. `--jax-unroll 0` fully expands a scan but retains its fixed batch shape.
* `--inference resident` and `graph` use device inputs. The `upload`, `reuse`, and `graph-upload` modes upload a complete input matrix every call. Both workers materialize the **whole dense output** on the host. Legal action selection happens after the timer. In Burn, `try_into_data` can return a [lazy read](https://docs.rs/crate/burn-cubecl/0.22.1/source/src/ops/base.rs). The old timer stopped before the first access to that data. A trace had **zero** device-to-host bytes. We exclude those earlier GPU inference times. The `host_head` field and the trace payload check guard against a repeat.
* `--features mlp-plan` with `cpu-fast` or `cuda-fast` enables a separate [fixed network experiment](../../crates/burn/bench/q_control/plan/mod.rs). `--engine schedule` is a specialized reference for studying overhead. On CUDA it uploads the initial flattened model and downloads both final models plus losses. Its JAX peer uses the same packed format. A direct comparison of this mode with a device-resident fit would change the transfer contract.
* `--first-operation train` runs the fit before any inference requests. The default order is inference first. For each worker, `ready_ns` adds setup and the first timed call of the chosen operation, including capture or compilation in either phase. The runner then takes the median across processes. Setup prepares **both** workloads. Process launch, module imports, problem generation, and scoring are outside this measurement. A fresh process can still reuse driver and disk caches.

Keep the first operation fixed within a comparison. The example below changes how Burn computes gradients at the step boundary while keeping the binary and replay fixed. The gradient experiment needs eager CUDA and `profile-graph,cube-loss,cube-adam`.

```sh
for engine in burn gradient
do
    python3 "$bench/control.py" "$bin" --cuda --workers 2 --task lake cliff inventory \
        --first-operation train --boundary step --engine "$engine" --inference graph \
        --gate --diagnostics --blocks 10 --repeat 41 --infer-repeat 512 \
        --json "/tmp/step-$engine.json"
done
```

### Inspect the Calls

Use [Nsight Systems](https://docs.nvidia.com/nsight-systems/UserGuide/) with CUDA profiling enabled. Each capture needs a fresh output prefix. Profiling changes execution. Measure latency with the ordinary runner.

```sh
out=$(mktemp -d)
profile() {
    name=$1
    shift
    python3 "$bench/control_profile.py" --program "$bin" --output "$out/$name" \
        --workers 2 --steps 12 --warmup 3 --repeat 2 "$@" > "$out/$name.json"
}
profile fit
profile shared --workers 1
profile peer --jax
profile replay --engine graph
profile envelopes --engine graph --whole-graph
profile predict --operation infer --inference graph-upload --repeat 13
profile first --cold
profile process --startup
profile compile --compilations
profile pool --memory --repeat 6
profile stacks --cpu-samples --repeat 100
profile allocations --heap --repeat 5
profile clocks --sample-clocks --repeat 25
```

By default, Nsight records individual kernels. Warm Burn captures check expected dispatch counts for the selected fast paths. For a graph, `--whole-graph` requests one interval per replay and checks the count and payload. This needs a driver and profiler that expose CUDA graph activity. It cannot measure the device busy fraction or verify which kernels ran.

In a [measurement of the profiler](../../crates/bench/measurements/samples.md) (`burn/profiling/instrumentation.csv`), each mode ran the same 35-step graph on 24 measured fits. With 700 warmup fits the median host time per fit was 4.895 ms without capture, 5.422 ms with individual nodes, and 4.895 ms for whole graphs. P95 was 4.907, 5.831, and 6.850 ms respectively. Both traced runs observed 1,590 MHz. The worker without capture did not sample clocks. Two warmup fits gave trace clocks as low as 585 MHz and a different ordering. These single runs illustrate possible perturbation. Use neither trace mode to rank P95.

The `--cold` trace covers the first call after setup, including lazy compilation. The `--startup` trace covers the worker process through reporting and exit. Both request a single call. The `--cpu-samples` and `--heap` modes use [`gperftools` CPU sampling](https://gperftools.github.io/gperftools/cpuprofile.html) and [heap profiling](https://gperftools.github.io/gperftools/heapprofile.html) in separate runs. Profiling can change allocation and scheduling. Use `--cpu` for a CPU executable and `--sqlite` to read a saved isolated Nsight export.

## Why the Original Run Was So Slow

The three `original,initial` training rows in [the timing archive](../../crates/bench/measurements/samples.md) (`burn/ab.csv`) give warm medians in milliseconds (Burn vs JAX) of 629.59 vs 4.77 on lake, 610.99 vs 4.98 on cliff, and 599.96 vs 4.82 on inventory. Each task used batch size 17, hidden width 31, and seed 41 with the same replay on both sides. Each median pools five blocks of seven fits in one worker. Dividing the pooled medians gives 132.0, 122.7, and 124.3 respectively. The blocks share processes, so these ratios describe those runs.

The following lake experiments report pooled times in milliseconds per fit. Each worker ran eight blocks of seven fits except in the 35-step run on two CPUs, which used ten blocks of 13. Each row comes from a separate experiment. Avoid multiplying factors across runs.

| Lake Experiment | Burn Median / P95 | JAX Median / P95 |
| --- | ---: | ---: |
| 35 steps on one CPU, after simplifying Huber | 559.88 / 585.56 | 4.96 / 5.54 |
| Same 35 steps on two CPUs | 74.07 / 403.03 | 4.89 / 5.50 |
| Original 12 steps on one CPU | 207.5 / 223 | 2.14 / 2.77 |
| Same 12 steps on two CPUs | 26.72 / 157 | 2.14 / 2.63 |
| Submit on the service thread, one CPU | 35.1 / 41.2 | 2.11 / 2.66 |
| Submit on the service thread, two CPUs | 48.5 / 54.7 | 2.19 / 2.82 |

In the 35-step, two-CPU run the fastest block of 13 fits took 932 ms. Threads spent a combined 18 ms runnable but waiting for a CPU. In the slowest block 4,052 ms elapsed and runnable wait reached 3,596 ms. The correlation across blocks was 0.999. Thread counters cover the worker request, including serialization. Summed thread times can overlap and cannot partition elapsed time.

In a separate profile, 2,492 of 2,779 host CPU samples on one CPU were in `submit_inner`. On two CPUs the share fell to 123 of 3,006 samples. In another two-CPU run it rose to 37%. These fractions describe sampled CPU activity. The [queue reproducer](../../crates/bench/compare/cubecl/README.md) shows a similar stall without a GPU or a network. Its bounded-wait patch helps under contention but has mixed effects on two CPUs. The default dependency remains unchanged.

### A Queue Boundary Reproduces the Delay without a Model

On a separate AArch64 host, [CubeCL 0.12.0-pre.4](../../crates/bench/compare/cubecl/README.md#isolate-both-spin-waits-on-cubecl-0120-pre4) showed similar sensitivity even with the upstream change to tentative reservations. One client submits counted jobs. A final blocking read queues one more job. The producer can wait for space or the server can wait for a full buffer. A thread spinning on the only available CPU delays its peer. The table gives medians across process medians in microseconds, with no added work.

| Jobs on One CPU | Stock | Skip Producer Spin | Skip Server Spin | Skip Both |
| --- | ---: | ---: | ---: | ---: |
| 31 | 4.68 | 4.82 | 4.58 | 4.76 |
| 32 | 2,994.33 | 126.66 | 2,996.56 | 6.32 |
| 64 | 5,997.33 | 250.74 | 5,996.39 | 9.80 |
| 1,024 | 95,916.24 | 3,988.80 | 95,916.40 | 114.46 |

The [process medians](../../crates/bench/measurements/samples.md) (`burn/profiling/queue.csv`) jump at the first full buffer with about 3 ms of additional delay per full buffer in the original build. On two CPUs the stock medians for 31 and 32 jobs were 9.66 and 9.76 µs. The candidate keeps the existing spin budgets there. For 1,024 jobs the two-CPU median went from 128.52 to 124.26 µs without added work and from 341.10 to 354.08 µs with work. This patch is an upstream experiment. A [separate training experiment](burn/dispatch.md#when-a-shorter-spin-helps) tests the change with and without graph replay.

A [separate queue experiment](burn/profiling/queue-client.md) measured whether cloning a logger reference caused the pause. Removing the clone changed submission costs by nanoseconds and left the full-buffer delay in place.

### Kernel Submission, Synchronization, Copies, and Compilation

The [trace table](../../crates/bench/measurements/samples.md) (`burn/traces.csv`) gives **totals over two warm 12-step lake fits** per row, with times in milliseconds. The kernel sum adds individual durations. The GPU span runs from the first device activity to the last, including gaps. Busy time takes the union of device intervals. The last column sums gaps over 500 µs between recorded CUDA API calls across host threads. These gaps can overlap GPU work and cannot measure submission wait alone. One graph launch can issue many kernels.

| Execution | Kernels | Kernel Sum | GPU Span | Host Launch Calls | Long API Gaps |
| --- | ---: | ---: | ---: | ---: | ---: |
| Plain, one CPU | 3,376 | 15.05 | 441.74 | 3,376 | 397.09 |
| Plain, two CPUs | 3,376 | 15.04 | 58.72 | 3,376 | 1.28 |
| Exclusive, one CPU | 3,376 | 15.05 | 79.99 | 3,376 | 0 |
| Graph, one CPU | 3,376 | 15.97 | 18.63 | 2 | 0 |
| Fusion, two CPUs | 1,350 | 9.25 | 429.12 | 1,350 | 399.97 |
| JAX scan, two CPUs | 586 | 2.95 | 5.57 | 34 | 2.45 |

Each plain trace transferred exactly 96 bytes of losses in 24 reads, with no host uploads. The five explicit synchronization calls in each trace took between 0.03 and 0.04 ms in total. Blocking reads and stream dependencies can also wait. A count of driver calls cannot establish how many times the application waited. JAX returned those 96 bytes in two reads. The original Burn graph still performed the 24 scalar reads.

The plain warm traces had no device allocation API calls or module loads. A separate first fit after setup loaded 66 modules. Its GPU span of 2.26 s includes gaps between device activities. Separate compiler log counts for setup, first inference, first fit, and two warm ranges were `2/6/60/0/0` for eager Burn, `2/4/41/0/0` for Fusion, and `1/1/1/0/0` for JAX. The systems log different units of compilation. A warm Fusion trace still loaded one module and uploaded 48 bytes late. Check stabilization again after changing shapes or features.

## Which Changes Helped

### Build and Execution Choices

Each cell compares a changed Burn build with the original release build in the same execution mode. Both ran a complete 12-step Double DQN fit on lake with two logical CPUs. The table gives the median of the warm block ratios (changed divided by original). A ratio below one favors the change. With nine calls per block, the nearest-rank P95 was the slowest call.

The [raw summary](../../crates/bench/measurements/samples.md) (`burn/ab.csv`) separates pooled times, throughput, process memory, setup, and first calls. Burn warms and records the graph during setup. Eager execution can still compile on the first call. Each comparison reused its worker pair. Use fresh pairs before making a release decision.

| Change | Eager Median | Eager P95 | Graph Median | Graph P95 |
| --- | ---: | ---: | ---: | ---: |
| Package optimization level 1 | 0.994 | 1.327 | 0.992 | 0.946 |
| One code generation unit | 0.992 | 0.840 | 1.000 | 0.898 |
| `fusion` | 2.565 | 3.330 | 0.777 | 0.809 |
| `autotune` | 1.026 | 1.060 | 1.015 | 0.982 |
| `fusion` and `autotune` | 2.442 | 2.782 | 0.848 | 0.762 |
| `cube-adam,cube-root` | 0.621 | 0.578 | 0.661 | 0.671 |

The first two changes used a Cargo release package override for `mcts-burn` alone. Their median ratios stayed close to one. Fusion reduced kernel counts, but the eager worker still prepared and scheduled the operations on each call. The graph reused the recorded work. The two explicit CubeCL operations require eager storage. They fall back to Burn operations for a Fusion handle, including when another dependency enables Fusion.

The [Huber objective](../../crates/burn/src/_loss.rs) uses the clipped residual once as a detached slope. This preserves the first derivative, including at ±1. [Adam](../../crates/burn/src/_adam/fused.rs) leaves automatic differentiation, groups, placement, optimizer state, and serialization to Burn. Its optional kernel updates one parameter tensor and its moments. [Root selection](../../crates/burn/src/_cube/root.rs) chooses the first legal maximum in the recorded order. DQN can select and evaluate with one vector. Double DQN can supply a separate score vector.

### Checking Gradients Without Another Barrier

A finite Huber loss can produce a gradient whose square overflows Adam's second moment. For example, a unit slope on an input of `1e20` gives a finite `f32` gradient of the same magnitude. With replicas, check again after combining gradients. Both GPU learners signal failure through the existing loss read. Reading a separate flag per parameter would add synchronization. The CPU checks locally. Burn's `fit_prepared` commits weights, moments, the target, and the step count only on success. With one call per step, each successful step commits separately.

The portable check uses Burn tensor operations for each parameter. On one graph workload (`check-graph`), enabling it increased the paired median fit time by 19.3%. The [CubeCL check](../../crates/burn/src/_adam/check/cuda.rs) groups up to eight parameter views. Each thread checks a logical element in each applicable view. On failure it writes a quiet NaN to private loss storage. It neither packs nor copies gradients. The same `f32` bound applies to both signs. Magnitudes at or above `2^64`, infinities, and NaNs fail. Unsupported tensors use the portable check.

Each row covers two warm 12-step fits. The counts include all kernels in the range. The time column sums all kernels in the grouped version. Loss reads count transfers, so the same count can occur with different completion boundaries.

| Execution | Kernels with Parameter Checks | Kernels with Grouped Checks | Grouped Run Kernel Sum | Loss Reads |
| --- | ---: | ---: | ---: | ---: |
| Burn graph | 1,776 kernels | 1,368 | 9.31 ms | 2 |
| Eager Burn | 1,752 kernels | 1,344 | 8.89 ms | 24 |
| Burn with per-step completion | 1,752 kernels | 1,344 | 8.89 ms | 24 |

All [six traces](../../crates/bench/measurements/samples.md) (`burn/traces.csv`) returned 96 bytes without an upload, a module load, or a new driver allocation in the warm range. The [paired comparisons](../../crates/bench/measurements/samples.md) (`burn/ab.csv`) kept gradient validation on both sides. The grouped checks gave a median ratio of 0.843 across nine graph workloads. Individual median ratios ranged from 0.789 to 0.868 and P95 ratios from 0.793 to 0.891. The eager median ratios ranged from 0.773 to 0.848. Eager P95 ratios reached 1.216 on inventory with Double DQN. With per-step completion at batch 127 and width 95, the median ratios were 0.868 on inventory and 0.884 on lake. The reported Q values and exported weights agreed exactly. Blocks shared workers within each comparison.

### Allocations, Copies, and Reuse

| Path | Host Allocations per Fit | Cumulative Host Bytes per Fit | Device Pool After 27 Fits |
| --- | ---: | ---: | ---: |
| Burn | 75,484 | 10,035,930 | 8 MiB |
| Burn with both CubeCL operations | 40,224.5 | 5,801,092 | 8 MiB |
| Burn Fusion | 74,415.5 | 14,271,510 | 8 MiB |
| Burn graph | 95 | 50,464 | 16 MiB |
| JAX | 931.5 | 115,762 | 258 MiB |

[Host counts](../../crates/bench/measurements/samples.md) (`burn/host.csv`) divide the increase in cumulative allocations by two fits under the same instrumented allocator. They exclude allocations invisible to that allocator. [Device pool counters](../../crates/bench/measurements/index.md#burn-profiling) depend on the allocator. Reservations stayed flat from 2 through 27 fits on each path. At the last sample, live bytes totaled 97,024 on the graph and 36,864 on JAX.

Separate process-wide driver traces recorded device peaks of 8 MiB for eager Burn, 16 MiB for the graph, about 8.05 MiB for the explicit schedule, and 266.13 MiB for JAX. Pinned memory peaked at 8 MiB for the Rust runs and about 2 MiB for JAX. The pool, driver events, process GPU residency, and host peak RSS cover overlapping resources. Do not add them.

* Reusing the upload buffer in eager mode gave a paired median ratio of 0.998 against a fresh upload. A graph with a fresh upload gave 0.265 against the eager baseline. Resident inputs remove the upload and change the workload.
* A synchronous host read on the same stream already waits for the graph. Removing an earlier redundant wait reduced the pooled median for resident prediction from 103 to 80 µs and for uploaded prediction from 125 to 97 µs. Both still read the full head. The [capture guard](../../crates/burn/src/_capture.rs) retains a synchronization on the error path.
* Recording one loss vector per fit reduced 24 reads to two for two 12-step fits. The 96 bytes stayed constant. Assembling the vectors added 24 kernels. Across 1, 12, 35, and 128 steps, the paired median ratios ranged from 0.996 to 1.005. Fewer driver calls had little effect here.
* The optional `schedule` uploads initial weights and downloads trained online and target weights. The matching JAX path packs its parameters too. Each transferred 5,240 bytes in two uploads and 10,576 in six downloads for two fits. Comparing either with a resident graph would change transfer, representation, and execution together.

### Clocks and Independent Trials

A P-state alone cannot establish equal conditions. Two runs paired JAX with eager Burn and two paired it with a Burn graph. Each run reused its workers. The [20 ms samples](../../crates/bench/measurements/index.md#burn-profiling) show mean SM clocks of 585 to 825 MHz in JAX blocks with eager Burn and 1,590 MHz in many blocks with graph replay. All runs reported P0 and a 5,000 MHz memory clock.

Use `--gate` for fresh process pairs. On CUDA each worker exits before its peer starts by default. The order alternates unless `--order-seed` sets a balanced order. Each worker records the first call of each operation as part of its initial warmup. The first operation can warm code used by the second. For startup, compare setup plus the first call of the same operation across builds. Keep warm blocks separate. Before each measured block, the default extra warmup on CUDA is at least 1,000 ms for timing gates and 250 ms for other fresh pairs.

`--gate` enables `--check-trace`. Both check all losses and final legal Q values from the last fit in each measured block. A separate verification fit supplies the online and target weights. The Rust evaluator scores both policies outside the timers. Repeat checks also cover the last result of each warmup and preconditioning request. Workers time every call but return only the last result per request, so transient errors can escape those checks. Without either option, the runner still validates the data, compares inference and the first two available losses, and records later differences.

For fresh CUDA pairs and GPU runs with `--diagnostics`, the runner attempts [NVML](https://docs.nvidia.com/deploy/nvml-api/latest/api/group__nvmlDeviceQueries.html) reads before and after each measured worker request. It leaves clock settings unchanged.

The default clock summary counts pairs with equal SM readings at all four endpoints. The ratios for matching pairs describe sensitivity. The timing test uses every pair. To require complete readings within 5% of the highest reading in each pair, use `--max-clock-spread 0.05`. A missing reading or excess spread gives status 2. The JSON retains all blocks.

Endpoints can miss changes inside a block. Even with isolated workers, `hot-alt` gave a training ratio of 0.73 with **zero** pairs at equal endpoint clocks. The original `strict-t4-pair` report recorded equal endpoints for all ten training pairs and none of the prediction pairs. The summary CSV omits those clock readings. The runs used different builds and workloads.

On Linux, `--diagnostics` reports CPU contention. For each measured request, `--max-runnable-share` limits queued time divided by the sum of CPU and queued time across worker threads visible at both endpoints. Missing samples or a violation in either worker invalidate the comparison with status 2. Every block stays in the JSON. This interval includes communication and predictions after the last timed fit. Earlier Rust workers also scored each request inside it. Use the share to check conditions. Leave the measured times unchanged.

Use `--infer-repeat` to lengthen both inference blocks without changing training. For example, [`sched-31` and `sched-4096`](../../crates/bench/measurements/index.md#burn-control) compared the same Arm binaries on three tasks with 31 fits per block and twelve pairs per task. The largest queued share fell from 86.3% at 31 inference calls per block to 5.1% at 4,096 calls. A 15% limit rejected the former and accepted the latter. A longer block reduces the influence of scheduling around a short request. Choose the window and limit before comparing builds.

For a fresh Nsight capture, `--sample-clocks` in the profile or product runner samples from the parent process. The reader uses the session's UTC start in the SQLite export and retains only NVML reads entirely inside the first-to-last kernel interval, or the graph interval for whole graphs. An empty list means no read fell entirely inside the interval. A null value means sampling or clock alignment was unavailable. Use `--warmup-ms 0` and `--no-isolate-workers` to investigate sensitivity to warmup and isolation. See the [paired runs](../../crates/bench/measurements/samples.md) (`burn/sensitivity.csv`) for the effects of isolation and packing live successors in JAX.

```sh
python3 "$bench/control.py" "$bin" --cuda --workers 2 --task lake \
    --engine graph --inference graph-upload --steps 12 --diagnostics \
    --repeat 31 --blocks 12 --gate --json /tmp/gate.json
```

Each process pair supplies a ratio of block medians and a ratio of nearest-rank block P95 values for each operation. The report takes the median of each series of ratios. One slow process can dominate the separate pooled P95. More calls per block can refine a process estimate. The timing test counts fresh pairs.

The gate applies Holm correction to one-sided sign tests for regressions across the requested comparisons. The two-sided sign intervals describe the median ratio. For `family_interval`, the runner splits the 5% error budget equally across comparisons and both tails. Too few pairs can leave no finite interval. Failure to detect a regression does not establish equivalence. Use independent seeds to assess policy returns. Repeating a fixed replay tests numerical stability.

### Replaying a Fixed 35-Step Fit

The [independent measurements](../../crates/bench/measurements/samples.md) (`burn/control.csv`) in `strict-t4-pair` timed a complete Double DQN fit on lake. Each call started from the same weights and ran all 35 updates before returning the loss vector to the host. Both learners checked gradients. The Burn graph used `cube-adam,cube-root` and the portable loss. The JAX scan used full-width successor inputs. The comparison checked the reported loss vectors, final legal Q values, and exported weights.

The run used two logical CPUs, 17 samples per batch, and 31 hidden units. Each of ten fresh pairs warmed for at least 1,400 ms before 39 measured calls per operation. All four endpoint readings in each training pair were 1,590 MHz. The table pools warm calls. The memory columns show the highest reported host peak and GPU residency sample across workers on each side.

| Implementation | Median in Milliseconds | P95 in Milliseconds | Transitions per Second | Peak Host RSS (MiB) | Resident GPU Memory (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Burn graph | 5.421 | 5.447 | 109,751 | 215 | 140 |
| JAX scan | 2.583 | 3.255 | 230,379 | 787 | 376 |

The median paired ratio was 2.095 for Burn divided by JAX. In a separate [loop comparison](../../crates/bench/measurements/samples.md) (`burn/sensitivity.csv`), `loop35-t4-explicit` reused one worker pair. Its explicit JAX fit used each step's exact live successor count and fixed the target refresh schedule at compile time. Its first fit took 20.73 s including compilation. The pooled warm median was 2.573 ms. This run changed both the program and the input shapes. It cannot isolate the effect of loop expansion. On shorter fits, either a scan or an expanded program could win.

A separate [profile](../../crates/bench/measurements/samples.md) (`burn/traces.csv`) used 700 warmup fits and 12 measured fits. The recorded SM samples were 1,590 MHz. Counts and sums below are **per fit**. Each fit returned 140 bytes with no host upload. Recording individual graph nodes perturbs timing. Never subtract kernel sums from latency measured without the profiler.

| Trace | Kernels | Matrix Kernels | Matrix Sum in Milliseconds | All Kernels in Milliseconds |
| --- | ---: | ---: | ---: | ---: |
| `warm-final` | 1,996 | 315 | 2.856 | 5.391 |
| `warm-rows` | 1,610 | 315 | 2.858 | 4.807 |
| `edge-graph` | 1,436 | 315 | 2.854 | 4.572 |
| `bound-graph` | 1,436 | 315 | 1.052 | 2.776 |
| `vendor-graph` | 1,436 | 315 | 1.045 | 2.753 |
| `warm-jax2` | 880 | 245 | 0.916 | 1.862 |

For this shape, the optimized JAX scan contained products with output shapes `[17,62]` and `[34,4]`. Combining two pairs of products that share operands accounts for seven matrix kernels per step against nine in these Burn traces. Kernel counts alone cannot explain the matrix times. The Burn traces also show different matrix times at the same count. Test the provider independently before changing the network interface.

### Reusing Part of a Changing Step

With per-step completion, both workers read a loss and wait for the updated state after **every update**. Each timed call still covers the entire sequence from the initial model. The [incremental experiment](../../crates/burn/bench/q_control/gradient.rs) records only the supervised forward pass, automatic differentiation, and gradient validation. Burn refreshes observations, actions, labels, and four parameter tensors in private storage. Outside the recording, the learner computes new labels, runs Adam, and updates the delayed target. The recorded batch shape stays fixed while the live successor count can change at each step. JAX compiles the entire update.

Across three tasks and three target rules, the [first paired run](../../crates/bench/measurements/samples.md) (`burn/ab.csv`) of 12-step fits gave median ratios of 0.372 to 0.799 and P95 ratios of 0.334 to 0.667 for gradient replay divided by eager Burn. Reported Q values and losses agreed exactly. Against JAX with compact successor inputs, the [Double DQN comparison](../../crates/bench/measurements/samples.md) (`burn/control.csv`) gave median ratios of 1.053 to 1.214 and P95 ratios of 1.161 to 1.278. Each case reused a worker pair. With fewer than 20 calls per block, P95 was the slowest call.

On lake, gradient replay increased the [kernel count](../../crates/bench/measurements/samples.md) (`burn/traces.csv`) from 480 to 564 per fit. The extra 84 launches match seven device copies for each of 12 updates in that version. Both Burn implementations returned 48 bytes per fit with no host uploads. The traces recorded different SM clocks, which limits comparisons of kernel time.

A later [matched-step experiment](../../crates/bench/measurements/samples.md) (`burn/control.csv`) used ten fresh pairs per task and the public CUDA provider below. The workers shared a completion boundary, but JAX used fixed-size successor inputs (`--no-jax-compact`) while Burn packed live rows. Training median ratios ranged from 0.865 to 1.108 and P95 ratios from 0.811 to 1.298. Only two of 30 training pairs had equal endpoint clocks. The corresponding [within-Burn replay comparison](../../crates/bench/measurements/samples.md) (`burn/ab.csv`) had only one such pair. These runs test sensitivity to the execution conditions. Whole-fit timings cannot predict the cost of incremental updates.

[Irregular batches](burn/updates/irregular.md) compare 37 steps with 23 transitions and 53 hidden units. The tables separate per-step completion, a replay from fixed initial conditions, and static JAX compilation. [Grouped training traces](burn/updates/gaps.md) show how much device time and host waiting remain when a changing learner returns all its losses together.

## What Remains after Using the Public CUDA Service

[Build the four variants](../../crates/bench/compare/cubecl/README.md#use-the-public-cuda-service-with-unmodified-dependencies) with the same release profile and locked dependencies. Compare `stock` with `cube-linear` to isolate the fused bias and ReLU. Compare `cube-linear` with `cube-blas` to isolate the switch to cuBLAS for eligible matrix products. The Burn model, graph recording, validation, and optimizer stay the same. For `cube-lt`, see [when vendor epilogues help and how duplicate libraries affect RSS](burn/updates/epilogues.md).

The CUDA service thread owns the cuBLAS handle. It [sets the current stream](https://docs.nvidia.com/cuda/cublas/index.html#cublassetstream) on each call and uses the library's default workspace pool. During a failed HW5 recording, four `cuStreamGetId` calls each returned CUDA error 900. Later launches and the end of capture returned 901. Resolving the current stream directly without querying its ID fixed the failure. Tests cover replay, stream reuse, views, and capture errors. Source and destination storage remain registered for the lifetime of the recording.

The [control table](../../crates/bench/measurements/samples.md) (`burn/control.csv`) compares the public `cube-blas` build with JAX in `prime-fixed`. The command below repeats that protocol with the supplied executable. The original run used Rust binary `e531ce6c982d` and JAX worker `7cc2240a8688`. Each pair used fresh, isolated processes. The order alternated across pairs.

Each worker measured its first fit during warmup. The `--precondition-with-training` option ran additional checked fits before each timed block, including short predictions. These extra fits warmed the device outside both timers. Predictions used resident inputs, the original weights, and host-visible scores.

```sh
python3 crates/bench/compare/training/control.py "$target/cube-blas" \
    --cuda --workers 2 --task lake cliff inventory --method double \
    --engine graph --inference graph --steps 35 --first-operation train \
    --blocks 10 --repeat 45 --infer-repeat 51 --warmup 2 --warmup-ms 1100 \
    --precondition-with-training --gate --diagnostics --max-clock-spread 0.05 \
    --json "$target/prime.json"
```

All 30 training pairs and all 30 prediction pairs had equal SM clock endpoints. Each fit started from the same weights and completed 35 updates on batches of 17 with hidden width 31. The table pools fit times per task. Throughput uses the pooled median and counts transitions per second. The final columns give medians of Burn time divided by JAX time within each pair. These can differ from ratios of the pooled times.

| Task | Burn Median / P95 (Milliseconds) | JAX Median / P95 (Milliseconds) | Burn / JAX Throughput | Median Ratio | P95 Ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| Lake | 2.542 / 2.572 | 2.542 / 2.643 | 234,107 / 234,092 | 1.001 | 0.979 |
| Cliff | 2.846 / 3.004 | 2.625 / 2.724 | 209,091 / 226,678 | 1.085 | 1.059 |
| Inventory | 2.777 / 3.035 | 2.646 / 2.815 | 214,274 / 224,901 | 1.058 | 1.027 |

The gate found slower training on cliff for both statistics and on inventory for the median (Holm-adjusted `p = 0.01172` each). The largest absolute differences were 6.20e-6 for legal Q values, 1.91e-6 for losses, and 5.96e-7 for model weights. The greedy policies and their evaluated returns agreed exactly. These short fits used one replay seed. They cannot establish stability on a new training distribution.

Peak host RSS was within 352--354 MiB for Burn and 776--781 MiB for JAX. Resident GPU memory after measurement was 148 MiB and 376 MiB respectively. These snapshots can miss temporary allocations.

In separate lake runs, the [allocation samples](../../crates/bench/measurements/index.md#burn-profiling) from the fifth through the fiftieth fit showed stable pool sizes and live byte counts for both workers. CubeCL reported 276 live allocations and a 16 MiB reservation (`pool-fixed`). JAX reported a cumulative allocation count that rose from 634 to 1,544 and a 258 MiB pool (`pool-xla`). A cumulative count can grow even if live storage stays constant.

The [compilation logs](../../crates/bench/measurements/samples.md) (`burn/profiling/compilation.csv`) show 18 compilation events on the first eager Burn fit (`launch-fixed`) and one on the first compiled JAX scan (`launch-xla`). The remaining warmup calls and repeated fits showed zero on either worker. These logs count events at different compiler layers. They do not measure graph replay latency.

For short predictions after training, paired median ratios were 0.084--0.090 and P95 ratios were 0.101--0.121. Both timers included the host call and the score transfer. Sustained inference gave a different clock profile. In `fixed-gate`, warming with prediction work for 1,500 ms gave **zero** prediction pairs with equal clock endpoints. Its 30 training pairs still had equal clocks and median ratios of 0.991--1.072. The short prediction ratios cannot establish a gain for sustained inference.

### Broadcasting a Reduction Gradient

The [isolated automatic differentiation experiment](../../crates/bench/compare/cubecl/autodiff/autodiff-reductions.patch) scales the smaller incoming gradient of a mean before broadcasting to the input shape. Broadcasting removes the full-size tensor of ones for both sums and means. The [derivative checks](../../crates/bench/compare/cubecl/reductions.rs) cover global and axis reductions, transposed inputs, and accumulation from two parents. All 199 enabled GPU library tests passed with the patch. The ordinary dependency remains unchanged. The [local implementation](burn/dispatch.md#reduce-the-number-of-operations) applies to objectives in this crate.

On HW5 the [35-step traces](../../crates/bench/measurements/samples.md) (`burn/traces.csv`) `fixed-graph` and `reduced-full` both used cuBLAS at 1,590 MHz. The reduction patch lowered the count from 1,225 to 1,155 kernels per fit and the kernel sum from 2.472 to 2.380 ms. Both returned 140 bytes with no upload.

The [paired check](../../crates/bench/measurements/samples.md) (`burn/ab.csv`) `reduced-graph` covered three tasks and three target rules. Each case reused a pair of workers for 15 alternating blocks of 49 calls per worker. All 135 training pairs matched clocks. Median ratios were 0.954--0.971 and P95 ratios were 0.952--0.970. The nine 12-step Arm cases gave about 0.966--0.999 and 0.967--1.006. Six more Arm cases with one row or irregular shapes had median ratios of 0.987--1.005. All reported losses, weights, and Q values agreed exactly with the unmodified builds. The Arm results give little reason to expect a general CPU speedup. Other backends need separate checks.

## Matrix Multiplication and Tuning

Check the training trace before attributing a timing to a provider. An early CUDA patch accepted only packed strides. In [product runs 11 and 14](../../crates/bench/measurements/index.md#burn-profiling), cuBLAS handled aligned shapes while ordinary CubeCL kernels handled many irregular products. The [`provider-blas-graph` trace](../../crates/bench/measurements/samples.md) (`burn/traces.csv`) recorded **zero** SGEMM launches and 315 CubeCL products per fit. This is a negative control. The build enabled the provider but the replay never used it.

The [current adapter](../../crates/burn/src/_cube/blas.rs) uses public CubeCL interfaces and needs no dependency patch. It passes the physical row stride to cuBLAS for all three operands and checks full storage spans. Use a matching `--gemm-symbol` in both the product probe and the training trace. Check the launch counts as well as the symbols.

The earlier patch for pitched rows used the same executable for `bound-graph` and `vendor-graph`. Each fit ran all 315 products through cuBLAS. The first trace used a dedicated workspace and the second used the library default. Both reached 1,590 MHz. Their kernel sums differed by less than 1%. Products accounted for about three fifths of kernel time in `edge-graph`. With cuBLAS most of the remaining time went to other kernels.

The `direct-plain` and `direct-linear` traces isolate the effect of `cube-linear` with CubeCL products on both sides. The kernel count fell from 1,436 to 1,225 per fit. One kernel replaced the add, compare, and fill operations in each of 105 hidden projections. The trace also had one fewer unary operation. The 315 matrix launches still took about 2.85 ms. All kernels together took 4.57 ms in `direct-plain` and 4.29 ms in `direct-linear` at 1,590 MHz. Both traces returned the loss vector with no uploads.

The [isolated paired run](../../crates/bench/measurements/samples.md) (`burn/ab.csv`) `bound-control` compared the patched cuBLAS provider with CubeCL on 12-step graphs. Both used the same root, loss, and optimizer kernels. This comparison predates the public `cube-blas` adapter. It covered three tasks and three target rules. Each case used ten independent process pairs, 1,100 ms of warmup per block, and 43 measured fits per worker.

All 90 training pairs had equal SM clocks at all four endpoints. Paired median ratios ranged from 0.577 to 0.687 and P95 ratios from 0.576 to 0.692. The largest observed changes were 1.79e-7 in legal Q values, 9.54e-7 in losses, and 5.96e-8 in weights. None of the greedy actions changed. Only 28 of 90 inference pairs matched clocks. Keep the inference times as sensitivity data.

In `bound-control`, peak host RSS rose from 189--190 MiB to 341--368 MiB. Resident GPU memory after measurement rose from 130 MiB to 146 MiB. Setup included recording the training and prediction graphs. Its median across cases fell from 2.28 s to 0.61 s on this host with warm disk caches. Both sides used Burn.

The [product probe](../../crates/bench/compare/cubecl/README.md#profile-the-matrix-products-alone) isolates forward and transposed products. It checks exact integer-valued float32 outputs and accounts for layout conversion kernels. The next comparison forces the existing CubeK `Naive` routine and measures it against the default routine. Both runs used 17 cycles in fixed order. The layout order changed between runs. The second run included all four combinations of normal and transposed storage. With 17 observations P95 is the maximum. See the [individual products](../../crates/bench/measurements/index.md#burn-profiling) for layout effects.

| Product `M × K × N` | Naive / Default, Run 1 | Run 2 |
| --- | ---: | ---: |
| 5 × 257 × 37 | 0.14 | 0.11 |
| 31 × 47 × 13 | 0.53 | 0.43 |
| 16 × 768 × 128 | 0.16 | 0.14 |
| 256 × 32 × 512 | 3.13 | 2.83 |
| 384 × 256 × 11 | 0.24 | 0.24 |
| 128 × 128 × 128 | 0.66 | 0.58 |
| 512 × 512 × 512 | 4.74 | 4.65 |

Each cell gives the median across layouts of the ratio of median kernel sums. A short inner dimension and a narrow output behave differently even at similar operation counts. Forcing `Naive` everywhere would slow down larger square layers.

At 17 rows and 31 hidden units, `Naive` reduced the time spent in the 216 matrix kernels of two graph fits from 5.22 to 1.29 ms (`current-graph` and `alt-graph`). Repacking increased total launches from 1,296 to 1,536. The sum of all kernel times fell from 9.05 to 5.89 ms. A separate comparison without profiling (`pair-routine`) covered three tasks and three target rules. Paired median training ratios were 0.628--0.735 against the unmodified backend.

The [tuner decisions](../../crates/bench/measurements/index.md#burn-profiling) cover 44 products and one Double DQN replay per configuration. The stock `balanced` run skipped `matmul_naive` on all 53 keys. At `full` it skipped the routine on all 66 keys even with short circuiting disabled. Full tuning used exact dimensions, so more of the compacted successor shapes received distinct keys. [Burn 0.22.1](https://github.com/tracel-ai/burn/blob/v0.22.1/crates/burn-cubecl/src/kernel/matmul/tune/base.rs) assigns the routine a lower priority than other members of the unit group for these products. In [CubeCL 0.11.4](https://github.com/tracel-ai/cubecl/blob/v0.11.4/crates/cubecl-runtime/src/tune/base.rs) a successful higher-priority round of a cutoff group leaves later rounds unmeasured. Disabling the time-based stopping rule does not change group membership.

The [ordered-group probe](../../crates/bench/compare/cubecl/matmul-candidates.patch) lets the tuner compare more of the existing unit kernels. It introduces no new matrix code. The published dependency and the lockfile are unchanged. [Burn 0.23.0-pre.4](https://github.com/tracel-ai/burn/blob/v0.23.0-pre.4/crates/burn-cubecl/src/kernel/matmul/tune/base.rs) already separates few-row and many-row candidate sets. Recheck the workload there before proposing changes upstream.

### Candidate Coverage versus Startup Cost

The second tuning run used 32 cycles and reversed the order on each cycle. The patch changed only the unit group from cutoff to ordered. The [decision log](../../crates/bench/measurements/index.md#burn-profiling) records the successful measurements and winners for both variants in this run. The product probe and learner have separate caches. The learner contributed 9 keys at `balanced` and 22 at `full`. Kernel sums cover two recorded fits. The final columns compare training times with the ordered group against the stock cutoff.

| Tuning | Naive Measured on 44 Products | Naive Wins, Products | Naive Wins, Learner | Graph Kernel Sum, Stock → Ordered | Median Ratio | P95 Ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Balanced | 42 | 8 | 2 / 9 | 9.41 → 7.25 ms | 0.635--0.817 | 0.637--0.827 |
| Full, short circuit off | 42 | 11 | 8 / 22 | 9.74 → 6.83 ms | 0.671--0.816 | 0.674--0.826 |

The tuner selected `matmul_double_unit_min_tile_size` on 21 of the 31 learner keys. The [timings](../../crates/bench/measurements/samples.md) (`burn/ab.csv`) measure the combined effect of admitting more candidates. They cannot isolate the contribution of `Naive`. The `swap-balanced` and `swap-full` runs covered lake and inventory. Both tasks ran Double DQN and return regression. Each case alternated two workers over ten blocks with 400 ms of extra warmup and 33 measured calls per block. The two builds agreed exactly on losses, Q values, and both models.

Setting up the inference and training graphs took **3.47--6.18 s longer** with the extra candidates across those eight cases. The pooled median fit saved 0.216--0.818 ms. Charging the entire setup difference to training and dividing by the saving in the same case gives roughly 4,200--27,200 replays to recover the cost. Estimate how many times each shape will run before enabling wider tuning. A cached decision, a different ordering, or a shape change can shift that threshold.

Fixed replay resets the model and optimizer. Replaying one fit thousands of times measures latency and provides no new training examples. These results support testing candidate selection upstream. The application remains independent of private tuner APIs.

## CPU Execution

When reusing a batch on the device, first check the type of the mask after selecting rows. The [Flex indexing tests](../../crates/bench/compare/burn-flex/README.md) reproduce a type change in both `select` and `gather`. The candidate fixes run on a separate copy of the dependency.

On Arm, JAX finished a complete training loop sooner once it had compiled the loop. Burn finished sooner when the caller needed a loss after every update. The distinction matters when choosing an optimization. Faster matrix products help large batches. Small batches spend much of their time building the gradient graph, managing tensors, and returning control to the caller.

The [Arm profiles](../../crates/bench/measurements/samples.md) (`burn/profiling/samples.csv`) used `gperftools` on Linux at 900 Hz on one logical CPU. Each fit ran 12 Double DQN updates on lake. The table shows selected symbol groups from the `stable` runs. Each sample counts the instruction at the leaf of the stack. We matched its address to the executable mapping and grouped symbols by the readable name prefix from `nm -nS --defined-only -C`. Inlined work counts toward the enclosing symbol. `outside` includes the allocator and shared libraries. `unknown` covers executable addresses without a matching symbol range.

| Batch × Hidden | Samples | GEMM | Hash Table | Burn Automatic Differentiation | Host Allocations per Fit |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 × 7 | 4,166 | 58 | 488 | 535 | 8,089 |
| 17 × 31 | 3,592 | 201 | 327 | 385 | 8,773 |
| 255 × 129 | 5,496 | 2,800 | 172 | 209 | 8,773 |

Matrix multiplication accounted for about half the CPU samples in the largest case and only 1.4% in the smallest. The [heap measurements](../../crates/bench/measurements/samples.md) (`burn/host.csv`) came from separate runs. At 17 × 31, stacks through Burn's automatic differentiation code accounted for about 5,110 allocations per fit. The optimizer path accounted for 1,062.

The [collection experiment](../../crates/bench/compare/cubecl/autodiff/autodiff-collections.patch) changed only the internal maps and sets in Burn's automatic differentiation code. Across three tasks, three rules, and three sizes on Arm, the median training ratios ranged from 0.903 to 0.973 relative to the original build. The framework supplied the keys in this test. The project keeps the dependency unchanged.

In [paired CPU tests](../../crates/bench/measurements/index.md#burn-control), reducing the legal root directly in Flex cut median training time by 8--18% on Arm and 14--35% on x86-64. Combining bias and activation after Burn's matrix product cut median prediction time by 6--24% on Arm and 10--28% on x86-64. That experiment changed only activations outside the gradient graph. Tracked projections still used Burn's linear layer. Training times moved in both directions, especially on x86-64.

In a separate Arm comparison, switching the same application to Burn 0.23.0-pre.4 reduced median training time by 2.8--8.8% across all 36 combinations of batch size, task, and target rule. Each case used 16 independent process pairs and 27 calls per block. The online and target weights and all reported predictions matched exactly across builds.

A separate comparison against JAX at 17 × 31 showed the limit of a library upgrade. The preview took 0.462--0.487 times the JAX median with synchronous steps and 2.26--2.70 times the JAX median for whole fits. JAX could still compile the full loop when the caller needed only the final response.

### Reducing the Graph for a Dense Layer

Burn already implements the backward pass for a linear layer. In 0.22.1 the dispatch backend breaks the forward call into smaller operations before the typed backend sees it. A [one-method experiment](../../crates/bench/compare/cubecl/linear-dispatch.patch) forwarded `linear` directly to the selected backend. This reduced Arm training medians by 1.5--12.1% in 24 tests of the portable configuration. The learner works without that dependency patch.

The [shared projection](../../crates/burn/src/_network/dense/project.rs) records one operation per dense layer, including an optional ReLU. On [Flex](../../crates/burn/src/_network/dense/flex.rs), Burn computes the matrix product, all three linear derivatives, and the activation derivative. The projection saves the input only when the weights need a gradient. It saves the weights only when the input needs a gradient. Any subset of inputs, weights, and biases can require gradients. Other layouts and backends can still use the ordinary layer. For scalar loss gradients, [scaling the slope directly](../../crates/bench/compare/training/supervised/flex/README.md) reduced median time in most CPU comparisons. The pooled P95 rose for grouped wide regression.

The [paired experiments](../../crates/bench/measurements/index.md#burn-control) used Arm, 12 updates per fit, 16 independent process pairs, and 47 calls per block. For each latency metric, we divided the first implementation's result by the second's within each process pair, then took the median ratio. The ranges span task, rule, and size combinations. A ratio below one favors the first implementation. The three allocation counts come from [separate measurements](../../crates/bench/measurements/samples.md) (`burn/host.csv`) of the entire 17 × 31 fit on lake.

| Tracked Implementation and Comparison | Cases | Median Ratio | P95 Ratio | Allocations per Fit |
| --- | ---: | ---: | ---: | ---: |
| Decomposed by dispatch | | | | 6,827 |
| Projection vs dispatch, same executable | 45 | 0.782--0.962 | 0.798--0.966 | 5,697 |
| Typed Burn linear and ReLU vs projection | 30 | 1.030--1.139 | 1.036--1.133 | 6,237 |
| Typed output layer alone vs projection | 30 | 1.004--1.073 | 1.004--1.091 | |

In the same executable, a switch selected the fallback only for calls that tracked gradients. The five sizes were 1 × 7, 17 × 31, 63 × 95, 255 × 129, and 16 × 768. The projection reduced allocation traffic from 1,093,836 to 973,384 bytes per fit at 17 × 31. Saving fewer inputs had a small, mixed effect on latency. A [512-step check](../../crates/bench/measurements/samples.md) (`burn/parity.csv`) compared the projection with the preceding implementation. The loss traces, final Q values, and both final weight sets matched exactly in all 90 cases.

The latent model uses the same operation for its encoder, dynamics, and prediction layers. In [16 paired runs](../../crates/bench/measurements/index.md#burn-control), the median ratio for the entire workload was 0.953 for 128 updates and 0.966 for 32 updates with reanalysis. Final reports agreed to the six printed decimals. In [six residual network cases](../../crates/bench/measurements/samples.md) (`burn/row_training.csv`), the training ratios were 0.985--1.001 with identical measured outputs. Most of the residual network's work lies outside the dense layer.

Sharing the tracked operation across backends left reported Q values and losses unchanged across 30 Arm cases. Relative to the Flex-only implementation, the paired median ratios were about 0.978--1.014 and the P95 ratios were 0.984--1.021. A separate build combined the [graph](../../crates/bench/compare/cubecl/autodiff/autodiff-graph.patch) and [collection](../../crates/bench/compare/cubecl/autodiff/autodiff-collections.patch) experiments. Training medians fell by 0.9--6.9% across 45 cases with identical results. These changes make individual operations cheaper. The eager learner still builds a new gradient graph at each step.

### Ownership and Copies in the Optimizer

The [shared optimizer](../../crates/burn/src/_adam/fused.rs) accepts Burn's parameter, gradient, and two moments. Flex can update a parameter or moment in place when it owns the only live handle. The optimizer borrows the originals for fallback until all conversions succeed. It then drops those aliases. Saved policies, delayed targets, and rollback copies still trigger copy-on-write. DQN and the joint policy and value learner move their staged model through the same [pending updates](../../crates/burn/src/_parallel.rs). If a loss check fails, the learner discards the complete transaction.

The [heap probe](../../crates/bench/measurements/samples.md) (`burn/host.csv`) measured 24 fits of 12 steps per configuration. It counted 386 fewer allocations per fit at each of five sizes. Reusing moments saved 264 allocations. Reserving space in the vector and moving the staged model saved two. Reusing weights saved 120. At 17 × 31, cumulative allocation requests fell from 1,386,220 to 1,289,964 bytes per fit. At 16 × 768 they fell from 9,688,284 to 7,611,100. These totals count bytes requested over time. The [latency table](../../crates/bench/measurements/index.md#burn-control) reports peak process memory separately.

We compared the combined change with an executable from before the ownership changes. The tests covered lake, cliff, and inventory with Double DQN and return regression. For whole fits, paired median training ratios ranged from 0.925 to 0.976 and P95 ratios from 0.921 to 0.980. Each case used 24 independent pairs. Blocks contained 67 calls at 1 × 7, 17 × 31, and 63 × 95, and 41 calls at 16 × 768. With a barrier after each step at the two middle sizes, median ratios ranged from 0.982 to 1.018. Both training modes preserved every reported loss, final Q value, and exported weight. Inference showed no repeatable benefit.

### Compiler and Loop Choices on Arm

Setting `CARGO_PROFILE_RELEASE_LTO=thin` for the full dependency graph reduced paired training medians by 1.9--6.9% in [30 comparisons](../../crates/bench/measurements/index.md#burn-control) against a normal release build from the same sources. Each case used 18 independent pairs of 37 calls. Inference ratios ranged from 0.926 to 1.005. This option affects build cost for every dependency. The regular manifest keeps Cargo's release defaults.

The main [Arm comparison](../../crates/bench/measurements/samples.md) (`burn/control.csv`) predates the tracked projection. Each pair ran two fresh processes in sequence on the same logical CPU. The starting order alternated. After at least three warmup fits and 32 ms of additional work, each process timed 41 fits. The 12 pairs per case used seed 41, 35 steps of Double DQN, and 17 × 31.

The table pools the warm calls for lake. Every fit started from the same weights and a fresh optimizer. Both workers returned every loss to the host. In fit mode they returned the losses together. In step mode they waited for each update and returned its loss before proceeding. Peak resident set size includes each language runtime and compilation. The reports keep that peak separate from allocator counters.

| Execution | Median in Microseconds | P95 in Microseconds | Transitions per Second | Peak RSS (MiB) |
| --- | ---: | ---: | ---: | ---: |
| Burn, fit | 3,172 | 3,375 | 187,568 | 8.4 |
| JAX, compiled scan | 799 | 857 | 744,491 | 275.3 |
| Burn, step barriers | 3,313 | 3,519 | 179,613 | 8.0 |
| JAX, compiled step with barriers | 6,773 | 7,576 | 87,855 | 286.0 |
| Fixed MLP schedule, fit | 266 | 290 | 2,240,877 | 7.3 |
| JAX scan paired with that schedule | 814 | 879 | 730,811 | 275.3 |

Across the three tasks, **Burn took 2.78--3.98 times as long as the compiled JAX scan**. The range uses ratios within process pairs, so dividing the pooled medians above can give a different answer. With one host completion per step, Burn took 0.484--0.512 times the JAX latency.

The fixed Rust schedule took 0.327--0.403 times its peer's fit latency. It commits to one network topology and optimizer and implements their training directly. This result shows what specialization can save for this MLP. It does not predict performance for an arbitrary model.

On 12-step workloads, [expanding the JAX loop](../../crates/bench/measurements/samples.md) (`burn/sensitivity.csv`) increased latency. Across three tasks and two target rules, median JAX fit times were 318--536 µs for a compact scan, 472--764 µs for a fully unrolled scan, and 507--861 µs with exact shapes at each step. The explicit program's first fit took 2.22--3.21 s compared with 0.84--1.01 s for the loop. These sensitivity runs reused one pair of workers. The compact scan provided the fastest comparison here.

A separate [policy check](../../crates/bench/measurements/index.md#burn-precision) used eight independent seeds per task and 128 updates. Greedy decisions agreed in all 24 Arm fits. The largest absolute differences were 3.96 × 10⁻⁵ in Q and 3.82 × 10⁻⁶ in loss. The check covers the fixed evaluation states. A [separate CPU study](burn/cpu/stability/README.md) measures how returns change as training continues. Generalization to new environments and stability during long online runs remain open.

### CPU Dispatch and Host Barriers

The [dispatch comparison](../../crates/bench/measurements/samples.md) (`burn/sensitivity.csv`) used a later Burn build. Both programs ran in fresh processes with the same CPU affinity. Each task used 35 Double DQN steps, 17 × 31, 12 pairs, at least 70 ms of warmup, and 41 training calls per block. A separate block of 4,096 prediction calls gave the faster program enough work to measure. The build and warmup changed from the preceding baseline, so use comparisons within this series to assess dispatch.

`--jax-cpu-dispatch inline` sets [`jax_cpu_enable_async_dispatch`](https://docs.jax.dev/en/latest/config_options.html#jax-cpu-enable-async-dispatch) to false before the JAX worker initializes its backend. `async` sets it to true. The controller verifies both settings. `auto` preserves the existing JAX configuration. Dispatch determines how the CPU worker submits work. Both modes wait for the result at the requested boundary. XLA can still use several threads internally.

On one logical CPU with inline dispatch, Burn took 1.91--2.54 times the JAX median for a whole fit. With a loss read after each step, the ratio fell to 0.394--0.432. Inference ratios were 0.151--0.283 in the fit comparison. On lake, whole fits took 1.94 ms in Burn and 0.758 ms in JAX. With step barriers the same updates took 2.13 ms and 5.42 ms respectively. The step runs include a host call and a wait per update. JAX also packs live successor rows in the step runs and uses fixed-size batches in the scan. The ratios compare complete execution paths. They cannot isolate the cost of a barrier.

Use `--diagnostics` on Linux to inspect CPU time and runnable wait per worker thread. `--max-runnable-share 0.15` requires counters for every block on both sides and a wait fraction at most 0.15. The controller sums runnable wait across threads visible at both ends of a request and divides it by their total CPU time plus runnable wait. A worker's own threads can compete on an otherwise idle host. A failed check retains every block and returns status 2. Inspect the thread records before attributing the delay to another user.

A second series allowed two logical CPUs with inline dispatch and the same number of independent pairs. Typical runnable wait fell on the single-row whole fit, but one inventory block still exceeded the limit. The table omits that entire whole-fit comparison. The single-row step comparison passed. Each cell spans three task medians of the paired Burn/JAX ratios. For tail latency, each pair compares the two block percentiles. Both programs returned dense predictions to the host, and the same evaluator scored both policies.

| Batch × Width | Training Boundary | Median | P95 | Inference Median |
| --- | --- | ---: | ---: | ---: |
| 1 × 7 | Step | 0.464--0.500 | 0.465--0.500 | 0.132--0.199 |
| 17 × 31 | Step | 0.399--0.437 | 0.389--0.436 | 0.149--0.279 |
| 17 × 31 | Fit | 1.931--2.677 | 1.873--2.521 | 0.153--0.285 |
| 63 × 95 | Fit | 1.288--1.439 | 1.288--1.420 | 0.203--0.489 |
| 255 × 129 | Fit | 1.075--1.189 | 1.070--1.142 | 0.234--0.570 |

In this series the whole-fit gap narrowed as the matrix products grew. In the small Arm profiles, most samples fell outside those products. Optimizing the product kernel alone would leave the per-step graph construction and tensor management in place. The compiled scan executes the update loop without issuing a separate host call for each step.

### How Many Fits Amortize the First Compilation?

[First-use measurements](../../crates/bench/measurements/index.md#burn-control) put training first in ten fresh process pairs per task. Each fit used two logical CPUs, inline JAX dispatch, and 35 Double DQN updates. Each block contained 47 warm calls. The largest runnable share in these four whole-fit comparisons was 10.4%. The second run on one-row inputs met the scheduling limit. Even then, a warm fit in Burn took 9.40--11.61 times as long as in JAX.

Burn returned its first result sooner at every size. The ready time adds setup and the first fit in each process. It includes compilation during either phase and excludes process startup and imports.

| Batch × Width | Burn Ready in Milliseconds | JAX Ready in Milliseconds | Estimated Fit Count at Crossover |
| --- | ---: | ---: | ---: |
| 1 × 7 | 2.03--2.12 | 687--702 | 480--489 |
| 17 × 31 | 3.22--3.54 | 672--708 | 573--672 |
| 63 × 95 | 5.50--7.59 | 714--740 | 602--636 |
| 255 × 129 | 15.3--25.0 | 725--753 | 268--822 |

The same series also tested the fixed two-layer Rust schedule. At 1 × 7 and 17 × 31, it took 0.220--0.436 times the JAX median across these tasks. Its maximum legal Q difference was 6.3e-6. A separate training implementation and packed weights make that schedule useful as a benchmark. Supporting another architecture would require maintaining another specialized path.

The crossover estimate compares `ready + (fits - 1) × warm median` within each process pair. The table shows the range of the three task medians, rounded to the nearest whole fit. Each fit restarts the same workload. The estimate assumes the same executable, replay shape, and warm cost on every subsequent call. It excludes Python import time. Changing shapes during training can trigger further compilation.

Use `control_profile.py --program "$bin" --cpu --jax --compilations --boundary step --steps 35 --task lake --output /tmp/live` with a CPU binary. In a separate run add `--no-jax-compact` and a new output path. The [compiler logs](../../crates/bench/measurements/samples.md) (`burn/profiling/compilation.csv`) counted 8, 3, and 2 XLA compilations during the first fit on lake, cliff, and inventory respectively when JAX packed the live successor rows. With padded rows the counts were 2 on each task. Both variants had zero events during repeated calls. Packing skips arithmetic on closed transitions. Each new live row count can require another compiled step.

In the separate timing runs on two Arm CPUs, keeping all successor rows at the step boundary gave [Burn/JAX training ratios](../../crates/bench/measurements/samples.md) (`burn/control.csv`) of 0.440--0.445 for the median and 0.435--0.447 for P95. For lake the median time to the [first complete result](../../crates/bench/measurements/index.md#burn-control) in JAX fell from 3,699 to 665 ms. For cliff it fell from 1,158 to 660 ms. Inventory was already near 690 ms. A scan uses a fixed shape for every iteration, so it avoids compiling a step for each live row count.

## Which Differences Affect the Policy

Compare both the Q values and the greedy actions. Small numerical changes can affect a near tie. A large weight difference can also leave the entire policy unchanged. The [512-step comparison](burn/precision.md) measures how the power calculation in Adam affects these outcomes. The [128-step check](burn/updates/epilogues.md#check-accuracy-on-new-replays) covers the same issue with vendor epilogues. The [supervised comparison](../../crates/bench/compare/training/supervised/archive/gpu/README.md) separates an eager step, a recorded gradient, and groups of recorded updates. It also checks raw predictions and held-out classification decisions.
