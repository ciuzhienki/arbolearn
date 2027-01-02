# Fixed Replay Training on T4

On a [T4](../../../measurements/hardware.md) with a known replay of 64 Double DQN updates, 64 rows, and 64 hidden units, use the Lt graph as a **conditional benchmark choice**. Two sessions measured whole warm fits about 12% to 13% shorter than a tuned JAX scan and 64% shorter than the stock Rust graph. The first session used CUDA 12 matrix libraries on both sides. The second used different major versions in the two processes. The [diagnostic](libraries.md) addresses this distinction.

```sh
cargo build --release --locked --manifest-path crates/burn/Cargo.toml \
    --example q_control --no-default-features \
    --features profile-graph,resident,cube-adam,cube-root,cube-loss,cube-lt
```

The benchmark trains a fresh model repeatedly on a prepared replay, using `--engine graph --inference graph`. It keeps target synchronization at eight, discount 0.95, and rate 0.004. Timing includes device work and loss reads for all 64 updates. It excludes data collection, search, preparation, capture, weight export, and policy evaluation. A continuously changing replay requires a different execution path. This is a recommendation for measuring this workload. Ordinary Burn settings and planner defaults are unchanged.

A [follow-up experiment](../targets/README.md) reuses target predictions across steps in one replay. It reduces warm time on T4 under repeated use. The cost to first fit increased and generalization beyond these inputs is open.

## Why the Old Gap Changed

[Development](study/development.md) recovered the old slowdown. Relative to the default scan on the same three task inputs, the stock graph took 2.07 to 2.42 times as long. Adding `cube-linear` gave 1.91 to 2.21, `cube-blas` gave 0.94 to 1.02, and `cube-lt` gave 0.74 to 0.84. The second stock run still took 2.08 to 2.42 times as long. Lt enables both [vendor epilogues](../../../../../docs/performance/burn/updates/epilogues.md) and [joint online projection](../../../../../docs/performance/burn/updates/joint.md). The experiment cannot assign the gain to one of those operations. At 128 × 63 × 95 the earlier epilogue build lost to JAX, while the later checked joint build had ratios 0.905 to 0.970 against its own JAX control. Neither tests the present set of tuned controls.

Every development arm had one score outside the full numerical tolerance. [Validation](study/validation.md) traced it to the Adam powers. Switching just JAX to matched integer powers (`--jax-powi`) reduced the original Inventory discrepancy from about 1.02e−5 to 8.94e−8. This improves cross-worker agreement. With [nominal double-precision Adam](reference.py), the native JAX maximum Q gap was 8.07e−7, versus 2.28e−5 for both Rust and matched JAX on that input. Keep that counterexample. See the separate [optional correction](study/accuracy_results.md) and [branch diagnostics](study/branch_results.md) on HW4.

The strongest complete validation scan was `--jax-powi --jax-unroll 8` at 4.469 ms geometric mean, against 4.813 ms for matched, 4.816 ms for compact, and 4.892 ms for static. These are six cases per configuration. Native powers remain a numerical control. We did not establish the fastest possible native JAX implementation.

### Two Confirmations

Use the [registered process order, seed unit, family bounds, and thresholds](study/confirmation.md). Each session covered 12 seeds, three tasks, and both orders per comparator, with 41 timed calls per block. Ratios below divide Lt time by the peer time. Intervals are the second and eleventh ordered seed ratios. The replacement C used a different allocation after [interruptions](study/recovery.md). No incomplete run enters the ratios.

* **A** gave 0.877 [0.824, 0.881] for the median and 0.867 [0.793, 0.875] for p95 against JAX. Against stock the median was 0.35525 [0.35486, 0.35533]. Lake, Cliff, and Inventory median ratios against JAX were 0.856, 0.942, and 0.842. The two orders gave 0.857 and 0.855.
* **C** gave 0.869 [0.867, 0.870] and 0.844 [0.835, 0.850] against JAX. Against stock the median was 0.35587 [0.35561, 0.35605]. Task medians were 0.845, 0.931, and 0.834. The two orders gave 0.844 and 0.845. All 144 Lt starts used CUDA 13.1.1.3 matrix files. All 72 JAX starts used CUDA 12 names.

The [independent reader](audit.py) checked 16,464 scalar pairs in each session. All stored losses and legal scores passed the strict tolerances, including the original first and last losses. Against JAX the maximum absolute training Q gap was at most 1.44e−6 and the largest parameter gap was below 2.69e−7. Repeat differences reached 9.54e−7. The workers agreed on all greedy actions, mean returns, and start returns. The numerical criterion allows rounding differences.

### Reusing C with CUDA 12 Filenames

In a new allocation using the same C assignments, both matrix libraries had the CUDA 12 filenames on every Lt and JAX start. The median ratio versus JAX was 0.853 [0.850, 0.856], the p95 ratio was 0.828 [0.826, 0.833], and the median ratio versus stock was 0.35558 [0.35542, 0.35592]. Lake, Cliff, and Inventory gave 0.830, 0.914, and 0.816. The two orders gave 0.829 and 0.831. All three limits passed. This repeated sample cannot increase the number of independent confirmations.

[Cross-session checks](audit.py) found identical workload and replay digests throughout. Comparing the two sets of stored losses and legal scores including signed zeros, all 16,464 Lt and 8,232 stock entries matched. JAX differed in 2,297 of 8,232 entries by at most 9.54e−7. No decision or return changed. Both Rust builds had different executable digests between allocations, with identical source inventories. The allocations, clocks, and compiled binaries cannot be held fixed retrospectively. The comparison supports the performance result under matched library names. It cannot identify a speed effect caused by the library version.

The diagnostic took 2,828 s end to end, including 2,555 s of measured steps and builds of 688 and 394 s. Setup and first fit medians were 951 and 6.47 ms for Lt and 482 and 4,817 ms for JAX. Resident inference gave a ratio of 0.105. Host memory peaks were 401, 1,090, and 206 MiB for Lt, JAX, and stock, with GPU residency as on C. Clock endpoints were unavailable.

### Startup and Memory

Pooled medians for setup and first fit on A were 1,040 and 6.73 ms for Lt and 543 and 4,359 ms for JAX. C gave 946 and 6.41 versus 481 and 4,764. The graph captures during setup. The measured first JAX fit includes compilation. The paired setup-plus-first ratios were 0.216 and 0.181. Warm inference ratios on resident inputs were 0.113 and 0.100. They do not include host feature generation. No general latency guarantee follows from these sessions.

C reported median GPU residency of 154, 376, and 140 MiB for Lt, JAX, and stock, respectively, and host peaks of 364, 1,090, and 206 MiB. A reported larger host peaks of 1,240, 4,022, and 332 MiB and no process GPU memory. Available A clock endpoints had zero relative spread. C lacked those endpoints. Compare allocations separately. See [reproduction](study/graph.md) for seed checks, executable commands, receipts, and version selection.

### Resource Costs

The initial package error took 40 s. Development and validation then took 503 and 729 s wall time. Session A took 2,068 s end to end including a preemption, with 1,749 s of successful steps including 166 and 95 s to build the workers. B was interrupted with no complete timing receipt. Its total cost cannot be recovered from the local logs. Three interrupted attempts and part of a fourth consumed 2,454 s before the recovery. C took 2,695 s including the queue, 2,551 s of steps, and 696 and 388 s of builds. Driver versions were 620.70.10 on A and 580.178.04 on C. Two devices were available on C. The workers used one. Durations describe elapsed cost and cannot be converted directly to a bill.

The [library loader](https://github.com/chelsea0x3b/cudarc/blob/ec1cac71dab29498240704a9e4a264fbbec19495/src/lib.rs#L204-L238) tries an unversioned name first. The [current comparison report](../control_report.py) flags differing filenames of shared CUDA libraries on each start even when the mappings are individually stable. It leaves the gate unchanged. The frozen measurements used the previous reporter.
