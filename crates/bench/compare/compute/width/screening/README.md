# Screening a Complete Value Iteration

Start with the [current default](permanent/README.md). Use [`Mdp::screened_value_iteration`](../../../../../../src/rl/mdp/_lookahead.rs) to select the one-step method measured below, including for unit discounts. Choose `dense_value_iteration` for full scans without optional storage. All three methods start at zero and return the same last accepted continuation, first winning actions at the final check, residual, and sweep count. Tree search keeps its own defaults.

## Confirmation

The [protocol](protocol.md) froze a new implementation after [two earlier studies](../rivals/README.md). In each cell the ratio compares the complete screened solve with the mean of two dense runs. Smaller is faster. Each group uses both orders. Each panel has 40 groups. Intervals use ranks 9 and 32. The family error bound over 256 intervals is 0.04664 under independent stable sampling. Serial clock noise can weaken it. Reads include the extra inspection as a fraction of all dense outcome visits. Worst is the largest observed ratio across both panels and hosts.

| Workload | Arm A | Arm B | `x86` A | `x86` B | Reads | Worst |
|---|---:|---:|---:|---:|---:|---:|
| lake | 0.442 [0.434, 0.449] | 0.441 [0.430, 0.447] | 0.498 [0.489, 0.508] | 0.497 [0.490, 0.502] | 36.45% | 0.549451 |
| stock | 0.099 [0.098, 0.100] | 0.099 [0.098, 0.099] | 0.106 [0.106, 0.107] | 0.107 [0.106, 0.108] | 8.33% | 0.111521 |
| cycle | 0.416 [0.411, 0.417] | 0.415 [0.412, 0.417] | 0.389 [0.385, 0.393] | 0.391 [0.386, 0.394] | 36.24% | 0.439089 |
| storage | 0.456 [0.443, 0.471] | 0.455 [0.436, 0.467] | 0.508 [0.496, 0.522] | 0.509 [0.489, 0.523] | 40.45% | 0.549452 |
| shuffled | 0.514 [0.494, 0.532] | 0.512 [0.485, 0.525] | 0.575 [0.556, 0.595] | 0.573 [0.537, 0.588] | 46.98% | 0.636006 |
| variable | 0.403 [0.381, 0.419] | 0.400 [0.379, 0.418] | 0.493 [0.476, 0.511] | 0.491 [0.466, 0.510] | 34.71% | 0.588424 |
| dispatch | 1.009 [0.992, 1.023] | 1.004 [0.995, 1.012] | 1.000 [0.997, 1.003] | 0.999 [0.996, 1.004] | 100.00% | 1.061625 |
| early | 1.005 [0.981, 1.024] | 1.007 [0.982, 1.030] | 1.012 [0.964, 1.025] | 1.012 [0.969, 1.032] | 100.00% | 1.06563 |
| loose | 1.007 [1.000, 1.018] | 1.006 [1.000, 1.012] | 1.001 [0.997, 1.004] | 1.001 [0.996, 1.004] | 100.00% | 1.126017 |
| two | 1.008 [1.000, 1.012] | 1.010 [1.001, 1.020] | 1.000 [0.997, 1.002] | 0.999 [0.995, 1.008] | 100.00% | 1.056228 |
| thin | 1.008 [1.002, 1.015] | 1.009 [1.002, 1.018] | 1.004 [0.999, 1.010] | 1.000 [0.997, 1.005] | 100.00% | 1.049712 |
| cutoff | 0.952 [0.945, 0.959] | 0.951 [0.947, 0.959] | 0.983 [0.979, 0.985] | 0.984 [0.977, 0.989] | 100.57% | 1.062855 |
| late | 1.024 [1.019, 1.030] | 1.026 [1.022, 1.036] | 1.044 [1.043, 1.046] | 1.045 [1.042, 1.048] | 110.00% | 1.106275 |
| ties | 0.681 [0.679, 0.684] | 0.680 [0.677, 0.684] | 0.889 [0.885, 0.894] | 0.891 [0.886, 0.893] | 100.38% | 0.945347 |
| outlier | 0.132 [0.131, 0.133] | 0.131 [0.130, 0.134] | 0.144 [0.143, 0.144] | 0.144 [0.142, 0.144] | 12.24% | 0.15036 |
| offset | 0.707 [0.699, 0.714] | 0.707 [0.701, 0.717] | 0.967 [0.961, 0.972] | 0.965 [0.957, 0.971] | 100.30% | 1.005118 |

For fitted inventory (`stock`), the first panel's median time went from 3,986 to 394 µs on Arm and from 6,329 to 673 µs on x86. For periodic inventory it went from 51.74 to 21.47 ms and 84.04 to 32.77 ms. The [controls and blocks](results.md) support the recommendation for both inventory models, the fitted lake, and the simulated storage model. The largest upper endpoint against forced scans among these cells was 0.503. Replacing local bounds with global ones more than doubled periodic time. It helped slightly on fitted inventory. The global rule is cheaper when every row has similar successors.

No duplicate dense interval excluded one. Every registered median gate passed. Two of the 2,560 individual paired groups exceeded 1.10, on the x86 loose and late checks. Some cases with no saving in reads ran faster. The screened loop also uses different code for selecting the winner. Its speed alone cannot identify an effect of omitting scores. The inventory speedup differs from the earlier 16-fold observation with another implementation and workload.

Each host checked 504,400 state results in 1,280 solves, including a separate replay from public scores. All non-clock fields agreed across hosts. Directed cases and 4,032 differential solves also passed per host. The most extra storage was 110,592 bytes at 2,304 states. The [invariant and rounding argument](bound.md) cover the shortcuts independently of these tests.

### Scope

An additional [stress test](switch.rs) makes 126 of 128 rows alternate leaders for 256 updates. At four actions with discount one, the median of 40 repeated clock pairs was 0.867 on Arm and 0.997 on x86. At 0.999 it was 0.873 and 0.993. The worst x86 pair reached 1.342. These repeat clocks used other cores for independent work and have no inferential role. The two-state cycle at discount one need never converge. A finite limit still gives a well-defined comparison. Keep screening an explicit option given the extra memory, variable latency, and limited model families.

[SwiftVI](https://proceedings.mlsys.org/paper_files/paper/2025/file/0f8426558905746fc38da5e335700aec-Paper-Conference.pdf) also avoids evaluating every action on every sweep. Its [heap implementation](https://github.com/constantinosskitsas/SwiftVI/blob/master/VIH_algorithm.cpp) uses an upper initialization and a stopping threshold of 0.0005. Comparing those complete times would change the trajectory and accuracy contract. No relative speed claim against it follows here.

### Reproduction

Run from the repository root. Use one available physical core per host. A separate Arm build can use `--arm-linker` with a cross linker for the installed Rust target. Transfer the two binaries and the schedule. Run the reader with both files to check cross-host identity. Each salt below opens the corresponding local commitment. There is no independent custodian.

```bash
d=crates/bench/compare/compute/width/screening
p=$(mktemp -d)
a=7a6b398179b5baa3ac1296af9801096dbaad820dc4744805beb62e8101399ff4
b=80fc717bf320318280f5f12732b0dee918ce461a531659004cc0ce5108496a0e
python3 -BS "$d/review.py" "$a" "$b" > "$p/schedule"
python3 -BS "$d/permanent/prior.py" "$p/previous"
mkdir -p "$p/previous/crates/bench/compare/compute" "$p/previous/crates/envs"
cp -R crates/envs/src "$p/previous/crates/envs/"
cp -R crates/bench/compare/compute/width "$p/previous/crates/bench/compare/compute/"
python3 -BS "$p/previous/$d/build.py" "$p/bin"
"$p/bin/differential"
cpu=$(python3 -BS -c 'import os; print(min(os.sched_getaffinity(0)))')
taskset -c "$cpu" "$p/bin/clock" < "$p/schedule" > "$p/local.tsv"
python3 -BS "$d/review.py" "$a" "$b" "$p/local.tsv"
rustc --edition=2024 -O --extern base="$p/bin/libarbolearn-base.rlib" "$d/switch.rs" -o "$p/switch"
taskset -c "$cpu" "$p/switch" > "$p/switch.tsv"
```

The compiled sources have the [registered inventory](protocol.md). Keep the inventory with fresh runs. Later edits may change it. The two original files had the same deterministic digest `e5df353b9408c6ca1551763ff18b09385ba3ccd99ef029f154eb40c1caa29856`. With Rust 1.101, compilation took 98.39 s for Arm and 81.30 s for native x86. The Arm build used Zig as a linker. Each full clock process includes controls, replay, and input construction. Reported memory is peak child resident memory, including the model tables.

| Host and Logical CPU | Clock Process | Differential | Peak KiB | Raw Clock File SHA-256 |
|---|---:|---:|---:|---|
| HW1 Arm 2 | 112.459 s | 0.203 s | 38,072 | `1e0075d44eb01f63efba071890dd529d21866208580ef3124510e3847534b42f` |
| HW4 x86 5 | 180.387 s | 0.429 s | 37,252 | `b001bb98c125fa4ba72acdc929a45e697fa96aa7288560d2adda253a42032361` |
