# Reusing Exact Backups on a Finite Graph

Keep the existing synchronous value iteration. A queue of affected states saves work on some cyclic models, including a machine with a final replacement opportunity. Letting the owner replace the machine at any age eliminates the savings. The short runs expose a cost that the long solves can hide.

## Why a Skipped State Keeps Its Action

A live row uses the same fixed rule, rounded chance law, legal actions, and cached priors at every sweep. The first sweep visits every row. A later backup can change only if at least one of its effective successor values changed bits. The [reverse index](../../../../../../src/rl/mdp/_lookahead/_components.rs) follows every legal action. This includes actions that lost the previous comparison. The model ignores continuations with zero effective discount.

A skipped row therefore repeats the same successful backup and action. Its residual contribution is zero. The first changing successor schedules a revisit even after many quiet sweeps. A parent can also switch action at constant value. Check the bits of each new value to preserve signed zeros, keep the usual stopping comparison, and use ascending state order to preserve the first error. Commit changed coordinates only *after* checking the residual. The returned actions come from that last check, while the continuation contains only the accepted sweeps. The scratch vector can contain older values outside the changed coordinates. A subsequent full pass overwrites the entire vector before swapping it.

The [private implementation](sparse.rs) reuses the original row backup and predecessor lists. A reverse graph costs space linear in the number of states and distinct predecessor pairs. Visiting a subset also pays for a sort of the affected parents. The comparison includes all bookkeeping and rebuilding the graph in each solve. No graph travels between solves.

## Measurements

The [local screen](protocol.md) measured 27 cases in two six-order blocks. On Ring, where one live state keeps changing after most cash out, the full-limit native to candidate ratios were 91.18 and 92.24. All 256 live states belong to a single strongly connected component because even dominated edges count. This control qualified for the [two-host follow-up](replication.md). The follow-up reuses the nine screened models and adds Service, Replace, and Dense. These are deterministic graph tests. Only timings vary across repeats.

The table shows paired ratios of reference time to candidate time. Larger than one favors the candidate. The native columns show the median and fourth to twenty-first ordered ratios across 24 pairs. The last column uses the median for the separate topological solver. It can solve a chain in one pass, can spend a separate budget on each cyclic component, and returns a continuation without the full vector of greedy choices. Its answer can differ at short horizons. The [cost table](../../../../measurements/samples.md) (`costs.tsv`) reports the largest absolute continuation difference against the native solution.

| Model | Limit | Native on Intel | Native on Arm | Topological on Intel and Arm |
| --- | ---: | ---: | ---: | ---: |
| lake4 | 4096 | 0.994 (0.986 to 0.999) | 0.985 (0.967 to 1.010) | 0.945 / 0.933 |
| lake8 | 4 | 1.928 (1.915 to 1.960) | 1.644 (1.635 to 1.648) | 2.436 / 2.274 |
| lake8 | 4096 | 0.975 (0.963 to 0.980) | 0.981 (0.974 to 0.986) | 0.965 / 0.962 |
| service | 4096 | 2.117 (2.110 to 2.140) | 1.936 (1.920 to 1.945) | 2.126 / 2.030 |
| replace | 4 | 0.778 (0.770 to 0.783) | 0.725 (0.721 to 0.731) | 1.090 / 1.112 |
| replace | 4096 | 0.967 (0.961 to 0.975) | 0.945 (0.936 to 0.958) | 0.974 / 0.983 |
| dense | 4 | 0.874 (0.870 to 0.888) | 0.752 (0.750 to 0.766) | 1.105 / 1.178 |
| dense | 4096 | 0.984 (0.978 to 1.005) | 0.967 (0.964 to 0.969) | 1.010 / 1.019 |
| ring | 4096 | 93.486 (92.764 to 94.169) | 85.538 (84.777 to 85.871) | 93.866 / 88.436 |
| retry | 4096 | 2.658 (2.635 to 2.671) | 2.420 (2.394 to 2.440) | 0.240 / 0.233 |
| chain512 | 4096 | 97.663 (95.686 to 98.843) | 101.871 (100.579 to 102.509) | 0.792 / 0.797 |

Both new gain checks passed on both CPUs. At the full limit, Service cut live backups from 45,696 to 16,830. With four accepted sweeps on Lake8 the candidate evaluated 88 of 265 live backups, including the residual check. At convergence Lake8 saved only 212 of 14,151 and took longer on both CPUs. The [complete timings](../../../../measurements/samples.md) (`timings.tsv`) include the pilot, all limits, median nanoseconds per solve, observed ranges, and six-order block medians. In the host column `native` identifies the second x86-64 run. In the reference column it identifies the original synchronous solver on either CPU. Each ratio is paired before taking its median. The intervals would have joint error below 4% for independent observations from the same continuous distribution within each cell. Host load, repeated orders, and the shared process can violate that assumption.

Five [timing gates](../../../../measurements/samples.md) (`gates.tsv`) failed. With replacement always available, the new machine's changing value makes every wear level a potential parent. On Replace and Dense the candidate built the reverse graph at limits four and 4,096 and skipped zero live backups. At four sweeps on Replace, median times grew from 23.61 to 30.24 microseconds on x86-64 and from 29.47 to 40.61 on AArch64. Dense also failed on both hosts. At the full limit Replace still missed the 5% slowdown ceiling on AArch64. Each one-sweep run avoided the index.

Memory use passed the planned test. For Dense the reverse lists and extra vectors required 135,192 bytes of capacity against an estimated table of 1,053,808 bytes. The largest relative charge was 55.0% on the 128-state chain. The separate offset and parent encoding occupied 131,088 bytes on Dense. The charge counts extra live vector capacities at the last check. It excludes allocator overhead, temporary copies when a vector grows, stack frames, common solver buffers, and the diagnostic encoding. There is no persistence cost in the model itself.

Keep this variant in the benchmark. Even a single component with few actions can produce either sustained savings or a loss. Without a reliable predictor of that behavior, an optional public path would give callers another choice to tune and require maintaining sorted revisits and two commit paths. On chains and Retry the existing topological solver is faster when its different stopping semantics are acceptable.

## Reproduction

Work in a `compute-sweep` source export. The [first inventory](source.sha256) binds the original solver, environment examples, and screen. The [second inventory](repeat.sha256) also binds the follow-up and its three new cases. Neither build edits the crate. The commands require Python 3.11 or later with its standard library and Rust 1.101.0. Cross-building requires the `aarch64-unknown-linux-gnu` target and Zig 0.17.1. Choose one available logical CPU on each Linux machine. The original runs used CPU 9 on [HW4](../../../../measurements/hardware.md) and CPU 2 on an AArch64 guest with [HW1](../../../../measurements/hardware.md). The build host ran Python 3.15.3.

```sh
set -eu
d=crates/bench/compare/compute/transfer/sweep
mkdir -p archives/lab
w=$(mktemp -d "$PWD/archives/lab/sweep.XXXXXXXX")
python3 -BS "$d/test_review.py"
python3 -BS "$d/build.py" --work "$w/screen"
"$w/screen/worker" --check
python3 -BS "$d/repeat.py" --work "$w/repeat" --target both
"$w/repeat/native" --check
```

The checks cover the final residual, immediate stopping, invalid arguments, overflow, delayed changes, a changing winner at a constant value, repeated edges, zero effective discounts, signed zeros, and several mixture rules. The original 36 paired continuations, residuals, and action vectors matched bit for bit across CPUs and against the candidate. The Python reader checks the recorded solutions across CPUs, reconstructs the work on chains, Islands, and Ring, and recomputes the summaries. The Rust worker performs the full comparison with the candidate. It shares the production row backup, so it tests scheduling and stopping and cannot detect a bug common to both row evaluations.

For fresh measurements, run the following on x86-64. The output of a timed worker contains no absolute host paths. Only the stripped `arm` worker needs to travel. Check its digest on both hosts.

```sh
cpu=${CPU:-9}
mkdir "$w/records"
taskset -c "$cpu" "$w/screen/worker" > "$w/records/pilot.tsv"
taskset -c "$cpu" "$w/repeat/native" > "$w/records/native.tsv"
(cd "$w/repeat" && sha256sum arm)
```

On AArch64, from the directory containing the verified worker, run the following and return `arm.tsv` to the x86-64 host's `"$w/records"` directory.

```sh
sha256sum arm
taskset -c "${CPU:-2}" ./arm --check
taskset -c "${CPU:-2}" ./arm > arm.tsv
```

On the build host run `python3 -BS "$d/review.py" --records "$w/records" --fresh "$w/tables"`. This checks every deterministic column against the measured digests and writes new timings and decisions separately. Clock values vary. The pilot timed 31,032 solves per method in 1.199 seconds overall. Each follow-up timed 279,360 solves per method, taking 13.727 seconds on x86-64 and 16.089 on AArch64 overall. Elapsed worker times include warmups and checks. Compilation took 4.46 seconds for the pilot and 16.45 for the two follow-up binaries together. The entire remote session including connection, transfer, verification, and cleanup took 22.76 seconds.

For the original archived measurements restore `compute-sweep` and run `python3 -BS "$d/review.py" --records "$d/records"`. This requires the three complete [record digests](records.sha256) and exact agreement with every published table. The standalone offline tests and both `--check` modes need no timing data.
