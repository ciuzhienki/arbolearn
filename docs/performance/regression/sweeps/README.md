# Ordinary Sweep Costs After Sharing the Readout Loop

The first shared readout slowed ordinary search. Moving policy setup out of the slot loop and letting the caller keep the frontier brought the aggregate close to the old loop. **One cheap recommendation still took over 5% longer in both layouts.**

Each entry compares a candidate with the original loop on 66 sweep cases. Lower ratios mean faster calls. The second build limits the consumer to one code generation unit (CGU).

| Candidate | Default P50 | Default P95 | One CGU P50 | One CGU P95 |
| --- | ---: | ---: | ---: | ---: |
| First shared readout | 1.058 | 1.057 | 1.027 | 1.026 |
| Owned readout returned by value | 1.013 | 1.019 | 1.009 | 1.009 |
| Caller-owned frontier | 1.008 | 1.015 | 0.996 | 0.996 |

The last version had different effects on each workload. A terminal reward leaves little other work to hide a change in the loop. The hidden layer here has only 128 weights.

| Workload | Cases | Default P50 | Default P95 | One CGU P50 | One CGU P95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Terminal reward | 22 | 1.020 | 1.020 | 1.024 | 1.024 |
| Scalar prediction | 22 | 1.004 | 1.026 | 0.967 | 0.966 |
| Hidden layer | 22 | 1.000 | 1.000 | 0.998 | 0.998 |
| Cached tree control | 9 | 0.998 | 0.996 | 1.000 | 0.999 |
| One-slot recommendation control | 6 | 0.975 | 0.970 | 0.997 | 0.999 |

Across all 162 case and quantile pairs, the first version had 21 slowdowns above 5% that passed the statistical screen in both layouts. The second had seven. The last had one. Recommending from 33 slots over five rounds at three roots took 5.25% and 5.66% longer at P50 with a terminal reward. The same case's P95 ratios were 1.051 and 1.057. Only the second passed the screen. The two controls that compared fresh processes of the same executable produced no alarms.

Some costs depend on the compiler layout. A single terminal slot at a single root took 16.4% longer at P50 in the default build and 4.4% longer with one CGU. For the last version, the upper endpoint of the simultaneous 95% sign intervals was at most 1.05 in 84 of 162 comparisons by default and 97 of 162 with one CGU. Wider intervals leave more uncertainty.

## Which Calls Moved

The [first change](../../../../crates/bench/compare/settled/sweeps/regression/share.patch) lets a single sweep loop drive ordinary labels and [bounded action decisions](../../budget/settled/sweeps/README.md). That change preserved outputs but made ordinary calls slower. The loop checked for the first slot on every proposal and recomputed a quotient and remainder whose inputs were fixed for the batch.

The [second version](../../../../crates/bench/compare/settled/sweeps/regression/repair.patch) reserves each policy before the first proposal, computes both possible initial probabilities once per batch, and moves the readout into the frontier. It hands the readout back by value. It also restores inline updates for terminal rewards. Its selector indexed a pair of probabilities with a boolean. The project's indexing lint rejected this code.

The [last version](../../../../crates/bench/compare/settled/sweeps/regression/frontier.patch) lets the caller own the frontier throughout each sweep. The loop updates it in place. Named fields replace the indexed pair. A partial final round gives one extra visit to the earliest slots. With halving, the final readout still derives each probability from that slot's actual visit count. The trial compares bundles of changes. It cannot isolate a cost for an individual branch, division, move, or compiler decision.

## What the Timings Include

Each comparison built the original implementation and one candidate from otherwise identical sources on a separate Linux x86-64 CPU instance. Rust 1.100.1 built the library in release mode. The [consumer](../../../../crates/bench/compare/settled/sweeps/regression/consumer.rs) used optimization level 3 with either the default layout or one code generation unit. Both layouts ran on the same logical CPU. The CPU controller reported no CPU throttling during measurement. Neighboring workloads on the host were outside the experiment's control.

The 81 cases cross three calls, three workloads, and nine shapes. Widths range from 1 to 127. The workloads use a terminal reward, a scalar prediction, or a 16-unit hidden layer with stochastic transitions and mixed termination. The calls return a full policy, one action, or the root and survivors after sequential halving. Nine cases use a cached tree. Six more settle a single-slot recommendation through the tree. The remaining 66 exercise the sweep. The harness never calls the bounded recommendation method.

Before timing, each executable printed 486 Rust debug reports from six seed panels. All 3,092,566 bytes matched for every comparison and both layouts. The original binary had the same SHA-256 digest across all three trials for each layout. The reports cover proposals, counts, means, probabilities, recommendations, and surviving slots. Each recommendation also had to match the action from a full search. This finite check does not cover all error paths.

For each of 24 blocks, two fresh processes ran the original binary and two ran the candidate. They took turns on one logical CPU, covering all 24 orders once. Each process reused a prepared planner and roots for three warmups and 31 timed groups of complete calls, including disposal of the results. Group size varies by case. P50 and P95 are the 16th and 30th ordered **group** durations. They describe grouped execution and cannot establish a single-call tail bound.

For each case and quantile, the block ratio is the geometric mean of the two candidate-to-control ratios. The [summary](../../../../crates/bench/measurements/samples.md) (`summary.csv`) keeps the median and number of ratios above one for each series, including same-binary checks. It also gives Bonferroni sign intervals across all 162 comparisons for each candidate and layout. Table rows give equal weight to each case and use the geometric mean of its median ratios. The driver applies a one-sided sign test, counting ties against a slowdown. Holm correction covers 162 comparisons separately for each candidate, layout, and comparator. The 5% size screen is descriptive. The study reused the case matrix while refining the code and cannot establish equivalence.

## Reproduction

From the repository root, recompute the table and repeated slowdowns with Python's standard library.

~~~sh
python3 -BS crates/bench/compare/settled/sweeps/regression/run.py
~~~

For fresh measurements on Linux, select Rust 1.100.1 and a new directory. The [driver](../../../../crates/bench/compare/settled/sweeps/regression/run.py) copies the current sources, reverses three patches with GNU patch and checks each round trip. Use `--prepare-only` with `--replay` to stage without compiling. The first trial preceded a comment reflow. The replay shares current surrounding code across all versions, so code layout and absolute times can differ.

~~~sh
RUSTUP_TOOLCHAIN=1.100.1 python3 -BS crates/bench/compare/settled/sweeps/regression/run.py --replay target/sweep-readouts
~~~
