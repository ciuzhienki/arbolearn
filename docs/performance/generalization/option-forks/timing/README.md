# Elapsed Time for Shared Validation

**Sharing cut total validation time by about 36% in each run. Of the 713 menus, 322 ran slower both times.** The five-policy menu ran faster on 197 of 201 fits. The two-policy menu ran slower on 261 of 311. The [step savings](../) alone cannot predict whether sharing pays for itself.

## Typical Menu and Total Time

The [Rust driver](../../../../../crates/bench/compare/options/selection/handoff/reuse/timing.rs) timed 32 complete rounds at a time. A menu is one task, block, and set of policies. C runs uniform play and either one or two skills. Where two skills exist, H adds both priority orders. Blocks 1257 through 1320 supplied 512 nonempty fits on eight tasks. The dry lake and dry cliff supplied no menus. Both timing runs used these same fits.

Each menu has six pairs of times. For each pair divide shared time by separate time, then take the median of those six ratios. Below one means faster with sharing. The median and nearest-rank 95th percentile below give every menu equal weight. The total divides the sum of all shared times by the sum of all separate times, so longer jobs carry more weight. Paired columns give run A then run B.

| Policies | Menus | Slower A / B | Median A / B | 95th Percentile A / B | Total A / B |
| --- | ---: | ---: | ---: | ---: | ---: |
| All | 713 | 324 / 322 | 0.923 / 0.918 | 1.123 / 1.131 | 0.638 / 0.637 |
| C with two | 311 | 261 / 261 | 1.041 / 1.051 | 1.089 / 1.097 | 0.844 / 0.844 |
| C with three | 201 | 59 / 57 | 0.737 / 0.737 | 1.175 / 1.168 | 0.765 / 0.764 |
| H with five | 201 | 4 / 4 | 0.452 / 0.451 | 0.965 / 0.961 | 0.512 / 0.510 |

Across the 512 C menus the distinction changes the conclusion. The median menu took 3.4% longer in A and 4.3% longer in B, while total C time fell by 21.2% and 21.3%, respectively.

Across all 713 menus, all six repetitions together took 4.599 seconds separately and 2.934 seconds with sharing in A. In B they took 4.599 and 2.929 seconds. The [summary](../../../../../crates/bench/measurements/samples.md) (`summary.csv`) also gives the arithmetic mean of the menu ratios, 0.779 in A and 0.783 in B, and separates the three pairs that started with sharing from the three that ended with it.

## Where Sharing Lost Time

All 279 menus that saved no primitive steps were slower with sharing. Among the 434 menus that saved steps, the number of slower menus fell from 45 in A to 43 in B. Only two menus changed direction. Both had three policies on the standard slippery lake. Block 1300 went from 1.0001 in A to 0.9965 in B, and block 1309 went from 1.0141 to 0.9936. Neither run had a tie.

On open corridor block 1271, both versions of C executed 2,962 steps and 2,247 decisions. The ratios of 1.305 and 1.314 were the worst in both runs. On block 1279, C saved 126 steps out of 3,635 but took about 25% longer. The only four losses for H also occurred in this corridor, on blocks 1257, 1271, 1307, and 1316.

The [individual losses](../../../../../crates/bench/measurements/index.md#general-option-forks-timing) include every menu slower in either run. The last column shows the 95th percentile of the menu ratios. For small groups this can be the maximum.

| Task | Policies | Menus | Slower A / B | 95th Percentile A / B |
| --- | ---: | ---: | ---: | ---: |
| Standard slippery lake | 2 | 41 | 41 / 41 | 1.059 / 1.070 |
| Standard slippery lake | 3 | 23 | 8 / 6 | 1.052 / 1.041 |
| Standard slippery lake | 5 | 23 | 0 / 0 | 0.507 / 0.504 |
| Large slippery lake | 2 | 6 | 0 / 0 | 0.554 / 0.551 |
| Large slippery lake | 3 | 58 | 0 / 0 | 0.580 / 0.581 |
| Large slippery lake | 5 | 58 | 0 / 0 | 0.346 / 0.345 |
| Open corridor | 2 | 43 | 26 / 26 | 1.136 / 1.152 |
| Open corridor | 3 | 21 | 12 / 12 | 1.298 / 1.298 |
| Open corridor | 5 | 21 | 4 / 4 | 1.031 / 1.023 |
| Middle hazard | 2 | 17 | 2 / 2 | 1.050 / 1.047 |
| Middle hazard | 3 | 47 | 18 / 18 | 1.178 / 1.173 |
| Middle hazard | 5 | 47 | 0 / 0 | 0.977 / 0.968 |
| Slippery cliff | 2 | 12 | 0 / 0 | 0.954 / 0.956 |
| Slippery cliff | 3 | 52 | 21 / 21 | 1.128 / 1.131 |
| Slippery cliff | 5 | 52 | 0 / 0 | 0.800 / 0.802 |
| Visible key | 2 | 64 | 64 / 64 | 1.055 / 1.060 |
| Hidden key | 2 | 64 | 64 / 64 | 1.054 / 1.072 |
| Harvest | 2 | 64 | 64 / 64 | 1.056 / 1.073 |

## Scope and Checks

The driver warmed both implementations and [checked each trajectory](../../../../../crates/bench/compare/options/selection/handoff/reuse/mod.rs) against separate execution before timing. The clock includes player setup, simulation, and disposal of results. It excludes fitting the skills, the warmup checks, choosing the winner, and printing. The [shared implementation](../../../../../crates/bench/compare/options/selection/handoff/reuse/fork.rs) keeps the main path in place. At a split it copies the simulator for each other command and puts only unfinished branches on the stack. The measurements compare this implementation with separate execution. They do not isolate the costs of copying, grouping, or allocation.

One pass through the menus comprises 22,816 rounds and 71,360 logical paths. Separate execution used 2,504,353 primitive steps and 2,158,297 decisions. Sharing used 1,411,522 steps and 1,180,522 decisions. These counts appear once per menu in the summary. Only the clock columns sum all six repetitions. The [checker](../../../../../crates/bench/compare/options/selection/handoff/reuse/timing.py) checks the schedule, order, counts, and the two additional paths per round in H. It also verifies a digest of the complete ordered workload without the clocks. The [checksums](../../../../../crates/bench/measurements/samples.md) (`checksums.csv`) cover the original uncompressed bytes of [A](../../../../../crates/bench/measurements/index.md#general-option-forks-timing) and [B](../../../../../crates/bench/measurements/index.md#general-option-forks-timing).

These are repeated timings on one x86-64 Linux host. They share tasks, seeds, and a CPU. Timing noise and the mix of short and long jobs can change these ratios. The results say nothing about choosing a better policy or the cost of training.

## Reproduce

Use Python 3.11 or later from the repository root. The first command checks both compressed files and reproduces the tables in memory.

```sh
tool=bench.compare.options.selection.handoff.reuse.timing
archive=docs/performance/generalization/option-forks/timing
python3 -BS -m "$tool" "$archive"
python3 -BS -m unittest bench.compare.options.selection.handoff.reuse.test_timing
```

To check a new pair of runs, keep the original archive intact and write to a fresh directory. The reference pinned the test to logical CPU 2 and ran no concurrent Rust measurements. It alternated order by block and repeat, starting with sharing when their sum was even. Use the same workload for a new implementation. When `timing-a.csv` and `timing-b.csv` already exist, set `out` to their directory and run just the last two commands with `tool` set as above.

```sh
set -eu
tool=bench.compare.options.selection.handoff.reuse.timing
out=$(mktemp -d)
export RAYON_NUM_THREADS=2 OMP_NUM_THREADS=1 CARGO_BUILD_JOBS=1 CARGO_INCREMENTAL=0
for run in a b
do
  taskset -c 2 cargo test --release --offline --locked -p arbolearn --example options \
    'observed::selection_study::work::handoff::reuse::timing::compare' \
    -- --ignored --exact --nocapture --test-threads=1 > "$out/timing-$run.log"
  grep -E '^(task,block,|slippery-|moderate-|dry-|key-|harvest,)' \
    "$out/timing-$run.log" > "$out/timing-$run.csv"
done
python3 -BS -m "$tool" "$out/report" --raw "$out" --write
python3 -BS -m "$tool" "$out/report" --raw "$out"
```
