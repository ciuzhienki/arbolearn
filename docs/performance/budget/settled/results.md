# Stop When the Most Visited Slot Is Fixed

Use [`Tree::try_recommend`](../../../../src/sampled/_tree/_settled.rs) when the caller needs only the most visited proposal slot and its action. A successful continuation to the original budget must choose that same slot. Two proposals for the same physical action keep separate counts.

A skipped model call could still have failed or changed the value estimate. Finish the budget for training labels, policy sampling, pooled action estimates, or reuse of the full tree. Sequential halving always runs to completion.

## Compare Four Ways to Choose an Action

The [Rust experiment](../../../../crates/bench/compare/settled/search.rs) starts each method from the same state and search seed.

| Method | Search | Readout |
| --- | --- | --- |
| Full | Original budget | Take a snapshot with `outcome()`, then call `best_slot()` |
| Once | Original budget | Call `settled_slot()` once and look up the action |
| External | Check after fresh model responses | Stop when `settled_slot()` proves the winner |
| Cache | Check even during cached simulations | Take the slot and action from `try_recommend()` |

Comparing Full with Once measures the cost of taking a snapshot and selecting from it. Use Once as the baseline for stopping. External skips checks that cannot succeed yet. In these trees at least two slots are possible. Let `g` be the lead in visits over the second slot and `R` the remaining visits. The proof needs `g ≥ R − 1`. A simulation can increase the lead by at most one while reducing the remaining budget by one. After an unsuccessful check, wait at least `max(1, ceil((R − 1 − g) / 2))` visits before checking again.

## Count Visits and Model Requests Separately

The [audit](../../../../crates/bench/measurements/samples.md) (`audit.csv`) matched all four methods on the slot, action, and action bits for 185,344 pairs of root and budget on each CPU. The two audit files were identical. The highest visit count was tied on 106,946 roots, including 38,800 where the leaders also tied in mean. Another 47,367 had a lead of one visit.

Each visit backs up one simulation. A request asks the model to produce a fresh transition. One call to `try_request` can run many cached simulations before returning a request or finishing the budget. This can hide the first moment the winner becomes certain.

| CartPole at 256 Visits | Early Stops out of 2,048 | Visits | Fresh Requests |
| --- | ---: | ---: | ---: |
| Once | 0 | 524,288 | 62,292 |
| External | 10 | 523,426 | 62,242 |
| Cache | 1,906 | 287,711 | 62,232 |

Cache saved 45.12% of visits but only 0.096% of requests against Once. For 1,896 of the 1,906 roots where Cache stopped before External, both made identical numbers of requests. A more expensive model can reduce the relative time saved here. On slippery CliffWalking at 256 visits, every visit required a fresh transition. Both stopping methods cut requests from 524,288 to 377,032, a 28.09% saving.

At 12 visits, all 25,600 Pendulum roots had four slots with three visits each. The next UCT choice went to the existing mean leader on every root. With 13 visits available, one extra vote would give that leader the unique highest count. Every search could stop after 12. At 14 visits, 3,762 roots changed action from the 13-visit result and every search ran to completion. These decisions are conditioned on states visited by the 12-visit controller. They do not measure the return of the other controllers.

## Time the Whole Decision

The table gives the median matched **Cache time divided by Once time**. A value below one favors stopping. The [complete results](../../../../crates/bench/measurements/samples.md) (`timings.csv`) include every method's median, P95, throughput, visit and request totals, and comparisons to both Full and External.

| Task and CPU | 4 | 12 | 13 | 14 | 32 | 64 | 128 | 256 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pendulum, Arm64 | 1.071 | 1.054 | 0.945 | 1.047 | 0.978 | 1.030 | 1.002 | 1.010 |
| Pendulum, x86-64 | 1.015 | 1.075 | 0.917 | 1.060 | 0.975 | 1.038 | 0.984 | 1.027 |
| CartPole, Arm64 | 0.763 | 0.728 | 0.659 | 0.673 | 0.513 | 0.528 | 0.513 | 0.511 |
| CartPole, x86-64 | 0.777 | 0.683 | 0.694 | 0.724 | 0.530 | 0.591 | 0.548 | 0.524 |
| FrozenLake, Arm64 | 1.040 | 1.016 | 1.011 | 1.018 | 1.010 | 1.003 | 0.994 | 0.987 |
| FrozenLake, x86-64 | 1.188 | 1.041 | 1.008 | 1.009 | 1.036 | 0.978 | 0.999 | 0.990 |
| Slippery CliffWalking, Arm64 | 1.033 | 0.988 | 0.974 | 0.972 | 0.883 | 0.804 | 0.718 | 0.692 |
| Slippery CliffWalking, x86-64 | 1.021 | 0.998 | 0.966 | 0.986 | 0.895 | 0.774 | 0.729 | 0.689 |

The checks can cost more than the work saved. At 12 visits on FrozenLake, 2,034 of 2,048 roots had an exact tie in visits and mean. Cache saved 11 of 23,490 model requests. Measure the cost on the deployment workload before enabling early stopping. The x86-64 blocks showed more variation. On FrozenLake at four visits, the fourth and thirteenth ordered ratios were 0.996 and 1.729. Small timing differences need replication.

## Reproduce

The [state panels](../../../../crates/bench/compare/settled/tasks.rs) each contain 25,600 states and search seeds. Use default UCT exploration, a discount of 0.99 and zero leaf estimates.

- Pendulum uses 128 starts from seed 184000000 and 200 decisions per episode. Apply the 12-visit decision to the environment. Draw uniform torques with square-root action widening, one deterministic outcome per slot, and depth six.
- CartPole, FrozenLake, and slippery CliffWalking start from seeds 191000000, 192000000, and 193000000. Draw uniform actions, resetting at a boundary or every 32 decisions. Search all actions to depth eight. Cache a single outcome for CartPole and use square-root outcome widening on the two slippery tasks.

Shuffle each panel with seed 196000000. Audit the first 2,048 roots at each of 14 budgets, using all roots for Pendulum at 12, 13, and 14. Compare action changes only on shared roots between successive tested budgets. The reward standard deviation pools immediate rewards from fresh transitions in Full. It includes interior nodes.

The [timing loop](../../../../crates/bench/compare/settled/timing.rs) uses two calibration blocks targeting 12 ms in Full, then freezes the root count for 16 matched rounds. A Williams design balances method positions and immediate predecessors. Each round uses a window of the shuffled panel, selected from seed 197000000. Windows may overlap. Time includes tree creation, model calls, checks, action selection, disposal, and a common checksum. It excludes state collection, instrumentation, and printing.

Median and nearest-rank P95 describe block averages per decision. With 16 blocks P95 is the largest block average. Throughput divides total decisions by summed elapsed time. The fourth and thirteenth ordered time ratios show variation. The experiment measured CPU search without neural inference. It leaves GPU costs open.

Run the benchmark on an idle CPU on each machine. Place both output directories side by side and run the last command once. The optional [reporting script](../../../../crates/bench/compare/settled/summary.py) uses only the Python standard library.

```sh
cargo build --locked --release -p arbolearn-validation --features tuning --example settled
arch=$(uname -m)
mkdir -p "$arch"
target/release/examples/settled audit > "$arch/audit.csv"
target/release/examples/settled time > "$arch/time.csv"
python3 crates/bench/compare/settled/summary.py aarch64 x86_64 > timings.csv
```
