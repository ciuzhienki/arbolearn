# Spending a Replay Budget Online

The [experiment](../../../crates/validation/examples/replay_budget.rs) asks whether changing the time of an update can change the deployed policy when the number of accepted transitions, sampled rows, and learner calls stays fixed. The primary comparison is `Budget` minus `Frequent` on the icy lake with online collection, 4,096 accepted rows, and 8,192 allowed draws. The outcome is the frozen greedy policy's expected undiscounted reward from the start after training, with a 100-step horizon. On the lake this is the probability of reaching the goal.

**Check the update interval against a frequent schedule at equal work.** On the icy lake, `Budget` reached 0.3189 success, compared with 0.3423 for training every eight arrivals and 0.2197 for training every 2,048 arrivals. On the slippery cliff, frequent updates also reduced losses during collection.

The [count experiment](../../performance/replay-budget/counts.md) keeps the `Budget` schedule and tests whether state visits and learner writes can replace the exploration probability and learning rate.

A [target refresh experiment](../../performance/replay-budget/target-refresh.md) checks whether prediction errors on incoming transitions can tell the learner when to copy its critic. A two-step example shows how this rule can block reward propagation.

[Full importance correction](../../performance/replay-budget/priority-floor.md) can reject updates when a low-probability transition gets a large weight. The experiment measures how much uniform sampling keeps every update within the table learner's limit.

## Protocol

Use training seeds 50,000 through 50,063 for the primary panel. Keep a second panel of 4,228 rows and 8,451 allowed draws on seeds 51,000 through 51,063 to exercise rounding and incomplete windows. Test all four schedules on each task and each collection stream. Pair by panel, task, collection stream, and seed. Use the mean of all 64 paired differences and one sample standard error across training seeds. Include policies that never reach a goal. No seed is reserved for choosing settings.

Every method accepts one transition at a time. Replay holds at most 2,048 rows. Each learner call draws at most 16 rows uniformly with replacement. `Budget` uses `ReplayConfig::from_budget`. `Frequent` calls the learner once per shorter interval with the same batch size and final number of updates. `Deferred` uses the budget configuration but waits until the end of each 2,048-row block and the final row to drain all pending work. `Hand` uses the [key grid schedule](../../../examples/key_grid.rs), with a warmup of 128 and one batch of 16 every eight rows thereafter. It has the same ceiling and can use fewer draws.

Use dry and icy FrozenLake, slippery CliffWalking, and the [inventory problem](../../../crates/burn/bench/q_control/problem.rs). The [Rust tasks](../../../crates/validation/examples/replay_budget/tasks.rs) use the two existing grids and the same inventory transition law as the control benchmark. The inventory starts with six units, holds at most 12, and allows orders of up to four without exceeding capacity. Unsold goods carry a cost. Unsatisfied demand is lost.

- `Coverage` shuffles the legal state and action pairs on each pass and samples one successor per pair. Every schedule gets the same ordered stream for a given task and seed. This isolates scheduling with access to an arbitrary-state simulator.
- `Online` runs a single environment with the current table's epsilon-greedy policy, exploration probability 0.15, and a 100-step episode limit. Each update can change subsequent actions and data. Matching a seed preserves the starting random streams while allowing the trajectories to diverge.

Both streams use [ordered one-step Q-learning](../../../src/rl/control/_table/_learner.rs) with a zero initial table, rate 0.2, and discount 0.97. A sample sees all earlier updates in its own batch. Only the replay sampler supplies rows to the learner. Training can bootstrap at a time limit and stops bootstrapping at a terminal. Freeze the table halfway through collection and again at the end. After training, take the first maximum in legal order and [evaluate the exact policy](../../../src/rl/mdp/_policy.rs) for 100 steps from the task start with discount one and zero continuation at the horizon. This evaluation supplies no training targets.

## From a Limit to Actual Updates

Let `R` be accepted rows, `D` allowed draws, `C` replay capacity, and `B` the batch limit. The [budget constructor](../../../src/rl/training/_budget.rs) fixes the following ordinary [replay configuration](../../../src/rl/training.rs).

```text
window     = max(min(floor(sqrt(R)), C), ceil(R / D))
allowance  = floor(window × D / R)
batch_size = min(allowance, window, B)
updates    = floor(allowance / batch_size)
warmup     = every = window
```

Given all four resource limits, the constructor derives [up to four settings](learning-parameters.md) that might otherwise need tuning. These are the warmup, interval, calls per trigger, and batch size. Tuning the draw allowance itself would add back one choice. The caller still decides how often to drain pending work and must stop collection at the specified row count. A window larger than capacity is infeasible. A schedule never releases a fractional batch.

The table gives counts per run. Each update is one learner call on 16 rows. Each drain executes all pending calls at that moment. First and last are accepted row counts at the first and last actual learner calls.

| Rows | Schedule | Warmup | Every | Calls per Trigger | Drains | First | Last | Updates | Draws | Unused |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | `Budget` | 64 | 64 | 8 | 64 | 64 | 4,096 | 512 | 8,192 | 0 |
| 4,096 | `Frequent` | 8 | 8 | 1 | 512 | 8 | 4,096 | 512 | 8,192 | 0 |
| 4,096 | `Deferred` | 64 | 64 | 8 | 2 | 2,048 | 4,096 | 512 | 8,192 | 0 |
| 4,096 | `Hand` | 128 | 8 | 1 | 497 | 128 | 4,096 | 497 | 7,952 | 240 |
| 4,228 | `Budget` | 65 | 65 | 8 | 65 | 65 | 4,225 | 520 | 8,320 | 131 |
| 4,228 | `Frequent` | 73 | 8 | 1 | 520 | 73 | 4,225 | 520 | 8,320 | 131 |
| 4,228 | `Deferred` | 65 | 65 | 8 | 3 | 2,048 | 4,228 | 520 | 8,320 | 131 |
| 4,228 | `Hand` | 128 | 8 | 1 | 513 | 128 | 4,224 | 513 | 8,208 | 243 |

The second panel has 65 complete windows of 65 rows and a three-row tail. Each window earns 129 draws, of which 128 fit in whole batches. This leaves 65 draws unused inside the complete windows. Rounding and the incomplete tail account for the other 66 draws. `Frequent` starts at row 73 to match the 520 calls and the last trigger at 4,225. This also changes the first update time. `Hand` samples fewer rows in both panels, so its differences include a change in work.

The program checks the draw cap after every accepted row, counting completed and pending updates together. It counts the rows actually reported by the learner and checks the trainer's final count and empty pending queue. The audit tracks each draw's original row number separately from the replay buffer. Age counts arrivals since collection. A draw of the newest row has age zero. `tail_draws` counts samples of rows after the last trigger.

## The Same Work Can Produce Different Policies

The following tables give means and paired differences with one standard error. Each difference uses `Budget` as the first schedule. Compute the difference for each seed before rounding, then divide the sample standard deviation by eight. The panels have different seeds and resources. Compare schedules within a row. Treat the secondary comparisons as descriptive.

### Final Return After Online Collection

| Rows | Task | Budget | Frequent | Deferred | Hand | Budget Minus Frequent | Budget Minus Deferred | Budget Minus Hand |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | Dry | 0.9844 | 0.9688 | 1.0000 | 0.9844 | +0.0156 ± 0.0156 | -0.0156 ± 0.0156 | 0 ± 0 |
| 4,096 | Ice | 0.3189 | 0.3423 | 0.2197 | 0.3648 | -0.0234 ± 0.0323 | +0.0992 ± 0.0268 | -0.0459 ± 0.0303 |
| 4,096 | Slippery | -160.02 | -159.33 | -195.81 | -166.01 | -0.69 ± 10.20 | +35.79 ± 13.07 | +5.99 ± 10.59 |
| 4,096 | Inventory | 43.49 | 43.52 | 43.18 | 43.56 | -0.03 ± 0.74 | +0.31 ± 0.70 | -0.07 ± 0.78 |
| 4,228 | Dry | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 ± 0 | 0 ± 0 | 0 ± 0 |
| 4,228 | Ice | 0.3871 | 0.3599 | 0.2619 | 0.3312 | +0.0272 ± 0.0309 | +0.1252 ± 0.0302 | +0.0559 ± 0.0348 |
| 4,228 | Slippery | -156.28 | -200.22 | -195.36 | -160.97 | +43.94 ± 49.09 | +39.08 ± 14.04 | +4.69 ± 8.81 |
| 4,228 | Inventory | 44.63 | 44.08 | 44.09 | 44.09 | +0.55 ± 0.56 | +0.54 ± 0.61 | +0.54 ± 0.57 |

The primary comparison on [ice](../../../crates/bench/measurements/index.md#replay-budget) was **-0.0234 ± 0.0323**. `Budget` beat `Frequent` on 28 seeds and lost on 36. The direction changed on the second panel. These results leave the choice between those two schedules open. The original hand schedule had the highest mean on the first panel despite using 240 fewer draws.

- Seed 50,042 saw the goal 13 times under `Budget`, yet the final greedy policy had zero chance of reaching it. Its top row of actions was `3330`. The first three states request up. The only way to leave that row is through the hole below the last state. `Frequent` reached 0.7298 success. Seed 50,030 went the other way, with 0.7106 for `Budget` and zero for `Frequent`.
- On the [slippery cliff](../../../crates/bench/measurements/index.md#replay-budget), seed 51,061 explains the large uncertainty in the second panel. `Frequent` requested down at the lower left start. Down and left hit the boundary. Right causes a fall and a return to the start. Each step costs `(1 + 1 + 100) / 3 = 34` in expectation, for -3,400 over 100 steps. `Budget` returned -293.29. This pair remains in the mean.
- Postponing all updates to block boundaries reduced ice success against `Budget` by 0.0992 and 0.1252 in the two panels. The two schedules have identical configurations and final draw counts. Pending work leaves the collection policy unchanged until the caller actually trains.

### Final Return with the Same Incoming Rows

| Rows | Task | Budget | Frequent | Deferred | Hand | Budget Minus Frequent | Budget Minus Deferred | Budget Minus Hand |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | Dry | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 ± 0 | 0 ± 0 | 0 ± 0 |
| 4,096 | Ice | 0.4057 | 0.4001 | 0.4015 | 0.4601 | +0.0056 ± 0.0354 | +0.0041 ± 0.0362 | -0.0544 ± 0.0356 |
| 4,096 | Slippery | -121.02 | -104.53 | -100.86 | -100.97 | -16.49 ± 13.33 | -20.15 ± 15.24 | -20.05 ± 15.41 |
| 4,096 | Inventory | 42.87 | 43.88 | 43.40 | 43.72 | -1.01 ± 0.71 | -0.54 ± 0.62 | -0.85 ± 0.74 |
| 4,228 | Dry | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 ± 0 | 0 ± 0 | 0 ± 0 |
| 4,228 | Ice | 0.4246 | 0.3889 | 0.4471 | 0.4367 | +0.0357 ± 0.0283 | -0.0225 ± 0.0320 | -0.0121 ± 0.0330 |
| 4,228 | Slippery | -113.07 | -103.50 | -118.64 | -152.53 | -9.57 ± 13.44 | +5.57 ± 16.33 | +39.46 ± 53.08 |
| 4,228 | Inventory | 43.21 | 42.94 | 42.54 | 43.79 | +0.27 ± 0.64 | +0.67 ± 0.71 | -0.59 ± 0.61 |

On [ice with shared inputs](../../../crates/bench/measurements/index.md#replay-budget), the difference against `Deferred` shrank to +0.0041 ± 0.0362 in the first panel and changed direction in the second. Subtracting the shared-input contrast from the online contrast within each seed gave +0.0951 ± 0.0422 and +0.1477 ± 0.0477. These streams also differ in state coverage and order. The comparison cannot isolate a single cause. There is little evidence of a general advantage from grouping eight calls.

### Online Return at the Midpoint

| Rows | Task | Budget | Frequent | Deferred | Hand | Budget Minus Frequent | Budget Minus Deferred | Budget Minus Hand |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | Dry | 0.8594 | 0.8438 | 0.9219 | 0.8906 | +0.0156 ± 0.0272 | -0.0625 ± 0.0378 | -0.0312 ± 0.0312 |
| 4,096 | Ice | 0.1951 | 0.2107 | 0.1654 | 0.1957 | -0.0156 ± 0.0258 | +0.0297 ± 0.0230 | -0.0006 ± 0.0274 |
| 4,096 | Slippery | -176.44 | -191.59 | -231.44 | -195.58 | +15.15 ± 10.49 | +55.00 ± 11.39 | +19.14 ± 10.54 |
| 4,096 | Inventory | 40.15 | 40.25 | 41.66 | 40.59 | -0.10 ± 0.82 | -1.51 ± 0.86 | -0.45 ± 0.88 |
| 4,228 | Dry | 0.8750 | 0.9219 | 0.9219 | 0.9375 | -0.0469 ± 0.0266 | -0.0469 ± 0.0412 | -0.0625 ± 0.0378 |
| 4,228 | Ice | 0.1798 | 0.2217 | 0.1636 | 0.2033 | -0.0419 ± 0.0214 | +0.0163 ± 0.0169 | -0.0234 ± 0.0208 |
| 4,228 | Slippery | -188.50 | -185.89 | -209.14 | -188.86 | -2.60 ± 8.98 | +20.65 ± 9.05 | +0.36 ± 9.20 |
| 4,228 | Inventory | 41.57 | 41.03 | 42.59 | 41.85 | +0.54 ± 0.76 | -1.02 ± 0.81 | -0.27 ± 0.80 |

At row 2,048, `Budget`, `Frequent`, and `Deferred` have each made 256 calls. In the second panel the halfway point is row 2,114. The first two have made 256 calls there and `Deferred` has made 248. The early comparison against `Deferred` in this panel includes a difference in completed work. `Hand` made 241 and 249 calls at the two midpoints.

### Online Collection Rewards

Sum the rewards of all accepted online transitions, including the last partial episode. On each lake this counts observed goals. These totals measure the cost of learning through interaction. The coverage stream has no comparable trajectory.

| Rows | Task | Budget | Frequent | Deferred | Hand | Budget Minus Frequent | Budget Minus Deferred | Budget Minus Hand |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | Dry | 395.80 | 385.22 | 249.84 | 390.83 | +10.58 ± 7.09 | +145.95 ± 11.00 | +4.97 ± 7.09 |
| 4,096 | Ice | 23.44 | 24.34 | 17.19 | 24.58 | -0.91 ± 1.02 | +6.25 ± 1.17 | -1.14 ± 1.08 |
| 4,096 | Slippery | -13,661.88 | -13,084.89 | -29,308.52 | -13,804.19 | -576.98 ± 169.43 | +15,646.64 ± 298.24 | +142.31 ± 161.71 |
| 4,096 | Inventory | 1,433.95 | 1,456.76 | 513.24 | 1,451.86 | -22.81 ± 22.83 | +920.72 ± 20.83 | -17.91 ± 22.61 |
| 4,228 | Dry | 425.48 | 430.16 | 266.64 | 426.48 | -4.67 ± 6.00 | +158.84 ± 11.03 | -1.00 ± 6.95 |
| 4,228 | Ice | 26.03 | 26.27 | 19.20 | 27.25 | -0.23 ± 1.25 | +6.83 ± 1.13 | -1.22 ± 1.30 |
| 4,228 | Slippery | -14,035.19 | -13,732.00 | -28,984.19 | -14,100.16 | -303.19 ± 161.02 | +14,949.00 ± 228.97 | +64.97 ± 142.88 |
| 4,228 | Inventory | 1,553.89 | 1,549.12 | 585.03 | 1,548.46 | +4.77 ± 17.78 | +968.86 ± 21.50 | +5.43 ± 19.61 |

The [slippery cliff](../../../crates/bench/measurements/index.md#replay-budget) exposes a cost of waiting. On the first panel `Budget` earned 576.98 ± 169.43 less than `Frequent` during training, even though their final expected returns differed by only -0.69 ± 10.20. On [inventory](../../../crates/bench/measurements/index.md#replay-budget), `Budget` earned 920.72 ± 20.83 more than `Deferred` during collection. Their final difference was +0.31 ± 0.70. If acquisition costs matter, check accumulated reward as well as the final policy.

## Draws, Delay, and Runtime

| Rows | Schedule | Distinct | Age | Tail Draws | Online Drain | Online Training | Coverage Training |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | `Budget` | 3,072.53 | 775.08 | 0.00 | 3.37 | 4.52 | 3.85 |
| 4,096 | `Frequent` | 3,048.23 | 768.08 | 0.00 | 3.40 | 4.59 | 3.92 |
| 4,096 | `Deferred` | 3,542.14 | 1,023.19 | 0.00 | 3.31 | 4.26 | 3.87 |
| 4,096 | `Hand` | 3,049.41 | 790.44 | 0.00 | 3.31 | 4.50 | 3.80 |
| 4,228 | `Budget` | 3,163.30 | 784.00 | 0.00 | 3.37 | 4.57 | 3.88 |
| 4,228 | `Frequent` | 3,158.33 | 789.02 | 0.00 | 3.37 | 4.59 | 3.97 |
| 4,228 | `Deferred` | 3,572.64 | 1,024.76 | 0.45 | 3.28 | 4.28 | 3.88 |
| 4,228 | `Hand` | 3,158.62 | 798.90 | 0.00 | 3.31 | 4.56 | 3.87 |

Distinct counts unique accepted row numbers drawn at least once. Age and distinct counts average over the 64 sampling seeds. The same sampling indices apply to all eight task and stream combinations for a schedule and seed. `Deferred` touches more distinct rows while drawing older data on average. On the second panel, 23 of 64 seeds sampled at least one of the final three rows, with 29 such draws in total. These rows released no new work. A delayed learner can sample them with earlier credit because sampling sees the buffer at update time.

The last three columns give median milliseconds across four tasks and 64 seeds in a release build on one AArch64 core with Rust 1.100.1. The four schedules rotate equally through all execution positions. Training includes collection, admission, accounting, a midpoint copy, and updates. Drain time is the subset spent sampling and applying pending work, including the row audit. Model construction, initial setup, final evaluation, and CSV output are outside both timers. Other cores had concurrent work. Small timing differences need an isolated follow-up before any throughput claim.

## Separate Update Timing from the Data It Changes

Does training as soon as each batch is paid for help? In the [second experiment](../../../crates/validation/examples/replay_budget.rs), `Paced` can shorten the release interval once the batch reaches its limit. It waits for at least one batch of observations, then waits `ceil(batch × rows / allowance)` arrivals between releases. Here each release funds one step. `Held` releases exactly the same work but samples only at the original budget window boundaries and at the end. Both continue to sample from the current buffer. Deferral affects which data can be drawn, even with a fixed incoming stream and the same sampling seed.

Use the same four tasks, streams, capacity, and batch limit as above. Each panel uses 64 new consecutive seeds starting at the indicated value. The [paired results](../../../crates/bench/measurements/index.md#replay-budget) include every losing seed. A win or loss requires an absolute difference above `1e-10` in expected final return.

| Panel | First Seed | Arrivals | Allowed Draws | Paced and Held | Budget and Deferred |
| --- | ---: | ---: | ---: | ---: | ---: |
| Aligned | 61,000 | 4,096 | 8,192 | 8,176 | 8,192 |
| Partial | 62,000 | 4,228 | 8,451 | 7,504 | 8,320 |
| Sparse | 63,000 | 4,800 | 1,531 | 1,504 | 1,104 |
| Dense | 64,000 | 4,379 | 17,619 | 17,456 | 16,896 |

Compare `Paced` with `Held` and `Budget` with `Deferred` to hold learner work constant. Comparing `Paced` with `Budget` also changes the number of gradient steps. Across 1,024 online comparisons, `Paced` beat `Held` 404 times and lost 365 times. With coverage the counts were 397 and 365. Keep `from_budget` unchanged. For example, on the aligned slippery cliff, earlier sampling earned 722 ± 150 more reward during collection, yet 35 of 64 final policies did worse. Their mean final change was +46.8 ± 51.8. One standard error describes variation across seeds within that panel.

### Replay Both Learners on Both Streams

The [crossover](../../../crates/validation/examples/replay_budget/crossover.rs) records the stream generated by each learner, including actions and outcomes. Train the other learner on those exact observations with the same replay seed. This gives four scores from a common start. The model evaluates frozen policies after training. Both original scores must match the ordinary runs.

For each stream, subtract the held learner's return from the immediate learner's return. The average of those two differences is the drain effect. Their difference (immediate stream minus held stream) is the interaction. Average the two stream changes at fixed learner in the same way. The two averages sum to the total change. This split shares the interaction equally. It does not estimate the effect of intervening on one online step. Across [4,096 comparisons](../../../crates/bench/measurements/samples.md) (`../../performance/replay-budget/crossover.csv`), the largest absolute residual from either this identity or `Mdp::compare_policies` was below `5.5e-12`. All 2,048 coverage controls reproduced both complete audits, with zero stream effect and zero interaction.

On the sparse slippery cliff at seed 63,059, both learners took 94 steps from 1,504 draws. Each score below is an expectation over 100 transitions.

| Learner | Held Stream | Paced Stream |
| --- | ---: | ---: |
| Held | −222.08 | −385.22 |
| Paced | −233.89 | −1,048.34 |

The change of −826.25 splits into −337.46 from drain timing and −488.79 from the stream. The interaction is −651.31. At start state 36 the new policy chooses right in place of left. It expects 23.59 visits. Each visit now has a one-third chance of a fall and reset, worth 99 less than a normal step. Restoring just the original start action recovers 778.49.

A state contribution weights the old continuation by visits under the new policy. Replacing the action also changes later visits. On the dry lake at seed 63,001, state zero contributes the entire loss of one, yet restoring it alone recovers zero. The new continuation still fails. These two cases are [regression tests](../../../crates/validation/examples/replay_budget/crossover.rs). Across the 365 online losses, restoring the most negative state improved 346 returns and erased 170 deficits. The intervention uses the exact evaluation model and is a diagnostic only.

## Reproduce and Audit

```sh
cargo test --locked --release -p arbolearn-validation --example replay_budget
cargo run --locked --release -p arbolearn-validation --example replay_budget > replay-budget.csv
```

For the second experiment run these extra checks. Only the report uses Python. The [checker](../../../crates/bench/compare/training/replay_cadence.py) requires complete panels and checks every schedule against both its prefix limit and its paired learner.

```sh
cargo run --locked --release -p arbolearn-validation --example replay_budget -- --cadence > cadence.csv
cargo run --locked --release -p arbolearn-validation --example replay_budget -- --crossover > crossover.csv
checker=crates/bench/compare/training/replay_cadence.py
python3 "$checker" < cadence.csv | diff -u docs/performance/replay-budget/cadence.csv -
python3 "$checker" --crossover crossover.csv < cadence.csv | diff -u docs/performance/replay-budget/crossover.csv -
```

The [tests](../../../crates/validation/examples/replay_budget/tests.rs) check actual learner calls, delayed sampling after eviction, independent coverage, repeatable online runs, and undiscounted scoring. The [archived](../../../crates/bench/measurements/index.md#replay-budget) `aligned/` and `partial/` directories split the 4,096 rows by task and collection stream. Every row preserves the halfway and final actions in state order, with `x` for an inactive state. The timing columns can change on a rerun.

The following check compares a new run with the archived rows and computes the primary contrast. Run it from the repository root with the standard Python library.

```python
from csv import DictReader
from pathlib import Path
from statistics import mean, stdev

def read(paths):
    rows = {}
    for path in paths:
        with path.open() as source:
            for r in DictReader(source):
                key = r["panel"], r["task"], r["collection"], int(r["seed"]), r["schedule"]
                assert key not in rows
                assert int(r["draws"]) == int(r["updates"]) * int(r["batch"])
                assert int(r["draws"]) + int(r["unused"]) == int(r["allowance"])
                rows[key] = {k: v for k, v in r.items() if not k.endswith("_ns")}
    return rows

rows = read(Path("docs/performance/replay-budget").glob("*/*.csv"))
assert len(rows) == 4096
assert rows == read([Path("replay-budget.csv")])

def value(i, schedule):
    return float(rows["aligned", "ice", "Online", i, schedule]["final_return"])

d = [value(i, "Budget") - value(i, "Frequent") for i in range(50000, 50064)]
print(mean(d), stdev(d) / 8)
```

For an independent check, propagate probability **forward** for 100 steps using the stored action at each state, adding expected rewards before dropping terminal mass. Across all 8,192 stored policy scores, the largest absolute difference from the Rust evaluator was below `2.3e-11`. A separate replay of the 4,204,544 draws shared across tasks and streams reproduced every distinct count, mean age, and tail count.
