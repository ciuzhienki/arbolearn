# When Fresh Predictions Miss a Useful Target Update

**Keep this error-based refresh rule experimental.** One-step prediction accuracy on fresh data missed useful copies of the target critic. In the [paired runs](../../../crates/bench/measurements/index.md#replay-budget), refreshing on lower error used 2,833 fewer copies than copying at every replay window. It required 345,295 extra successor queries and 1,048,576 current-action lookups. Each successor query scores both tables over the legal actions. That works out to 122 queries and 370 lookups per saved copy. The cost in seconds depends on the model and hardware.

## A Two-Step Failure

At the start, action 0 stops for zero. Action 1 moves to a state with a single action that pays one. Start both tables at zero. Train first on the reward, then on the transition to that reward. Each window holds one sample. After one update at rate 0.2 the online successor value is 0.2. The target still gives zero.

Both tables predict zero for the new action at the start. Their squared errors match for **any** common label. Keeping the old target leaves the start values tied, so the first legal action wins and the return is zero. Copying the critic gives the second action a value of `0.2 × 0.97 × 0.2 = 0.0388`. It now wins and earns one. The [regression](../../../crates/validation/examples/replay_budget/target.rs) uses the same replay trainer and table learner as the larger comparison.

## Test the Timing

Fresh compares the two tables before learning from each window of 64 arrivals. For unequal predictions, the online table selects greedy actions, splitting ties equally. The old critic evaluates them. With old and online predictions `a` and `b`, the paired reduction in squared error against that common one-step return `y` is `(b − a)((y − a) + (y − b))`. Copy the pre-update online table only if the sum is positive. The target holds throughout each batch.

Each seed supplies 4,096 arrivals and 512 updates of 16 draws from a 2,048-row FIFO. Learn with rate 0.2 and discount 0.97. Coverage shuffles legal state and action pairs. Online uses epsilon 0.15 and may change its data when the policy changes. Evaluate the greedy policy with first tie breaking for 100 steps using the exact model and discount one after training.

Window copies 63 times, Batch 511, and Frozen never. All skip the initial empty snapshot. Swap exchanges the Fresh copy masks of adjacent seeds. This preserves the total work within each pair. We then added Even to isolate timing at the same copy count per seed. For C observed copies it makes the nearest integer to `i × C / 63` cumulative copies by window i, numbered 0 through 63. Both controls need another run.

Each difference below is Fresh minus the named control in task return units. Swap averages eight adjacent seed pairs. Other comparisons use 16 paired seeds. Keep conclusions exploratory across these eight settings.

| Task | Stream | Fresh | Δ Window | Δ Swap | Δ Even | Median Δ Even |
|---|---|---:|---:|---:|---:|---:|
| Dry lake | Coverage | 1 | 0 | 0 | 0 | 0 |
| Dry lake | Online | 0.938 | −0.063 | 0 | 0 | 0 |
| Icy lake | Coverage | 0.295 | −0.135 | 0.008 | −0.016 | −0.015 |
| Icy lake | Online | 0.163 | −0.170 | 0.028 | −0.053 | −0.035 |
| Slippery cliff | Coverage | −94.628 | 3.030 | 3.203 | 3.263 | 0.644 |
| Slippery cliff | Online | −150.020 | 10.651 | 8.952 | 201.869 | −3.873 |
| Inventory | Coverage | 40.219 | 0.400 | −3.002 | −0.181 | 0 |
| Inventory | Online | 43.139 | −1.007 | −2.514 | −1.153 | −0.413 |

On dry lake online seed 3817013, Fresh saw 60 ties, copied four times and scored zero against Window's one. On icy lake coverage seed 3817005, 3,583 unequal predictions still gave 0.104 against Window's 0.730. More labels cannot by themselves ensure a useful copy.

On the slippery cliff, Fresh and Even each won eight online seeds. Seed 3817005 dominates the mean. Both copied 40 times. Even chose down at the bottom-left start. The [three equally likely outcomes](../../../crates/envs/src/grid.rs) hit a wall twice or fall off the cliff once. All return to the same state. The expected 100-step return is `−100 × (1 + 1 + 100) / 3 = −3400`. Fresh earned −117.74. The table retains this failure.

## Reproduce

```sh
cargo test --locked --release -p arbolearn-validation --example replay_budget target::
cargo test --locked --release -p arbolearn-validation --example replay_budget target_refresh_ledger \
  -- --ignored --nocapture --test-threads=1 |
  awk '/^task,mode,seed,arm,|^(dry|ice|slippery|inventory),/' > refresh.csv
```

The 768 raw rows include observation counts, costs, halfway and final returns, and the final policy. The archive groups each seed's six final returns and keeps the Fresh copy count, unequal prediction count, live successor evaluations, tied windows, and copy mask.
