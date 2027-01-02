# Full Correction for Prioritized Replay

On slippery CliffWalking the table learner rejected a batch in 30 of 64 runs with full importance correction, even with priorities capped at 16. Mixing uniform draws into the proposal at the learner's base rate prevented all such rejections. **Keep this as a validation experiment.** The mixed proposal gave no consistent improvement in final return across tasks.

## Bound Each Update

For a pool of `N` transitions, let `m` be the selected row's priority, `M` the sum of priorities, and `p = m/M`. The [ordered table learner](../../../src/rl/control/_table/_learner.rs) requires an effective rate in `(0, 1]`. Full correction under `p` gives a rate of `a/(Np)`. At base rate `a = 1/4`, two priorities of 1 and 15 give the rare row a rate of 2.

The [experiment](../../../crates/validation/examples/replay_budget/priority.rs) draws uniformly with probability `a` and by priority otherwise. The combined probability is `q = a/N + (1-a)p`. Using weight `w = 1/(Nq)` gives

```text
a w = M / (M + 3 N m) ≤ 1
```

The implementation forms the integer denominator before dividing, then scales by four to supply the weight. Rounding can make the numerator and denominator equal while preserving their order. For a fixed set of row increments, `q w = 1/N` recovers the uniform mean conditional on the current table and frozen priorities. Later table values, priorities and policies can still diverge.

## Matched Pools

Each seed supplies the same 2,048 [coverage rows](../../../crates/validation/examples/replay_budget/tasks.rs) to all five methods. Each pass shuffles the legal state and action pairs and samples one successor per pair. This requires access to arbitrary states. The test isolates replay with fixed data and does not assess online collection.

Start with a zero table and unit priorities. Freeze the masses for 16 independent draws with replacement. Apply one-step greedy Q-learning in draw order at discount 0.97. On success update the masses in that order, so the last replacement wins on a repeated row. The [key grid rule](../../../examples/key_grid/priority.rs) caps `1 + round(8 × |target − value after the update|)` at 16.

| Method | Draw Probability | Weight | Priority |
|---|---|---|---|
| Uniform | 1/N | 1 | Constant |
| SqrtCap | p | 1/√(Np) | Capped |
| FullCap | p | 1/(Np) | Capped |
| MixCap | q | 1/(Nq) | Capped |
| MixRaw | q | 1/(Nq) | Same residual scale without the ceiling |

Evaluate the frozen greedy policy after 256 and 512 batches by propagating probabilities for 100 steps in the original model with discount one. Stop at 512 batches or the first rate rejection. The rejected batch leaves the table unchanged. FullCap stopped early on 16 main and 14 fresh cliff seeds. All other fits completed. Seed 184716 failed on its last batch at a rate of `1 + 1/8192`. Seed 183722 failed after 484 batches at `1 + 46/8192`. The largest attempted rates for MixCap and MixRaw were 0.6551 and 0.9257.

## Policy Quality

Each cell gives a paired difference in final return and one sample standard error over 32 seeds. Higher is better. The main panel uses seeds 183701 through 183732 and the fresh panel uses 184701 through 184732. Compare only runs with equal work. Every method scored one on dry FrozenLake.

| Task | Panel | MixCap − Uniform | MixCap − SqrtCap | MixRaw − MixCap | MixRaw − Uniform |
|---|---|---:|---:|---:|---:|
| Icy lake | Main | +0.0650 ± 0.0448 | −0.0249 ± 0.0466 | 0 ± 0 | +0.0650 ± 0.0448 |
| Icy lake | Fresh | +0.0784 ± 0.0466 | −0.0800 ± 0.0475 | 0 ± 0 | +0.0784 ± 0.0466 |
| Slippery cliff | Main | +2.92 ± 13.20 | +4.84 ± 8.89 | −11.32 ± 8.71 | −8.40 ± 13.51 |
| Slippery cliff | Fresh | +14.20 ± 14.09 | +7.03 ± 11.23 | −18.15 ± 11.13 | −3.95 ± 18.19 |
| Inventory | Main | −1.06 ± 1.24 | −1.10 ± 1.31 | +0.04 ± 1.39 | −1.03 ± 1.29 |
| Inventory | Fresh | −2.30 ± 1.21 | +1.15 ± 1.45 | −1.60 ± 1.51 | −3.90 ± 1.55 |

Removing the cap keeps the priority scale dependent on reward units. Absolute rewards reached 1 on the lakes, 4.2 in inventory and 100 on the cliff. No lake update exceeded the cap. On the cliff, the largest uncapped mass reached 850. On fresh seed 184706, MixRaw scored −398.19 against −96.70 for MixCap. Across fresh cliff seeds, the mean weight fraction `sum(w)² / (draws × sum(w²))` fell from 0.657 to 0.340. This measures weight concentration and ignores correlations among samples.

## Reproduce

```sh
cargo test --locked -p arbolearn-validation --example replay_budget priority::tests
cargo run --locked --release -p arbolearn-validation --example replay_budget -- --priority-floor > priority-floor.csv
```

The CSV retains all 1,280 fits. Match by panel, task, and seed. For `invalid_rate`, `return` is the last committed policy's score and `max_rate_tried` includes the rejected batch. The other training statistics count committed draws only.
