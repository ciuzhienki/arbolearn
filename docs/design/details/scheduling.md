# Where to Spend the Next Backup

Start with one decision and one continuation per successor. A root rule turns action scores into a distribution and a value. Changing which row to update can change the result at a finite budget. Separate two questions.

- Which stored sample should the learner see next?
- Which state of a known model should get a new continuation?

A replay buffer contains observed transitions. A known model supplies the complete distribution for each action, including every chance branch. A large error on one noisy sample can coexist with a small error on its expectation.

## Sample Stored Transitions

[Prioritized experience replay](https://arxiv.org/abs/1511.05952) uses information such as TD error to change the sampling distribution. [Reverb](https://github.com/google-deepmind/reverb) separates sampling, removal, and scheduling across client and server. For a local Rust loop, [`PrioritizedTrainer`](../../../src/rl/training/_priority.rs) keeps the FIFO eviction, warmup, update schedule and retry semantics of `ReplayTrainer`. Keep the uniform trainer when there is no useful priority signal. Its random access costs constant time.

Use [`VisitSampler`](../../../src/root/_visits.rs) to draw repeatedly from a search root or to maintain a changing distribution over slots. The same count law as `Rule::Visits` gives slot `i` probability `n[i] / sum(n)`. A binary indexed tree stores integer sums in `u128`. Selecting a rank or replacing one count takes logarithmic time. Even a unit count after more than 2⁵³ visits retains an interval. Both interfaces [round the integer ratio once](../../../src/root/_samples.rs) to report a probability as `f64`.

Replay takes a positive `NonZeroU64` mass for every retained row. The caller decides how to convert a learning signal into a count. Sample with replacement. For a buffer of `N` rows with total mass `M`, a draw of mass `m` reports `probability = m / M` and `uniform_weight = M / (N * m)`. The trainer rounds each ratio independently. Use the returned weight. For masses 3 and 8, the first row's weight rounds to 1.8333333333333333. Inverting the reported probability after multiplying by two gives 1.8333333333333335.

For exact probabilities `p(i)` and a fixed statistic `f`,

```text
E[uniform_weight * f(i)] = sum_i p(i) f(i) / (N p(i)) = sum_i f(i) / N.
```

This identity requires positive support. A fractional power gives a partial correction. An online table updating between draws also changes the statistic. [`TableLearner::update_weighted`](../../../src/rl/control/_table/_learner.rs) multiplies the learning rate by the supplied factor. Keep the resulting step in range.

Write replacement counts into the feedback slice. Every draw in the batch sees the original distribution. The final replacement wins on a duplicate. For a separate refresh use `set_priority` with an index in the **current** oldest-first order. Eviction shifts these indices. [`update_reanalyzed`](../../../src/rl/training/_reanalysis.rs) also accepts refreshed teacher decisions. Failed updates preserve priorities, the generator state, and pending work. Learners manage their own rollback.

Save `state()` and every `(row, mass)` from `entries()` in order. `PrioritizedTrainer::from_state` restores the same future draws after ring wrap. Unit counts reproduce the uniform trainer with the same schedule and seed.

With [Burn DQN](../../../crates/burn/src/dqn/_weighted.rs), read errors **before** the optimizer step. The errors and the loss use the same forward pass. A repeated draw contributes again. The weighted Huber loss uses the unnormalized correction shown above. All replicas together divide by the number of samples. A zero weight still produces an error for that row. The [braking experiment](../../performance/learning.md#change-which-rows-the-learner-sees) shows what changes when the correction is omitted.

### Charge for Refreshing Predecessors

```sh
cargo run --release --no-default-features --features rl --example key_grid -- --priority-curve
cargo run --release --no-default-features --features rl --example key_grid -- --priority-confirm
```

The [example](../../../examples/key_grid/priority.rs) stores each of the 60 reachable transitions once. Train on batches of 16 with discount 0.95 and learning rate 0.25. Score 100 greedy episodes from the start with seed 817 and a 40-step limit. A mean return of zero means all 100 took the shortest route. This checks the policy from one start. The RMS residual checks the whole table.

After a sampled update, use `1 + min(15, round(8 |target - new Q|))`. The residual method changes only sampled priorities. The largest-change method also recomputes the error of every recorded transition into the state of the largest absolute Q change in that batch. The full method refreshes predecessors of all changed states, once per distinct row per batch.

The exploratory run uses seeds 87100 through 87131 and counts draws. At 1,024 draws, uniform replay solved 4 of 32 seeds. Starting from mass one, the largest-change and full methods each solved 20. They used 164 and 1,902 extra evaluations on average. Counting only draws overstated the benefit of full refresh.

The second run uses seeds 92100 through 92163 with one unit charged for each draw **and** each extra TD target. Reserve the largest possible refresh before starting a whole batch. Unspent budget carries to the next checkpoint. The table reports means at a cap of 1,024 and successful seeds at three caps. All five use the original learning rate without importance correction. Times are median cumulative training times on one [HW1](../../../crates/bench/measurements/hardware.md) core, excluding evaluation.

| Method | Initial Mass | Draws | Refreshes | RMS | Milliseconds | 1,024 | 1,280 | 1,536 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Uniform | 1 | 1,024 | 0 | 0.775 | 0.335 | 7 | 23 | 55 |
| Residual | 16 | 1,024 | 0 | 0.657 | 0.396 | 24 | 52 | 62 |
| Largest change | 1 | 874 | 141 | 0.551 | 0.369 | 22 | 41 | 64 |
| Largest change | 16 | 870 | 143 | 0.582 | 0.367 | 14 | 40 | 63 |
| Full | 16 | 341 | 630 | 1.094 | 0.249 | 1 | 1 | 1 |

At 1,024 the residual method gained 11.22 reward over uniform with paired standard error 3.34. Full refresh lost 7.31 with standard error 2.12. The independent units here are training seeds. This one small deterministic grid gives no guarantee for a larger or stochastic environment.

## Schedule Exact State Backups

The [full sweep](../../../src/rl/mdp/_lookahead.rs) integrates all chance outcomes in model order and calls the root rule at each live state. The same row operation supplies the following schedules. Both accept a warm continuation, ignore terminal entries, cache state priors once, and report the maximum absolute change a full additional sweep would make. Check that residual even when the limit is reached.

- [`Mdp::prioritized_sweeping`](../../../src/rl/mdp/_lookahead/_priority.rs) follows [prioritized sweeping](https://publications.ri.cmu.edu/prioritized-sweeping-reinforcement-learning-with-less-data-and-less-real-time). Set the limit in **individual state updates**. The [tournament](../../../src/root/_tournament.rs) used by [MCTS packet allocation](water-filling.md) picks the largest residual and breaks ties toward the lower index. After each update refresh every distinct predecessor, including the state itself for a self-loop. Residual priorities can increase. The monotonicity argument for allocating a packet of visits applies only to fixed marginal sequences.
- [`Mdp::topological_iteration`](../../../src/rl/mdp/_lookahead/_components.rs) uses the decomposition from [topological value iteration](https://homes.cs.washington.edu/~weld/papers/dai-jair11.pdf). Visit strongly connected components from sinks to sources. A state outside a cycle needs one backup. Set the limit in **synchronous sweeps per cyclic component**. Each finished component supplies a frozen continuation to the next. A later change cannot alter an earlier component's residual because that would require a dependency in the opposite direction.

Both graphs use every legal action and skip zero effective discounts. Counts include initialization and any residual checks. The schedules can return different values before convergence. For a contraction with factor `gamma < 1`, the distance to the fixed point is bounded by `residual / (1 - gamma)` in exact arithmetic. Greedy maximization has this property. A Boltzmann expectation can fail to converge.

### Compare Schedules

```sh
cargo run --release -p arbolearn-bench --example priorities
```

[The benchmark](../../../crates/bench/examples/priorities.rs) rotates the order of three solvers for 15 warm repetitions on one HW1 core. Include building any scheduling data, exclude model construction and use greedy backups at tolerance `1e-10`. Require identical continuations on deterministic chains. Elsewhere check the sum of the two contraction bounds. Times are medians in microseconds.

| Model | Live States | Full Backups | Priority Backups | Component Backups | Full Time | Priority Time | Component Time |
|---|---:|---:|---:|---:|---:|---:|---:|
| Chain | 32 | 1,056 | 63 | 32 | 17.0 | 4.5 | 3.4 |
| Chain | 512 | 262,656 | 1,023 | 512 | 7,941 | 87.6 | 58.6 |
| Chain | 2,048 | 4,196,352 | 4,095 | 2,048 | 154,825 | 369 | 240 |
| Chain with retries | 128 | 23,936 | 35,763 | 1,611 | 889 | 5,593 | 88.9 |
| Mixing, outcomes 2 | 32 | 1,728 | 2,171 | 1,728 | 110 | 195 | 126 |
| Mixing, outcomes 8 | 32 | 1,728 | 7,601 | 1,728 | 181 | 963 | 206 |
| Mixing, outcomes 32 | 32 | 1,728 | 30,624 | 1,728 | 476 | 18,030 | 517 |

The deterministic chains pay one on the final transition. A dense sweep moves that signal one state. A retry adds a 15% self-loop and a discount of 0.98. Each local cycle can settle before passing its value to its predecessor. The mixing models have two actions per state, discount 0.65 and one component. Prefer `iterate` there. Use `prioritized_sweeping` for a tight state-update budget or sparse local changes, and `topological_iteration` for a model with a long chain of dependencies.
