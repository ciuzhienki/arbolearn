# Generalization across Tasks

[The Rust example](../../examples/generalization.rs) tests one sampled search configuration on control, transfer, and games. It compares one root visit with 32. A separate diagnostic integrates the environment's randomness to distinguish a bad draw from a worse policy.

```sh
cargo test --example generalization
scripts/test/regressions
cargo run --release --example generalization
cargo run --release --example generalization -- --held-out --exact
cargo run --release --example generalization -- --held-out --beliefs
cargo run --release --example generalization -- --held-out --timing
```

Omit `--held-out` for development seeds. For the [alpha panel](../alpha/generalization.md) use `--first-seed 1743000`. A custom starting seed needs room for the preceding 32 training seeds and the 32 evaluation seeds. Add `--csv` to the exact or belief command to compare with the archived rows. One [historical centered estimate](../alpha/generalization.md#one-historical-difference) used a second normalization. The timing run excludes both diagnostics and CSV output.

## Controls and Limits

- [Sampled search](../../src/sampled.rs) keeps the library defaults, including UCT exploration $\sqrt{2}$, all legal indexed actions, square-root widening for generated actions, and EXP3-IX on simultaneous turns. Indexed actions enter in a random order. Read out the most visited move, breaking ties by the larger mean and then the first slot. For simultaneous decisions, evaluate the actual mixed strategies.
- Each simulation gets at most 24 primitive transitions. The control tasks end after at most 64 primitive steps. The undiscounted objective uses the task's original reward scale. Forced waits count toward elapsed time. A macro can end partway through its program at either limit. The [control adapter](../../examples/generalization/control.rs) includes remaining time in information keys and checks the duration, visit count, policy mass, and work bound.
- Each budget sees the same reset, live environment, and search seed streams. The three streams are separate. The order of the two runs alternates by seed. A different action or a macro can still change which transitions consume a given draw.
- Development uses 720000 through 720031. The second panel uses 820000 through 820031. Search rules, resource ceilings, actions, scoring and model collection were fixed before running the second panel. The later belief diagnostic reuses both panels. These seeds are now public regression cases. Use fresh seeds for future model selection.
- One visit measures the same planner with very little information. Finite-state oracle values and the hidden information bounds below give separate quality references. No score is averaged across different tasks.

## Second Panel

Means are over 32 pairs. SE is the sample standard deviation of the paired changes divided by $\sqrt{32}$. W/L counts strict improvements and losses. Ties account for the remaining pairs. These are descriptive estimates on small panels with shared tasks and related controls.

| Task | 1 Visit | 32 Visits | Change | SE | W/L |
|---|---:|---:|---:|---:|---:|
| CartPole | 23.094 | 64 | +40.906 | 2.344 | 31/0 |
| Pendulum | -413.785 | -273.647 | +140.137 | 10.295 | 32/0 |
| Sparse corridor | 0.0625 | 0.7813 | +0.7188 | 0.0808 | 23/0 |
| Dry lake | 0 | 0.5313 | +0.5313 | 0.0896 | 17/0 |
| Fitted dry lake | 0 | 0.5313 | +0.5313 | 0.0896 | 17/0 |
| Slippery lake | 0.0313 | 0.0938 | +0.0625 | 0.0625 | 3/1 |
| Fitted slippery lake | 0.0313 | 0.1250 | +0.0938 | 0.0690 | 4/1 |
| Cue hidden | 0.5313 | 0.3750 | -0.1563 | 0.1110 | 4/9 |
| Cue remembered | 0.5313 | 1 | +0.4688 | 0.0896 | 15/0 |
| CliffWalking primitives | -669.469 | -89.219 | +580.250 | 68.737 | 29/2 |
| CliffWalking with transfer | -295.719 | -17.906 | +277.813 | 41.833 | 32/0 |
| Take-away | 0.5000 | 0.8438 | +0.3438 | 0.0964 | 12/1 |
| Public guesser | 0.5813 | 0.5077 | -0.0735 | 0.0772 | 13/19 |
| Private reporter | 0.3438 | 0.5070 | +0.1633 | 0.0612 | 23/9 |

[Task adapters](../../examples/generalization/tasks.rs) plan from public observations. CartPole reconstructs the state from visible float coordinates. Pendulum proposes continuous torques uniformly on $[-2,2]$. The sparse corridor needs eleven advances for its only reward. The lake and cue scores are binary. The [perfect-information game](../../examples/generalization/games.rs) checks the optimal move at eight winnable starts, balanced over both players. The last two rows are the two players' expected utilities in one simultaneous general-sum game.

At **32 visits per root**, the [source skill](../../examples/common/transfer.rs) increased CliffWalking return by 71.313 (SE 9.293), improving all 32 pairs. It came from 16 search trajectories on a stochastic one-row lake with a value-iteration bootstrap. The target adapter supplies the mapping of coordinates and action labels. Adding the skill reduced total real steps from 1,964 to 474, roots from 1,964 to 155 and simulated primitive steps from 1,244,241 to 80,400. The action set and decisions changed. For a separate comparison holding executed primitive actions fixed, see [options and accounting](options.md#measure-work-and-transfer). The [transfer study](details/skill-transfer.md) separately tests how to filter a skill with logged episodes when the new route contains hazards.

## Stochastic Dynamics and Bootstrap Error

The [lake diagnostic](../../examples/generalization/lakes.rs) constructs a known model and, separately, a snapshot estimated only from interaction. The fitted variant knows the declared spaces. Its training seeds are the 32 immediately preceding each panel. A uniform policy collects at least 4,096 rows and continues until all cells and legal pairs are covered. Coverage failure at 65,536 rows is an error. This assumes all declared cells can be reached. Each pair shares one frozen snapshot. The second panel needed 4,096 rows per model on both lakes.

The live run records each chosen action's gap to the best 64-step countdown action at the same remaining time. It also counts searches where no simulated path reached a goal. `--exact` freezes each seed's search draw at every time index, computes the policy at every reachable state for that time, then integrates its value backward under the true transition law. This integrates environmental noise conditional on the planner seeds and fitted snapshot. Only the scoring pass uses the true dynamics in fitted-model experiments.

The table shows the resulting expected returns at 32 visits on the second panel. The direct planning column performs complete expansion under the planner's own model out to 24 steps at every decision. The optimum uses the true model over the entire episode.

| Model | Rollout | Uniform Leaf | Greedy Leaf | Centered | Direct Planning | Optimum |
|---|---:|---:|---:|---:|---:|---:|
| Corridor | 0.78125 | 1 | 1 | 1 | 1 | 1 |
| Dry lake (both models) | 0.53125 | 1 | 1 | 1 | 1 | 1 |
| Slippery, known | 0.03327 | 0.05713 | 0.09116 | 0.30834 | 0.62779 | 0.62954 |
| Slippery, fitted | 0.03392 | 0.05859 | 0.08460 | 0.22393 | 0.48282 | 0.62954 |

- Slippery seed 820013 lost its observed success at the larger budget. With known dynamics its exact probability of success **increased** from 0.02304 to 0.03277. Across both panels every paired seed improved in expectation. Absolute quality remained poor. Of the 257 held-out roots, 141 saw zero simulated goals.
- The uniform and greedy leaf variants replace random continuations with frozen finite-horizon tables. Each uses the same visit cap. [Centered sampling](../../src/rl/mdp/_lookahead.rs) keeps the sampled successor and uses a control variate on the edge reward. For a frozen estimate $V$, model expectation $Q = E[r + dV(s')]$ and effective continuation $d$, the simulated reward becomes $Q - dV(s')$. Bootstrapping with $V$ recovers $Q$ on every draw. A different continuation $W$ contributes the sampled residual $d(W - V)$. This preserves the one-step mean for fixed estimates. Adaptive action choices, return distributions and risk-sensitive objectives can change. Keep the adjusted reward out of real replay and evaluation.
- Centering improved over greedy leaves in all 32 pairs for each slippery model, by 0.21719 (SE 0.00579) with known dynamics and 0.13933 (SE 0.00785) with fitted dynamics. The gap to full expansion remains substantial. Even direct planning lost 0.14497 (SE 0.02348) with the fitted model. This isolates an additional model error. Forecast tables and complete expansion have extra computation costs. These diagnostic controls do not establish a throughput gain.

## Information Limits and Opponent Changes

[Matched hidden-state evaluation](../../examples/generalization/beliefs.rs)
holds the search stream fixed and enumerates the possible hidden bits.

In the cue control, a flash is followed by twelve blank frames before the choice. Without memory, the same visible history is compatible with two equiprobable bits. Every guess has expected accuracy 0.5 under both budgets. With the cue, paired accuracy rises from 0.5 to 1. This explains the observed drop in the blind row without attributing it to planning.

In the simultaneous game, the guesser sees only the public 80/20 prior. The reporter observes the bit, earns 0 for a lie, 0.5 for truth and a further 0.5 for truth with a matching guess. The guesser earns 1 for matching the report. For any fixed reporter with marginal probability $p$ of reporting true, the best public response gets $\max(p,1-p)$. Honesty strictly dominates lying for the reporter, yielding a public best response of 0.8. Actual sampled reporters can report one constant bit and therefore allow a higher public score.

Let $S(a,b)$ score the public strategy at budget $a$ against a private strategy at budget $b$, integrating both hidden bits and both mixed actions. Averaging the change in each strategy over the two possible fixed opponents splits $S(32,32)-S(1,1)$ exactly.

| Second-Panel Public Comparison | Change | SE |
|---|---:|---:|
| Both strategies change | -0.07352 | 0.07719 |
| Guesser contribution | -0.03930 | 0.03863 |
| Reporter contribution | -0.03422 | 0.04142 |
| Honest reporter with both prior directions per seed | +0.02373 | 0.00273 |

The mean best response to the actual reporters falls from 0.92500 to 0.59863. Against honest reporting, balancing both prior directions on each search stream gives 0.50000 then 0.52373. This still leaves a large gap to 0.8. The data provide little evidence that increasing only the guesser's budget hurts. Future comparisons should retain fixed opponents alongside joint scores.

## Regression and Cost

The [development](../../crates/bench/measurements/index.md#general-budget-panels), [held-out](../../crates/bench/measurements/index.md#general-budget-panels) and [alpha](../../crates/bench/measurements/index.md#general-budget-panels) archives contain paired rows for every task and seed. The [replication](../performance/generalization/replication/README.md) adds four blocks of 32 seeds. The [regression test](../../examples/generalization/replay.rs) checks the worst observed loss for each of eight tasks. With the [archived measurements](../../crates/bench/measurements/README.md), `scripts/test/regressions` checks all 3,136 pairs across seven panels, including the 278 former losses. A remaining loss must preserve both the larger budget's score and the paired gap within floating-point rounding error. The [development](../../crates/bench/measurements/index.md#general-budget-panels) and [held-out belief rows](../../crates/bench/measurements/index.md#general-budget-panels) retain the matched diagnostics. Their tests check the information bounds and exact decomposition independently.

One release run on a shared AArch64 CPU, pinned to one core, measured these 32-visit held-out costs. Times in milliseconds cover each seed's full evaluation, including adapter and live-step work. Model fitting, construction of reference tables and exact policy integration are excluded. Episodes have different lengths. Throughput divides total work by total time.

| Task | Median | P95 | Roots per Second | Simulated Steps per Second |
|---|---:|---:|---:|---:|
| CartPole | 4.128 | 4.179 | 15,488 | 8,557,842 |
| Pendulum | 5.018 | 5.335 | 12,670 | 7,982,220 |
| CliffWalking primitives | 6.803 | 6.886 | 9,333 | 5,912,643 |
| CliffWalking with transfer | 0.268 | 1.935 | 11,184 | 5,801,187 |

Transferring the skill mainly saves work by reducing the number of roots. The timings describe these examples on one host. They do not compare backends, memory use, or accelerator performance.
