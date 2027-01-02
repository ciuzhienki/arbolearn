# Continuous Control and Search Budgets

The [same proposal interface](../../design/continuous.md) supports a one-level sweep, a widening tree, and a fixed menu. The experiments below separate three questions. Does the tree agree with an existing solver? Does a wider choice improve a complete episode? Can a learned actor benefit after search is removed?

## Compare with MCTS.jl

The [Julia harness](../../../crates/bench/compare/julia/dpw.jl) calls the installed [MCTS.jl double progressive widening solver](https://juliapomdp.github.io/MCTS.jl/latest/dpw/) and checks the [Rust implementation](../../../crates/bench/examples/dpw.rs) before timing. Use Julia 1.11.7 with MCTS 0.5.7 and `POMDPs` 1.0.0. The Rust build here used 1.100.1. The Julia command installs its dependencies in a temporary project.

```sh
cargo build --locked --release -p arbolearn-bench --example dpw
julia --threads=1 --startup-file=no -e '
    using Pkg
    Pkg.activate(temp=true)
    Pkg.add([PackageSpec(name="MCTS", version="0.5.7"),
             PackageSpec(name="POMDPs", version="1.0.0")])
    include("crates/bench/compare/julia/dpw.jl")
' target/release/examples/dpw
```

The task has six steps, action `a` in `[-1, 1]`, dynamics `x' = 0.5 x + a + noise`, reward `−(x² + 0.125 a²)`, and discount 0.95. Initial states are the midpoints of 256 equal bins on `[-1, 1]`. Noise is zero or independent uniform on `[-0.125, 0.125]`. Both solvers use zero leaf values, zero initial counts, UCT coefficient 0.5, no repeat checks, and uniform action proposals. Widening uses the square root of visits for actions and, with noise, for outcomes. Deterministic slots reuse one transition. We use fresh trees, separate proposal and transition streams, and identical random draws across languages.

For **2,048 paired roots**, every slot's action and count, the simulator call count, and the highest-mean recommendation agreed. Maximum absolute Q difference was zero with a tolerance of `2e-12`. The Julia solver selects by mean. The Rust planner defaults to visits. We explicitly compare both on the same evidence.

| Noise | Visits | Julia | Rust | Median Paired Ratio | Regret by Mean | By Visits | Best in Sample |
|---|---:|---:|---:|---:|---:|---:|---:|
| None | 16 | 20.77 | 5.90 | 4.26 | 0.10631 | 0.10257 | 0.08285 |
| None | 64 | 73.78 | 21.86 | 3.85 | 0.04101 | 0.04169 | 0.02122 |
| None | 256 | 195.32 | 75.81 | 2.57 | 0.02822 | 0.02946 | 0.00836 |
| None | 1,024 | 910.32 | 496.61 | 1.94 | 0.01704 | 0.01739 | 0.00218 |
| Uniform | 16 | 13.72 | 3.12 | 4.49 | 0.08665 | 0.09038 | 0.08071 |
| Uniform | 64 | 40.78 | 13.50 | 3.02 | 0.02577 | 0.02761 | 0.02249 |
| Uniform | 256 | 188.14 | 88.59 | 2.36 | 0.01320 | 0.01375 | 0.00720 |
| Uniform | 1,024 | 696.69 | 403.17 | 1.79 | 0.00859 | 0.00854 | 0.00183 |

One CPU, one thread per solver. Times in microseconds per root are medians of nine warmed pairs with alternating order, excluding process startup, compilation, and validation. The ratio is the median of Julia time divided by Rust time within pairs. Rust finished first in all nine pairs in each cell. Noisy runs can be cheaper because a new outcome ends a simulation at a shallower depth. Each simulation here requests one new sample. The result applies to this scalar simulator and data layout.

Regret measures only the choice of first action assuming optimal later control. Start at `p = 0` and update `z = 0.95 p`, `p = 1 + 0.25 z × 0.125 / (0.125 + z)` five times. For `w = 0.125 + 0.95 p` the optimal action is `−0.5 × 0.95 p x / w`. Completing the square gives regret `w (a − a_opt)²`. Later optimal actions remain in bounds and independent zero-mean noise adds the same expected cost for every first action. The last column uses the best possible choice among the proposals. With no noise and 1,024 visits, a large part of the remaining error comes from ranking actions already available. Mean and visits disagree on 60 of those 256 roots.

## Why a Wider Sweep Can Lose

Run [Pendulum](../../../examples/continuous.rs) in release mode. The measurements here used an AArch64 CPU. Each fit trains five controller weights by cross-entropy search, with 48 candidates per generation, six elites, a deviation floor of 0.04, twelve generations, and four episodes per candidate. The controller sees cosine, sine, and angular velocity. Slot zero always includes its torque. The remaining slots draw uniformly from the full range half the time. Otherwise they move 20% from the controller's torque toward a uniform draw.

```sh
cargo run --release --example continuous -- --show 37 3791 32
cargo run --release --example continuous -- --confirm
cargo run --release --example continuous -- --validation
```

`--show` includes depth-eight trees and a one-level comparison. Square-root widening at 8, 32, and 128 visits opens 3, 6, and 12 slots. The paired studies use **sweeps with 6 and 12 actual model evaluations at the root**. Both take the highest predicted return. Each draw gets a step and H further controller steps at discount 0.99 unless indicated. The real score is the undiscounted sum over 200 steps. The wider sweep uses more simulation work. Its candidates start with the smaller sweep's entire list at any common state with the same draw stream.

The first study uses fit seeds 1200 through 1215. Validation uses 1300 through 1315. Each fit uses 64 common starts from `Rng::new(98_000 + seed).next_u64()`. The standard error uses the 16 paired differences between fit means. The last two columns count fits with positive change and episodes where the larger sweep lost over 50 points. Keep these counts alongside the means.

| Fits | H | Six | Twelve | Change | Standard Error | Better / 16 | Losses / 1,024 |
|---|---:|---:|---:|---:|---:|---:|---:|
| First | 24 | −170.87 | −194.98 | −24.11 | 8.18 | 2 | 47 |
| First | 48 | −162.86 | −161.45 | +1.41 | 0.65 | 12 | 6 |
| First | 96 | −163.83 | −162.17 | +1.66 | 0.49 | 14 | 4 |
| First, γ = 1 | 48 | −181.18 | −188.52 | −7.35 | 6.77 | 8 | 17 |
| Validation | 24 | −166.66 | −183.14 | −16.48 | 8.00 | 6 | 28 |
| Validation | 48 | −161.77 | −158.87 | +2.89 | 0.45 | 16 | 2 |
| Validation | 96 | −163.16 | −161.43 | +1.73 | 0.40 | 15 | 3 |
| Validation, early stop | 96 | −163.16 | −161.43 | +1.73 | 0.40 | 15 | 3 |
| Validation, early stop | 200 | −163.04 | −161.32 | +1.72 | 0.36 | 15 | 3 |

The task-specific early stop ends the simulated tail when one step costs less than `1e-5`. At H = 96 the paired validation run took 6.47 s with this approximation and 24.76 s without it. Mean changes were +1.73066 and +1.73070 respectively. A small current cost cannot guarantee a small future cost.

### Attribute Each Lost Point

The [audit](../../../examples/continuous/audit.rs) replays the larger policy. At every visited state it verifies the common candidate prefix, equal future random streams, and that the predicted maximum never falls. Let `V6(t, s)` be the exact remaining real return of the smaller policy using those future random draws. For an edge taken by the larger policy accumulate `r + V6(t+1, s') − V6(t, s)` with `Backup::shaped`. The terms cancel across the episode, leaving the exact score difference. A shared action contributes zero. The audit asserts agreement to `1e-8`.

At each changed action compare the difference between two Q estimates. First use the planner, then remove observation rounding at the simulated transition, replace the fixed lookahead by the true time remaining, remove discounting, and finally replace the controller continuation with `V6`. These increments telescope too. Their individual sizes depend on intervention order.

```sh
cargo run --release --example continuous -- --audit 1214 12600445697235193031 64 24 0.99 46
cargo run --release --example continuous -- --audit 1214 12600445697235193031 64 96 0.99 46
cargo run --release --example continuous -- --audit 1313 10639632115861140855 64 96 0.99 50
cargo run --release --example continuous -- --audit 1313 10639632115861140855 64 200 0.99 50
cargo run --release --example continuous -- --audit 1313 10639632115861140855 64 96 1 50
```

- **Failed swing.** At seed 1214, episode 46, H = 24, the wider policy changed 114 decisions and fell from −363.24 to −1,962.64. It never reached the upright region. The local predicted improvements sum to +29.10. Rounding accounts for less than 0.001. The horizon contributes −105.05, discounting +22.36, and changing the continuation −1,545.82. They sum to −1,599.41 before rounding. At H = 48 the difference was −0.29. At H = 96 the wider policy reached upright at step 56 and gained 6.22.
- **A different future.** At seed 1313, episode 50, H = 96, the score still fell from −227.84 to −350.34. At step 11, torque changed from 1.92274 to 1.73602. The gain predicted for that switch was +0.013743. The same calculation with full state precision gave +0.013748, as did discounting all remaining controller steps. Even the undiscounted controller favored it by +0.071614. Continuing with the actual smaller planner valued that switch at **−124.019374**. H = 200 gave the same failure. With γ = 1 the two trajectories changed and the difference became +6.76. The first study shows that changing γ alone can also hurt.

The new draws let the planner exploit an error in the assumed continuation. Merely improving simulator precision or expanding the fixed horizon cannot fix all such cases. A new search after each move needs a policy value that accounts for subsequent searches, or a way to keep a good continuation available.

### Keep a Complete Path

```sh
cargo run --release --example continuous -- --fortify
```

The [retained path experiment](../../../examples/continuous/fortify.rs) uses H = 96 with the early stop for proposals. For scoring it has extra information, the true unrounded state, exact deterministic dynamics, and the original remaining deadline. It seeds [`RolloutPlan`](../../design/continuous.md#preserve-a-known-path) with one or two complete trajectories. At each move it compares the saved suffix to a new first move from the larger planner followed by the controller to the end.

| Saved Initially | Mean Baseline | Mean with Replacements | Better Than Baseline | Below Ordinary Twelve | Extra Steps per Episode |
|---|---:|---:|---:|---:|---:|
| Six | −163.16171 | −162.57620 | 1,000 | 524 | 20,300 |
| Better path of six and twelve | −160.92325 | −160.86423 | 868 | 0 | 20,500 |

All 1,024 validation episodes met or exceeded the initial baseline in both cases. Ordinary twelve alone averaged −161.43105. Retaining only six protects against a particular loss but can discard gains from twelve. Scoring both initial paths already captures most of the improvement in the second row. Extra steps count exact trajectory scoring in addition to all proposal searches. This is a diagnostic and an option for exact planning. It requires more information and computation than acting directly from observations.

## When More Proposals Reward Luck

The [repeated proposal example](../../../examples/repeated.rs) has one decision and two physical actions. Draw each with probability one half. Action A pays 10 or 0 with equal probability. B always pays 6. Every proposal gets a fresh sample and the root uses the greedy rule. There is no leaf model, deeper return, halving round, or approximation of the dynamics.

```sh
cargo run --release --example repeated
```

The same 8,192 seeds supply every budget. Both readouts see identical samples. A label is the value reported by the teacher on its own samples. Fresh reward is the expected payoff of its chosen distribution on an independent transition. It is exactly `6 - P(play A)` for any policy on these two actions. The final column integrates over all possible draws.

| Visits | Slot Label | Fresh Reward | Pooled Label | Fresh after Pooling | Exact after Pooling |
|---:|---:|---:|---:|---:|---:|
| 1 | 5.5051 | 5.5009 | 5.5051 | 5.5009 | 5.5000 |
| 4 | 8.7258 | 5.3066 | 7.0269 | 5.5870 | 5.5938 |
| 16 | 9.9517 | 5.0121 | 6.3423 | 5.6988 | 5.7062 |
| 32 | 9.9990 | 5.0002 | 6.1629 | 5.7773 | 5.7835 |
| 128 | 10.0000 | 5.0000 | 6.0153 | 5.9426 | 5.9444 |
| 512 | 10.0000 | 5.0000 | 6.0000 | 5.9993 | 5.9993 |

With independent slots A wins whenever at least one A pays 10, or every slot is an A that pays zero. These events are disjoint. For `n` proposals their combined probability is `1 - (3/4)^n + (1/4)^n`. More trials make a lucky draw nearly certain. The reported value approaches 10 while the chosen action earns 5 on average.

[Pooling](../../design/continuous.md#repeated-proposals-for-one-action) first averages every draw of each action. Let `K` count proposals for A and `J` count its high payoffs. Both `K` given `n` and `J` given `K` are fair binomial draws. For `0 < K < n`, A wins if `5J > 3K` and gets half the mass at equality. With no A it cannot win. With no B it always wins. The example uses Pascal's recurrence to sum these probabilities and checks both readouts. At 512 visits the exact pooled reward is 5.9993.

This isolates a reason for worse decisions at higher budgets. It depends on sampling the same physical action more than once. The [earlier continuous task](#why-a-wider-sweep-can-lose) and [chance allocation study](chance.md) need separate diagnoses.

## Allocate Episodes to Controller Proposals

In the [population experiment](../../../examples/continuous/population.rs) a root action is a complete five-weight pendulum controller. One outcome costs one 200-step episode. Each of 12 generations draws 48 proposals from a diagonal Gaussian and spends 192 episodes on them. [`RootSchedule`](../../design/continuous.md#compare-candidates-on-the-same-scenarios) determines the initial rounds and the simulator seeds. The optimizer weights the six highest mean returns with `Rule::Elite(6)` and fits the next Gaussian from that root. Its minimum deviation is 0.04.

```sh
cargo run --locked --release --example continuous -- --population 1600 16
cargo run --locked --release --example continuous -- --population 1700 16
cargo run --locked --release --example continuous -- --population 2000 128
```

The two short runs test the design. The table uses **128 separate fit seeds** from 2000 through 2127 on an Arm CPU. Independent starts pair reset `k` of a given slot across schedules. Shared starts also pair it across slots. Each fit checks that all methods start from identical proposals. Later populations can diverge.

To check the first decision, evaluate all 48 initial controllers on 64 fresh common starts. The **gap** is the mean of the best six on this probe minus the probe mean of the six chosen during training. Smaller is better. This finite reference can itself favor lucky controllers. Training never sees the probe. The final score evaluates the fitted center on another 64 fresh starts. Its change and standard error use paired differences between fits relative to equal visits with independent starts. Wins also count fits.

| Starts | Initial Rounds | Remaining Visits | Slots with One Episode | Most Episodes per Slot | First Gap | Final Score | Change ± SE | Wins |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| Independent | 4 | None | 0 | 4 | 51.84 | −196.12 | 0 | n/a |
| Shared | 4 | None | 0 | 4 | 17.13 | −187.07 | +9.05 ± 3.80 | 79 |
| Independent | 1 | UCT | 29.98 | 68.40 | 105.90 | −195.03 | +1.09 ± 3.48 | 62 |
| Independent | 1 | Scaled UCT | 8.81 | 22.72 | 82.53 | −192.46 | +3.66 ± 3.15 | 66 |
| Independent | 2 | UCT | 0 | 44.93 | 106.07 | −192.59 | +3.52 ± 3.46 | 67 |
| Independent | 2 | Scaled UCT | 0 | 17.80 | 88.60 | −188.09 | +8.03 ± 3.22 | 76 |
| Shared | 1 | Scaled UCT | 8.68 | 20.56 | 34.14 | −182.94 | +13.18 ± 3.71 | 80 |
| Shared | 2 | Scaled UCT | 0 | 15.57 | 35.45 | −183.16 | +12.96 ± 3.48 | 89 |

Running the same three commands with the full tree and again with batched equal rounds produced identical printed statistics in all 24 rows. The episode counts average over generations and fits. UCT adds an exploration bonus with coefficient √2 to an entire episode return. Multiplying that coefficient by 200 puts the comparison on the scale of mean reward per step. This reduces concentration. Enforcing two visits alone leaves a large gap. Even with no adaptive allocation, sharing starts cuts the first gap by 34.71 ± 5.69. That comparison isolates the noise in ranking several controllers on different starts.

Final training is less predictable. With independent starts the two short runs gave changes of −9.20 and +3.00 for ordinary UCT. The larger run found little evidence for a final advantage from that switch. The two shared, scaled schedules finish close together. The small difference between their means gives no basis for preferring one. These comparisons hold the episode budget fixed. They do not establish a monotonic relation between return and search budget.

### Spend Equal Rounds on Successively Smaller Sets

Run the same command with `--population 2000 128` and `--population 9200 128` to compare [sequential halving](../../design/continuous.md#eliminate-candidates-between-rounds) with the previous controls. The second range gives a separate check on 128 more fits. The first phase gives every slot one or two episodes. Halve twice, leaving twelve candidates for the final six places. Starting with one episode gives the finalists eleven visits in total. Starting with two gives them eight. The final scores come from disjoint test episodes with paired starts. Each difference below uses the equal-allocation, shared-start control from the same fits.

| First Seed | Allocation | First Gap | Test Score | Change ± Paired SE |
|---|---|---:|---:|---:|
| 2000 | Shared, four rounds | 17.13 | −187.07 | 0 |
| 2000 | Independent, halve after one | 15.62 | −181.43 | +5.64 ± 3.52 |
| 2000 | Shared, halve after one | 8.94 | −177.78 | +9.29 ± 2.81 |
| 2000 | Shared, halve after two | 11.24 | −176.47 | +10.60 ± 2.75 |
| 9200 | Shared, four rounds | 18.61 | −187.47 | 0 |
| 9200 | Independent, halve after one | 12.50 | −180.57 | +6.90 ± 3.68 |
| 9200 | Shared, halve after one | 6.45 | −177.90 | +9.57 ± 3.22 |
| 9200 | Shared, halve after two | 9.07 | −179.09 | +8.38 ± 3.34 |

First-stage selection benefited from sharing starts and reserving fresh comparisons for a smaller set. With one initial round the first gap fell by 8.20 ± 2.59 and 12.16 ± 2.79 relative to equal shared rounds. This did not decide the ordering at the end of training. The two shared halving schedules traded places, and shared scaled UCT with one initial round also reached −178.03 in the second range. These results support offering a choice of allocation at a fixed cost.

### Cross the Proposal and Scenario Streams

The [one-step root](../../../examples/continuous/population/generations.rs) can run these comparisons without storing a tree. Each fit uses 48 proposals, six elites, 12 generations of 192 episodes each and 64 fresh episodes for evaluation. Equal allocation gives every proposal four shared episodes. Sequential halving gives all 48 proposals one episode, the best 24 two more episodes and the best 12 another eight. Both spend 2,304 training episodes per fit. Within each proposal method, both allocations start from the same population. Their proposals can diverge after the first update.

```sh
cargo test --locked --release --lib sampled::_schedule::halving::batch::tests
cargo test --locked --release --example continuous population::generations::
cargo build --locked --release --example continuous
runner="${CARGO_TARGET_DIR:-target}/release/examples/continuous"
"$runner" --generations 19300 64
"$runner" --generation-streams 19300 64
"$runner" --generation-streams 29000 256
"$runner" --generation-streams 31200 768
```

`--generations 19300 64` gave a reversal. Equal allocation scored −180.73. Halving after one episode with 12 finalists scored −183.99, a change of −3.26 ± 3.50. Only 27 of the 64 fits improved. This run used the [population from the optimizer](../../../src/rl/evolution/_halving.rs) and a separate evaluation seed. It remains a useful failure case.

`--generation-streams` crosses two ways to generate proposals with two ways to generate common starts. Optimizer proposals come from one stream. Slot proposals come from one stream per candidate, as in the sampled tree. Phase starts use one seed per elimination phase. Indexed starts assign a scenario to each visit number, so changing the phase boundaries preserves the common draws.

#### How a Proposal Entered Its Own Evaluation

The original **Slot × Phase** experiment restarted the simulator from the same seed used to generate the proposals. [`HalvingRoot::try_draw`](../../../src/sampled/_schedule/halving/batch.rs) reserved the first fork of that generator for simulation and gave the next forks to proposal slots 0, 1, and 2. [`Runner`](../../../src/rl/_runner.rs) took one fork per episode. Under equal allocation the second, third and fourth episodes therefore replayed the streams of those three proposals.

The overlap reached the task. The runner consumes two words before [Pendulum resets](../../../crates/envs/src/classic.rs). The next two uniforms determine the initial angle and angular velocity. Those same uniforms generated the third and fourth Gaussian weight perturbations of the corresponding proposal. Halving starts with only one episode and advances the phase seed before the next evaluation. The overlap therefore affected the equal-allocation control. It cannot explain the loss in `--generations`, which uses a different proposal stream.

The table records the **original runs**. Each entry is the held-out change for halving relative to equal allocation, averaged over paired fits ± one standard error. To replay these rows in an isolated copy, set the first phase seed in `try_draw` to the incoming search seed. Leave the proposal draws and indexed scenarios unchanged. The [stream regression](../../../src/sampled/_schedule/halving/batch/tests.rs) detects that reuse.

| Proposals | Starts | 64 Fits | 256 Fits | 768 Fits |
|---|---|---:|---:|---:|
| Optimizer | Phase | −3.26 ± 3.50 | +6.21 ± 2.32 | +6.08 ± 1.31 |
| Slot | Phase | +3.48 ± 3.98 | +7.91 ± 2.39 | +6.76 ± 1.24 |
| Optimizer | Visit index | +0.11 ± 4.64 | +10.32 ± 2.53 | +8.23 ± 1.34 |
| Slot | Visit index | +4.88 ± 4.38 | +7.48 ± 2.21 | +9.07 ± 1.38 |

The original four-cell averages were +1.30 ± 2.15, +7.98 ± 1.32 and +7.54 ± 0.69. The largest panel gave a slot effect of +0.76 ± 1.25 and an indexing effect of +2.23 ± 1.36. All five summaries include the affected control. The indexed slot result remains informative on its own. Only 469 of 768 fits improved despite the positive average.

#### Pair the Starts after Separating the Streams

`try_draw` now takes the first phase seed from the simulator stream. [The crossed experiment](../../../examples/continuous/population/generations.rs) scores both populations on the same slot requests, checking that the two schedules agree on the first visit, scenario indices, and episode count before scoring. This changes the phase starts in **both** proposal methods. The two indexed comparisons retain their original random streams. Any change in the phase results also includes the effect of drawing new training starts.

The **corrected runs** used the same three ranges of fit seeds on an AArch64 CPU. Across all 1,088 seeds, all 4,352 indexed scores reproduced exactly. All 4,352 phase scores changed. Each fit supplies one held-out difference per cell, halving minus equal allocation. For the final row average those four differences within each seed. Each standard error is the sample standard deviation across seeds divided by the square root of the number of fits.

| Proposals | Starts | 64 Fits | 256 Fits | 768 Fits |
|---|---|---:|---:|---:|
| Optimizer | Phase | +11.75 ± 5.26 | +8.12 ± 2.36 | +10.15 ± 1.39 |
| Slot | Phase | +13.34 ± 5.34 | +4.71 ± 2.09 | +7.08 ± 1.40 |
| Optimizer | Visit index | +0.11 ± 4.64 | +10.32 ± 2.53 | +8.23 ± 1.34 |
| Slot | Visit index | +4.88 ± 4.38 | +7.48 ± 2.21 | +9.07 ± 1.38 |
| Both | Within-seed average | +7.52 ± 2.61 | +7.66 ± 1.26 | +8.63 ± 0.72 |

In the largest panel the Slot × Phase gain changed by +0.32 ± 1.86 between paired runs. The Optimizer × Phase gain changed by +4.07 ± 1.86 even though its proposals had no overlap. The change of sign on the first 64 optimizer fits shows how sensitive that comparison is to the training starts. The rerun cannot isolate a benefit from removing the overlap.

On the 768 corrected fits, switching from optimizer to slot proposals changed the gain by −1.11 ± 1.31 averaged across start methods. Switching from phase to indexed starts changed it by +0.03 ± 1.42 averaged across proposal methods. Halving improved the four-cell average on 516 seeds and lost on 252. It lost in **all four cells** on 26 seeds. The largest average loss was at seed 31716. In table order the changes were −48.62, −100.79, −8.02 and −47.39. Replay that case with `"$runner" --generation-streams 31716 2` and inspect the two lines for seed 31716. The experiment supports a mean gain from reallocating a fixed budget on this task. It leaves open when a particular early elimination will hurt.

The [indexed checks](../../../src/sampled/_schedule/halving/batch/tests.rs) compare proposal draws and scenario seeds with a serial tree even when replies arrive in reverse order. At 192 and 197 episodes, the Pendulum test now requires exact equality of the complete `Finalists` from the batch and planner, including the evidence for a partial last round. Both use [exact root sums](../../design/continuous.md#eliminate-candidates-between-rounds).

### Finish Part of the Last Round

After the 192 visits above, 12 controllers remain. Each has seen the same 11 starts. A budget of 198 visits gives six controllers a twelfth start. If that start is unusually easy, an action can look better simply because it received the extra visit. [Paired estimates](../../design/continuous.md#compare-a-partial-last-round) remove the average change for those six, keeping the differences between them.

[Replay each prefix](../../../examples/continuous/population/partial.rs) of the same 204 visits and check every controller and simulator seed. Use two independent groups of 3,072 initial populations. Keep the first elimination after one round. Evaluate each finalist on 64 common held-out starts. This measures the choice in one generation.

```sh
cargo run --release --example continuous -- --partial 20500 3072
cargo run --release --example continuous -- --partial 81100 3072
```

For each population, subtract the ordinary result from the corrected result at **the same budget**. Average the two groups equally. Report the mean and its paired standard error. The first column of changes is the MSE of the 12 returns after centering the estimates and the held-out returns separately. Smaller is better. The last two columns measure returns of the best predicted controller and the mean of the six selected controllers. Larger is better.

| Extra Visits | Change in Centered MSE | Change for One | Change for Six |
|---:|---:|---:|---:|
| 1 | +3.36 ± 6.32 | −0.021 ± 0.146 | −0.015 ± 0.037 |
| 3 | −8.78 ± 5.70 | +0.147 ± 0.194 | +0.065 ± 0.048 |
| 6 | −23.90 ± 5.64 | +0.005 ± 0.246 | +0.121 ± 0.051 |
| 9 | −21.95 ± 4.66 | −0.166 ± 0.221 | +0.106 ± 0.040 |
| 11 | −11.71 ± 2.96 | −0.086 ± 0.138 | −0.005 ± 0.021 |
| 12 | 0 | 0 | 0 |

At 198 visits the correction reduced centered MSE by 24.50 and 23.30 in the two groups. Both groups also gained on the six selected controllers. There was no consistent advantage for a single winner. The ordinary mean remains the default. With a single extra draw the corrected comparison preserves the earlier scores. After a complete round the two methods agree exactly.

### Choose a Finalist after a Partial Round

The count leader used to win under `Play::Recommended`, with the last tied slot winning a tie. For 12 equally visited controllers, a single additional episode picks the controller to play **before observing its return**. Even a deterministic loser then wins if it happened to receive that episode.

Run the [same replay](../../../examples/continuous/population/partial.rs) with two new groups of 1,024 populations. Use a common panel of 64 held-out starts per population to score all 12 finalists. For each extra budget, compare the old choice with the first maximum by estimated mean. This is the new recommendation of `planner.halving(12)?`. Report average reward and paired gain ± standard error over populations.

| Extra Visits | Old | Gain | Old on Repeat | Gain on Repeat |
|---:|---:|---:|---:|---:|
| 1 | −1,038.58 | +569.36 ± 10.86 | −1,033.21 | +548.61 ± 10.68 |
| 3 | −1,043.68 | +574.42 ± 10.92 | −1,026.12 | +541.70 ± 10.69 |
| 6 | −1,033.27 | +564.51 ± 10.96 | −1,033.89 | +549.39 ± 10.61 |
| 9 | −1,021.41 | +552.73 ± 10.86 | −1,018.45 | +534.84 ± 10.64 |
| 11 | −1,017.72 | +548.84 ± 10.85 | −1,020.21 | +537.05 ± 10.73 |
| 12 | −1,021.25 | +552.58 ± 10.82 | −1,017.95 | +534.71 ± 10.84 |

Using the mean only to break visit ties gained exactly zero at one extra visit. At six extra visits it gained 421.39 and 411.31 on the two sets. Once every controller received the extra visit, either ordering by mean gave the same result. The paired adjustment had a much smaller effect. At six extra visits its gains over the old recommendation were 564.12 and 549.49. The earlier table already compared two choices by score. These gains specifically measure changing a **recommendation based on counts**. They do not apply to a planner already executing the greedy label.

```sh
cargo run --release --example continuous -- --partial 121000 1024
cargo run --release --example continuous -- --partial 131000 1024
```

## Train without Search at Evaluation

The [two-dimensional reaching task](../../../crates/burn/examples/reach.rs) trains the same Burn network with PPO or [search distillation](../../../crates/burn/examples/reach/search.rs). Each round collects 16 lanes of 16 real decisions with the current actor. The teacher reanalyzes those states with the frozen actor. The sweep uses 24 fresh draws with the top four as targets. The tree uses 24 visits with square-root action widening, deterministic outcomes, depth six, UCT coefficient 0.5, and visit targets. Each method makes 16 Adam updates per round with batches of 64. The actors diverge after training starts and collect their own trajectories.

```sh
for rounds in 5 10 20; do
  for seed in 29 73 127 211 307 401 503 601; do
    cargo run --locked --manifest-path crates/burn/Cargo.toml --example reach -- --compare "$rounds" "$seed"
  done
done
```

Means across eight fits on a CPU worker with the default Burn backend. Each evaluation uses only the greedy actor, seed 8731, 128 episodes, and at most 24 steps. Times are illustrative debug training times without compilation. Search calls cost extra even when the number of real interactions and optimizer updates agree.

| Real Steps | Method | Successes / 128 | Mean Return | Additional Simulator Steps | Seconds |
|---:|---|---:|---:|---:|---:|
| 1,280 | PPO | 61.00 | −2.690 | 0 | 0.196 |
| 1,280 | Sweep | 128.00 | +1.960 | 30,720 | 0.398 |
| 1,280 | Tree | 112.13 | +1.344 | 28,684 | 0.397 |
| 2,560 | PPO | 115.75 | +1.507 | 0 | 0.386 |
| 2,560 | Sweep | 128.00 | +2.195 | 61,440 | 0.766 |
| 2,560 | Tree | 128.00 | +2.190 | 52,204 | 0.744 |
| 5,120 | PPO | 128.00 | +2.114 | 0 | 0.745 |
| 5,120 | Sweep | 128.00 | +2.253 | 122,880 | 1.579 |
| 5,120 | Tree | 128.00 | +2.273 | 101,122 | 1.412 |

At five rounds seed 211 reached the goal only 5 times with the tree. The sweep reached it 128 times for every seed. Both teachers reached 128 for every seed by ten rounds. PPO did so by twenty. The same three methods reached 128 at twenty rounds for seed 29 on a CUDA [HW6](../../../crates/bench/measurements/hardware.md). This short task rewards broad first-action coverage. Report both model calls and real steps when comparing training cost.
