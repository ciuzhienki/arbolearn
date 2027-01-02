# When to Stop a Search

More visits improved the mean decision on all three tasks in the first panel. They still hurt **53 of 768 roots**. A second panel lost 50 of 768. On one task, supplying a perfect critic made the *mean* change harmful on both panels. The fitted reward on each simulated step gradually displaced the correct continuation.

The [Rust study](../../../examples/budget.rs) compares decisions at a single root under an optimal continuation. Regret is the true optimal value minus the true Q of the selected action. Smaller is better. These are decision errors. To test a complete controller on new episodes use the [paired validation methods](../validation.md).

## Separate Four Sources of Error

[Nguyen and Ramanujan](https://arxiv.org/abs/2212.05208) established that a larger search can choose worse moves in synthetic adversarial games. [Dynamic Simulation MCTS](https://arxiv.org/abs/2012.07910) uses uncertainty predictions to stop at checkpoints. Both motivate controls here. A stable search can preserve a mistake, so the reference labels come from outside the search.

We compared **fresh** searches at 8 and 128 visits. Both use the same learned priors, including after a model replacement. A separate comparison reads the 128-visit search at 8 visits. The fresh small search can consider up to four actions. Its first eight visits can differ from the larger search's prefix.

| Task | Regret at 8 | Regret at 128 | Change ± Paired SE | Worse / Better Roots | New Panel Change ± Paired SE | Worse / Better Roots |
|---|---:|---:|---:|---:|---:|---:|
| FrozenLake | 0.00624 | 0.00564 | −0.00060 ± 0.00077 | 5 / 16 | −0.00159 ± 0.00056 | 5 / 18 |
| CliffWalking | 0.27504 | 0.14172 | −0.13332 ± 0.12981 | 32 / 19 | +0.00222 ± 0.00172 | 27 / 16 |
| Contracts | 0.20385 | 0.11795 | −0.08590 ± 0.02743 | 16 / 34 | −0.05082 ± 0.02292 | 18 / 24 |

In CliffWalking seed 540152, the 16 samples of action 1 at state 32 missed a fall paying −100 with true probability one third. The small search took action 1. The large search took action 0 and recovered 33.23087 units. **That root alone contributes −0.12981 to the mean change.** It remains in the results. A count of reversals and the size of each reversal answer different questions.

First rerun search with the true dynamics including rewards, the true optimal state values, or both. The search can allocate its visits differently. The table gives the change in regret from 8 to 128 visits on the first panel.

| Task | Original | Replace Dynamics | Replace Critic | Replace Both |
|---|---:|---:|---:|---:|
| FrozenLake | −0.00060 | −0.00166 | −0.00012 | −0.00108 |
| CliffWalking | −0.13332 | −0.00367 | −0.13154 | −0.00046 |
| Contracts | −0.08590 | −0.14758 | +0.05862 | −0.02870 |

Then [keep each allocation fixed](../../../examples/budget/audit.rs). Use `FiniteModel::explain` against the optimal continuation **inside the fitted model**. Let `y` be true optimal Q, `m` fitted optimal Q and `q` the tree estimate. Each visited action satisfies

```text
q = y + (m − y) + simulated choices + chance coverage + critic error.
```

Choose `b` by true value among visited actions, `a` by the highest tree estimate and `p` by the actual search recommendation. Break the two diagnostic ties in original action order. For every term `x`, take `Δx = x[a] − x[b]`. We check the following identity at both budgets.

```text
regret(p) = max(y) − y[b]                            missing root coverage
          + Δ(m − y)                                dynamics and rewards
          + Δchoices + Δchance                      interior allocation
          + Δcritic                                 leaf values
          − Δq                                      estimated lead
          + y[a] − y[p]                             readout
```

Using the same pair throughout prevents a rounding difference at an intermediate tie from changing the actions under comparison. The terms are signed and can cancel. The following columns show how each contribution changed between budgets. This accounting does not predict how changing one component will reroute the tree.

| Task | Coverage | Dynamics | Choices | Chance | Critic | Negative Lead | Readout |
|---|---:|---:|---:|---:|---:|---:|---:|
| FrozenLake | 0 | −0.00033 | −0.00022 | −0.01467 | +0.00089 | +0.01148 | +0.00225 |
| CliffWalking | 0 | −0.14807 | +0.17966 | −0.02800 | +0.00352 | −0.13267 | −0.00777 |
| Contracts | −0.00275 | +0.19580 | 0 | 0 | −0.33763 | +0.05418 | +0.00449 |

With both replacements, 27 CliffWalking roots still got worse on the first panel. At seed 540037, both leading actions received 48 visits at 128. The optimal action 1 lost 1.08733 in subsequent simulated choices. Action 0 lost 0.00867. Both critic errors were zero. The true advantage of action 1 was only 0.00876. At 8 visits, the prior and final readout favored 1 despite a smaller estimated Q.

## How Depth Repeats a Model Error

Contracts has eight irreversible choices. The root pays zero. Each later step pays a fixed expected rate with discount `γ = 0.9`. Let `L` be the value of receiving the fitted rate forever and `C` the critic's value after commitment. With `n` visits to one arm and no depth cut, the forced chain gives

```text
w(n) = (1 − γⁿ) / (n (1 − γ))
Q(n) = γ [L + w(n) (C − L)].
```

Each expansion adds one more payment before bootstrapping. Averaging those predictions gives the geometric sum. The critic's weight falls from 1 at one visit to about 0.252 at 39 visits. The fitted rate's error persists even with infinitely many visits. The [tests](../../../examples/budget/tests.rs) check this equation on the tree with both critics.

At seed 540028, contracts 7 and 0 have true Q values of 8.3274 and 6.4904. The fitted model ranks them in reverse at 7.875 and 8.4375. Their estimates at 8 visits were 8.3831 and 7.875. At 128 visits both received 39 visits and the estimates were 8.0169 and 8.2956. The switch cost 1.8370. Across all roots, using a perfect critic left a mean increase in regret of **0.05862 ± 0.01529** and **0.06343 ± 0.01420** on the two panels. When both models were exact, no contract root got worse.

## Calibrate a Whole Search

The [validation extension](../../../crates/validation/src/search.rs) uses one [split conformal score](https://arxiv.org/abs/2107.07511) per labelled root. It requires a risk between zero and one. The experiment uses 0.1. It has no coefficient for treating visits as independent observations.

For each checkpoint `t` let `g` be the first maximum of its forecast vector `q`. For every action `a` with strictly better reference value `y[a] > y[g]`, form

```text
q[g] − q[a] + y[a] − y[g].
```

Take the maximum with zero across **all** these actions and reads. A large error on an inferior action cannot set this threshold. At `n` calibration roots select the score of rank `ceil((n+1)(1−risk))`, using infinity when the rank exceeds `n`. With exchangeable calibration and new roots, the probability of the new root's score exceeding this radius `R` is at most the risk. Dependence among reads within the root is unrestricted.

On a covered root, a predicted advantage over the incumbent greater than `R` rules out a strictly worse move. When playing `g`, the possible improvement remaining is at most `max(0, R − lead)` where `lead` compares `g` with the runner-up. If a better action existed it would contribute at least its true advantage plus this lead to the score. Earlier upper bounds remain valid after a safe promotion. An unresolved disagreement keeps the previous bound, initially infinity.

1. Freeze the prediction procedure, checkpoint schedule, label convention, and risk. Align every row in physical action order, including eliminated candidates. Supply actual forecasts for every legal alternative. A missing Q cannot silently become zero.
2. Use `SearchCalibration::observe` on every **complete** calibration trace. Call `finish` once. A fixed predictor or a fresh fit drawn by the same procedure on each root can give exchangeable roots.
3. Begin a new `SearchGuard::start` with an incumbent slot. Read each checkpoint through `SearchReview::observe`. Stop when its returned bound cannot pay for the next block of search. The [online implementation](../../../examples/budget/plan.rs) pauses `model::single_until` on drained packets and checks the stop against an independent complete run. The incremental review uses constant space and linear time in action count.
4. At exhaustion, either keep the conservative choice or play the ordinary full-budget recommendation. The latter preserves the full controller on unresolved roots. It gives up the promotion guarantee against the initial incumbent there.

This guarantee is marginal over calibration and one new root. It does not condition on stopping, bound the size of losses outside coverage or protect a sequence of changing states. A fixed calibration set can exceed the nominal miss frequency on a finite panel. A validator fitted on fresh data gives a guarantee about **its own labels**. For simultaneous bounds on true expected values, supply the corresponding exact labels or establish independent bounds under a fixed continuation using [bounded samples](../validation.md#collect-independent-evidence).

## Check Correlation and Stopping Cost

For each root, compare the errors of all ordered action gaps. Pool products before computing correlation. Including both directions makes the mean error zero. The prefix and the final prediction share visits. The independent verifier uses a third, disjoint transition sample.

| Task | Prefix vs Final Error | Verifier vs Final Error |
|---|---:|---:|
| FrozenLake | 0.776 | 0.063 |
| CliffWalking | 0.820 | 0.138 |
| Contracts | 0.787 | −0.017 |

The correlations use the first panel. The next table compares two calibrations on that panel (54) and the confirmation panel (55). **Truth** uses exact optimal Q labels for an offline diagnostic. **Proxy** uses the separately fitted verifier. Both freeze the same search, use the same visit price and need no further labels while running.

Each check compares possible improvement with the next block's visit count times the price per visit. Here the price equals the mean verifier regret of the 8-visit prefix on calibration roots divided by the remaining 120 visits. This assumes full recovery of that loss. [Paired and zero prices](pricing.md) test the effect of this assumption on two new panels. The tables count recurrent rows with `Measured`. One initial model row is common to every search. Calibration, fitting, verifier queries, tree inspection and timing overhead are separate.

Each row has 256 roots. A **miss** means some forecast violated its calibration radius against its own label source. A **breach** means the true improvement still available over the incumbent exceeded its bound at the first stop or at exhaustion, before any fallback. Count each root once. The early column restricts breaches to early stops and gives their separate 95% conditional risk interval in percent. **Hurt** counts early decisions worse than ordinary full play. A breach can leave the chosen action unchanged.

| Panel | Task | Labels | Mean Rows, Full → Stopped | Misses | Breaches | Early Breaches / Stops | Risk (%) | Hurt |
|---|---|---|---:|---:|---:|---:|---:|---:|
| 54 | FrozenLake | proxy | 104.83 → 104.20 | 17 | 1 | 1/2 | 0.6--99.4 | 0 |
| 54 | FrozenLake | truth | 104.83 → 102.80 | 11 | 3 | 1/7 | 0.1--63.9 | 0 |
| 54 | CliffWalking | proxy | 127.05 → 93.29 | 20 | 6 | 3/74 | 0.5--13.4 | 0 |
| 54 | CliffWalking | truth | 127.05 → 93.29 | 17 | 6 | 3/74 | 0.5--13.4 | 0 |
| 54 | Contracts | proxy | 128.00 → 123.47 | 26 | 0 | 0/12 | 0.0--26.5 | 0 |
| 54 | Contracts | truth | 128.00 → 104.72 | 26 | 14 | 2/55 | 0.2--14.7 | 0 |
| 55 | FrozenLake | proxy | 103.25 → 102.80 | 18 | 2 | 1/2 | 0.6--99.4 | 0 |
| 55 | FrozenLake | truth | 103.25 → 101.29 | 14 | 6 | 4/7 | 13.4--93.5 | 0 |
| 55 | CliffWalking | proxy | 126.80 → 86.12 | 20 | 5 | 5/90 | 1.2--14.5 | 1 |
| 55 | CliffWalking | truth | 126.80 → 85.87 | 25 | 6 | 6/91 | 1.7--16.0 | 1 |
| 55 | Contracts | proxy | 128.00 → 121.16 | 23 | 0 | 0/15 | 0.0--21.8 | 0 |
| 55 | Contracts | truth | 128.00 → 104.72 | 20 | 11 | 1/55 | 0.0--11.4 | 0 |

Both guards harmed the same CliffWalking root at seed 550020. The 64-visit leader beat its runner-up by 1.29872, above the thresholds of 1.20129 and 1.23823. Action 0 still lost 0.36102 to the final choice 1. The regression includes both failures.

Keeping the conservative choice with truth calibration even at exhaustion cost more opportunities. The confirmation regrets for FrozenLake, CliffWalking and Contracts were 0.01013, 0.02147 and 0.19318. Full play scored 0.00592, 0.01891 and 0.09041. Alternatively, accepting a change from the prefix to the final move only when the independent verifier preferred it scored 0.00613, 0.01752 and 0.08206. This last controller needs all visits and another model at decision time. None of these policies replaces the search default.

## A Boundary Case in Contracts

Contracts recorded **27 proxy misses** on panel 54. The fused Bellman update gives **26**. Only seed 540007 changed coverage. The two original records below refer to the same proxy comparison in the search and [pricing](pricing.md) studies. The miss against truth and the harmful switch from action 3 to 5 with the exact critic remain in both arithmetic paths.

```text
Contracts 540007 critic=3>5 uncovered proxy-uncovered
Contracts 540007 truth-miss proxy-miss
```

At risk 0.1, the proxy radius is the 116th smallest score among 127 calibration roots. Both the boundary root 520036 (slots 4 and 5) and the held-out root 540007 (slots 0 and 7) reach their maximum score at eight visits. The score adds the forecast lead over the rival to the gain the verifier predicts for switching to it. Both gaps are nonnegative. At the exact fixed point, each additional payment observed in 16 trials is worth `9/16` at entry. The two scores are equal, `(3 + 3) × 9/16` and `(4 + 2) × 9/16`.

After 262 sweeps, fusing the multiply and add raises the verifier value for slot 5 of 520036 (14 payments in 16 trials) by three representable steps. The guard rounds each gap and their sum upward. Its radius moves from three representable steps below the held-out score to three above.

For an independent replay on ARM64 we changed only the deterministic Bellman step in a temporary build, replacing `edge.apply(next)` with `edge.discount * next + edge.reward`. The split update reproduced all 520 historical search records and 363 pricing records byte for byte. The fused build changed just the proxy tag for 540007 in each file.

The [focused regression](../../../crates/validation/tests/search.rs) uses the observed payment counts for these two roots. It substitutes 115 lower and 11 higher scores for the other calibration roots to preserve the rank. It checks both arithmetic paths without a tolerance.

```sh
cargo test --locked -p arbolearn-validation --test search rounding_can_change_coverage_at_a_near_tie
```

## Can a Root Read Predict a Switch?

**A shrinking lead predicts a change of action. It cannot say whether that change will help.** Pause the 128-visit tree at 32. Compare its recommendation with the other visited action of highest Q, breaking ties by slot. Write U for the recommendation's initial lead using each edge's reward and discounted child prediction, and Q for its current lead. Mark the root when `U > 2 max(0, Q)`. An initially positive lead has lost more than half its value. Equal changes to both estimates never trigger the rule.

The [first test](../../../crates/bench/measurements/index.md#budget-continuation) inspected the entire prefix. At each later decision, split the change from the node prediction into drift D to the best initial child estimate among visited moves, and loss L from mixing those moves. Propagate both terms using the recorded weights and discounts. Keep chance corrections separate. Two bits say whether D and L each favor the recommendation over its rival. With 127 calibration roots, removing Cliff seed 520019 reversed all four decisions. On Contracts, rounding and truncated value iteration classified 133 of 193 exact drift ties as positive.

The [second test](../../../crates/bench/measurements/index.md#budget-continuation) used the single root marker. We calibrated each task on 2,048 fresh fits and tested two more blocks of 512. Let d be the signed gain from continuing according to the independent verifier. Let c be the number of extra model rows. Continue for a group if its sum of d exceeds its sum of c times `sum(d) / sum(c)` across calibration. This relative price favored continuing on **unmarked** grid roots and **marked** Contracts roots. Removing any one calibration fit preserved these decisions. The marker matched exact arithmetic on all 3,072 Contracts fits.

| Task | Changes on Marked Roots | Changes Elsewhere | Gain vs 32, Panels 9123 / 9124 | Gain vs 128 | Mean Time / Full |
|---|---:|---:|---:|---:|---:|
| FrozenLake | 20/115 | 44/909 | −.00013 / −.00078 | +.00033 / +.00046 | 92% / 91% |
| CliffWalking | 34/116 | 124/908 | −.00102 / −.00189 | −.00009 / +.00080 | 90% / 92% |
| Contracts | 30/30 | 143/994 | +.02078 / +.04046 | +.00588 / −.02079 | 23% / 24% |

Why did all 30 marked Contracts decisions change? Each action had four visits. Let x and y be the recommendation's excess payment counts over the rival in the critic and search fits. The [forced-chain formula](#how-depth-repeats-a-model-error) gives `U = 9x/16` and `Q = (9/16)(3439x + 561y)/4000`. A mark requires `x > 0` and `1439x + 561y < 0`. The pooled observations therefore favor the rival. The full search chose that rival in 29 cases.

All six panels had more frequent changes on marked roots after deleting any one fit. At equal expected extra rows, the rule beat an uninformed mixture on five panels. **Always stopping at 32 beat it on both grids.** On Contracts it missed a gain of 2.7727 at seed 9123390. The scan took 16% to 25% of a full diagnostic. Timings include search and the live rule on a prepared CPU model. Recovering the extra calibration search alone would take about 2,800 deployments on Contracts and 22,000 to 26,000 on the grids at these row savings. This excludes verifier data. Keep the default unchanged.

The two files retain every action change and the original median times in nanoseconds. Replay the [study](../../../crates/bench/compare/budget/continuation.rs) on an isolated CPU. Use the [analysis script](../../../crates/bench/compare/budget/continuation.py) to check decisions and costs.

```sh
cargo build --locked --release --example budget
for mode in fold root; do
  target/release/examples/budget --continuation "$mode" > "$mode.csv"
  python3 -B -S crates/bench/compare/budget/continuation.py "$mode" "$mode.csv"
done
```

## Choose a Depth with a Sampled Root

A [sampled MCTS root](../../../examples/budget/plan.rs) sets a ceiling of 256 validation trials among depth limits 1, 2, 4, ..., 128. Each depth runs a separate 128-visit search. Surviving depths face the same held-out models on a given draw. One selection uses the value the verifier assigns to the recommended action. Another uses negative mean squared error of every distinct ordered Q gap against the verifier. The second objective was added after inspecting the first panel. Its independent comparison uses the confirmation panel.

The schedule assigns 64 trials each to fields of eight, four, two, and one. The [sole survivor](../../design/continuous.md#eliminate-candidates-between-rounds) is known after 192 trials. The last 64 can improve its score but cannot change the choice. Both selectors use only the chosen depth. Each trial has its own seed, so skipping these evaluations preserves later draws. Setting the original budget to 192 would also change the earlier allocations.

Both selection columns count recurrent model rows by action and gap objective, in that order. The full column replays the original search to completion. All six selections match. At the fixed seed below, the early exit reduces total selection work from 85,430 to 74,368 rows. The savings depend on the depth of the last survivor.

The [paired halving study](halving/README.md) repeats this check on 1,536 additional selections and measures how the final trials affect the winner's score. It also compares reallocating those trials to several remaining candidates.

| Task | Limits by Action / Gap | Selection at 192 | Full Selection at 256 | Confirmation Regret by Action / Gap / Full | Mean Recurrent Calls by Action / Gap / Full |
|---|---:|---:|---:|---:|---:|
| FrozenLake | 1 / 1 | 11,586 / 8,700 | 11,842 / 8,956 | 0.00627 / 0.00627 / 0.00592 | 4 / 4 / 103.25 |
| CliffWalking | 4 / 1 | 19,791 / 10,131 | 24,709 / 10,387 | 0.01665 / 0.01174 / 0.01891 | 77.07 / 4 / 126.80 |
| Contracts | 4 / 8 | 10,912 / 13,248 | 12,960 / 16,576 | 0.10276 / 0.08904 / 0.09041 | 32 / 52 / 128 |

A depth of one reuses the fixed predictions while visits can still change the readout. Depth here counts recurrent edges including chance afterstates. In Contracts, mean squared gap error on confirmation roots fell from 1.798 at depth one to 1.035 at eight and rose to 1.057 at full depth. The gain from using all gaps for selection did not eliminate every loss. In the first panel both short CliffWalking limits missed the recovery on seed 540152. Test a disaster-prone controller on enough independent fits and keep the original observations when assessing rare losses.

A [separate comparison](adaptation.md) reuses the guard to choose candidate widths before allocation. It also measures the cost of fitting confidence and of estimating UCT exploration in return units.

## Reproduce

[Task generation](../../../examples/budget/tasks.rs) draws a decision uniformly among active states on the standard slippery grids. Contracts draws eight independent uniform rates. Per fit, sample each state-action row 16 times or draw 16 Bernoulli observations per contract. Solve separate fitted models for the critic and the verifier. The labels use the true model. Value iteration uses discount 0.9 and a maximum Bellman residual of `1e-12`. Each row has a fresh fit. Standard errors use the sample standard deviation of paired changes divided by 16 for each 256-root panel.

The source policy standardizes each row of one-step scores. `PriorUpdate::fit_temperature` learns its scale from verifier winners at seeds 510000--510063. The fitted scales are 1.18480, 1.42326 and 2.48746. Search uses `Spec::adaptive`, progressive widening, the standard residual normalization, and zero root noise. The [parameter inventory](../../design/search-parameters.md) lists dependencies. The depth tournaments start at seed 511000. Complete traces at seeds 520000--520126 calibrate the guard. The pilot uses 530000--530031, the first report 540000--540255 and the confirmation 550000--550255.

```sh
cargo test --locked -p arbolearn-validation
cargo test --locked --release --example budget -- --include-ignored
cargo run --locked --release --example budget
target/release/examples/budget --confirm
target/release/examples/budget --explain Cliff 540037
target/release/examples/budget --explain Contracts 540028
target/release/examples/budget --failures
```

The [regression lists](../../../crates/bench/measurements/index.md#budget-regressions) preserve all 520 roots with a failure in the three panels, including coverage misses and improvements lost to conservative play. Each entry gives the task, seed, and the old and new action slots for changes that raised regret by more than `1e-9`. The `dynamics`, `critic`, and `both` fields rerun both budgets after the named correction. `hN` doubles the horizon to N. `depth` and `gap` compare each learned limit against unrestricted play. `guard` and `proxy` compare conservative choices to the prefix. The `-cap` suffix compares them to the full controller. The `stop-` prefix limits the intervention to early stops. A replay checks every entry and detects new failures.
