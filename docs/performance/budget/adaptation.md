# Estimating Search Width and Exploration

A search with eight visits to eight actions in the contracts task always chose a maximizer of the initial forecast. **It used all eight visits without correcting the forecast's ranking.** Restricting the first pass to four actions freed later visits to test the continuations. It missed an optimal action on four of 512 roots yet improved mean regret on both panels. This is a case where better coverage and a better final choice come apart.

The [experiment](../../../examples/budget/adaptation.rs) uses the [same three tasks](calibration.md) with new fits. We measured one decision per independently fitted root. Regret is the difference in expected return from an optimal action in the same state. Changes are paired, so positive numbers mean harm. Each ± gives one standard error. No rule uses the true solution for allocation, calibration, or stopping.

## Adapt the Candidate Set

A pre-search forecast `q` contains one fitted Bellman action value per legal slot. Its standardized scores already supply the decision prior. Separate verifier fits supply reference action values `y`. The [same guard](../../../crates/validation/src/search.rs) used for stopping supplies a candidate mask after calibration on single-read traces.

Let `g` be the first maximum of `q`. The [calibrated radius](calibration.md#calibrate-a-whole-search) bounds `q[g] − q[a] + y[a] − y[g]` for every action `a` with a strictly larger reference value than `g` on a covered root. Keep the actions within the radius of the forecast maximum. The mask includes `g`. If `g` is suboptimal under the reference, every strictly better action has a forecast gap smaller than the radius. Hence at least one reference optimum remains. This guarantee applies to the **menu before allocation**. It does not constrain which member the search chooses.

`SearchGuard::candidate_mask` returns one boolean per slot with no allocation. Use `Spec::exclude` for the rejected slots and request the full retained width. Check the positive support, budget, and masks before claiming coverage. Recalibrate later reads if an earlier pruning decision changes their distribution. In this experiment all retained actions received a visit or were the only move. The single-action fast path returns without recurrent inference.

When only the initial candidate set needs a guarantee, [calibrate retention directly](menus/README.md). That study measures the cost and coverage of both masks after repeated independent fits.

The comparison uses 8 visits, zero root noise, and the same fitted temperature throughout. `Spec::adaptive(8)` offers four moves under all three tasks. The full alternative offers four grid moves or eight contracts. A separate run keeps the calibrated mask instead of a fixed count. We measured the number of offered actions, whether they included a true optimum within `1e-9` and the actual recurrent rows, including savings from cached edges. Each search also needs an initial prediction.

| Task and Panel | Mean Mask Width | Verifier Hit / 256 | True Hit with Mask / 256 | True Hit with Four / 256 | Mean Recurrent Rows with Mask | Regret with Four | Change with Mask ± SE |
|---|---:|---:|---:|---:|---:|---:|---:|
| FrozenLake A | 3.50 | 252 | 256 | 256 | 7.80 | 0.01102 | −0.00013 ± 0.00043 |
| FrozenLake B | 3.41 | 245 | 254 | 256 | 7.57 | 0.01129 | −0.00042 ± 0.00032 |
| CliffWalking A | 2.78 | 250 | 255 | 256 | 5.34 | 0.02472 | −0.00142 ± 0.00141 |
| CliffWalking B | 2.59 | 247 | 253 | 256 | 4.97 | 0.01998 | −0.00096 ± 0.00068 |
| Contracts A | 3.41 | 252 | 255 | 254 | 7.50 | 0.17944 | +0.00785 ± 0.00579 |
| Contracts B | 3.22 | 252 | 256 | 254 | 7.28 | 0.15529 | 0 |

The alternatives without the mask used eight recurrent rows. The full contract menu covered all 512 roots. Relative to four candidates, it increased regret by **0.05633 ± 0.01956** and **0.04890 ± 0.01440**. The first visit after committing pays zero and uses the bootstrapped critic. The prior is monotone in that same forecast. With eight alternatives the budget ends immediately after the first pass. With four, later visits introduce the separately fitted rates. Either source can be wrong. In panel A the wider menu helped seven decisions and hurt nineteen. In B it helped one and hurt fifteen.

The radius uses risk 0.1. Full gap coverage against the verifier ranged from 221 to 238 roots per panel of 256. The predicted set can still contain the best action when the gap bound fails. Split conformal coverage is marginal over calibration and an exchangeable future root. A shared frozen calibration set makes the coverage indicators dependent across draws when averaging over calibration sets. In CliffWalking seed 580227, the verifier gap was covered while the mask excluded all true optima. This distinguishes the calibration claim from the quality of a separate learned model.

### Price of Calibration

The score temperature is fitted against independent verifier winners on 64 roots per task using `PriorUpdate::fit_temperature`. Fitted scales were 1.07549, 1.24233 and 2.63502. Relative to the same four-candidate allocation with unit scale, fitting improved two FrozenLake decisions and two CliffWalking decisions, hurt one CliffWalking decision, and left contract regret unchanged. The average effect is too small here to justify unconditional refits.

The mask uses a further 127 roots per task, with radii 0.13948, 0.32766 and 2.81250. Each root uses three fits from disjoint data for transitions, the critic, and the verifier. A fit takes 16 samples for every legal state-action pair on the grids, or 16 Bernoulli observations per contract. These are the actual observation counts in the generator. A production system could reuse suitable independent logged data.

| Task | Samples per Fit | Temperature Stage | Additional Mask Stage | Additional Recurrent Rows per Deployed Decision |
|---|---:|---:|---:|---:|
| FrozenLake | 704 | 135,168 | 268,224 | 0 |
| CliffWalking | 2,368 | 454,656 | 902,208 | 0 |
| Contracts | 128 | 24,576 | 48,768 | 0 |

The final column assumes the one-step values already used for the prior are available. A policy-only model may require extra inference across all actions to produce such forecasts. Count that cost before applying the mask. Offline data collection, simulator calls, and recurrent inference can have different prices.

## Estimate the UCT Coefficient in Return Units

For each state-action pair draw two returns `X` and `Y` with fresh randomness under the same continuation. Conditional independence and identical distributions give `E[(X − Y)²] = 2 Var(X)`. [`PairedExploration`](../../../src/alloc/_noise.rs) estimates `c` as the square root of the mean squared difference. This sets the scale of the UCT bonus `c * sqrt(ln(parent) / visits)`. Identical draws produce zero. Biased deterministic forecasts and rare-event uncertainty need separate checks.

```rust
use arbolearn::{alloc::PairedExploration, sampled::TreeConfig};

fn from_pairs(
    scale: &mut PairedExploration,
    pairs: impl IntoIterator<Item = (f64, f64)>,
) -> Result<TreeConfig, arbolearn::root::Error> {
    let exploration = scale.observe(pairs)?;
    Ok(TreeConfig { exploration, ..Default::default() })
}
```

Reuse `scale` to pool earlier paid samples from the same return distribution. The estimate also supplies `sampled::Config::exploration` and the `c` field in host and device UCT. The accumulator works in one pass with constant memory. It shares the large-residual arithmetic with online standardized tracking. Tiny observations have separate units to avoid squaring away a real difference.

The [one-step sampled trees](../../../examples/budget/adaptation/rollouts.rs) use 32 visits. Every controller takes two passes over the slots, then UCT allocates the remaining visits. The first two passes cost eight simulations per grid root or sixteen per contract root and count toward 32. At the grids each observation samples a true transition and bootstraps from the independently fitted critic. A contract observes a Bernoulli payoff times its lifetime discount factor `γ / (1 − γ)`. The experiment scores the most visited action against the expected payoff of that simulator. We report the optimal-continuation task metric separately.

The fixed coefficient is √2. The local estimate uses just the first two passes. The pooled estimate freezes observations from 127 independent roots. It costs another 1,016 simulations per grid task and 2,032 for contracts. Frozen coefficients were 0.17086, 26.27305 and 5.07454.

| Task and Panel | Fixed Regret | Change with Local ± SE | Change with Pooled ± SE | Fixed Allocation Changed at 1/1,024 and 1,024 Units |
|---|---:|---:|---:|---:|
| FrozenLake A | 0.01063 | −0.00239 ± 0.00112 | −0.00251 ± 0.00112 | 151, 256 |
| FrozenLake B | 0.01133 | −0.00128 ± 0.00122 | −0.00230 ± 0.00149 | 162, 256 |
| CliffWalking A | 0.27792 | +0.12776 ± 0.12895 | −0.00252 ± 0.00192 | 208, 213 |
| CliffWalking B | 0.14716 | −0.00276 ± 0.00138 | +0.00719 ± 0.00440 | 221, 202 |
| Contracts A | 0.39796 | +0.01443 ± 0.04434 | −0.04110 ± 0.04137 | 256, 26 |
| Contracts B | 0.49612 | −0.01794 ± 0.03029 | −0.00232 ± 0.03503 | 256, 35 |

Changing units by either power of two and re-estimating the coefficient preserved **every visit vector and recommendation** for both paired methods on all 1,536 roots. This checks scale dependence. Neither estimator consistently dominated at the native units.

### A Large Loss from Two Draws

At CliffWalking seed 570219 the root was state 36. The first two observations of action 1 were −9.87135 and −9.91094. Both missed the fall. Action 2 fell **twice** and returned −108.91094 twice. Two identical large losses contribute zero to a within-action difference. The resulting local coefficient was 0.03428. The fixed coefficient gave visit counts [5, 12, 2, 13] and selected safe action 3. The local one gave [5, 13, 2, 12] and selected action 1. A one-third probability of a fall costing 100 in place of a cost of 1 accounts for the 33-unit difference. This reversal alone adds 0.12891 to the mean change on panel A.

The same root with probe stream 105 misses every fall in the first two rounds. Every pair agrees, producing `c = 0`. The [fast regression tests](../../../examples/budget/adaptation/rollouts.rs) retain both this degeneracy and the actual 33-unit decision loss from the original panel.

## Pool across Successive Roots

After inspecting the local and frozen estimates, we tested an online estimate on fresh streams. Each task has two panels of 32 independent streams, each stream with 32 roots. Start the estimator empty per stream. Include the current pair per action and all previous pairs from that stream. The coefficient sees no simulation from a later decision. Each root still receives 32 visits including its initial probes. This removes the separate coefficient fitting cost. We used **6,144 additional roots** across the tasks and 196,608 simulations per controller.

This table uses true task regret under the optimal continuation. Average within each stream before computing the paired standard error over 32 streams. Comparing every choice as an independent observation would miss dependence from the shared estimate.

| Task and Panel | Fixed Regret | Local Minus Fixed ± SE | Online Minus Fixed ± SE | Online Minus Local ± SE |
|---|---:|---:|---:|---:|
| FrozenLake C | 0.01054 | −0.00263 ± 0.00055 | −0.00269 ± 0.00057 | −0.00005 ± 0.00035 |
| FrozenLake D | 0.01050 | −0.00333 ± 0.00069 | −0.00326 ± 0.00066 | +0.00007 ± 0.00029 |
| CliffWalking C | 0.21509 | +0.02985 ± 0.03246 | +0.00247 ± 0.00139 | −0.02738 ± 0.03254 |
| CliffWalking D | 0.14430 | +0.06154 ± 0.04492 | +0.00219 ± 0.00089 | −0.05934 ± 0.04506 |
| Contracts C | 0.46090 | +0.00749 ± 0.01942 | +0.01745 ± 0.01860 | +0.00996 ± 0.01823 |
| Contracts D | 0.51216 | −0.00950 ± 0.01837 | −0.01225 ± 0.01564 | −0.00275 ± 0.01411 |

The online estimate improved FrozenLake on both panels. On CliffWalking it limited the observed losses from local calibration, yet still had slightly higher regret than the fixed coefficient. Contract differences were small relative to their uncertainty. A stable conversion between return units alone cannot identify the coefficient with best decision quality. The default exploration coefficient remains unchanged.

## How Root Arithmetic Changes the Replay

With two compulsory rounds the [sampled tree](../../../src/sampled/_tree/_plan.rs) now keeps exact root sums. It uses those sums to compute the means through the [handoff to UCT](../../../src/sampled/_tree/_tests.rs) and on subsequent visits. The original implementation updated each mean incrementally. A small rounding difference can break a tie and redirect a later visit. The same seeds and initial probes therefore need not lead to the same subsequent samples. The [fixed allocation comparison](menus/confirm.md#equal-success-counts-on-contracts) isolates arithmetic on common draws.

We replayed both versions with the same fitting seeds and controller settings. The fitted exploration coefficients, candidate results, and all CliffWalking measurements matched. On Contracts B, local minus fixed regret changed sign from +0.01998 ± 0.03637 to −0.01794 ± 0.03029. Both two-standard-error ranges include zero. The arithmetic affected the decisions, but neither estimate establishes an improvement in quality.

| Record | Incremental | Exact Sums | Removed | Added | Changed in Place |
| --- | ---: | ---: | ---: | ---: | ---: |
| A and B roots | 390 | 394 | 3 | 7 | 11 |
| C and D streams | 181 | 181 | 1 | 1 | 38 |

Each row counts records keyed by task and seed. Changed in Place means the key remained but the recorded failures differed. All ten added or removed roots in A and B came from Contracts. In C and D the Contracts stream starting at 600320 left the list and 600576 entered. The number of individual roots with a reported loss in those two panels rose from 551 to 566. A failure list alone cannot identify all changes to the search.

## Reproduce

```sh
cargo build --locked --release --example budget
target/release/examples/budget --adaptive > target/adaptation-report.txt
target/release/examples/budget --explain Cliff 570219
target/release/examples/budget --adaptive-failures > target/adaptation-failures.txt
python3 -BS docs/performance/budget/adaptation/check.py target/adaptation-report.txt target/adaptation-failures.txt
cargo test --locked --release --example budget -- --include-ignored
```

Temperature fitting uses seeds 560000--560063. Candidate calibration and the frozen UCT pilot use 561000--561126. Panels A and B use 570000--570255 and 580000--580255. Online panels C and D use 590000--591023 and 600000--601023. Probe draws, subsequent simulator draws and task fitting use separate random streams.

The [394 recorded roots](../../../crates/bench/measurements/index.md#budget-regressions) in A and B include failures of the gap bound, the menu, the UCT changes, and the unit sensitivity checks on the fixed coefficient. The [181 affected streams](../../../crates/bench/measurements/index.md#budget-regressions) in C and D identify each seed and the old and new choices for losses against fixed or local allocation. A loss is an increase in regret above `1e-9`. The replay checks both lists exactly and catches new failures.

To recover the earlier 571 records, use a separate copy of the project. The [replay patch](../../../crates/bench/compare/sampled/incremental-adaptation.patch) changes the root accumulator selection and restores both snapshots. Run these commands in the copy.

```sh
patch --batch --forward -p1 --fuzz=0 < crates/bench/compare/sampled/incremental-adaptation.patch
cargo build --locked --release --example budget
target/release/examples/budget --adaptive > target/old-report.txt
target/release/examples/budget --adaptive-failures > target/old-failures.txt
cargo test --locked --release --example budget replay_adaptation_failures -- --ignored
```

In the original tree append `--incremental PATH/target/old-report.txt PATH/target/old-failures.txt` to the [checker](adaptation/check.py) command, substituting the copy's location for `PATH`. It verifies both failure lists, checks the reported loss counts, and prints both versions of the UCT tables. It applies and reverses the patch in a temporary directory.
