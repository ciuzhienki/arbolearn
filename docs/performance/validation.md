# When to Increase a Search Budget

An expensive controller needs to earn its place on fresh episodes. An [earlier CartPole test](budget.md#interventions) traced most of a reversal to the fitted leaf value. This test leaves the model alone. It asks what to deploy when the model may be wrong.

## What Can Be Reused

A paired comparison can ask how much one fixed controller improves on another. Run both from the same starting conditions and record the difference in returns for each independent trial. A range of [0, 500] for each return implies a range of [−500, 500] for the difference. Counting individual visits to a shared search tree as independent trials can give an unjustified decision.

The [bounded mean](../../crates/validation/src/mean.rs) handles a scalar observation with a known range and a common conditional mean. It offers separate bounds for a fixed sample size and for repeated inspection. The [one-sided test](../../crates/validation/src/evidence.rs) combines bets on a paired improvement. These operations can be useful outside search. The [controller gate](../../crates/validation/src/lib.rs), [budget screen](../../crates/validation/src/screen.rs), and [calibration of search outputs](../../crates/validation/src/search.rs) also make choices about which episodes, controllers, and roots to compare.

The Rust [e-process library](https://docs.rs/e-process/latest/e_process/struct.ConfidenceSequence.html) provides a confidence sequence for a bounded mean. [Anytime-valid](https://docs.rs/anytime-valid/latest/anytime_valid/) includes betting tests for Bernoulli observations. The [`confseq` implementation](https://github.com/gostevehoward/confseq) supplies additional reference methods for confidence sequences. When comparing methods, match the outcome range, null hypothesis, and stopping rule. A fixed-sample guarantee alone does not justify stopping after a favorable interim result.

## Choose on Paired Episodes

Set a fixed list of budgets. Match episode starts across controllers and keep a separate set of starts for the test. The [Rust example](../../examples/cart_pole_model/validation.rs) uses a controller with eight visits as the fallback. Each new candidate challenges the current controller. It takes over only when the evidence for an increase in expected return passes a threshold.

```rust
use arbolearn_validation::PairedGate;

let gate = PairedGate::new(0.0..=500.0, 0.05)?;
let decision = gate.select([8, 16, 32], |&budget| validate(budget))?;
let budget = decision.selection.choice;
```

Here `validate` returns a [`Report`](../../src/rl/_evaluation.rs) from a frozen controller. A five-point improvement may matter more than simply breaking even. Use `gate.with_margin(5.)?` in that case. Inspect `decision.challenges` for the incumbent index, observed differences, and the evidence at each comparison.

Two choices serve different purposes. To maximize the observed mean, use [`select_by_return`](../../src/rl/_evaluation/_selection.rs) in the core library. To limit the risk of adopting a worse controller, add [`arbolearn-validation`](../../crates/validation) as a path dependency. It depends on `arbolearn` with just the `rl` feature. It can compare direct controllers, checkpoints, or planners.

A list of returns is one root action with as many visits as samples. [`Branch::from_returns`](../../src/root/_samples.rs), report means, and the mean of paired differences use the same reduction. A running average could rank `[0, 0, 1]` above `[1, 0, 0]`. Both now round to the same third. The full reduction uses two fixed arrays of 35 words per player. The reducer sums positive and negative magnitudes in units of the smallest subnormal, subtracts, divides by the count, and rounds once to nearest with ties to even. The [sampled search comparison](budget/menus/means/README.md) also checks when rounding in the visit loop can change which actions survive. Reordering episodes can still change when an early test stops.

Use [`BranchSamples`](../../src/root/_samples/stream.rs) when the samples arrive one at a time. Keep a separate accumulator per action. `observe_n(value, count)` adds repeated observations in one operation. Use `merge(&other)` to combine disjoint shards of the same action before calling `branch(action)`. This keeps the full sum across shard boundaries. A scalar starts inline. Each player starts with room for two floating-point terms and switches to the integer arrays if the next exact sum needs more space. Counts include repeats and must fit in a `u64`. A sample with an invalid payoff or an overflowing count leaves the accumulator unchanged.

## Results on Fresh Fits

Freeze a model fitted to 8,192 real steps on each training seed. Compare 8, 16 and 32 visits on 64 starts per fit. Score the same three policies on another 64 starts. Each real step earns one point through step 500. Use the validation choice to look up its test score. Both selectors see the same data. The seeds for validation and test are the training seed plus 101,003 and 809,983 respectively.

Each group has 32 fits. The error column gives the standard error of the paired change against eight visits across those fits. The last two columns count higher and lower test means. Ties include cases that retained eight visits.

| Training Seeds | Rule | Mean | Change | Error | Higher | Lower |
|---|---|---:|---:|---:|---:|---:|
| 30000--30031 | 8 visits | 384.59 | 0 | 0 | 0 | 0 |
| | 16 visits | 382.02 | −2.57 | 20.85 | 16 | 14 |
| | 32 Visits | 349.35 | −35.25 | 29.52 | 14 | 18 |
| | Highest validation mean | 441.34 | +56.75 | 15.09 | 16 | 1 |
| | Paired test | 438.58 | +53.99 | 14.59 | 12 | 0 |
| 40000--40031 | 8 visits | 424.53 | 0 | 0 | 0 | 0 |
| | 16 visits | 410.93 | −13.60 | 18.79 | 17 | 12 |
| | 32 Visits | 368.13 | −56.41 | 29.16 | 12 | 18 |
| | Highest validation mean | 475.81 | +51.28 | 13.58 | 17 | 0 |
| | Paired test | 466.10 | +41.57 | 13.33 | 9 | 0 |

Choosing the highest mean earned more on both sets. The test kept the cheaper eight-visit policy on 20 and 23 fits. The mean rule kept it on 14 and 15. The test missed some gains. The absence of a loss in these 64 comparisons gives no guarantee on a particular new fit.

## When Does a Shared Evaluation Save Time?

[`EpisodeStart::paired`](../design/learning.md#share-the-first-steps-of-a-pair) shares environment calls until the policies first disagree. If two episodes of lengths L and R share C initial actions, the simulator runs L + R − C steps. Two separate evaluations would take L + R steps.

In 1,596 pairs this saved 143,431 of 575,951 steps, leaving 432,520. The environment forked 847 times. The Arm64 and x86-64 audits produced identical files. Each audit matched two separate evaluations on rewards bit for bit, episode lengths, boundaries, observations, actions, and policy random states. On 9,110 shared decisions, the two policies finished drawing in different random states.

| Policy Comparison | Steps Saved | Arm64 Time Ratio | `x86-64` Time Ratio |
| --- | ---: | ---: | ---: |
| CartPole, same feedback | 50% | 0.542 | 0.531 |
| FrozenLake, trained Q table, greedy vs. ε = 0.02 | 35% | 0.880 | 0.863 |
| FrozenLake, greedy vs. ε = 0.80 | 1.3% | 1.003 | 1.160 |
| `Acrobot`, change action after 40 steps | 21% | 0.824 | 0.851 |
| `Acrobot`, change the first action | 0% | 1.002 | 0.999 |
| Pendulum, UCT at 12 vs. 13 visits | 50% | 0.981 | 0.991 |
| Pendulum, UCT at 12 vs. 24 visits | 0.5% | 1.000 | 1.008 |

Ratios below one favor pairing. Pendulum still pays for two searches even when every real action agrees. Early disagreement leaves little work to share. Timings vary more on x86-64. For example, the sixth and fifteenth ordered ratios at ε = 0.80 were 0.799 and 1.461.

The [full results](../../crates/bench/measurements/samples.md) (`validation/paired.csv`) cover 12 comparisons per machine. Each audit used 128 standard starts plus five time limit checks. The prefix percentage divides shared steps by the sum of the shorter path lengths on standard starts. Steps saved uses the total calls from both separate evaluations in the timing run. Each time ratio is the median of 20 matched blocks with balanced method and policy order. Median and P95 microseconds describe block averages per episode pair. Throughput uses total pairs divided by elapsed time.

Run the [audit](../../crates/bench/compare/paired/audit.rs) separately from the [timings](../../crates/bench/compare/paired/timing.rs) on an idle core.

```bash
cargo build --release -p arbolearn-validation --features tuning --example paired
target/release/examples/paired audit > audit.csv
target/release/examples/paired time > time.csv
```

The [tuning example](../../crates/validation/examples/tuning.rs) now pairs the fixed policy with the selected policy on fresh starts. If a guarded run accepted no changes, it reuses the identical deterministic result. All 256 [held-out rows](../../crates/bench/measurements/index.md#validation-tuning) matched the earlier evaluations byte for byte. A sequential race can already have scores for the incumbent. Keep those cached scores when charging for new evidence.

## Stop a Comparison Early

Use [`PairedGate::race`](../../crates/validation/src/race.rs) to budget pairs as you go. Each `EpisodeStart` recreates the same streams as the full evaluator. Pass in a resettable environment and a frozen policy.

```rust
use std::num::NonZeroUsize;

let run = gate.race([8, 16, 32], seed, NonZeroUsize::new(64).unwrap(), |&budget, start| {
    start.evaluate(environment(), &mut controller(budget), 500)
        .map(|episode| episode.reward)
})?;
let budget = run.choice;
let episodes: usize = run.episodes.iter().sum();
```

A challenger can win on a prefix. The test also stops for evidence of a loss, when even maximal future gains cannot win, or at the pair limit. The incumbent stays in all three cases. A later comparison reuses the incumbent's returns on common starts, extending the sequence as needed. At most two score histories are live. The final contest reads any saved prefix without adding scores. With a single challenger, including [confirmation after training](../design/tuning.md), the race stores no per-episode scores. Sum `run.episodes` to charge for evaluations. Doubling the sum of `contest.pairs` can count reused starts twice.

The example compares each requested episode with the corresponding full run. All 64 fits yielded the same choice with and without early stopping. That agreement is specific to this experiment. A strong early run can cross the threshold before a late reversal. Estimate the chosen controller's return on independent starts.

| Training Seeds | Procedure | Episodes per Fit | Real Steps | Requested Visits |
|---|---|---:|---:|---:|
| 30000--30031 | Full | 192 | 71,200 | 1,301,371 |
| | Early stop | 128.88 | 49,892 | 910,430 |
| 40000--40031 | Full | 192 | 76,877 | 1,393,138 |
| | Early stop | 127.00 | 53,235 | 942,596 |

Across 128 comparisons, 27 promoted a challenger, 46 found evidence of a loss, 53 ran short of possible gains and two used all pairs without a decision. The figures exclude training and test episodes. A cached leaf can serve several visits. Even with early stopping a short deployment may favor a fixed budget. When real episodes are scarce, [check predictions directly](budget.md#diagnose-a-reversal) and distinguish success in a simulator from performance in the task.

```sh
cargo test -p arbolearn-validation
cargo run --release --example cart_pole_model -- --budget-gate
```

## What the Test Protects

Fix the list, the order, reward bounds, margin, and risk before collecting validation data. Use a known range of possible **episode totals**. Sample extrema can miss rare outcomes and invalidate the test. Reset the task and policy every episode. Independent starts suffice. The two controllers in each pair can share randomness.

Let `D` be the new return minus the incumbent return on one start, `B` the width of the reward range and `m` the required gain. Under the null hypothesis the conditional mean of `D` given all previous pairs is at most `m`. For each fixed fraction `f` in the [implementation](../../crates/validation/src/evidence.rs), form a product over episodes.

```text
X = (D − m) / (B + m)
wealth(f) = product(1 + f X)
evidence = mean of wealth(f) across fractions
```

Since `D` is at least `−B` and `0 < f < 1`, every factor is positive. Its conditional expectation under the null is at most one. Each product and their average are nonnegative supermartingales starting at one. The code sums logarithms and combines the products on a common scale. This uses the betting method of [Waudby-Smith and Ramdas](https://arxiv.org/abs/2010.09686).

For `K` candidates there are `M = K(K − 1)/2` possible comparisons in order. The current choice depends on the validation results. Count **all** those pairs even though only `K − 1` comparisons run. Each fixed null pair has probability at most `risk / M` of reaching `M / risk` by Ville's inequality. A union bound covers every possible promotion in this list. Here `M = 3` and the threshold is 60. A singleton keeps its only controller.

The bound concerns expected return for one list. A realized episode can still be worse. Reusing the data to design additional controllers, changing the order or testing many new fits needs separate error control. The 5% risk applies per fit. Do not feed correlated visits from a changing tree to this test. Use fresh complete trials. For related work with logged data see [Thomas, Theocharous, and Ghavamzadeh](https://proceedings.mlr.press/v37/thomas15.html).

## Calibrate Readouts from Fixed Rows

Use `PairedGate::race_on(controllers, &rows, score)` for paired positions or previously computed returns. The score closure receives a controller and the same row for each comparison. A row can hold all the decisions extracted from one tree. The early stopping rule and assumptions match `race`. `incumbents()` returns the winning index for each prefix, using the threshold for the whole list.

An alternative is [`PairedGate::screen_on`](../../crates/validation/src/screen.rs). It compares every challenger to the **same** fallback on all rows. With `k` challengers and risk `alpha` the admission threshold in evidence units is `k / alpha`. Each null challenger crosses with probability at most `alpha / k` under the assumptions above. The union bound covers all admitted challengers, even when the scores on one position are correlated. Each method has its own risk budget. If deploying the better result of multiple tests, allocate the risk across them in advance.

When one tree supplies several controllers, use [`PairedGate::panel`](../../crates/validation/src/screen/panel.rs) to avoid storing the score matrix.

```rust
let mut panel = PairedGate::new(0.0..=1.0, 0.05)?.panel(3)?;
for position in calibration {
    let tree = search(position);
    panel.observe(&[played_score(&tree), keep_score(&tree), fitted_score(&tree)])?;
}
let screen = panel.screen()?;
let choice = screen.targets_with(arbolearn::root::Rule::Argmax)?;
```

The first column is always the fallback. Submit all scores from one position together. A missing, extra or out-of-range score rejects the entire row. `screen()` takes a snapshot with the same means, evidence and threshold as `screen_on` on that prefix. It can be called after any positive number of rows. State size grows with the number of controllers. Branch means merge across workers, but the sequence of paired differences still matters for decisions on prefixes. The [controlled search experiment](budget/critical.md#choose-a-reader-and-a-budget-together) tests both a fixed fallback and one fallback per cost ceiling.

Each controller is a [root branch](../../src/root/_samples.rs) whose visits are the calibration rows and whose value is their mean return. `screen.eligible()` includes the fallback. `screen.targets_with(Rule::Argmax)?` selects the first highest mean among these branches. A stochastic readout can choose one controller for a whole episode. Choosing by state within an episode changes the policy and needs its own evaluation.

Order candidates by increasing cost to get a choice at each budget ceiling. The race tests upgrades against its current incumbent. It can retain a cheaper policy when the evidence for the next improvement is weak. Screening can admit two policies with similar scores when both beat the original baseline. It gives no guarantee about their relative order. For both methods, commit to the score bounds, candidates and ordering before seeing the calibration set. Evaluate the resulting choices on independent rows.

### Guard Each Increase in Budget

If the last choice is the one to protect, pass the ordered costs to [`budget_panel`](../../crates/validation/src/screen/budget.rs). Equal costs form one group. At a new cost all candidates face the same previous winner. A promotion requires both a higher mean and enough paired evidence of a gain above the specified margin. The highest mean among qualifying challengers wins. Ties favor the first qualifying entry in the supplied order.

```rust
let mut panel = PairedGate::new(0.0..=1.0, 0.05)?.budget_panel(&[0, 8, 8, 32, 32])?;
for scores in calibration_rows {
    panel.observe(&scores)?;
}
for selection in panel.choices()? {
    println!("{} {} {}", selection.ceiling, selection.incumbent, selection.index);
}
```

The incumbent depends on the same observations. Testing only the observed pair at each ceiling can therefore spend too much risk. Before seeing any scores, allocate the risk uniformly across all possible pairs. With one direct action and two readers at each of 8 and 32 visits there are two challenges at 8 visits. At 32 there are six, because either reader could face any of the three cheaper controllers. The bound covers all prefixes of the stream under the same conditional mean assumption as the paired test. Choosing a new prefix can change earlier choices. Use one frozen prefix for the whole schedule and evaluate on independent rows.

Each observation costs one pass through the comparisons. The panel stores running evidence per pair and scores per controller. Storage stays constant as the number of trials grows. If comparing to a fixed reference is enough, the ordinary panel requires only linear space in the controller count. The [critical tree experiment](budget/critical.md#test-the-next-change-against-the-last-choice) measures the tradeoff. The Othello runner also reports `gate=previous` for the same rows when using `--readouts` with separate calibration positions.

## Compare Both Gates on Solved Positions

The [Othello runner](../../crates/burn/examples/othello/decisions/explain/readouts.rs) can calibrate on separate positions before opening the test panel. The fallback uses the policy network without search. The fixed list then adds the played action and Keep + prior (inverse temperature 10) at each budget. Each method uses a risk level of 0.05 over its own list. The paired outcome is the solver return of the selected action, between −1 and 1. Improving a loss to a win counts twice as much as improving it to a draw.

```sh
for pair in "select 71257" "test 62117"; do
  set -- $pair
  cargo run --release --manifest-path crates/bench/compare/Cargo.toml -- positions "out/$1" 1024 "$2"
done
"$runner" --sweep-training "$fit" --calibrate out/select/endgames-14.json \
  --positions out/test/endgames-14.json --readouts --budgets 8,16,32,64,128,256
```

First, on different calibration and test seeds 52147 and 96043, the sequential race protected all 24 [root-trained fits](training.md). On 24 child-trained fits it often kept an early improvement. It averaged 78.0 visits and 735.1 optimal actions for Rust, 29.3 visits and 724.5 optimal actions for JAX. Using all 256 visits gave 761.0 and 763.9. An improvement over the direct policy is easier to establish than a small gain over an already strong incumbent.

The command above uses two fresh panels and six new initialization seeds, 2032 through 2037. Each model trained for six epochs. The table gives the mean number of optimal actions out of 1,024 at a ceiling of 256 visits. The visit columns show the selected budgets. Both gates evaluate the same candidates. The highest tested budget has no privileged place in the selection.

| Value Labels | Trainer | Direct | Always 256 | Race | Visits | Screen | Visits |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Roots | Rust | 634.3 | 564.8 | 634.3 | 0 | 634.3 | 0 |
| Roots | JAX | 634.7 | 566.2 | 634.7 | 0 | 634.7 | 0 |
| Children | Rust | 639.7 | 756.8 | 731.7 | 77.3 | 756.8 | 256 |
| Children | JAX | 637.0 | 756.7 | 735.3 | 152.0 | 756.7 | 256 |
| Children in rounds | Rust | 646.2 | 752.0 | 704.8 | 52.0 | 749.2 | 234.7 |
| Children in rounds | JAX | 643.5 | 753.5 | 708.3 | 50.7 | 754.7 | 256 |
| Stratified children | Rust | 639.8 | 731.8 | 704.3 | 34.7 | 733.5 | 234.7 |
| Stratified children | JAX | 641.8 | 733.5 | 707.8 | 38.7 | 735.2 | 213.3 |

The [stratified schedule](training.md#track-the-outcome-mix-in-each-batch) spread rare outcomes across batches. It gained optimal moves over direct play but cost both trainers more than 20 correct moves at 256 visits compared with shuffling the same children together.

All 12 root-trained models kept the fallback with either rule. With randomly ordered children the screen chose the original recommendation at 256 visits in all 12 cases. In rounds, the screen sometimes selected Keep + prior. That change could help or hurt on the test panel. Both methods protect expected return against a specified baseline under the [sampling assumptions above](#choose-on-paired-episodes). Neither certifies every realized score, every budget increment, or the winner between two training libraries. The risk level does not cover choosing between the methods after inspecting the test outcomes.

## Test the Outcome Filter

Use the [independent value pools](training.md#keep-forced-losses) and keep seed 88453 for choosing a readout and budget. Report only on seed 91079. Each pair gives mean optimal moves out of 1,024 and mean regret across six initialization seeds. The screen uses the same candidates and confidence setting as above.

| Pool | Trainer | Direct | Always 256 | Screen | Mean Visits |
| --- | --- | ---: | ---: | ---: | ---: |
| Filtered | Rust | 674.2 / 0.582 | 579.2 / 0.756 | 674.2 / 0.582 | 0 |
| Filtered | JAX | 674.2 / 0.582 | 587.7 / 0.745 | 674.2 / 0.582 | 0 |
| All outcomes | Rust | 669.5 / 0.592 | 767.3 / 0.418 | 761.8 / 0.427 | 234.7 |
| All outcomes | JAX | 672.5 / 0.588 | 764.5 / 0.423 | 762.2 / 0.429 | 256 |

The screen kept the direct policy in every filtered run and selected search in every run with all outcomes. It chose 128 visits once. The best choice on the calibration panel can still lose to another tested budget on new data. Improving the training sample and checking the deployed budget address different risks.

## Protect a Baseline inside the Tree

A search visit to a fitted model gives no new observations of the real task. [Safe Policy Improvement with Baseline Bootstrapping](https://proceedings.mlr.press/v97/laroche19a.html) fixes the action probabilities of a reference policy where the data provide little support. [The authors of MCTS-SPIBB](https://proceedings.mlr.press/v202/castellini23a.html) use this constraint during MCTS. The [finite Rust implementation](../../src/rl/mdp/_policy/_baseline.rs) takes a different route. It compiles the constraint into the transition table once, so every decision inside the tree uses the same probabilities. It implements the policy restriction. The papers' statistical guarantees need additional assumptions.

Let `F` be the actions at a state whose observation count is below the threshold. Let `b` be the baseline and `m` the sum of its probabilities outside `F`. Choosing an available action `a` now means drawing from the following law.

```text
P'(outcome | a) = sum over i in F of b[i] P(outcome | i) + m P(outcome | a)
```

An outcome includes a reward, a successor, and a discount. The same identity holds for expected returns at every fixed continuation. A policy over choices allocates the free mass `m`. It can allocate some to an action of zero baseline probability if its data meet the threshold. When `m` is zero the single choice implements the entire baseline. No extra environment step or discount is required.

1. For recorded transitions use [`data.baseline_model(start, &baseline, minimum)`](../../src/rl/mdp/_empirical.rs). It uses the counts in the data. It can omit an unobserved legal action only when the threshold is positive and the baseline assigns that action exactly zero mass. A live endpoint after truncation needs its own baseline and samples. To use an independent simulator and counts, pass `|s, a| data.visits(s, a)` to `Mdp::baseline_model`.
2. Search `plan.model()`. Use `plan.conditional_baseline()` for the initial priors. For risk-neutral planning, [merge repeated successors](../../crates/mdp/src/coalesce.rs) with `coalesced()` before compiling `FiniteModel`. The expected reward and discount conditional on each successor suffice. Terminal outcomes can share one terminal ID.
3. On the real task, use [`plan.deploy(planner.recurrent())`](../../src/rl/mdp/_policy/_baseline/_deploy.rs). The wrapper gives the controller the smaller action set and samples the physical action. `decision.info` retains the complete inner decision. For a single offline row, `expand_choice` converts a recommended action and `expand_targets` converts the teaching distribution. `expand_policy` converts a list of recommendations.

When the inner policy is stochastic, the probability of a free action is `m` times **its execution probability**. For example a recommendation with mass one and a teaching target of 0.6 gives a behavior probability of 0.75 when `m = 0.75`. Sampling from the teaching target would give 0.45. `Collector::new(plan.deploy(controller))` records the physical probability for either rule. Apply any exploration to the inner controller. Uniform exploration over the full environment after deployment would undo the constraint.

### Replay the Actions that Reached the Environment

Use [`plan.evaluator(&mut teacher)`](../../src/rl/mdp/_policy/_baseline/_replay.rs) with `reanalyze_vtrace`. The teacher runs once per batch on the reduced observations and original seeds. At a free action it supplies the conditional probability. At a protected action it supplies only a state value and any cost already included there. If the action was legal but had too little data and no baseline mass, the adapter returns probability zero. An action that was never legal fails validation.

Suppose that action 2 has a protected probability of 0.25. The immediate rewards for actions 0, 1, and 2 are 0, 1, and 5. If the teacher allocates free mass with probabilities 0.25 and 0.75, it sees Q values 1.25 and 2. The physical policy is `[0.1875, 0.5625, 0.25]`. Its value of 1.8125 agrees with the reduced policy. The physical Q for action 1 is 1. Reusing the reduced Q of 2 would charge the protected branch twice. This is why the adapter returns a policy estimate. Use a separate physical critic if individual action estimates are needed.

Regularization on the conditional policy charges the state once per decision, including when a protected action is drawn. A bootstrap already includes it. A different objective, the KL between the two expanded distributions, scales conditional KL by `m`. Indeed the protected terms vanish and the factors of `m` cancel inside each logarithm. Choose the intended scale before fitting the value function. The [enumeration test](../../src/rl/mdp/_policy/_baseline/_replay/tests.rs) checks the conditional objective by averaging over every physical action.

### Separate Data from Search Visits

Run `cargo run --release --example offline`. The [example](../../examples/offline.rs) gives two actions known rewards of 0.6 and 0.8. The third pays one with probability `p` and zero otherwise. The baseline probabilities are 0.65, 0.34 and 0.01. Collect 128 observations of each known action and `n` of the third. Fit a model for every possible success count. Weight the deployed returns by the exact binomial probabilities. The table uses the search recommendation for the free mass, zero search noise, and the same baseline before improvement. The protected controller requires eight observations and combines outcomes that end the episode.

| True Probability | Samples | 2 Visits | 256 Visits | Protected, 2 Visits | Protected, 256 Visits |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.25 | 1 | 0.8000 | 0.6625 | 0.7945 | 0.7945 |
| 0.25 | 4 | 0.8000 | 0.7979 | 0.7945 | 0.7945 |
| 0.25 | 32 | 0.8000 | 0.8000 | 0.8000 | 0.8000 |
| 0.95 | 1 | 0.8000 | 0.9425 | 0.8015 | 0.8015 |
| 0.95 | 4 | 0.8000 | 0.9222 | 0.8015 | 0.8015 |
| 0.95 | 32 | 0.8000 | 0.9499 | 0.9499 | 0.9499 |

At two visits the unconstrained search compares the two leading priors. With more visits it discovers a third action that can appear perfect. At `n = 1` and `p = 0.25`, a single lucky observation makes that action win a quarter of the time. The true return drops to `0.75 × 0.8 + 0.25 × 0.25 = 0.6625`, below the baseline of 0.6645. Fixing its probability at 0.01 gives `0.99 × 0.8 + 0.01 × 0.25 = 0.7945`. At `p = 0.95` the same constraint delays discovery of the best arm. The count threshold is a study parameter. The experiment gives no universal cutoff.

Keeping separate chance nodes for the protected outcomes changed the first protected result at two visits to 0.5965. With the same model and priors, combining the terminal rewards resolves each action on its first visit. At zero visits the double-precision conditional policy expands back to the baseline. In the host search, converting priors to single precision changed the baseline return by about two billionths.

## Guard a Change at the Root

The [robust baseline regret problem](https://arxiv.org/abs/1607.03842) compares a candidate and a baseline in the same uncertain environment. We use a smaller problem at a single decision. Supply a baseline `p`, a proposed distribution `q`, and simultaneous bounds `[lᵢ, hᵢ]` on the value of each action **followed by the baseline**. Keep the opponent fixed. The [root guard](../../src/root/_guard.rs) works with any source of proposals. One possibility is the final policy of a higher-budget search.

For a deployed distribution `r`, define `dᵢ = rᵢ − pᵢ`. Require each coordinate to lie between the corresponding entries of `p` and `q`. The worst expected improvement over the box of possible values is

```text
G = sum of dᵢ lᵢ over positive changes + sum of dᵢ hᵢ over negative changes.
```

We maximize the mass moved, `sum |dᵢ| / 2`, subject to `G ≥ 0`. Scaling every change by one fraction scales `G` by the same fraction. A losing proposal cannot gain by this method. Instead, take probability from donors in order of increasing upper endpoint and give it to recipients in order of decreasing lower endpoint. Each slot stops at its proposed probability. Exchanging a worse donor or recipient for an available better one improves the bound without changing the amount moved. Thus for every possible amount this ordering maximizes `G`. The marginal gains decrease. Keep going after they become negative until the accumulated gains run out, taking a fraction of the last transfer if necessary.

For example, move from `[1, 0, 0]` toward `[0, 0.25, 0.75]` when the three return intervals are `[1, 1]`, `[2, 3]`, and `[0, 4]`. The second action provides at least 0.25 gain, enough to cover moving 0.25 to the uncertain action. The result `[0.5, 0.25, 0.25]` keeps half the proposed change.

The [numerical check](../../src/root/_guard/_check.rs) accounts for the actual mass of each output row. It scales values by a power of two and subtracts a common center. Outward rounding usually settles the sign. If the interval includes zero, an [exact check](../../src/root/_guard/_check/exact.rs) compares the two weighted sums in units of the smallest subnormal cubed. Even a loss of a single subnormal counts. Near zero the algorithm may retain less change or return the original baseline if rounding the transfers would make the result worse. Tied endpoints favor earlier slots. A full acceptance takes linear time. The two sorted lists take at most `O(n log n)` time and linear space.

Use `TrainingTargets::guarded` when both policies contain the same slots in the same order. It clears the old value. Otherwise, call `write_policy` twice with the same action mapping, include all actions with positive mass on either side, and call `root::guard_policy` on the two rows. Expand a restricted model's recommendations into physical action probabilities first. Sample the result and record the new execution probability. The guarantee applies to its expectation. Executing an earlier recommendation or taking the mode can change that expectation.

### Deploy a Guarded Controller

Use [`Guarded`](../../src/rl/control/_guard.rs) for a table, a learned actor, or a planner that implements `ActionProbability`. It needs the complete physical action set. For example, suppose a search always recommends a move with a high predicted value. The baseline gets 1 from its usual move. The recommendation could get anything between −1 and 5.

```rust
use arbolearn::rl::{Discrete, Policy, control::{Collector, Guarded, QTable}};
use arbolearn::{rng::Rng, root::Rule};

let mut q = QTable::default();
q.set(0, 'b', 5.)?;
let controller = Guarded::new(q.policy(Rule::GREEDY),
    |_: &Discrete<i32, char>, a: &char| match a {
        'a' => (1., (1., 1.)),
        _ => (0., (-1., 5.)),
    });
let mut actor = Collector::new(controller);
let row = actor.act(&Discrete::new(0, ['b', 'a']), &mut Rng::new(1))?;
assert_eq!(row.action, 'a');
assert_eq!(row.info.probability, 1.);
assert_eq!(row.info.targets.proposal.action, 'b');
```

The second argument to `Guarded::new` returns the baseline probability and an interval for each action. The controller retains the original decision for training. A planner using `Play::Recommended` can have a uniform training target yet place all execution mass on one action. With `Play::Improved` the controller combines the probabilities of repeated proposals. `TrainingTargets::probabilities_for` also exposes this calculation on an arbitrary list of physical actions.

If the distribution passes, the controller preserves the action and random stream. A changed row requires a fresh sample. `Collector` then records the conditional mass of the executed move. Keep extra exploration inside the guard. A later uniform override could undo its protection. A failed batch restores every action stream. A recurrent controller still has to handle a changed action or a failed batch in its own state.

### Use the Right Continuation

[`Mdp::guarded_countdown`](../../src/rl/mdp/_policy/_guard.rs) computes the exact baseline continuation on a supplied model for each remaining horizon. Popping the policies from the end gives a policy at least as good in expectation as the baseline, up to rounding. For the induction step, the root check with the baseline tail gives a nonnegative change. Replacing that tail with the previous guarded layer adds another nonnegative change because discounts are nonnegative. Returned values include the latter change.

An example has two choices. Cashing out earns three. Waiting earns one and returns to the same state. With a unit discount and four steps, a proposal to always wait becomes three waits and a cash payment, worth six. Reusing the first decision all four times would earn only four. The test also checks random transitions and different edge discounts. The result applies to the supplied model. Approximate search means can have the wrong continuation and model error can reverse a comparison.

### Collect Independent Evidence

[`BoundedMean`](../../crates/validation/src/mean.rs) lives in the optional validation crate. Give each unknown mean a share of the allowed failure probability before observing data. For a range fixed in advance, transform returns to `[0, 1]`. Every observation must have the same conditional mean `m` given the past. Extra visits to a fitted model cannot improve a bound on the real mean. For adaptive collection, a fresh return from a fixed rollout policy can qualify even when earlier observations determine which action to sample next.

- `fixed()` requires a sample count fixed in advance. At observed mean `x` it inverts `n KL(Bernoulli(x) || Bernoulli(m)) = log(2 / risk)` on either side. Convexity bounds the conditional moment generating function of a bounded observation by that of a binary observation with the same mean.
- `anytime()` covers all sample counts at once. Following the [betting approach](https://arxiv.org/abs/2010.09686), for a fixed fraction `f` and proposed mean `m > 0` multiply by `1 − f + f X / m` on each observation `X`. At the true mean this nonnegative process starts at one and each factor has conditional expectation one. A [time-uniform bound](https://arxiv.org/abs/1810.08240) controls the chance that the product ever exceeds the reciprocal of its risk allocation. Concavity of the log gives a lower bound of `n log(1 − f) + n x log(1 + f / ((1 − f) m))` on the log product. The implementation solves for `m` directly. It tests 28 fractions on each side with share `1 / (k (k + 1))` of that side's risk for index `k` starting at one. Repeat on `1 − X` for the upper endpoint.

The risk statement holds for one selected procedure under these assumptions, in exact arithmetic. Selecting a procedure after seeing its outputs or reusing a fixed-count bound at several data-dependent sample sizes needs additional control. The [test](../../crates/validation/src/mean/tests.rs) propagates the probability of every Bernoulli success count for 101 true means through 96 observations. For the sequential check it removes paths on their first miss.

### Compare the Cost of Caution

Run the same `offline` example with `minimum=0 merged=true` and no count restriction. For each data set keep the last accepted distribution from budgets 0, 1, 2, 4, 16, 64, and 256, starting from the baseline above. In this one-step task all continuations end immediately. Each procedure uses 5% risk on the unknown arm. The same event covers all seven proposals at one sample size. The table reports expected returns at 256 visits. The Hoeffding radius is `sqrt(log(40) / (2 n))`.

| True Probability | Samples | Unguarded | Hoeffding | Fixed | Anytime |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.25 | 1 | 0.66250 | 0.80000 | 0.80000 | 0.80000 |
| 0.25 | 4 | 0.79785 | 0.80000 | 0.80000 | 0.80000 |
| 0.95 | 1 | 0.94250 | 0.80000 | 0.80000 | 0.80000 |
| 0.95 | 32 | 0.94987 | 0.80000 | 0.87799 | 0.82906 |
| 0.95 | 128 | 0.95000 | 0.94151 | 0.94971 | 0.94593 |

The guards retain the 0.8 decision at low data counts even when the unknown arm is superior. The `_drop` columns in the output give the probability of **any** true drop greater than `1e-12` along the path, including a change from the original baseline. Even when the final mean rounds to 0.8, an intermediate decision can lose. At true probability 0.25 and 32 samples these probabilities are 0.0101%, 0.671%, and 0.117% for Hoeffding, fixed, and anytime respectively. Statistical bounds leave residual risk.
