# When One More Visit Forces the First Proposal

A scheduled sweep with eight proposals and 32 visits gives each proposal four observations. Visit 33 goes to slot zero. At that point `Outcome::best_slot` and `SampledPlanner::recommend` must choose slot zero, even if all five observations were poor. Visit counts decide before mean return can break a tie.

More generally, after `8k + r` visits with `0 < r < 8`, only the first `r` slots can win by visits. This happens in fixed, fresh coverage rounds without model error. Earlier studies cover [elimination](../../../continuous.md#choose-a-finalist-after-a-partial-round) and [cached transitions](../../../sampled-width.md#isolate-the-effect-of-a-partial-final-round).

For equal coverage, stop at a round boundary. To use every observation and let all slots compete, read `Outcome::best_mean_slot` after `search`. That picks the first highest mean. The default `repeated_sweep` play policy shares ties uniformly. The visit rule keeps its existing contract. The argument only covers scheduled visits, before any adaptive allocation.

## Measure the Effect on Held-Out Starts

The [protocol](protocol.md) fixes two panels of 64 roots, Sequential and Shared scenarios, two starting budgets, and five extensions each. Every comparison keeps the proposals and the original observations. Each controller receives the same 64 held-out episode starts within a root. Larger returns are better.

C chooses the highest mean at the last complete round. V chooses by visits and M by mean at the extended budget. Each combination of panel and scenario mode gives one cell. The table shows the range of the four cell means. The last two columns compare decisions on paired roots.

| Task | Visits | C | V | V − C | M − C |
| --- | --- | ---: | ---: | ---: | ---: |
| CartPole | 32 → 33 | 231.92 to 252.61 | 66.43 to 70.29 | −182.32 to −165.48 | −0.27 to +0.26 |
| CartPole | 128 → 129 | 236.50 to 253.43 | 66.43 to 70.29 | −183.14 to −170.07 | 0 |
| Pendulum | 32 → 33 | −1,021.03 to −811.11 | −1,514.49 to −1,452.43 | −641.32 to −493.46 | 0 to +1.10 |
| Pendulum | 128 → 129 | −992.13 to −795.20 | −1,514.49 to −1,452.43 | −657.23 to −522.36 | 0 |

V lost to C on average in all 48 controller cells with 1, 4, or 7 extra visits. These cells share roots. Once the eighth visit restored equal counts, V and M always agreed. Completing a round could still cost up to 1.50 points on CartPole and 2.66 on Pendulum in these cell means.

Two cases at seed 28,501,045 separate the causes. Slot numbers start at zero.

- CartPole, Sequential, 32 → 33. Slot 5 kept the highest mean and scored 500 on validation. Counts forced slot 0, which scored 9.046875. Replacing the last observation 32 times never changed either choice.
- Pendulum, Shared, 32 → 36. Slots 1 and 3 both received an extra visit. Both rules switched from slot 1 to slot 3 and lost 358.18 points. Replacing the extra scores with independent estimates of their means kept slot 1. Across 32 fresh replacement rounds the selected return had a standard deviation of 120.35. The extra evidence alone could change the decision.

## Check an Exact Counterexample

Each binary proposal is equally likely to be safe (always 6) or risky (0 or 10 with equal probability). In the [exact calculation](../../../../../../crates/bench/measurements/samples.md) (`binary.csv`), one extra visit always gives V an expected 5.5. With four rounds, C scores 5.25667 under Sequential and 5.68604 under Shared. Independent risky copies have more chances to win by luck. Forcing slot zero helps in the first case and hurts in the second.

Even **five complete Shared rounds** lose to four in expectation. A menu contains both actions with probability 254/256. In a mixed menu all risky copies see the same outcomes. At four rounds the safe action wins with probability 11/16. At five rounds it wins outright with probability 16/32 and ties with probability 10/32. By symmetry a tie gives it half the wins across mixed menus. The expected change is `(254/256) × (21/32 − 11/16) = −127/4096`. Equal visits remove the prefix restriction but leave this sampling effect.

The [leave-one-round-out test](omit/) holds proposals and transition probabilities fixed. Changing only the correlation between draws reverses the effect of voting. Neither control task shows a reliable gain over reading the highest mean.

## Skip Trials Without Changing the Mean Winner

For a fixed fresh schedule, the last partial round changes each proposal's final count. The [bounded readout](../../../../../../src/rl/planning/proposals/_sweep/bounded.rs) uses that count in both endpoints of the possible final mean. An extra trial can improve a score, but it cannot by itself disqualify a proposal with fewer trials.

The [proof checks](../../../../../../crates/bench/measurements/index.md#budget-settled-sweeps) use eight slots, four or sixteen complete rounds and one, four, or seven extra draws. Each row below includes 1,152 decisions across two panels of 64 seeds, three random stream conventions, and three final widths. The same seeds recur across conditions. Replaying the full and filtered schedules yielded **the same highest-mean action in all 6,912 decisions**.

| Task | Rounds | Different Action by Visits | Full Steps | Executed Steps | Saved |
| --- | ---: | ---: | ---: | ---: | ---: |
| Binary | 4 | 249 | 41,472 | 37,771 | 8.9% |
| Binary | 16 | 280 | 152,064 | 142,039 | 6.6% |
| CartPole | 4 | 523 | 2,647,631 | 2,242,582 | 15.3% |
| CartPole | 16 | 517 | 9,633,608 | 7,544,420 | 21.7% |
| Pendulum | 4 | 597 | 8,294,400 | 7,709,200 | 7.1% |
| Pendulum | 16 | 598 | 30,412,800 | 26,714,800 | 12.2% |

The third column counts decisions where the visit leader and mean winner proposed different physical actions. It cannot tell which one would perform better on a fresh episode. Bounds are [0, 10] for binary, [1, 500] for CartPole and [−3400, 0] for Pendulum. Each of 200 pendulum steps costs at most π² + 0.1 × 8² + 0.001 × 2², below 17. The table counts simulator work. A wall clock also includes endpoint calculations and the cost of extracting smaller batches.

Each hexadecimal mask identifies seeds using the convention below. `short_winner` marks a mean winner outside the prefix, `changed_action` accounts for duplicate actions, and `saved_work` marks any skipped trials. `after_skip` counts later trials that still needed their original stream positions. To reproduce, follow the [bounded sweep instructions](../README.md#reproduce) including the partial panel.

## Read the Files

[Summary](../../../../../../crates/bench/measurements/samples.md) (`summary.csv`) reports means and standard errors (`_se`) across 64 roots per row, including unchanged decisions. `steps` counts environment steps for the search alone. `visit` is V − C, `restriction` is V − M, and `score` is M − C. The alternative decomposition uses `frozen` and `within`, restricting the old means first and then updating the scores. `greedy` compares uniform ties with the same policy at the complete round. `excluded` counts different winning slots. `change_m` and `change_v` count different actions from C, while `change_vm` compares V with M.

M0 and V0 replace extra observations with separate estimates of their expectations. MM and VM average returns across 32 replacement rounds. For each rule, `center` measures the change up to the mean replacement, `noise` the change from there to the replacement average, and `realized` the remaining difference to the observed result. `_sd` gives the root mean square of within-root standard deviations and `_flip` the fraction of replacement choices differing from M0 or V0. Calibration itself has sampling error for controllers.

[Cases](../../../../../../crates/bench/measurements/index.md#budget-settled-sweeps) preserves every loss and gain for the four main comparisons. Read each hexadecimal mask from its least significant bit. Bit `i` identifies seed `first + i`. Neither bit set means a tie. Each `_seed` gives the first minimum, even if the minimum is zero.

## Reproduce

The [Rust probe](../../../../../../crates/bench/compare/settled/sweeps/partial/partial.rs) checks full searches and recommendations against the same 136-visit sequence. Run the [combined check](../README.md#reproduce) from the repository root. The original x86-64 run used Rust 1.100.1. Math library differences can affect exact controller comparisons across hosts.

The archived probe also required every recommendation to use the full budget. A later optimization proves the winner with one successful backup when exactly one visit begins a new round. The combined check expects one call there and the complete budget in all other tested cases. It still compares the action to full search and checks every requested transition against the tape.

```sh
scripts/bench/settled-sweeps
```
