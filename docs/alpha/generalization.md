# Alpha Validation across Tasks

## Protocol

Freeze the [existing comparison](../design/generalization.md) before evaluating an additional panel. Keep the same task implementations, default sampled search rules, model fitting, readout, and action sets. Use 1 and 32 visits, a simulation depth of 24 and at most 64 primitive steps in control tasks. Report all 14 tasks separately. The comparison tests a budget change under those limits. It does not estimate the benefit of search over every possible baseline.

Use 32 new evaluation seeds starting at 1743000. Fit the dry and slippery lake models on 1742968 through 1742999 and reuse each snapshot for both budgets. Repeat the information diagnostics on the same 32 evaluation seeds. Do not tune on this panel or replace a seed. Keep ties, losses, training failures and incomplete runs visible. Check the previous development and held-out panels for changes.

```sh
cargo run --release --locked --example generalization -- --first-seed 1743000 --csv --exact > alpha.csv
cargo run --release --locked --example generalization -- --first-seed 1743000 --csv --beliefs > alpha-beliefs.csv
```

The primary comparison uses each task's episode score. Count strict changes within a seed. Compute the mean and its standard error across the 32 paired differences. The lake diagnostic integrates the same frozen policy over the true transition law. For hidden information, check complementary initial signals and the bounds on strategies with the same public history. Report the diagnostic independently of observed wins.

A valid run has 896 main records, 384 belief records, finite scores, correct root visits and policy mass, and no violations of the work and information bounds. A larger budget can lower the score. Keep those pairs for regression checks.

## Results

The [main table](../../crates/bench/measurements/index.md#general-budget-panels) contains all 448 pairs. AArch64 and x86-64 produced identical files for all 896 rows (SHA-256 `0f5cc0f2546726c3cbaa3f9822e873713edb47e186608e77c255f99da328be9f`). The larger budget scored higher in 257 pairs, tied in 155 and lost in 36. The sources of those losses matter. The blind actor lost eight times, the stone game four, the public guesser 14, and the private reporter ten. Different task scales and related controls preclude a pooled return.

| Task | 1 Visit | 32 Visits | Change | Paired SE | Wins/Losses |
|---|---:|---:|---:|---:|---:|
| CartPole | 21.6250 | 64.0000 | +42.3750 | 2.0819 | 31/0 |
| Pendulum | -411.9749 | -262.3828 | +149.5921 | 10.8690 | 32/0 |
| Sparse corridor | 0.1250 | 0.9062 | +0.7812 | 0.0742 | 25/0 |
| Dry lake | 0.0000 | 0.3750 | +0.3750 | 0.0870 | 12/0 |
| Fitted dry lake | 0.0000 | 0.3750 | +0.3750 | 0.0870 | 12/0 |
| Slippery lake | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0/0 |
| Fitted slippery lake | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0/0 |
| Blind cue | 0.4375 | 0.5000 | +0.0625 | 0.1342 | 10/8 |
| Remembered cue | 0.4375 | 1.0000 | +0.5625 | 0.0891 | 18/0 |
| CliffWalking primitives | -784.8438 | -82.0312 | +702.8125 | 66.9300 | 32/0 |
| CliffWalking with transfer | -441.9062 | -20.7812 | +421.1250 | 65.2361 | 32/0 |
| Take-away | 0.5938 | 0.8750 | +0.2812 | 0.1208 | 13/4 |
| Public guesser | 0.4688 | 0.5109 | +0.0422 | 0.0723 | 18/14 |
| Private reporter | 0.3250 | 0.5184 | +0.1934 | 0.0547 | 22/10 |

### What the Losses Measure

The [belief checks](../../crates/bench/measurements/index.md#general-budget-panels) average the two equally likely initial signals on each search seed. The blind actor always gets 0.5 in expectation at both budgets. Its apparent gains and losses depend on the signal drawn. The actor with memory goes from 0.5 to 1. Searching longer cannot recover a discarded bit.

In the game with private information, both players adapt to the budget. The public actor loses on seed 1743011, from 1 to 0.505859375. Even with an honest reporter and balanced priors, one seed (1743010) falls from 0.5 to 0.490625. Average gains against a changing opponent do not establish a safe policy improvement.

On the slippery lake, none of the 128 live episodes succeeded. Integrating transitions gives a higher expected score on all 32 seeds for both models. Mean changes are +0.01764 with known dynamics and +0.01703 with fitted dynamics. At 32 visits both means are still near 0.031, far below the finite-horizon optimum of 0.62954. In 157 of 257 roots with known dynamics and 158 of 262 roots with fitted dynamics, the simulations never reached a goal. Zero sample variance in the observed scores says little about that gap.

The transfer run uses the same source skill discovered on seeds 0 through 15 and a fixed mapping to the target task. These pairs measure generalization to fresh evaluation seeds with one skill library. CliffWalking always starts at state 36. The [CliffWalking training study](../../crates/bench/compare/training/quality/README.md) instead fits a neural action value model to replay and scores a greedy policy without planning. Its scores answer a different question.

### Four Additional Panels

The [replication](../performance/generalization/replication/README.md) adds 128 evaluation seeds and 1,792 paired comparisons across the same 14 tasks. There were 1,003 wins, 636 ties, and 153 losses. Four slippery lake policies lost expected success even though the live scores tied. With the transferred skill, six losses came from longer routes, one involved a fall, and one exhausted the horizon.

The [equal-cost study](../performance/generalization/transfer-budget/README.md) charges every primitive step inside a skill, including safety probes. The [private-bit study](../performance/generalization/replication/allocation/README.md) holds total work at 96 simulations and varies the split between public and private decisions. Both use fresh seeds. In the [slippery cliff comparison](../performance/generalization/transfer-budget/slippery/README.md), rejecting commands with an observed first-step fall reduced expected return in 116 of 1,024 paired comparisons. Under the same evaluation horizon the deterministic version recorded no return losses.

### Risk over a Whole Skill

On the [same 1,024 slippery cliff pairs](../performance/generalization/transfer-budget/slippery/adaptive/README.md), charging for additional probes reduced losses against ordinary UCT from 116 to zero for both uniform and adaptive allocation. In 1,024 new comparisons the first-step veto lost 113 times and both probe methods again lost zero. Comparing Adaptive directly with the first-step veto still gives 26 losses. The budget buys evidence at the cost of search visits. When we compare equal numbers of primitive calls, much of the benefit comes from gathering more evidence.

The [per-action audit](../../crates/bench/measurements/samples.md) (`../performance/generalization/transfer-budget/slippery/adaptive/calibration.tsv`) compares predictions to exact probabilities before and after selection. The posterior assigned an average probability of 11.20% to the 156,672 fresh Adaptive candidates. The actual mean was 8.69%. A command can fail later even when its first step is safe. The chance of at least one fall over 64 steps also depends on which commands are repeated.

### Transfer and Repeated Failures

The [shuffled graph study](../performance/generalization/transfer-budget/slippery/adaptive/shift/README.md) learned where to apply a skill from 1,184 calibration calls. Across five motion laws the Adaptive procedure lost to ordinary UCT in 36,596 of 143,360 comparisons despite raising mean return. A [mixed set of demonstrations](../performance/generalization/transfer-budget/slippery/adaptive/shift/refit/README.md) yielded an empty skill library in half the training histories. We retained those cases.

The [budget-dependent rule](../performance/generalization/transfer-budget/slippery/adaptive/shift/refit/confirm/README.md) sometimes spent all remaining calls on search. Across 192 new histories this raised return by 0.459 on average but lowered it by 0.629 from reset. A [local calibration check](../performance/generalization/transfer-budget/slippery/adaptive/shift/refit/confirm/tail/README.md) prevented 18 severe reset outcomes on nearly deterministic terrain. A [clean exit check](../performance/generalization/transfer-budget/slippery/adaptive/shift/refit/confirm/tail/escape/README.md) cut severe outcomes on the two noisiest laws from 301 to 18 on new histories. A severe outcome here means an expected reset return below −1,000. Counts refer to paired policies and include dependent menus.

A [variation threshold](../performance/generalization/transfer-budget/slippery/adaptive/shift/refit/confirm/tail/escape/filters/README.md) reduced severe reset outcomes from 336 to nine in a fresh high-noise subset. It lost no comparisons to the local guard across the seven laws. On [seven intermediate laws](../performance/generalization/transfer-budget/slippery/adaptive/shift/refit/confirm/tail/escape/filters/gap/README.md) the same rule lost 144 of 96,768 pairs. Every loss replaced Left with Up at reset, where a rightward slip leads to a fall. Requiring an observed fall by the original action prevented those losses, yet left 76 severe cases in the earlier high-noise subset.

### Two Decisions with Private Information

The [two-round experiment](../performance/generalization/replication/allocation/multistage/README.md) uses 672 transitions across 15 information sets. A noisy cue separates simultaneous decisions. With an accurate 80/20 prior, allocating more visits to likely histories improved both players' average payoff on two panels. Reversing the prior hurt the reporter in 356 of 512 pairs. Policy changes by either player can affect the other's payoff.

### Regression Coverage

```sh
cargo test --locked --example generalization
scripts/test/regressions
```

The normal test retains the worst observed loss for each of eight tasks. [Import the archived panels](../../crates/bench/measurements/README.md) for the second command. It checks all 3,136 pairs across seven panels for new or larger losses, including the 278 observed losses. The additional release diagnostics integrate the four hidden lake regressions and repeat the fixed-cost comparisons. A budget comparison can pass even when both policies get worse. Keep the original scores, auxiliary columns, and belief diagnostics when comparing versions.

### One Historical Difference

The held-out table and both earlier belief tables reproduced byte for byte on x86-64. Every observed score and work count matched the [development table](../../crates/bench/measurements/index.md#general-budget-panels). One auxiliary value changed in the fitted slippery lake at seed 720000 and 32 visits. The centered policy now scores 0.19166030184599525 in expectation. Reapplying the old normalization to the same fitted probabilities recovers 0.19157611162726307.

The [reproduction test](../../examples/generalization/lakes.rs) fits 4,096 transitions with seed 719968. The snapshot rounds each observed share once. Building an external table from the rounded shares rescales two rows. One has frequencies 1/7, 4/7 and 2/7. The extra rounding changes one action in the integrated policy at state 13 with four steps left, from 2 to 3. Its conditional success drops from 0.197531 to 0.160494. The original table remains available. This is a sensitivity to model construction, separate from the primary rollout score.
