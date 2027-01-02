# How Do Visits and Prior Scores Affect the Played Action?

**Keep both parts of the play rule.** Each simpler rule passed four of six fresh comparisons. All three increased the frequency of losses on both Cliff panels. Keeping only the visit leaders and choosing by Q avoided one severe loss, but introduced 136 and 133 new losses across the two panels. These results concern the last decision on a completed tree. They give no reason to adopt the learned backup by default.

## Compare Four Decisions on Each Tree

The [protocol](../../../../../crates/bench/compare/budget/return_plan/readout/protocol.md) keeps the [previous search](../cross/README.md) fixed at 128 visits per nontrivial root. A uses ordinary backups and M uses the learned mixture. All root actions received visits. For each tree we read four complete policies.

| Eligible Actions | Highest Q | Highest Standardized Score |
|---|---|---|
| All actions | Q | R |
| Tied for most visits | V | P |

P is the planner's actual move. R is the mode of its improved policy. With zero root noise and no proof bounds, the score is `scale × Q + ln(prior)`. The [Rust checks](../../../../../crates/bench/compare/budget/return_plan/readout/mod.rs) compare R and P with this score at every root. Greedy Q breaks ties within 1e−9 of the maximum by lowest action ID. The score comparison includes scaling and tie handling. The prior still guides allocation in all four policies.

Each policy earns its expected return from reset over 512 decisions under true dynamics at discount 0.9. Each new panel contains 256 paired fits per task, starting at 31845000 and 31846000. Standard errors use the sample standard deviation across fits divided by 16. We count a loss when a return falls below ordinary play (AP) by more than 1e−9. Mean shortfall averages `max(0, AP − return)` over all 256 fits.

## Test Each Replacement for Mixed Play

The [screen](../../../../../crates/bench/measurements/samples.md) (`screen.csv`) requires the candidate's mean difference from MP to be at least −2 paired standard errors. Its loss count and mean shortfall against AP must each be at most MP's in every new comparison. These are descriptive checks. Each policy column below shows losses / mean shortfall. The [policy table](../../../../../crates/bench/measurements/samples.md) (`policies.csv`) includes all eight returns, standard errors, paired differences from AP, and extreme losses.

| Task and Panel | MP − AP | MP | MQ | MV | MR |
|---|---:|---:|---:|---:|---:|
| [Lake, first](../../../../../crates/bench/measurements/index.md#returns-search-plan) | +0.001021 ± 0.000536 | 47 / 0.001744 | 43 / 0.001372 | 42 / 0.001386 | 46 / 0.001720 |
| [Lake, second](../../../../../crates/bench/measurements/index.md#returns-search-plan) | +0.001549 ± 0.000433 | 44 / 0.001226 | 43 / 0.001112 | 42 / 0.001096 | 44 / 0.001226 |
| [Cliff, first](../../../../../crates/bench/measurements/index.md#returns-search-plan) | −0.04082 ± 0.03035 | 33 / 0.04418 | 180 / 0.01465 | 167 / 0.00674 | 59 / 0.04439 |
| [Cliff, second](../../../../../crates/bench/measurements/index.md#returns-search-plan) | +0.16415 ± 0.16409 | 20 / 0.00315 | 180 / 0.01178 | 149 / 0.00662 | 57 / 0.00342 |
| [Contracts, first](../../../../../crates/bench/measurements/index.md#returns-search-plan) | +0.00390 ± 0.01548 | 17 / 0.03455 | 12 / 0.01953 | 13 / 0.02263 | 17 / 0.03455 |
| [Contracts, second](../../../../../crates/bench/measurements/index.md#returns-search-plan) | −0.04006 ± 0.01711 | 13 / 0.05044 | 11 / 0.04554 | 11 / 0.04554 | 13 / 0.05044 |

On the first Cliff panel MQ, MV, and MR respectively avoided 3, 2, and 2 losses and added 150, 136, and 28. MQ and MV both avoided MP's 6.95003 loss on **31845160**. MQ introduced a loss of 0.83554 on **31845045**, where MP tied AP. On the second panel they avoided 2, 4, and 1 and added 162, 133, and 38. MQ and MV also failed the mean test at −0.008607 ± 0.001176 and −0.004207 ± 0.000508 against MP. MR passed the mean test twice but increased both measures of downside twice. A single gain of 42.00374 on **31846112** accounts for nearly all of MP's second-panel mean gain over AP. The [seed lists](../../../../../crates/bench/measurements/index.md#returns-search-plan) retain every avoided and new loss.

The [removal table](../../../../../crates/bench/measurements/samples.md) (`remove.csv`) compares each simpler rule to P on its own tree. Among fresh fits, dropping the score alone cost up to 1.38730 on M (Contracts **31845246**) and 2.41847 on A (Contracts **31846224**). Dropping the visit restriction alone cost up to 0.00881 on M (Cliff **31846044**) and 1.14697 on A (Contracts **31845010**). Losing an advantage over AP can still leave a tie.

## Split the Difference Between Play and Greedy Q

Within a fit, visits contribute `((V − Q) + (P − R)) / 2` and the score contributes `((R − Q) + (P − V)) / 2`. The terms sum to P − Q on each tree. Subtracting A's terms from M's splits the prior study's play effect. We take absolute values of these paired differences before averaging. The [full table](../../../../../crates/bench/measurements/samples.md) (`effects.csv`) includes both trees, the differences, and their magnitudes.

| Task and Panel | Visit Difference | Score Difference | Mean Absolute Visit Difference | Mean Absolute Score Difference |
|---|---:|---:|---:|---:|
| Lake, first | −0.000471 ± 0.000198 | −0.000828 ± 0.000304 | 0.001135 | 0.002007 |
| Lake, second | −0.000744 ± 0.000176 | −0.000272 ± 0.000387 | 0.001203 | 0.002768 |
| Cliff, first | −0.08537 ± 0.07711 | −0.01740 ± 0.04549 | 0.08923 | 0.08121 |
| Cliff, second | −0.00050 ± 0.00091 | −0.00267 ± 0.00078 | 0.00344 | 0.00515 |
| Contracts, first | −0.00603 ± 0.00474 | −0.01242 ± 0.01435 | 0.00603 | 0.04445 |
| Contracts, second | 0 | −0.01560 ± 0.01078 | 0 | 0.01975 |

The score had the larger mean absolute contribution in five comparisons. On the first Cliff panel, **31845229** alone contributed −19.61162 to the sum of visit differences. All four M policies agreed there. The large difference came from A.

## Diagnose Four Earlier Cliff Failures

The [action records](../../../../../crates/bench/measurements/index.md#returns-search-plan) cover 37 states on each tree for each seed. All 296 roots split visits 48, 48, 16, and 16. Each pair had identical priors by action. The [single-state checks](../../../../../crates/bench/measurements/index.md#returns-search-plan) change one action on every visit in the base policy (`adopt`) or undo it in the other policy (`revert`). Each entry measures the change in reset return. These interventions can change future state frequencies, so their effects need not add up.

| Seed | MP − AP | MQ − AP | MV − AP | MR − AP |
|---|---:|---:|---:|---:|
| [31835145](../../../../../crates/bench/measurements/index.md#returns-search-plan) | −1.87612 | −0.42343 | +0.16842 | −1.87973 |
| [31843253](../../../../../crates/bench/measurements/index.md#returns-search-plan) | −1.68187 | −0.30580 | −0.30580 | −1.68187 |
| [31844052](../../../../../crates/bench/measurements/index.md#returns-search-plan) | −1.63389 | −1.63389 | −1.63389 | −1.63389 |
| [31844001](../../../../../crates/bench/measurements/index.md#returns-search-plan) | −0.00506 | −53.11229 | −0.00253 | −0.00506 |

- **31835145, state 17.** Up and right each had 48 visits. Both greedy policies chose down with 16 visits, and both V policies chose up. The priors were 0.60370 for right and 0.19826 for up, giving right a 1.11351 advantage in log prior. At scale 3.96532 the Q penalty shrank from 2.04089 on A to 0.89715 on M. The resulting margin changed from −0.92738 to +0.21636. MP turned right, exposing [the missed fall at state 29](../changes/README.md). Restoring up alone gained 1.46873. Across the full policies the score difference was −1.88390 and the visit difference −0.00661. Only MV beat AP.
- **31843253, state 14.** Right's score margin over up changed from −0.57054 to +0.37461. Both Q and V still preferred up. Restoring just up gained 1.60439 on MP. Switching the entire policy to MV gained 1.37606 and left a loss.
- **31844052, state 15.** The Q ranking itself reversed. Right trailed up by 1.08764 on A and led by 0.01489 on M. All M policies agreed in every state. Restoring up here gained 1.08279. The [previous cross](../cross/README.md) attributed −1.59157 to the backup itself.
- **31844001, state 24.** Greedy Q chose left with 16 visits and prior 0.02684. Either restriction to leaders or scoring with the prior recovered up. Switching just this state to left cost 53.10856 on AP and 53.10636 on MP. Removing both protections across the full policies cost 58.62784 and 53.10722 respectively.

The [follow-up study](response/README.md) reduces the prior's weight when learned backups shrink the correction to the first prediction. It compares ordinary and learned backups on the same visits, then tests the rule on two new panels.

## Verify the Archive

For the four earlier panels, the [crossover archive](../cross/README.md) supplies AQ, AP, MQ, and MP as AA, PA, MM, and PM. All 3,072 repeated fits matched those action strings, returns, and recurrent row counts. A cell in `rows-*.csv` stores `return:actions` or repeats an earlier arm in the same fit. The [independent calculation](../../../../../crates/bench/compare/budget/return_plan/readout/truth.py) checked all 36,864 reset returns within 1.14e−13. We retained every fit.

Run from the repository root. Omit `--fit` to verify without displaying a policy.

```sh
study=crates/bench/compare/budget/return_plan/readout
root=docs/performance/returns/search-plan
python3 -BS "$study/test_review.py"
python3 -BS "$study/review.py" "$root" "$root/readout" --fit Cliff 31835145
```

To compare the archive with new Rust logs, continue in the same shell. The original test writes four panels in one file.

```sh
(
  set -eu
  out=$(mktemp -d)
  for panel in original fresh_a fresh_b
  do
    cargo test --locked --release -p arbolearn --example budget "pooled::return_plan::readout::$panel" \
      -- --ignored --exact --nocapture --test-threads=1 > "$out/$panel.log"
  done
  python3 -BS "$study/review.py" "$root" "$root/readout" --replay "$out"
)
```
