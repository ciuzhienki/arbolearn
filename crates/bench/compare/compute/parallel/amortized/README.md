# One Price Vector for an Entire Search

**The learned rule passed both screens. The strongest direct rule finished exact searches faster.** One shared three-coefficient model reduced total prefix visits by 28% and 8% against a tuned one-coefficient price. Optimizing one resource at a time at each root saved more work and needed no training. The relative speed reversed under short visit budgets. Performance at equal deadlines remains open.

The learner chooses how to bound the remaining value of a partial plan. Search still chooses every action. Poor prices can cost time, but they cannot remove an optimal plan.

Learning action labels in [offline search](../distill/README.md) preserved errors of the teacher. In [Stations](../forecast/README.md), more accurate values left the most important comparisons unresolved. Even a [single vector prediction](../gapnet/README.md) struggled to beat simple local scores. Here the task has additional structure. Known additive costs and hard resource limits allow an exact test of every proposed cut.

We borrow the idea of training directly on a dual bound from work on [predicting Lagrangian multipliers](https://proceedings.mlr.press/v235/demelas24a.html) and [learning valid bounds in constraint programming](https://arxiv.org/abs/2408.12695). Our implementation uses a three-coefficient rule, one prediction at the root, and a separable relaxation. It needs neither a continuous solver nor a teacher during fitting.

## What the Screen Found

All offers are known. The first panel uses one paid offer plus idle at each of 14 or 18 stages. Transfer changes both the length and menu size to 10 or 12 stages with two paid offers plus idle. Each panel has 16 independent seeds, with both lengths sharing a prefix and capacity fractions. The [fitting panel](../../../../measurements/samples.md) (`fit.tsv`) contains 24 independent binary instances. Each fitted rule used 17,496 candidate evaluations. No reward labels from optimal plans entered fitting.

The screen uses observed visit counts against Zero, H, F, and P. It requires fewer total visits than P as well as a mean relative saving. Neither wall time nor superiority to Axis, Iterate, or Exact determined passage. These checks guide research. They cannot justify deployment or changes to general search defaults. Equal candidate counts give different parameter ranges and shapes. Both panels share one fit and generator family, so the reported uncertainty excludes variation across fits. The transfer comparison cannot separate changes in length from changes in menu size.

G selected one half times each resource's shortage plus five quarters times its positive excess over the other shortage. Its coefficient for the share of total shortage reached the lower endpoint of zero. Apply the common reward and cost scale and round once. The tuned single multiplier P selected 83/91. The fixed normalized prices F selected (10, 1)/13. All minima were unique on their grids. A boundary optimum leaves the effect of widening the grid unknown. The [protocol](protocol.md) allowed one conditional revision. The first fit passed directly, so we applied it unchanged on transfer.

The [work counts](../../../../measurements/samples.md) (`work.tsv`) and [incumbents](../../../../measurements/samples.md) (`quality.tsv`) below cover 32 instances per panel. Each cell lists development followed by transfer. Full time is the mean of the individual median wall times in microseconds. Regret is the mean fraction of the unconstrained reward sum R, shown as a percentage. Every completed search produced the exact optimal plan, including ties.

| Rule | Full Visits | Completion Time | Regret at 256 Visits | Optimal Reward at 256 |
| --- | ---: | ---: | ---: | ---: |
| Zero | 90,280 / 92,228 | 31.85 / 33.34 | 7.05 / 5.06 | 3 / 8 |
| H | 49,579 / 39,113 | 20.67 / 14.80 | 5.05 / 4.39 | 6 / 10 |
| F | 52,573 / 68,031 | 21.72 / 27.60 | 4.95 / 4.27 | 8 / 11 |
| P | 48,158 / 40,009 | 19.59 / 15.21 | 5.02 / 4.44 | 7 / 10 |
| G | 34,509 / 36,824 | 14.05 / 14.87 | 4.61 / 3.90 | 8 / 15 |
| Axis | 11,914 / 11,303 | 6.39 / 5.92 | 2.85 / 2.08 | 17 / 18 |
| Iterate | 19,580 / 15,396 | 9.14 / 7.25 | 3.85 / 3.12 | 12 / 17 |

The [paired contrasts](../../../../measurements/samples.md) (`contrasts.tsv`) average the two relative savings for each seed. G saved 59.44% and 54.26% against Zero, 14.87% and 9.70% against H, and 2.54% and 27.60% against F. Against P it saved 13.42% and 9.77% with standard errors of 8.16 and 9.08 percentage points. G visited fewer prefixes than P on 25 and 23 instances. Its worst individual ratios reached 2.35 and 2.27 times P. On transfer the mean saving changed from −5.99% to +25.53% across the two groups of eight seeds. The development comparison with F also reversed sign between halves. We cannot infer a stable ordering across new fits or tasks.

At 32 visits G gave the same reward as Zero on every instance. At 256 it declined once against P on transfer, earning 321 versus 359 with R = 870. Against Axis at 256 it declined on 18 and 14 instances. Losses of at least 5% of R occurred on 3 and 5 instances. The largest were 95/835 and 80/854. At 32 the worst transfer decline reached 90/777. The guarantee below only compares with Zero at equal visits. Good average progress against P cannot ensure good decisions at a deadline.

### Costs and Limits

At completion G used 2.90 and 3.26 times as many visits as Axis. Its aggregate time was 2.20 and 2.51 times that of Axis and 1.54 and 2.05 times that of Iterate. In contrast, at 32 visits G took 46% and 38% less aggregate time than Axis, though 17% and 15% more than Zero. At 256 visits G took 15% and 11% less time than Axis. Both short budgets cost G more than P on both panels. Matching visits therefore leaves a timing difference in either direction. The time ratios of G to Exact at completion were 0.00491 and 0.00588. This sparse reference implementation took substantially longer than any of the price rules.

Against P the mean paired time saving for complete transfer searches was 3.62% with a standard error of 9.78 percentage points. The two halves gave −13.34% and +20.57%. Even H had lower aggregate time than G on transfer. The small positive difference in mean time against P could easily change sign.

The three candidate grids took 1.50, 1.57, and 2.13 ms of Rust worker time for F, P, and G. With preparation, record handling, and exact selection, all grids together cost 155.02 ms before independent checking. Consider two arithmetic scenarios to illustrate sensitivity. If selection and data costs cancel and only the extra worker fit counts, savings of 5.53 and 0.34 µs per completed search over P would cover that difference after about 101 and 1,615 instances. Charging the entire 155.02 ms to G against an already available P gives 28,013 and 451,222. Neither scenario establishes a reliable recovery point. With the observed completion times G cannot recover any training expense against Axis or Iterate.

The [original archive](records.sha256) has seven files totaling 200,795 bytes. A single Linux x86-64 core at low priority took 7.23 s elapsed and 7.02 CPU seconds including compilation, both panels, and verification. The Rust build took 1.13 s. Independent checks of the fit, development, and transfer records took 1.98, 1.12, and 1.69 s within that run. A separate archive replay took 4.90 s on Python 3.11.18. A new build and complete run on Python 3.15.3 reproduced all [decision locks](../../../../measurements/samples.md) (`locks.json`) in 6.48 s.

Before fitting another model, a useful test would reuse the actions that maximize the adjusted reward for each axis to construct a stronger feasible starting plan. Keep the original greedy plan if it earns more. This avoids an extra bound calculation at every prefix. For any learned joint bound, keep Axis in the minimum and compare with Axis alone, Axis plus Iterate, and Axis plus a joint price minimizing the two-resource root bound. Charge the extra pricing and bound checks. A lower root bound need not save visits, as the example below shows. The current panels do not evaluate these proposals or establish any result for stochastic search.

## Valid Bounds at Every Prefix

Choose one action per stage. The input gives the complete ordered menu at every stage, with integer rewards r and nonnegative integer resource costs c. Every menu includes a free idle action. Only the remaining resources constrain future choices. For a partial plan with reward g, remaining budget b, and next stage t, any nonnegative price vector λ gives

```text
Uλ = g + λ · b + sum over i ≥ t of max over a (rᵢₐ − λ · cᵢₐ).
```

Every feasible continuation spends at most b. Subtracting its actual spend at these prices and adding λ · b can only increase its reward. Maximizing each stage separately can increase it further. One reverse scan stores the remaining sums for every depth. A bound then needs one dot product, regardless of the number of remaining stages.

Use the smaller of Uλ and U₀. Store prices in units of 1/256 and floor the resulting bound to integer reward units. The [prototype](prices.py) uses arbitrary precision integers. A fixed-width implementation must check that products and sums fit before pruning.

## What Survives Interruption

All runs begin with the same feasible greedy plan. Visit siblings by decreasing immediate reward and then by input index. Discard a subtree only if its bound is **strictly below** the best complete reward. At equal reward keep the lexicographically first index sequence.

Every extra cut relative to U₀ removes only plans that could never change the incumbent, including its tie choice. By induction the retained prefixes appear in the same order with the same incumbent at each matched point. This gives three consequences.

- Finishing the search preserves the exact reward and canonical plan. It pops no more prefixes than U₀.
- After the same number of pops, the priced search has progressed at least as far along this common order. Its best feasible reward is at least as high.
- Neither bound can increase from a parent to its child. The chosen action's reduced reward cannot exceed its stage maximum. The larger of the incumbent and the maximum bound over pending prefixes therefore cannot increase as the search advances. At a fixed pop count this upper certificate is at most the corresponding one for U₀.

The last property uses the minimum with U₀ at each prefix and identical traversal. At matched points, extra pending descendants in the unpriced search belong only to subtrees already below the incumbent. None of these statements compares elapsed time or arbitrary pairs of price vectors. A zero gap certifies value alone. Pending ties may still change the action.

## Constructed Checks

Use one resource with capacity two and one optional unit-cost job per stage. The following small examples test properties, not statistical performance.

| Rewards in Order | Price | Root Bound after Flooring | Prefixes Popped |
| --- | ---: | ---: | ---: |
| 10 down to 3 | 0 | 52 | 77 |
| 10 down to 3 | 4.875 | 25 | 20 |
| 10 down to 3 | 8.53125 | 19 | 11 |
| 1, 1, 1, 1, 2 | 1 | 3 | 39 |
| 1, 1, 1, 1, 2 | 2 | 4 | 35 |

The first three rows compare free resources, the shortage heuristic, and a fit to the same eight gains in reverse order. This checks the mechanism only. Picking the two largest rewards directly also solves these examples. In the last two rows a tighter root bound **increases** the work.

There is also information missing from the features. Gains (12, 11, 10, 0) and (19, 5, 5, 4) have identical totals and costs. Consider the original Uλ before flooring or taking the minimum. The first bound is tight at prices from 10 through 11. The second is tight only at 5. The first excess over optimal reward is at least 10 − λ and the second at least λ − 5. Hence at least one bound misses by 2.5 or more for any common price.

From the repository root use Python 3.11 or later with its standard library.

```sh
python3 -BS crates/bench/compare/compute/parallel/amortized/test_prices.py
```

The [tests](test_prices.py) enumerate feasible completions under 25 resource limits and six price settings. They check every interruption budget on a small tree, including exact ties, and verify the constructed failures. No archive, reserved panel, or accelerator is needed.

## Independent Checks

The [development protocol](protocol.md) fixes the grids, pricing rules, controls, and gate. The Rust collector uses integer ticks throughout. [The reader](check.py) uses exact fractions, forward dynamic programming, and a separate implementation of each price rule. It checks every deployment row and every training score. A public test also forces a weaker control at the second fit. Keeping an unchanged candidate or selecting a worse one must leave transfer closed.

From the repository root, a standalone Rust toolchain with edition 2024 support can run the short checks. The scratch directory holds the binaries.

```sh
scratch=$(mktemp -d archives/lab/prices.XXXXXXXX)
study=crates/bench/compare/compute/parallel/amortized
python3 -BS "$study/test_panels.py"
rustc --edition 2024 --test "$study/worker.rs" -o "$scratch/tests"
"$scratch/tests"
rustc --edition 2024 -Copt-level=3 -Dwarnings -Coverflow-checks=yes "$study/worker.rs" -o "$scratch/example"
python3 -BS "$study/test_worker.py" --worker "$scratch/example"
```

Use `python3 -BS "$study/run.py" --records "$records"` on Linux to authenticate the archive. To rebuild from the published inputs in an empty scratch directory set `slot` to one available logical CPU index and run `nice -n 15 taskset -c "$slot" python3 -BS "$study/run.py" --worker "$scratch/fresh" --records "$scratch/records" --retrained`. The collector compiles a new binary. A fresh build verifies decisions and excludes wall times from equality checks.

The four summaries separate fitting, decisions, work, and paired contrasts. Each work row counts one execution per instance. Timed cells use the median of three calls on the same instance. Contrasts compare G with the named control. An observation averages the two lengths before taking the mean and standard error across 16 seeds. Total ratios divide the two sums over 32 instances. Declines, large losses, and the worst normalized regret increase count individual instances. Exact supplies a time comparison at completion only. Its memo hits and terminal calls have different costs from prefix visits.

Each receipt records six intervals for input preparation, worker execution, record handling and decoding, selection, independent checking, and reporting. Every interval gives wall, controller CPU, and child CPU nanoseconds in that order. The worker's own clocks cover the computations on resident menus. Full phase clocks include process startup and record handling. The environment record contains the separate build cost.
