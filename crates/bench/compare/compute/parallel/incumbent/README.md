# Reusing Resource Prices for a Feasible Start

**Warm gave the fastest complete proofs on average. Density visited fewer prefixes, and a direct heuristic gave better early plans.** Both [registered criteria](protocol.md) failed on development. The [amendment](amendment.md) leaves the same conclusion. We stopped before transfer. These measurements support a distinction between visits and cost in this allocation family. They cannot establish a general default.

Can a search construct a better complete plan using the same numbers it already computes for pruning? A plan supplies a lower bound on the optimum. The existing [Axis method](../amortized/README.md) supplies upper bounds, using the best price for each resource separately. This proposal saves one preferred action per resource and stage while computing those bounds. It leaves the search order and the bound at each prefix unchanged.

This construction assumes known offers, additive rewards, two hard capacities, and the ability to do nothing at any stage. The ordering proof below applies more generally. A plan can reserve actions out of stage order because offers are independent of past decisions and no prefix can spend more than the entire plan. A future assignment that depends on today's action would invalidate that shortcut. See the [screen](protocol.md) for the full domain and cost controls.

## What the Development Panel Showed

Each of 24 new seeds supplied a pair of binary menus at lengths 14 and 18, sharing the shorter prefix. Every stage offered one paid job or idle. All methods knew the full offer sequence and both capacities. The experiment required no learned model or fitted parameter. The separate key for menus with two paid jobs remains unopened. No independent confirmation or cross-family claim follows.

The [quality table](../../../../measurements/samples.md) (`quality.tsv`) reports regret as the mean shortfall from optimal reward divided by the sum R of unconstrained stage maxima. Here percentages are relative to R. Times are mean microseconds per call over 48 instances on one AArch64 CPU. Each instance contributes its median of five blocks, each containing eight complete calls on resident inputs. Times include preparation, construction of the initial plan, search, and the final certificate. They describe hot execution. No single-call deadline was enforced.

| Rule | Initial Regret | Initial Time | Regret at 32 | Time at 32 | Regret at 256 | Time at 256 | Completion Time | Full Visits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Axis | 20.13% | 2.073 | 17.38% | 3.005 | 3.22% | 7.071 | 11.018 | 20,565 |
| Warm | 2.60% | 2.312 | 2.47% | 3.191 | 0.59% | 5.614 | 6.904 | 10,818 |
| Pass | 6.93% | 2.452 | 6.53% | 3.362 | 1.36% | 6.765 | 8.759 | 14,661 |
| Density | 1.79% | 3.446 | 1.65% | 4.316 | 0.45% | 6.524 | 7.741 | 10,058 |
| Joint | 20.13% | 3.861 | 17.38% | 5.199 | 3.21% | 11.428 | 17.074 | 19,790 |
| Direct | 1.44% | 2.108 | n/a | n/a | n/a | n/a | n/a | n/a |

Pass proposes unusually rewarding or inexpensive jobs. Density ranks jobs by reward per unit of each resource separately. Each supplies two extra candidates. Direct combines all four without pricing or search. Its loose unpriced bound provides little assurance about solution quality. Joint adds the Iterate upper bound to Axis and uses the original starting plan. Every completed search returned the same canonical optimum as exact dynamic programming.

### Early Plans

The [paired outcomes](../../../../measurements/samples.md) (`returns.tsv`) give Warm a gain of 14.90 percentage points over Axis at 32 visits. Axis spends the first T + 1 visits retracing its initial greedy path at horizon T. Under [the extra allowance](../../../../measurements/samples.md) (`matching.tsv`) Axis received 48 visits in 44 cases, 64 in three, and 96 in one. The gain for Warm fell to 11.45 points with a paired standard error of 1.20 points. The average gains at the two lengths were 9.25 and 13.66 points. In two cases Warm fell behind the expanded search. The worst loss was 0.26 points.

The [aggregate time](../../../../measurements/samples.md) (`costs.tsv`) for Warm at 32 visits exceeded ordinary Axis by 6.18% but came in 5.94% below the expanded comparison. In 39 of 48 cases a larger budget ran faster than the previous one somewhere on the calibration curve. The matching rule deliberately grants the next rung above the largest affordable budget. Ratios of measured to calibration medians were near one within each selected group. No measured expanded call remained cheaper than Warm at 32. The conservative substitution count was therefore zero, and the decision without substitutions also failed.

The decisive failure was against stronger starting plans. Warm fell behind Density by 0.82 percentage points and Direct by 1.03 points instead of gaining at least one. Of the 48 cases, Warm declined in 14 against Density and 17 against Direct. Each comparison had five losses of at least five points, affecting five seeds. In the worst case Warm earned 241 against 310 for Density and 338 for Direct, with R = 848. Direct required less time than Warm at 32 visits and attained the optimum in 25 cases against 20 for Warm. These rankings can change when a certificate matters.

### Complete Proofs

Warm saved 47.40% of visits and 37.33% of time in total against Axis. Mean time also fell by 21.17% against Pass, 10.80% against Density, and 59.56% against Joint. Descriptively, Warm had the shortest completion time among the five search methods on 34 instances and beat Density on 40. The time margin against every control exceeded the required 5%. Yet Warm visited 7.56% more prefixes in total than Density. Its mean relative visit saving against Density was −15.35% with a paired standard error of 5.73 points. The completion rule required positive mean savings against each such control. The original gate, amended gate, and all 24 checks omitting one seed failed. We retain the registered stopping decision.

The [work ledger](../../../../measurements/samples.md) (`work.tsv`) suggests a reason for the difference. Warm and Density each made 1,536 additional feasibility checks. Density also used 6,920 insertion sort comparisons. The initial call for Warm cost 1.135 µs less. Subtracting the initial mean from the full mean gives 4.593 µs for Warm and 4.294 µs for Density. Thus the difference at initialization more than covers the subsequent disadvantage. This descriptive subtraction compares separately timed endpoints. It cannot attribute the difference solely to sorting. A useful engineering control would reuse an existing order for the density proposal, keeping its exact decisions and accounting for construction of that order. No transfer test or implementation change follows from the timing result alone.

Starting Axis with the canonical optimum reduced visits to 7,178. Warm therefore realized about 72.8% of the available reduction under unchanged bounds and traversal. Generating that diagnostic plan by sparse dynamic programming cost 3,400 µs on average before the 7.05 µs traversal. Each diagnostic was measured once per instance and is excluded from the repeated timing comparison.

## Constructing the Starting Plan

Start with the usual feasible greedy plan. For each of the two Axis prices, take the first action maximizing reward minus that price times the relevant cost. Idle is always first, so an offer must have positive adjusted gain. Try these proposals in stage order. Accept only if both capacities permit the action. Then fill idle stages with the highest immediate feasible reward. Skip a previously rejected job because the remaining capacities can only decrease. Keep the best of the three plans by reward, breaking ties by the lexicographically smallest sequence of action indices. The two proposals use independent copies of the full capacities.

An implementation can retain two action indices per stage while preparing the suffix bounds. It must still pay for writing the indices, constructing the plans, handling failed offers, repairing the empty positions, and comparing the results. There is no extra dot product per popped prefix.

## What a Stronger Starting Plan Guarantees

Let A and B use the same deterministic depth-first traversal and sibling order. A pop consumes one feasible prefix, including a cut or a leaf. Each solver starts with a feasible plan. Order plans by larger reward first and then by smaller action sequence. Assume the following conditions.

1. B starts with a plan at least as good as A's.
2. Every prefix bound is admissible, and B's bound never exceeds A's on the same prefix.
3. A's bound never increases from parent to child. Both solvers discard a prefix only when its bound is strictly below the incumbent reward.
4. A run replaces its incumbent by the better of that plan and each leaf it reaches. It stops only at the stated pop limit or an empty frontier. It never reorders the remaining prefixes.

The two axis bounds and their minimum with the unpriced bound meet these conditions. Taking one action cannot contribute more adjusted gain than that stage's maximum. The same holds after flooring to integer reward units.

**Proof.** Visit each parent before its children in both trees. At a common prefix B's incumbent dominates A's by induction. If A cuts, B also cuts. If B alone cuts, every leaf in the discarded subtree has strictly lower reward than B's incumbent. Processing this entire subtree in A cannot reverse the ordering. A shared leaf updates both solvers using the same comparison. Hence B's pop sequence is a subsequence of A's. B uses at most as many pops to finish.

After k pops, counting a finished solver as stationary, B has covered at least the first k positions of A's traversal. This includes the subtrees it cut. Its incumbent is at least as good as A's at that budget, including the tie rule. Every remaining B prefix lies in an unexplored A subtree. A's bound at the root of that subtree dominates B's bound on the prefix. Strict cutting and admissibility imply that A's certificate covers the optimum. B's feasible reward is at most that optimum. Thus B's certificate, the maximum of its reward and remaining bounds, is no higher than A's. Both solvers finish with the same canonical optimum.

At the same prefix of the common traversal both stacks contain the same pending siblings. Every stack size encountered by B therefore occurs somewhere in the complete A run. This bounds B's peak number of stack entries only at completion. The stacks at a common pop count can differ, and B needs extra working storage. A priority queue ordered by changing bounds need not preserve the common traversal.

The proof allows a diagnostic lower limit on visits. Give the same search the exact canonical optimum at the start. No feasible initial plan can finish in fewer visits under the same bounds, ordering, and stopping rule. Hence the maximum possible saving is the difference between the visits of A and this ideal start. This statement does not apply to a method using an extra joint bound or a different traversal. At a given pop count any reward improvement over A is bounded by its current regret.

## Why Equal Work Is Different

Consider three stages, one paid offer per stage, and four units available in each resource.

| Stage | Reward | Cost per Resource |
| --- | ---: | ---: |
| First | 4 | 4 |
| Second | 6 | 2 |
| Third | 9 | 4 |

Each single-resource price is 2.25. The adjusted gains are −5, 1.5, and 0. The greedy start earns 4. Both price proposals earn 6. Each proposal makes one reservation check and two unsuccessful repair checks. With the same nine pops both solvers have reward 9. Full traversal needs ten pops for Axis and eight with the improved start.

Now charge one illustrative unit per pop and one per additional paid offer check. Leave other operations outside this example. At nine units Axis still earns 9. The improved solver has spent six on preparing its two additional plans and can pop only three prefixes. It earns 6. Even skipping the duplicate proposal would leave just six pops, one short of finding the optimum. This counterexample uses artificial costs. Actual time requires a separate measurement. Pass already earns 9 at initialization with the same six extra feasibility checks. After four pops Axis has one prefix pending while Warm has two.

A better start may also save **zero** pops. With two units and offers of rewards 2 and 6 each costing two per resource, the improved start already earns 6. The first branch still has upper bound 6. Preserving ties requires visiting it at the selected price of 1. Price 3 is another minimizer of the root bound. It lowers this branch's bound to 2 but also makes the second offer tie with idle. With that price our heuristic retains the original greedy start. Both searches make six pops. A zero gap proves the value only. For two equal offers competing for one slot, a later branch can still contain the lexicographically first optimal plan.

## An Early Opportunity and Its Limitation

Give each resource 39 units. Use the three offers (20, 28), (36, 33), and (8, 7), with reward first and the same cost for each resource. Append fifteen identical offers (1, 4). At the selected price of 279/256 the second job has a positive adjusted gain of just 9/256. Warm reserves it and earns 37 immediately. Axis, Pass, Density, and Joint still earn 29 after 128 pops. Warm completes in 141 pops against 293 for Axis. This construction depends on the price grid, the order, and the many ties. Lowering the second reward to 33 makes its adjusted gain zero, and Warm starts at 29 like Axis. These examples establish possibilities only.

## Offline Checks

From the repository root use Python 3.11 or later and its standard library.

```sh
python3 -BS crates/bench/compare/compute/parallel/incumbent/test_start.py
```

[The reference](start.py) authenticates its two dependencies against the earlier source lock. It imports their price, ordering, and exact solution routines without opening any experimental panels. [The tests](test_start.py) enumerate feasible assignments for 36 capacity pairs on a five-stage problem with ties. They check every interruption, compare Axis against the earlier traversal at its three budgets, and exercise the two counterexamples above. The public tests include a case where Warm reaches a peak stack of 11 entries in 32 pops while Axis reaches only 10. This small reference scans the actions twice for clarity. Its execution time would not represent an implementation saving the preferred actions during the existing scan.

The isolated [builder](build.py) reads the pinned implementation without modifying it. In a temporary directory it keeps the original plan, initialization, price solver, sparse exact solver, and depth-first loop. It inserts the proposal logic and extra witness counters around that loop. The optimized worker stores action indices during its existing scan. From the study directory, set `scratch` to a new temporary directory outside the source tree and run the public examples.

```sh
python3 -BS build.py --worker "$scratch/worker"
python3 -BS test_worker.py --worker "$scratch/worker"
```

## Archive and Reconstruction

The [original archive](records.sha256) contains two files totaling 72,706 bytes. The [HW1](../../../../measurements/hardware.md) worker on logical CPU 2 at niceness 15 processed 71,808 deployable calls, 48 exact solves, and 48 diagnostic traversals in 0.614 s elapsed and 0.609 CPU seconds. The remote request including transport took 5.03 s. Independent local reconstruction of the worker decisions during collection took 3.25 s. Development had to pass before the separate transfer key could be read. Only the development key is published.

For the original archive set `records` to the directory containing both files. From this study directory run the following checks. For a new isolated run use the worker built above and set `slot` to one available logical CPU index. The second command uses only source, the released key, and the [semantic lock](../../../../measurements/samples.md) (`locks.json`). It follows the original phase list even if timings change.

```sh
python3 -BS run.py --records "$records"
nice -n 15 taskset -c "$slot" python3 -BS run.py --worker "$scratch/worker" --records "$scratch/rebuilt" --retrained
```

The archive check verifies both clocks and decisions, reproducing the five summaries. It took 3.60 s on Python 3.11.18. A fresh Linux x86-64 run on Python 3.15.3 took 3.52 s without recompilation and reproduced all fixed-budget decisions, work counts, and certificates. The emitted binary used Rust 1.101.0. The original AArch64 build used Zig 0.17.1. The exact timing-dependent matching choices belong to the original archive.
