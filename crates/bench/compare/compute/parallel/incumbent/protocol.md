# Does a Better Starting Plan Save Enough Search?

**Preregistered development screen.** The [proof and examples](README.md) and the following choices precede opening the inputs. The scope is one deterministic allocation family. It does not change a general search default.

## Question

Can we convert the adjusted gains used in the Axis bound into a better first decision without adding work at every prefix? Separately, does the stronger feasible start reduce the cost of proving an exact plan? The principal outcome is incumbent reward at 32 visits. Finishing sooner is an independent reason to investigate, even if the early advantage disappears.

The [previous experiment](../amortized/protocol.md) found mean regret of 17.61% and 11.94% of unconstrained reward for Axis at 32 visits. Full solutions took about six microseconds per instance on that host. These observations motivated the budgets and practical thresholds. They are excluded from the new inputs.

## Choices for the Comparison

Give every method all offers and capacities at the start. Each stage has idle at index zero and either one or two paid offers. Idle gains and costs zero. A job subtracts positive integer costs from both remaining capacities and pays its integer reward. No discounts, changes to future offers, or terminal payments apply. Never exceed a capacity. Require the first action in input order on any local tie. When comparing complete plans maximize reward and then minimize the action sequence lexicographically.

Reuse the earlier [price arithmetic](../amortized/price.rs), greedy plan, strict cuts, and depth-first traversal. At each stage try branches in descending order of immediate reward, preserving input order on ties. Every method that traverses the tree uses both Axis bounds and the unpriced bound. Keep the existing greedy plan as a fallback.

- **Axis** retains the original pricing, initial plan, and traversal. It independently optimizes one price per resource at the root to the nearest minimizing grid value. Prices have 256 ticks per unit. Scan the stages backward for the suffix tables.
- **Warm** adds two plans as defined in the proof. Record each axis's first maximizing action in the existing suffix scan. In stage order, try each proposed paid job once, skipping any that fail either capacity. In a second pass through idle slots try paid actions in the usual greedy order until one fits. Do this independently for each axis. Retain the best complete witness.
- **Pass** adds two plans without using prices for proposals or sorting the stages. For the first select each stage's highest paying job. Propose it if its reward reaches the mean of those selected rewards. For the second select each stage's job of smallest total cost across both resources. Propose it if the total cost is at most the mean of those selected costs. Use integer cross products, original stage order, and the same repair as Warm.
- **Density** adds two plans without using prices for proposals. For each resource independently select each stage's job with the greatest reward divided by that resource cost. Try these jobs by decreasing ratio. Compare with integer cross products and prefer earlier stages on ties. Use the same repair. Count the additional sorting and comparisons. Pass and Density match the number of proposals and repairs attempted at the plan level. Neither matches every instruction or feasibility check.
- **Joint** uses the ordinary greedy plan. Add the earlier Iterate joint price to the minimum of the bounds. Include its eight updates, nine objective scans, extra suffix entries, and dot products. This can reduce visits even if the incumbent is unchanged.
- **Direct** computes only the greedy plan and all four Pass and Density proposals. It supplies the unpriced root bound and performs no Axis pricing or search. This gives the unpriced proposals a cheap deployment option.
- **Floor** is a diagnostic only. Start Axis with the exact canonical plan obtained by the independent solver. Still use the original traversal and strict cuts. Report the visit floor and upstream exact solve separately. Never supply this plan to any deployable method, prices, or choices.

Warm, Pass, and Density always attempt both proposals, even if identical. Charging both is conservative when implementations could skip duplicates. In every repair skip an action that failed its reservation. Remaining capacities can only decrease. No training, tuning, teacher calls, or model selection are required. The approaches do use different amounts of information processing over the same known menus.

## Inputs and Commitments

Use the earlier binary and two-offer laws with fresh independent 32-byte keys. For each stage draw each paid reward uniformly from integers 1 through 100 and each cost independently from 1 through 40. For each resource independently draw a fraction uniformly from one quarter, one half, and three quarters. Capacity is the floor of this fraction times the sum of the largest costs at each stage in that resource.

- Development uses 24 independent seeds. Each produces binary lengths 14 and 18.
- Conditional transfer uses 24 new independent seeds. Each produces lengths 10 and 12 with two paid offers per stage. This changes menu size and horizon jointly within the same family.

Reuse the shorter prefix and capacity fractions within each seed. Compute the absolute capacities separately at each length. For split key K and zero-based index i, seed Python's standard random generator with the unsigned big-endian integer of SHA-256 over K, the byte i, and the ASCII stream name. Use `jobs` for stage rewards and both costs in that order, `capacity` for fractions, and `order` with the instance index for timing order. Use Python's inclusive `randint` for each job and each fraction numerator from one to three over four. Draw reward first and then the two costs, in stage and offer order. Generate the shorter member first. Never load prior measurements or used keys as inputs.

Before drawing any instances, lock every implementation and protocol file, hashes of referenced sources, and commitments to both keys. Record input hashes covering the ordered worker commands. Keep the semantic output digest separate from the measured timings. On reconstruction follow only the phases opened in the official run. Cross-host verification must match all decisions at fixed budgets. Timings and the derived matching budget can change on another host. Require independent verification of every stage and a frozen development decision before opening transfer. Use only public toy inputs for implementation tests. No revision or extra fits are allowed on either split.

## Verification and Costs

Test zero, 32, and 256 actual prefix pops and completion. A pop consumes one prefix from the stack, including a leaf or cut. At zero report the complete initial plan and the root upper certificate before popping anything. At every interruption check the frontier certificate, incumbent path and gain, pending count, peak stack, and terminal scans. Only compare peak stack dominance at completion. Keep equal bounds alive. Finishing before the pop limit leaves the final result unchanged.

An independent implementation reconstructs every input and checks the proposals, price ticks, and legal assignments. Recompute the optimum and canonical path by dynamic programming on reachable resource totals. Compare every endpoint with an independent traversal and require the guarantees in the proof relative to Axis. Check that every method with unchanged bounds takes at least as many visits as Floor. Stop on any mismatch.

Time the search methods at every specified limit from resident offers and empty working state. Evaluate Direct only at zero. Compute the optimum by sparse dynamic programming after all deployable calls and then run Floor to completion. Record those two diagnostics once per instance. Each timed block of a deployable method contains eight complete independent calls on the same input. Use the last result for checking. Compare results across all blocks. Shuffle the following combinations afresh within an instance, drawing from the same order stream across calibration and measurement. Include the ordinary starting plan, additional proposals, all pricing, the search, and the final frontier scan. Use a single pinned CPU at low priority. Exclude generation, serialization, and independent verification from these method clocks. Report them separately with build time and overall CPU and wall costs. Keep complete raw logs outside Git. Take the median block time divided by eight before aggregating across instances. No pass at fixed visits establishes equal-time performance.

### Paying for Extra Preparation

Run Axis at zero, 32, 48, 64, 96, 128, 192, 256, 384, 512, and 1,024 visits, and at completion. First use three calibration repetitions of these 12 endpoints plus Warm at zero and 32. Write A and W for the medians of Axis and Warm at the indicated budgets. The allowance for Axis is the larger of W(32) and A(32) + max(0, W(0) − A(0)). Take the largest affordable Axis budget of at least 32 visits. Give Axis **one more budget level** if possible. This choice uses no rewards.

Next measure five repetitions of all 12 Axis endpoints, Warm, Pass, Density, and Joint each at the four ordinary endpoints, and Direct. Retain the calibrated Axis budget even if timings move. Report its realized cost relative to Warm at 32. If this Axis call still takes less time in the second measurement, conservatively use the exact optimal reward in place of that instance's Axis reward for the early decision gate. This only strengthens the comparator and cannot influence any deployed plan. Also report the unadjusted observations and the number of substitutions. The comparison charges setup in a noisy proxy. It does not simulate enforcing a real deadline. Calibration is an extra evaluation cost and never a deployment requirement.

Each instance therefore costs 3 × 14 + 5 × 29 = 187 deployable blocks and two diagnostics. A panel contains 71,808 deployable calls in addition to 48 direct solves and 48 runs of Floor. Changing visit limits reruns the entire preparation and search. The calibration and measurement blocks all count in the full study cost.

### Work Accounting

Count feature and suffix scans, sorting, root trials, initial comparisons, reservation checks, repair checks, successes and failures, visited prefixes, pruning, leaves, action checks, final bound evaluations, and peak stack memory. Charge saved action columns, candidate storage, and any extra bound terms. The toy work units in the proof establish a counterexample only. They do not price a deployment. The visit savings from changing only initial plans cannot exceed visits of Axis minus visits of Floor. At any budget the largest possible reward gain over Axis is its remaining regret.

As in the parent study, count one feature scan over all entries and nine full trials for Iterate inside Joint. Axis takes two paid-entry scans, two hull sorts, and two full trials per fractional axis. Count three suffix terms per entry for Axis, Warm, Pass, and Density, four for Joint, and one for Direct. Each pop and each final pending check looks up the same number of terms. Pass and Density each scan the paid offers once per resource proposal, with an additional threshold pass for Pass or insertion sort for Density. Direct pays both. Warm records both columns during the suffix scan. Report logical counts separately from timed compiler behavior.

## Decision and Interpretation

Let R be the sum of the best immediate reward at each stage with capacity ignored. Express regret as (optimal reward − incumbent reward) / R. Compare Warm to each control at each endpoint. Average the two within-seed differences before estimating means, standard errors, halves of 12 seeds, and worst seed. Also report the two lengths separately, individual optima and canonical hits, certificate gaps, losses of at least 0.05 R, and worst losses. For visit counts report both the mean of individual relative savings and the ratio of sums. For time report the same comparisons using the median measurements. Count individual losses separately from the number of seeds affected.

The following two engineering criteria can qualify the unchanged method for transfer.

1. **Early decisions.** At 32 pops require a mean gain of at least 0.02 R over the strengthened Axis comparison above using the per-instance normalization above. Require at least 0.01 R over each of Pass, Density, and Joint at 32 and also over Direct at zero. The gain over strengthened Axis must be positive at each length and in both halves. Also compare at matched visit counts. Report the metrics at zero and 256 pops without using them for selection.
2. **Complete proofs.** Require at least 10% fewer total visits than Axis and positive mean relative savings over each of Pass, Density, and Joint at completion. Require at least 5% lower total completion time than each of those four deployable controls.

Proceed only if every correctness check and at least one criterion passes on development. Evaluate the same two criteria on transfer. A claim about either criterion requires that same criterion to pass both panels. The thresholds are practical screening choices motivated by the earlier gaps and short runtimes. With 24 seeds a paired standard deviation of 0.08 R would give a standard error of about 0.016 R. The smaller margins therefore serve only to reject weak ideas cheaply. Do not infer significance or safety. No recommendation at a fixed deadline follows without independently matching real elapsed budgets.

## Changes before Opening Inputs

An early draft only checked equal visits. Axis spends its first T + 1 pops reaching the end of the greedy path at horizon T. Reserving further offers can cost more checks than a 32-pop allowance. Review prompted the conservative compensation above, the Direct control, a higher minimum margin against alternatives, and a time margin at completion. Removing known failed retries applies to every proposal. These choices followed mathematical examples only. No study key was used for any change.
