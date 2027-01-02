# Can a Few Discovery Orders Replace Integrating All Cuts?

## Scope

Fix the integer posterior, one deterministic network, four independent scored draws, and every paid reply. Estimate the posterior mean of the raw mover score. Change only this scalar. The comparison does not select moves, modify gradients or feed the estimate through another nonlinear step. Every estimator reusing tickets uses the **same** lists, replies, and acceptance draws. A changed action or extra request invalidates the comparison.

Development used only [earlier validation positions](development.md) for the [order screen](order-dev.md). On 6,144 packets, averaging eight discovery orders reduced squared error by 31.2% against the integrated anchor. Midpoints of a preliminary timing sweep favored that method over averaging cyclic cuts. These observations select the candidate and provide no independent test.

## New Menus

Commit to five fresh independent 32-byte keys, the service sources, decision rules, estimators, and scoring code before collection. Use the [frozen game and network](../boards/README.md), β = 1, K = 4, 16 analysis threads and a maximum engine batch of 16. Keep the same summary precision, initial control requests, three turn windows and two legal menu paths as in [the earlier collector](../gradients/collect.py). The replay must verify every sparse reply against its dense counterpart. Record setup, both root requests, successors, batches, and sampled device activity.

One batch of 16 games is for service, agreement, and timing checks only. Make no selection on these games. The next two batches form A. The last two form B. Open both for scoring together. Retain all 32 games in each panel, including duplicate positions, constant scores, and all three stages. Never discard a slow request. A missing phase invalidates the panel. A service failure can be retried with the **same** key and settings in a clean directory. Keep the failure record. Stop for an unexplained numerical discrepancy.

At every position replay 1,024 independent packets from the stored integer menu. Initialize [Tape](../boards/plans.py) with SHA-256 of the ASCII string `discovery-1` followed by the batch key, the tickets arm, game number, and actual turn. Call the original planner and evaluator, in that order, once per packet. No fixed ticket cap. The replay adds no network calls. Keep a separate audit of all 240 physical readouts against Python with absolute tolerance 2 × 10⁻¹². Outside the signed control, every paid estimator must lie in the paid range within 10⁻¹¹. No clipping.

## Comparisons

Use the [two orientations at every list boundary](order.md) as the primary candidate. Primary comparators are the [integrated anchor](../gradients/bounded/proof.md) and [paired cuts](../gradients/orbits/README.md). Also report the following controls.

- One orientation, both orientations at the original boundary, and all cyclic cuts. The cyclic method preserves ticket counts and forgets cut locations. The discovery method forgets repeats and uses the original boundaries to generate orientations. These conditional expectations need not be ordered by variance.
- The [full conditional anchor](positive.md) up to eight distinct paid labels, then either paired or cyclic cuts. Switching by paid count is valid on every menu.
- Mean of the winners, conditional ticket law, signed correction, imputed payoff, prior policy mean on full scores as a diagnostic, and exact enumeration. The prior **policy mean** requires all scores. Also report the original network root score at no successor cost.
- The [convex oracle minima](../gradients/bounded/floor.md) with and without the requirement of the correct mean. Neither has to be achievable with the available information.

## Decisions

The primary loss is squared error against the full integer posterior mean. Average equally over packets, then stages, then games. In each panel test both primary comparisons. A game win requires loss lower by more than 10⁻¹². Count all other outcomes against the candidate. Use the one-sided exact binomial upper tail under win probability 1/2 with Bonferroni level 0.05/4. This requires at least 23 wins in each test. It tests the probability of a win under this game generator. It does not test the mean effect.

Report loss ratios, signed errors, worst observed absolute errors, worst increases in game loss, and the phase breakdown. For scale, report descriptive 95% paired bootstrap intervals for the difference in mean loss. Resample 32 games with replacement 8,192 times with Python Random seeded by 20261231, keeping all three stages with each game. Use the sorted differences at zero-based indices 204 and 7987. These intervals have no multiplicity guarantee.

A signal worth repeating requires at least 10% lower mean loss than the integrated anchor and lower mean loss than paired cuts on **both** panels. Recommending this implementation for further experimental use additionally requires all four sign tests, no stage with over 25% higher mean loss than the anchor in either panel and the timing condition below. These thresholds cannot qualify a default algorithm. Report the full effects even on a miss.

## Host Work

Replay the first 128 packets from each position in the separate service batch, in phase, game, packet order. Use one pinned host CPU, optimized Rust with overflow checks, and eight readouts. For mean cost, warm every method once on all 6,144 packets. Run 16 passes, cycling the starting method every two passes and reversing the order every other pass. Report the median of pass means and their range. For a separate latency measurement, warm once again and time each readout on each packet once, rotating the first method by packet index. Include reading the clock. Report the median and 95th and 99th percentiles by nearest rank.

The engineering target for the eight orders is a median pass mean below half that for cyclic cuts and below three times that for paired cuts. Include any cost increase against the original anchor. These clocks start from validated compact replies and include the method's own allocations. They exclude input parsing, common validation, planning, acceptance, and network evaluation. The separate physical service measurements cannot establish an end-to-end speedup.
