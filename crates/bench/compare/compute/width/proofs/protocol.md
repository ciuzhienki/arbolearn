# Can Early Rollouts Protect a Winning Proof?

## Question

A longer Sequential Halving schedule can give more moves a second chance. It can also spend fewer visits on a move that ordinary search proves wins. Test whether a cheap forecast can restrict the delay to positions where many initial rollouts win. With a small number of promising moves, keep the ordinary schedule so these moves can receive visits earlier. Ask separately whether the rule protects proofs, reduces severe reversals, and improves average payoff.

The [previous experiment](../schedule/README.md) motivated the budget and games. In a **post hoc** replay at 64 visits, the longer schedule lost 380 of 7,089 Hex decisions that ordinary search solved and that won with optimal continuation. Of 277 changes from win to loss, 46 came from these solved decisions. Even restoring every one would leave 220 of 2,048 pools with a loss. A solved decision need not establish its payoff. Measure both kinds of proof directly on new positions.

The rule and threshold below reflect exploratory inspection of the earlier rollouts, including counts of wins, ties at the cut, and the case of no wins. Favoring a delay only at three quarters or more gave 58 affected Hex pools. This informed the hypothesis and sample size only. Use no old positions for selection or new evidence. Exploration read the existing 98,304 games and their eight decisions each. It checked 653,801 children and computed 645,489 forecasts for children where play continued on all those boards, including the earlier Othello sample with ten empty squares. No historical search needed to run again.

## Intervention

Use one graph per decision, at most 64 visits below the root, and the [previous search settings](../schedule/protocol.md#positions-and-search). These include 16 candidates, uniform priors, zero root noise, Tracking inside the graph, standardized values and one random continuation per state keyed by the board and a rollout seed. Accept proof stops. Use packet size one and read the recommendation after draining the driver.

| Method | Declared Visits | Decision |
| --- | ---: | --- |
| Zero | 0 | First legal action in board order, with no evaluator |
| Native | 64 | Ordinary search |
| Middle | 80 | Intermediate delay |
| Long | 96 | Longer delay |
| Tuned | 64, 80, or 96 | One fixed horizon selected per game before testing |
| Guard | 64 or 96 | Apply the rule below |
| Shift | 64 or 96 | Assign the same number of delays to other games |

For **Guard**, keep Native with two legal moves. Otherwise let m denote the number of legal moves and k the ceiling of 3m/4. In board order, play each move on a copy of the root and evaluate the resulting position with the ordinary rollout. Count a win for the original mover only. Choose Long at k wins and Native when reaching k is impossible. Stop probing at the first decision. Choose Native immediately on encountering a terminal child, without evaluating that child. No comparison search or exact solver supplies any input.

Cache the prefetched evaluations by game key. Charge every call, including prefetched calls and the root. Every cached row must be consumed once in search. Verify that the decision, proof, allocation, evaluation rows and rollout steps agree with the independently executed fixed schedule. Charge the extra root moves of the probe separately and include them in the work limit. Include setup, probing, cache management, search and reading the recommendation in the clock.

**Shift** uses the same paid probes across the pool. Group eligible roots by the same number of legal moves in slot order. Eligibility requires more than two moves and no terminal child during probing. Within each group of size n greater than one, rotate delays by a nonzero offset drawn from 1 through n minus one, using a separate digest reduced modulo n minus one. Keep singleton and ineligible assignments unchanged. Report how often Shift retains the same horizon and how often no exchange is possible. This removes alignment with an individual game while keeping the exact number of delays. Reconstruct Shift from the matching fixed trajectories and charge the full probe on each game with the same cache credit as Guard. This control requires a pool and has no independent timer. Tuned selects its actual fixed trajectory and cost. Zero has no search or evaluation work. It uses the same tie order as the uniform prior.

## Proof Accounting

Count a winning certificate only when the chosen action has a lower payoff bound of +1 for the mover. Also count solved decisions, including those with no established win. Check each certificate and every solved recommendation against exact play offline. For each comparison count lost certificates, new certificates, payoff declines from a certified win, and all other declines. Split severe flips by the same criterion. Count declines from win to draw and draw to loss separately. Count affected pools after hypothetically restoring only the control's certified wins. This is an optimistic diagnostic with no deployment claim.

Where Native certifies a win and Long does not, examine Native's chosen action in Long. Count moves absent from the final shortlist separately from moves still present. Within each group count those receiving fewer visits than Native used on the same move by its proof. The shortlist describes the last allocation and may include stale entries until the next visit. This association cannot identify the effect of adding visits to just one move. Continue Long on the same graph to its original 96 visits unless already solved. Record new certificates, payoffs, visits, and cost. This descriptive diagnostic tests whether continuing the whole schedule restores a certificate for any move. No decision at 64 may use that continuation.

## Selection and Blinding

Follow the [previous generators](../schedule/protocol.md#positions-and-search) for Othello with nine empty squares and five by five Hex with nine empty squares. Preserve forced Othello passes, resample early endings and require at least two legal actions. Keep trivial and repeated boards, recording their counts. Both games are now part of the registered test. Draw an independent stream for each board, search, and rollout. Share the streams across all arms of one game. Reject stream collisions with the previous endgame and schedule studies and within this run.

Commit code and protocol digests, the worker digest and four new salt digests locally before collection. For each game collect 768 independent pools of eight roots on development, then 768 on validation. Rank the three fixed horizons by mean payoff on development. Among the first two choose the larger validation mean. Prefer the smaller horizon on ties at both steps. Charge all three candidates on both sets. Guard has no tuning on these sets. Retain all observations. Freeze these records and the selected horizons before opening either test panel.

Use two independent blind panels, each with 2,560 pools per game. Within each panel run one game family at a time, reversing their order on the second panel. Execute the four actual searches in a balanced order. Randomly relabel `0 1 3 2` per pool, adding the slot index modulo four before relabeling. Each arm occupies each position twice and follows each other arm twice in a pool. Keep warmup and outliers. Use one local CPU worker with possible competing jobs. Timings are descriptive. No equivalence or speed claim follows from the work counts. Exclude rendering diagnostics, offline solutions, and generation from decision timing. Time continuation separately.

Complete both panels before examining results. A failed run may restart on exactly the same jobs before inspection, retaining the failed attempt outside the final archive. Stop and investigate unexpected proof, allocation, work, cache, or oracle inconsistencies. A change to the protocol, code or analysis after opening a blind panel requires new commitments and entirely new test panels. An infrastructure failure alone permits the same jobs. Replay every path and verify every legal move with the independent Othello and Hex solvers.

## Evidence

For both games compare Guard with Native, Long, Tuned, Shift, and Zero. Also compare Long with Native. Score the chosen move under perfect continuation as 1, 0 or -1. Average paired differences within each pool, then combine the two panels for the same game. Test mean payoff and the frequency of certified wins in every contrast. Use [paired two-sided Student tests](../inference.py) with one Holm family of 24 at 0.05, retaining duplicate comparisons if Tuned coincides with another control. Report marginal 95% intervals. A gain requires a corrected probability below 0.05 and a strictly positive mean difference on both panels. A constant difference gives no evidence of a gain.

Report individual changes from win to loss and loss to win and the frequency of pools with at least one such event in each direction. Preserve the first worst decline per contrast and the first loss from a certified win when present. Use a separate Bonferroni family of twelve for one-sided exact binomial upper bounds on win to loss risk. Require the upper bound below 5%, allowing at most 215 affected pools of 5,120. Reverse changes cannot cancel severe losses.

Comparable work requires visits, evaluation rows and rollout steps each at most 102% of a nonzero control on each panel. Additionally require rollout steps plus extra probing moves to stay within 102% of that same combined total. Report work against Zero as increments. Report payoff and proof gains separately. A practical advantage over an active control requires payoff gain, comparable work, and the risk limit. A general recommendation over ordinary and tuned search would require passing against both on both games. An advantage over Shift tests the value of matching the signal to the position. Do not change any default.

The exploratory standard deviations for Guard minus Native pool payoffs were 0.0672 in Othello and 0.0760 in Hex. At the first Holm threshold, 5,120 pools give approximate 80% power for gains of 0.00368 and 0.00417 respectively. These estimates are conditional on the exploratory rule. They give no assurance for the other contrasts, rare proof events, or joint gates. Failure of a gate alone does not establish the opposite claim.
