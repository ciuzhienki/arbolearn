# Paying to Check a Proposed Change

## Question and Scope

Can repeated games protect a decision when an exact solution is unavailable? Does a small gap at the root identify where to buy more model calls? The [proof study](../recycle/README.md) could rely on exact bounds. Here the target is expected payoff against a **fixed continuation rule**. We make no claim about optimal play.

Use Othello with 24 empty squares. From the initial board play uniform legal moves, counting forced passes. Redraw if the game ends or fewer than two moves are legal. Choose by the remainder of a random 64 bit word divided by the legal count in board order. This has a probability error below 64 divided by 2 to the power 64. In each independent pool draw eight positions. Reuse them for both budgets. Score a win, draw, or loss as 1, 0, or −1 in the original mover's coordinates.

A separate pilot used fit seed 1510026 and job seeds 15150000 through 15154095. On 512 positions, extensions proposed 88 and 52 changes at 32 and 64 visits. The sequential check through 256 pairs accepted 39 and 22. Pilot standard deviations of the protected difference per position were 0.049 and 0.020. At 32,768 new positions the corresponding rough detectable differences at 80% power are 0.0010 and 0.0004, using 3.6 standard errors. These figures are differences above the test margin. For a 0.001 margin at 32 visits the expected gain would need to be about 0.002. This calculation assumes independent positions for full extension. Allocation contrasts, switched pools and both panel directions can have less power. No pilot observations enter fitting or inference.

## What Costs a Model Call?

On a separate stream fit one shared ridge regression from 131,072 independent positions. Choose 8 through 24 empty cells by remainder, sample as above and play one uniform game to completion from each position. Predict the mover's payoff using an intercept, differences in counts of discs in five regions or sets, mobility difference and the count difference over the entire board, with interactions with the scaled number of empty squares. Use the exact masks and scaling in [model.rs](model.rs). Add 8 to every diagonal of the normal equations. Clamp predictions to the payoff range. Freeze the weights before development. Inference concerns this fit.

Use the existing search with Tracking, Standardized values, no root noise, uniform priors, and up to 16 root candidates. At B equal to 32 and 64, plan H = 3B/2 and pause at B. Freeze its recommendation a as the baseline. Pay one regression call for each evaluated position including the root. Continue the same graph to H for a single candidate c when selected. Permit earlier proof stops. If there is no extension or c equals a, keep a and spend no verification games.

- Full extends all eight roots.
- Slots extends the first four unfinished roots in draw order.
- Gap extends the four smallest absolute gaps between the estimate for a and the highest estimate among its visited rivals at B. Compare mover values rounded to millionths. Assign zero gap when either estimate is missing. Break ties by slot.

All methods skip solved roots. Rank those last for Gap. Each extension costs at most B/2 visits. The paired comparison of Gap and Slots has the same visit cap, initial calls, and maximum number of verification games. Record actual counts separately. Different proposal counts can change the number of games played.

## Decision Rule

Generate fresh independent pairs of games after a and c are fixed. In each pair play both moves from the same position. Finish both games uniformly using the same sequence of random words, one per turn including passes. Count every played move starting with the two proposed moves. Let X be the second payoff minus the first, with expectation Δ conditional on this board and these moves. A **severe change** has Δ at most −0.25. Define

```text
E(n) = mean over λ in {1/8, 1/4, 1/2, 1} of
       product over i through n of [1 + λ (X_i / 2 + 1/8)].
```

Under a severe change each factor is nonnegative with conditional mean at most one. The mixture starts at one and is a nonnegative supermartingale. Ville's inequality bounds the probability of ever reaching 160 by 1/160. The union bound over at most eight proposals gives at most 5% per pool for either rule that requires this threshold. This argument assumes independent fresh pairs with the stated law. It applies to each frozen deployment separately. It cannot certify the risk conditional on changing a move, smaller declines, or performance after changing the continuation rule.

Use the same pairs for four readouts, charging each separately.

1. Latest always takes c and pays for no pairs.
2. Mean takes c only when the sample mean at the chosen cap is positive.
3. Fixed requires a positive sample mean and E at least 160 at that cap.
4. Sequential requires both conditions at the first passing check among 16, 32, 64, 128, and 256 pairs up to the cap. Stop there. If none pass, keep a.

Evaluate Fixed with Full at caps 64, 128, and 256 on 256 development pools. Keep the two highest mean gains, preferring smaller caps on ties. On 256 separate validation pools choose the smallest finalist within 0.001 of the highest validation gain among finalists. Select separately for each budget, use the same selected cap for all placements and readouts and charge all three candidates on both sets. Freeze before blind collection.

## Independent Scoring

For each distinct proposal within a position and budget, audit both moves using fresh streams independent of the fit, search, and verification. Use only the **first 1,024 new pairs** for all mean differences, even when an audit continues. Report individual transitions in both directions including draws. These depend on the coupling. An unchanged move has exactly zero difference. Repeat independently under a change of rule where both players choose uniformly among corners whenever possible. This second law is descriptive. No solver labels any move.

For severe changes only, continue each audit at cumulative counts 4,096, 16,384, and 65,536 if the interval still touches −0.25. Use the sample mean plus or minus √(176/n) after n pairs. Stop at strict separation or the last count. Hoeffding's bound for a variable in [−2, 2] gives two sided error at most 2 exp(−22) per look. Across 36,864 positions, two budgets, two laws, and four looks this costs less than 0.001 by a union bound. Count unresolved switches as potentially severe. List pools containing any certain case and any possible case separately.

Use the possible case count for a conservative one sided exact binomial upper limit. Allocate 0.049 equally over 96 limits across three placements, four readouts, two budgets, two laws, and two denominators. Pool the two blind panels for risk. Each denominator counts either all blind pools or those with at least one switch. The second binomial statement conditions on the switched pool count. Fewer than 148 switched pools cannot pass even with zero possible cases. This combines with audit error to give at least 95% simultaneous coverage. Require both unrounded limits strictly below 5% under uniform play for a risk pass. Empty denominators are unresolved. Keep the worst estimated change and a possible severe example whenever present.

## Tests and Decisions

Two new blind panels each contain 2,048 independent pools. The unit of analysis is the average over eight positions, including unchanged decisions. Let F, G, and S denote the uniform gains of Sequential over a under Full, Gap, and Slots. Let L denote the gain from Latest under Full and T the gain from the tuned Fixed readout under Full. Test four positive contrasts at each budget.

| Contrast | Interpretation | Additional Requirement |
| --- | --- | --- |
| F − 0.001 | Useful gain over the baseline | Full Sequential passes risk |
| F − L | Benefit from checking the same proposals | Full Sequential passes risk |
| F − T + 0.001 | Retain payoff within 0.001 of Fixed | First test passes and Full Sequential uses at most 90% of Fixed verification steps on each panel |
| G − S | Better placement at the same caps | Gap Sequential passes risk and uses at most 102% of Slots model calls on each panel |

Apply two sided paired Student tests on the pooled differences with Holm adjustment across eight tests at 0.05. Require a positive mean contrast on both panels and adjusted probability below 0.05. Set the probability to one for constant contrasts. Also do so for fewer than 32 pools with unequal policy gains. This conservative screen applies to the comparison with Fixed even if all observed actions coincide. Sparse differences leave the claimed tolerance unresolved. Report marginal 95% intervals. The payoff and risk families are separate. Their joint error can reach 10% under the test assumptions. Both work and time comparisons are descriptive.

Always report Latest and Mean as alternatives. If Latest meets both risk limits and checking fails to add payoff, the comparison gives no empirical reason to pay for checking. Call the placement comparison similar in work only if Gap also uses at most 102% of Slots verification steps on each panel. If Gap uses more steps, report the difference in total payoff per extra step. Report the fraction of Full gains and extra model calls under Gap when the denominators are positive. No primary test establishes a latency advantage.

## Collection and Audit

Before fitting, commit the source inventory, worker fingerprint, protocol, and five distinct salt digests. Reject reused job streams or seeds below 2 to the power 32. Derive separate streams for drawing boards, search, verification, scoring, and changed play. Balance the two budget orders within every pool. Do not inspect blind results until both panels complete. Preserve failures. A pure infrastructure failure may repeat the same inputs. A change to scoring, selection or collection after opening requires new registration and new blind panels.

Record shared collection once. For standalone use charge each policy for its prefixes, any continuation, assignment and readout, and the pairs it uses. Report visits, actual model rows, model time inside search, verification pairs, steps, search time, verification time, and replay overhead. Keep fit, drawing, and audit costs separate. Instrumented CPU timings are descriptive. Record the cost of the pilot separately. Store the move path, search summaries and paired outcome counts by batch so an offline reader can rebuild every published contrast and risk limit. Check an independent sample against regenerated trajectories and retain a verified backup.
