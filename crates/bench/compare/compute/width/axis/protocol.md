# Does Another Player's Unit Change My Move?

## Effective Protocol

This file supersedes two planning drafts. The first used one scale increase. The second added opposite and common changes with player zero always at the root. Neither draft produced screening data. The effective design balances mover labels within each group, adds direct paired switches, and checks native-unit quality against the controls. The development cases and constructed examples stay outside selection and the screen.

Standardized pools prediction errors from different players. Keep [the search rules](../defaults/method.rs). For every evaluation already contributing an observation, take its difference d from the nearest decision ancestor's prediction, through any rewards and discounts. Axis accumulates d[p]² in every player coordinate. Each decision reads its mover's sum divided by twice the number of observations, takes the square root, and retains the 10⁻⁸ floor. Keep the same square root of the maximum supported visit count. Use the new denominator at interior nodes, cuts, and final recommendations.

In exact arithmetic above the floor, multiplying one coordinate by a positive number multiplies its Q differences and scale equally. Fixed priors, order, and coupled draws then preserve tracker and halving comparisons by induction. A translation b would also require adding (1 − discount)b to the corresponding reward. Test unit changes here. Floors, rounding at ties, stale statistics, or inconsistent bounds and priors may invalidate a machine-level claim. Repeat the motivating exact prediction and adverse examples with the production correction for constant means present.

## Fresh Cases

Use the library's Rolit and alternating-offer bargaining games with their bounds and shared nodes. In three-player Rolit reach eight empty cells on a six by six board by uniform legal play. Retry positions with fewer than two legal moves. Draw the integer bargaining pie uniformly from 7 through 14, rounds from 3 through 5, and rejection discount from 36 through 61 divided by 64. Reject duplicate boards or triples across stages and skip the pilot and the four zero-salt dry runs per family. Retain payoff ties and all early proofs. Sampling without replacement induces slight dependence.

Each original start belongs to player zero. Exchange labels zero and one on the odd indices of each family within each group. Apply that permutation to movers, predictions, outcomes, rewards, and bounds. This leaves physical rules and action order unchanged. When only player one changes units, report the cases changing the root mover and those changing another player separately. These are different instances.

Select controls with eight new instances per family. Lock choices before reading groups A and B, each with 16 new instances per family. Combine A and B into one 32-instance screen per family. No validation or confirmation belongs to this screen. Generate independent 32-byte salts with the operating system. Commit SHA-256 of each raw salt locally. The [plan](plan.py) fixes the stream, rejection rules, order, and encoding. No labels or timings enter generation. Use seed zero with no drawn noise. The first synthetic instance per family serves as the warm-up. Give each warm-up engine 32 visits with the fixed local prior and both orders. Reveal salts after collection. Freeze sources including the protocol, drivers, library, and executable fingerprints before selection. The local lock has no external timestamp. Retain partial data. Replace a whole stage only on a documented execution or transfer failure. Stop on unexplained source, decision, or independent scoring discrepancies.

## Comparisons

Use budgets 32 and 128, one request at a time, original action order, and zero root noise. T16 uses ordinary Sequential Halving, Tracking, and Standardized. Axis changes the residual rule alone. G16 uses the library's alternative Gumbel transform. Range applies T16 after dividing each supplied reward, prediction, outcome, and bound by that player's known full payoff width. In physical units this is 36 pieces or the whole pie. The caller must know the ranges.

Select one fixed search per family by least mean normalized regret among T16, T4, G16, R16, U16, V16, P16, Q16, and Range in that tie order. On the screen keep T16, Axis, G16, Range, and the selected control. Reuse identical controls. A direct control takes the first move of greatest prior weight without search. Calculate it once per physical instance and prior because neither budget nor unit affects its inputs.

Use flat weights and a fixed physical prior. In Rolit add one to the mover's piece count after each action. In bargaining add one to the proposer's requested share, the responding player's share on acceptance, or the discounted midpoint on rejection. Evaluate leaves by current piece counts or the midpoint for each player. No continuation labels enter the search.

Keep three strata separate. Use native units, change player one alone, or change all players together. In each perturbation use both factors 32 and 1/32. Apply the change throughout the tree to the corresponding rewards, predictions, bounds, and outcomes. Keep priors in physical units. Average the two directions, priors, and budgets equally within each stratum. Give the three strata equal weight for selection.

## Observations

Score first actions with each subsequent player maximizing their own payoff, preferring the first listed action on ties. Report reversing all subsequent ties as a sensitivity check. Enumerate attainable continuation payoffs for the worst changes. Report raw payoffs and regret divided by 36 or the pie. Count changed moves, changed payoffs, and severe losses and gains of at least one tenth of the full payoff range. Report all decisions, conditional denominators, and separate affected instances. Also compare the same method on the same instance before and after each unit change. A change of units and a change of method are distinct comparisons.

Record visits, requests including the root, rows, and simulated moves including prior preparation. Each request carries one row. Count the direct action as one policy row. Record a diagnostic x86-64 replay in a separate ledger. Report visits unused after proofs without reassigning them. Check moves and compare physical root Q and visit summaries separately from decisions. A digest cannot establish equality of unobserved nodes. Record offline scoring and preparation separately.

Time complete decisions on one pinned AArch64 CPU. Include construction, conversion, evaluation, allocation, readout, root summary, and release of the search. Stop the clock before formatting and dropping the returned summary. Exclude physical case generation, one offline solve per instance, and formatting. Within each case repeat the planned order in reverse. Retain all outliers and add both times for paired cost comparisons. Reject disagreement across repeats in any deterministic field. Warm up separately on synthetic cases. Check deterministic fields on x86-64. Record compilation and collection costs separately. Timings are diagnostic.

## Screening Rule

Let H be the family's mean native-unit T16 selection regret divided by the payoff range. Stop on zero H. A gain is comparator normalized regret minus Axis normalized regret divided by H. Report H and raw changes. Average paired differences within each physical instance before estimating uncertainty. Pool by averaging the two family scores at the same instance index.

Use paired Student intervals with 31 degrees of freedom and Bonferroni family error 0.05 over 21 estimates. Compare Axis against T16 in all three strata and against Range and the selected control in native units and when changing player one alone. Each of these seven contrasts has two family estimates and one aggregate. These intervals are approximate and condition on the selection and H. Flag zero empirical variance. They cannot establish equivalence. Role, budget, prior, and direction breakdowns are descriptive.

Advance only if **all** checks pass.

- No Axis action changes under either unit perturbation in either direction. Report any work or value discrepancies even with unchanged decisions.
- Against T16 when changing player one alone, recover at least 3% of H overall, exceed one paired standard error, gain in both families, and avoid negative changes at either budget. In the other six contrasts require at least −2% of H overall and −10% in each family.
- In every contrast, limit absolute severe loss frequency to 5% in each family. Limit observed excess severe losses over severe gains to 0.5 percentage points overall and one point per family. These are spending limits. With 32 independent cases even zero affected instances leaves a one-sided 95% binomial upper bound near 9%. Flag conditional denominators below 20 changed decisions.
- Against T16 in each stratum, average the two family ratios of totals. Allow at most 2% additional rows, 3% additional simulated moves, and 5% additional time. Allow at most 10% additional time in any family.

A pass licenses fresh validation only. A miss ends this screen. Grade evidence as **worth pursuing** after a pass, **experimental** after a miss, a **supported option** only after independent validation, a **conditional recommendation** only after confirmation in a stated setting, and a **general default** only after broad reproducible gains and acceptable risks. This study cannot reach the last three grades.
