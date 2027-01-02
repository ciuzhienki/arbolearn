# Selecting One Move from Scored Candidates

**Include a short prior prefix as a control in future play tests.** On 48 development positions, taking the best model score in a prefix at the ticket budget recovered 96.73% of the mean gap between the prior mode and the full menu maximum. The same model supplied both the selection scores and the evaluation. Playing strength remains unknown.

Even the full menu could only add 0.000754 to the prefix mean. The [analysis plan](plan.txt) required at least 0.001, gains in two phases, and no increase in severe losses. The first condition was impossible on this sample. All eight zeros in the gate column reflect that limit. The screen cannot distinguish the alternatives or rule out smaller gains.

This is a retrospective analysis of [16 generated Go histories](../boards/README.md) with three equally weighted phases each. We knew the published summaries when we wrote the plan and locked the comparisons before reading the underlying development records. There was no blind test, fresh inference, or independent outcome. Choosing one move relaxes the original requirement to return four independent draws with their scores.

## What the Budget Buys

The [original target](../boards/protocol.md#model-and-target) weights each legal move by its integer prior times a rounded exponential of the signed mover score Q. We use β = 1. A hit includes any highest Q. A severe loss means selecting a move more than 0.1 below the prior mode in Q. Both probabilities average over randomness and positions.

| Rule | Expected Successor Requests | Mean Q | Hit | Severe Loss |
|---|---:|---:|---:|---:|
| Prior mode | 0 | 0.074612 | 0.396 | 0 |
| Score of one draw, paying for four | 9.673 | 0.048665 | 0.254 | 0.08369 |
| Best of four returned moves | 9.673 | 0.081396 | 0.513 | 0.00954 |
| Best of all paid moves (Paid) | 9.673 | 0.094134 | 0.800 | 0.00028 |
| Best paid move including a required mode | 9.681 | 0.094234 | 0.803 | 0 |
| Independent prior proposals | 9.673 | 0.094705 | 0.812 | 0.00003 |
| Mode plus proposals from the remaining prior (TailB) | 9.673 | 0.094751 | 0.813 | 0 |
| Prefix plus four prior fallbacks, matched cost | 9.673 | 0.096817 | 0.899 | 0 |
| Prefix with a random last move (Last) | 9.673 | 0.096812 | 0.899 | 0 |
| Fixed four | 4 | 0.093091 | 0.708 | 0 |
| Fixed eight | 8 | 0.094128 | 0.833 | 0 |
| Fixed sixteen | 16 | 0.097315 | 0.917 | 0 |
| Prefix rounded down | 9.083 | 0.096747 | 0.896 | 0 |
| Prefix at the expected budget (Head) | 9.673 | 0.096935 | 0.904 | 0 |
| Complete posterior mode in one wave | 5.042 | 0.080968 | 0.417 | 0 |
| Complete menu maximum | 261.208 | 0.097690 | 1 | 0 |

Add one root prior request and multiply by two for this engine's neural rows. The ticket budget B pays for the union of **all four** lists. Ordering just one scored sample would cost [3.924 successors on average](../../../../measurements/samples.md) (`../boards/tables/budget.tsv`). Exact sampling reproduces a distribution. Only the changed decision rules try to maximize Q.

Head and the four-list service both average 21.345 neural rows. The largest expectation for a single root is 17.757 successors for both. In any one realization Head pays for at most 18 successors here. A ticket plan can cover the entire menu, up to 354 successors. The four lists together need 29.56 random proposals on average before removing duplicates. Independent prior proposals need 27.82 at matched cost. Reserving the mode and sampling from the remaining prior takes 16.89. Head requires a ranking and a width choice. None of these counts measures latency.

Choosing among all paid moves requires access to the internal scores. Including the prior mode before evaluation adds 0.00805 requests on average because the service often already paid for it. If only the four returned scores are available, the caller can instead request the mode when missing from the returns. That costs 0.20562 extra requests and waves on average, including any repeats across that boundary.

## Sensitivity and Controls

Head orders moves by decreasing prior, breaking ties by slot. It rounds the current root's B up with probability equal to its fractional part and down otherwise. It maximizes Q within that prefix, resolving ties by prior and then slot. Every prefix includes the prior mode. Head gained 0.02232 on average over the prior mode. Removing one history at a time leaves gains of 0.01627 to 0.02381. Game 11 contributes about 32% of the total gain.

Always rounding down changed the expected score relative to Head at just one root, game 8 at turn 8. The best move ranked ninth and B was 8.383. Keeping four prior fallbacks alongside the largest affordable prefix gave 0.096773 at 9.228 requests. Interpolating adjacent prefix widths at the full budget (PrefixB) put it 0.000118 behind Head despite winning on four roots and losing on only one. Removing game 8 reverses the sign for both PrefixB and the random last move. Fixed sixteen gained 0.000379 over Head while spending 65% more on successors.

The [additional controls](appendix.md) came after seeing the comparison. Fixed widths nine and ten achieved the same scores at all 48 roots, with 41 hits each. They cost 20 and 22 neural rows including the root. Batch uses width ten with probability 0.672680 and nine otherwise. It needs all 48 priors together and transfers payment between positions. Its expected payment is 9.673 at every root, matching Head only on the full batch.

Batch beat Head at one root and lost at three. Removing one history while holding the schedule fixed leaves differences from −0.002793 to +0.000201. Omitting game 7 reverses the sign. Its middle and late best moves ranked 13 and 11 and Head had budgets of 15.798 and 12.554. After omitting it, Head averages 9.488 requests against Batch's 9.673. This sensitivity check generally breaks cost equality. Recalculating the mixture at 9.488 would restore equality without changing these scores since widths nine and ten tie everywhere.

The full posterior mode differs from the prior mode only in game 11 at turn 215. Its gain of 0.305077 there accounts for its entire average gain of 0.006356. The posterior mode within Head coincided with the full mode at every root. Conditioning instead on the random paid set gave 99.12% agreement in expectation. High agreement with that mode still left substantial Q regret.

The [examples](../../../../measurements/samples.md) (`examples.tsv`) show expected scores for every Head or Batch miss and every change by the full posterior mode. Games start at zero and ranks at one. These rows cover a subset of failures. For example, the mean of one posterior draw fell more than 0.1 below the prior mode in game 11 late and game 15 in the middle phase.

## Planning and Acceptance

The [ticket planner](../drawset/draw.py) draws moves in proportion to the prior. For lower and upper factors a and b, a ticket lands in its lower band with probability a/b. **The first lower ticket ends the planned list.** The [service](../boards/plans.py) pays for every distinct move across the four lists before seeing a successor score. Only then can an earlier ticket with realized factor v win with conditional probability (v−a)/(b−a). Even if all factors equal b and each first proposal wins, the service still pays for the rest of its plan.

For a set of prior mass x, one list avoids the set when a lower ticket outside it occurs before any ticket inside it. This gives a(1−x)/(a(1−x)+bx). Raise it to the fourth power for four lists and sum the singleton inclusion probabilities to obtain B. This is the actual expected one-wave charge for every score vector. The [query bound](../drawset/proof.md) assumes independently variable scores and four independent scored returns. Sequential rejection could stop paying on acceptance. For the four returned moves, the miss probability is the fourth power of one minus the set's posterior mass. A forced slot makes its set impossible to miss. Differencing miss probabilities down a ranking yields the selected move's law. Only this integration needs the full menu.

For r independent proposals, sum 1−(1−p)ʳ over prior probabilities p. Interpolate between adjacent counts to match B. This cost is concave, so rounding up the total mean ticket count 4b/a suffices as a count bound. Conditioning on the remaining prior increases each remaining proposal probability, so B minus one also fits this bound when the mode is required. Adding a move to a prefix with four fallbacks costs the probability that all four miss it. Last replaces the final slot of Head with one draw from the remaining prior whenever the width exceeds one.

## Posterior Certificates and Precision

Compare pairs of integer posterior weight and negative slot in lexicographic order. Keep all moves whose upper pair beats the prior leader's lower pair. If only the leader remains, its identity is known for free. Otherwise each remaining score can change the answer. Vary a rival between endpoints with all others low, or vary the leader while holding an eligible rival high. These queries are necessary and sufficient to identify an unscored mode in one wave when endpoint assignments are independent.

PostSerial buys decreasing priors until the best measured pair dominates the next upper pair. Its 2.729 mean requests take as many serial waves. Other orders can cost less. With prior weights five and four and both factors at a, buying the leader first requires both queries. Buying the rival first proves the leader wins in one query.

The calculations target the integer posterior. Each multiplier agrees at both neighbors of the correctly rounded 50-digit decimal exponential. Rounding the scaled factor to the nearest integer changes it by less than 8.11 × 10⁻⁸ in relative terms. Primary budget comparisons and interpolation weights use rational arithmetic. Cumulative probabilities use a grid of spacing 10⁻⁵⁰. Differencing two floors costs less than one step per move. Mixing adds at most one for the weight and one for cumulative rounding. Batch uses a lower endpoint within one further step. Over 362 moves this bounds the absolute error before binary64 reporting by 2 × 10⁻⁴⁷ per mean score and 3 × 10⁻⁴⁷ per paired difference. Signs use a tolerance of 2 × 10⁻¹¹ before the tables round to ten significant digits.

## Why Score Can Mislead

Suppose one move has known value 1/4. Every alternative has true value zero and an independent unbiased estimate of +1/2 or −1/2. Among h moves including the known one, the selected action's true mean falls to (1/4) 2^(1−h). Its expected reported score rises to 1/2 − (1/4) 2^(1−h). Selection alone suffices for this reversal.

For fixed selection laws on these 48 roots, a uniform absolute score error e changes the mean difference by at most 2e times the mean total variation. The corresponding error thresholds for a positive Head advantage are about 0.01984 against Mode, 0.01027 against Paid, 0.00895 against TailB, 0.00837 against PrefixB, and 0.00733 against Last. The data supply no such error guarantee. When few decisions differ, a large threshold may reflect just one changed root. It gives no statistical assurance on new games.

## Replay

Run these commands here with Python 3.11 or later. Set RECORDS to the extracted four-file compute-boards directory. Ordinary tests use only synthetic menus.

```sh
sha256sum -c source.sha256
python3 -BS test_review.py -v
python3 -BS review.py --records "$RECORDS" --check
python3 -BS review.py --records "$RECORDS"
python3 -BS review.py --records "$RECORDS" --examples
```

The reviewer checks the inventory and original SHA-256 digests before reading any menu. The [summary](../../../../measurements/samples.md) (`summary.tsv`) reports expected requests and successor waves. TargetOne uses one return from a four-draw order. Returned and Paid maximize Q over the returned moves and paid moves respectively. The plus sign adds the prior mode, with Surface+ limited to returned scores. The maximum is the largest root expectation. Proposals count random slots before removing duplicates. The map column measures agreement with the full posterior mode. Closed is the fraction of the prior-to-maximum gap recovered. The columns `eps_mode` and `eps_head` divide the signed gain against each reference by twice the mean total variation and return zero for identical laws. Only positive values give error thresholds for the named rule's advantage. Loss and severe are decision probabilities. Worst and bad roots concern the mean on each root. Paired counts give wins followed by losses. The omit columns remove one game at a time from the comparison with Head. A dash in the gate column marks a reference outside the screen.
