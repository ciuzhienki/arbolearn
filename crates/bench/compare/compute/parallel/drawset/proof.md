# One Batch for Several Scored Actions

A single batch can draw from the full exponential policy and return the winning scores while minimizing expected queries for each action. The [reverse KL policy](reverse.md) admits the same guarantee with a common score interval, but the result can fail with different lower bounds. These are mathematical results with [synthetic checks](check.py). The [application plan](plan.md) separates query savings from elapsed time and strength.

## A Query Contract

On a frozen finite menu let the expensive deterministic score of action i be `qᵢ`. A cheap root evaluation supplies a prior and valid bounds. For the exponential update use `wᵢ = pᵢ exp(β qᵢ)` with fixed positive β and retain only actions of positive prior. More generally let `Lᵢ ≤ wᵢ ≤ Uᵢ` with nonnegative bounds, finite total upper mass U, lower mass L, and positive true total W. A score query reveals one coordinate and its weight. A known coordinate must include its recoverable score and costs no additional query. Such coordinates still compete. At β zero draw from p and query only distinct winners whose scores are unknown.

The output comprises K independent samples with replacement from `w/W` **and their exact model scores**. This supplies both a played action and teacher targets for policy and value. K specifies what the caller requested. It is independent of the number of candidates to evaluate. One batch means fixing the entire paid query set before any answers. An initial shared encoder, bound computation, or prior inference still counts in end-to-end cost.

The oracle lower bound assumes a rectangle of independently variable unknown coordinates. It applies to one-batch algorithms correct almost surely at each input. The scores share no unknown constraint. The same query set must work across the entire rectangle with its distribution fixed before any answer. A particular network on a fixed game may permit much stronger deductions. Equal physical actions can be merged before computing the bound when they share one deterministic scalar. Sum their priors and recover a slot from its conditional prior if needed. Repeated stochastic draws need a different contract.

## Minimum Expected Number of Distinct Queries

Let D contain the unknown scores with positive weight width. Here every fixed weight must have a recoverable score. With positive β and pᵢ the exponential mapping over real numbers is invertible. Integer rounding can merge distinct scores. Preserve the original score and whether it is known separately. A different model can have a fixed weight but a hidden score, in which case include that coordinate among the paid ones whenever it could win. For i in D put

```text
rᵢ = Uᵢ / (Uᵢ + L − Lᵢ).
P(query i) ≥ 1 − (1 − rᵢ)ᴷ.
```

Indeed, fix the other coordinates at their lower endpoints and i at its upper endpoint. Its selection probability is maximal there. If an algorithm could select i without querying it, change just its score and couple the two computations with the same random tape. On that event the transcripts, selected actions, and reported scores coincide. At least one answer must be wrong. Thus the query probability must cover the probability of seeing i even once in K independent draws. The batch distribution is independent of the unknown answers. Limits from the interior suffice for open intervals. The lower bound sums over D and also holds with any nonnegative fixed per-coordinate charges.

This is an output-specific bound. Exact marginals alone permit copying one sample K times. It would cost the same as one draw without reducing the variance. Nor does the bound minimize the cost of reaching a given training error. Ordinary sequential rejection has a different contract. Its probability of accessing i before or at the first acceptance is `Uᵢ/(Uᵢ + W − wᵢ)`, which can be smaller than rᵢ.

### A Finite Comparison Using Exponential Clocks

For each draw generate independent unit exponential Eᵢ and retain all possible winners

```text
C = { i : Eᵢ/Uᵢ ≤ minⱼ Eⱼ/Lⱼ }.
```

Use infinity for division by zero and omit zero upper masses. Batch the union of C across draws, restricted to D. Return the action minimizing `Eᵢ/wᵢ` in each draw's C and its score. Independent exponential races give the exact law. Action i can win on this random tape exactly when it wins at its own maximizing corner, apart from null ties. It belongs to C with probability rᵢ. The lower bounds all hold with equality. This construction uses K times the number of actions in cheap random keys, and a fixed number of arithmetic passes. Guard ties in finite arithmetic.

### The Same Random Work Set via a Rejection Sampler

Draw tickets independently, choosing i with probability `Uᵢ/U` and a uniform height in `[0,Uᵢ]`. The first ticket below wᵢ has law `w/W`. The first ticket below Lᵢ accepts for every possible model. Generate up to and including that ticket before calling the scorer. Equivalently when L is positive, use these steps.

1. Draw the number of preceding tickets F with `P(F ≥ f) = (1 − L/U)ᶠ`.
2. Draw their labels independently with probabilities `(Uᵢ − Lᵢ)/(U − L)`. Skip this step if U equals L.
3. Draw the last label with probabilities `Lᵢ/L`. Batch all distinct unknown labels across K independent lists.
4. In each list, accept every preceding ticket independently with probability `hᵢ = (wᵢ − Lᵢ)/(Uᵢ − Lᵢ)`. Use the first acceptance or the last label if none. Repeated labels reuse the score, with fresh acceptance randomness.

For any subset A of D, the chance one list avoids A is

```text
Σᵢ∉A Lᵢ / (Σᵢ∉A Lᵢ + Σᵢ∈A Uᵢ).
```

Take the empty set as always avoided. For nonempty A the first decisive ticket is either a lower ticket outside A or any ticket in A. The same expression follows by racing the clocks outside A at their lower rates against those inside A at their upper rates. Avoidance probabilities for all subsets determine the law of the paid set. Raise them to K for the union. If L is zero, each unknown positive upper mass could carry the entire target. Query all those coordinates once and draw from the result.

### A Bound for Shared Costs

The set comparison holds against **every** correct one-batch procedure. For any subset A of unknown scores, put them all at their upper endpoints and the others at their lower endpoints. The target probability that none of the K draws touches A is exactly the K-th power of the avoidance probability above. Any correct batch avoiding A must also avoid selecting it. Thus both constructions maximize avoidance simultaneously for all subsets. The converse uses the appropriate corner separately for each A.

This minimizes expected cost for any fixed nonnegative sum of charges for touching groups. The groups may overlap. Examples include opening one fixed data page, executing a shared prefix required by any selected child, and invoking a model block once for several actions. The bound requires those charges to be unavoidable when accessing the corresponding coordinates. Dynamic packing, contention, and different models of the scores can break that cost interpretation.

**A capacity counterexample.** One known action has weight one. Two unknown actions have weights x and y in [1,2]. For K = 1 the constructions pay for zero, one, or two scores with probabilities 1/5, 3/5, and 1/5. A different exact algorithm chooses each singleton with probability 5/12 and both actions with probability 1/6. On a singleton of weight x select it with probability `(12/5)x/(x+3)` and otherwise return the known action. Use the same rule for y.

When querying both, assign each unknown its remaining probability divided by 1/6. The remainder for x is `x/(1+x+y) − x/(x+3) ≥ 0`. The sum of the two remainders is

```text
3/(x+3) + 3/(y+3) − 1 − 1/(1+x+y).
```

It decreases with each weight since `(x+3)/(1+x+y) ≤ 4/3 < √3` and the same holds for y. Its maximum is 1/6 at (1,1). Assign any unused mass to the known action. The new expected row count is 7/6 instead of one. For costs 0, 1, and c the expected bills are `5/6 + c/6` for the alternative and `3/5 + c/5` for the original, so the alternative costs less when c exceeds seven. Coverage optimality therefore need not minimize a general increasing batch cost, including a penalty for crossing capacity.

### A Less Noisy Training Target

After the scores arrive, integrate the acceptances. Set leftover mass to one. For each preceding ticket add `leftover × hᵢ` to its label and multiply the leftover by `1 − hᵢ`. Give the remainder to the last label. The vector Y equals the conditional mean of the sampled one-hot vector given the ticket lists and answers. Its expectation is the full teacher distribution. Similarly `Σ Yᵢ qᵢ` estimates the raw mean payoff. For any frozen scalar observable the reduction in variance equals the expected conditional variance. Averaging K lists divides the variance by K. This also applies to the gradient of cross-entropy against a fixed student with finite gradients and a detached teacher.

For a check take `L = (1,2,3,5)`, `U = (3,4,3,9)`, and `w = (2,3,3,6)`, using vector notation here. The third coordinate is already known. Expected paid rows are 74/65 for one label and 45398/21125 for three. For one label, expected squared Euclidean error falls from 69/98 to 481/882. [The script](check.py) solves the first-ticket recurrences for the first two moments and sums repeated visits exactly. None of these targets equals the full distribution on every packet. Selecting the mode of a packet, fitting a student through many updates, and measuring actual reward all require separate evaluation.

## A Mean Saving Allows a Full Batch in the Tail

Even an adaptive program that only returns one categorical action generally cannot guarantee fewer than n calls on every draw for n positive independently variable weights. Take n ≥ 2. For a fixed random tape its decision tree on the corners of any small box has leaves that each omit at least one coordinate under that cap. Every leaf's contribution cancels in the full alternating corner sum, as does its expectation. Yet

```text
∂₁…∂ₙ (wᵢ/W) = (−1)ⁿ⁻¹ (n−1)! (W − n wᵢ) / Wⁿ⁺¹
```

is strictly of one sign on some smaller box. Its integral is the alternating sum. With a known positive mass, use the probability of a known label instead. Its mixed derivative over all unknowns is everywhere nonzero. The ordinary first-label marginal suffices for any K. This hard-cap obstruction does not give the earlier marginal lower bound for an action-only interface.

The clock approach bounds cheap work in advance. The list approach averages `KU/L` tickets and can have a long tail. If a list reaches a predetermined limit on preceding tickets, include all unknown scores in this same batch before seeing any answers. Keep the ordered acceptance tests for that prefix. After those fail use a fresh dense sample, since the unexamined ticket sequence is independent. Redrawing the entire list conditioned on overflow without its prefix can bias the law. Dense fallback can lose query optimality. No numerical threshold is required by the two basic constructions.

## Where the Comparison Changes

- Direct greedy play, an unscored draw, and a dense policy tensor are different outputs. For action alone in the two-label case, one uniform number outside the entire possible probability interval already identifies the answer. For K = 1 and L positive, changing only i while the rest stay at their lower bounds changes the chance of i by `rᵢ − Lᵢ/L`. On tapes skipping i the output cannot change, so even a label alone requires at least this query probability. Attainment does not follow.
- Conditional on an already generated menu of continuous actions, use the menu's actual weights including the prescribed proposal correction. Charge drawing all slots, both densities, clipping rules, and legal masks. Integrating over the menu generally gives a different distribution from a posterior on the continuum. Redrawing menus independently between draws also changes the requested joint law.
- Independent transition noise can be frozen into a deterministic score oracle by fixing a return tape for every label. Draw these tapes independently of the proposals and queries. The result then samples the noisy realized-score teacher. It generally differs from the update using each action's mean return. Reusing one tape also induces dependence after marginalizing over it.
- The current project [race](../race/README.md) integrates bounded stochastic rewards using products. The earlier [envelope](../envelope/README.md) checks attainable reverse-KL modes on a frozen graph. This note requires scored samples. See [reverse](reverse.md) for the change of operator.
- If the joint law of all reported labels and scores may differ from the target by total variation ε on each input, subtract 2ε from the single-coordinate bound. At the maximizing corner the event of selecting i and reporting its correct score loses at most ε. On tapes skipping i this same report persists at an input with a different score, costing at most another ε. This argument requires distinguishable scores and fails if the allowed score tolerance covers the whole interval.

## Numerical Checks

Use open-interval uniforms for exponential clocks and a fixed tie rule shared with the dense reference. An infinite upper time represents division by zero. Round weight bounds outward, keep uncertain candidates, and verify `0 ≤ hᵢ ≤ 1` before accepting. A missed winner changes the law. A verified enclosure protects the shortlist, while exact acceptance and comparisons still require enough precision or explicitly discrete laws. Neither a tie rule nor clipping can certify the continuous distribution.

Run `python3 -BS crates/bench/compare/compute/parallel/drawset/check.py -v` with Python 3.11 or newer. The script independently integrates the minimum lower clock time, compares the entire paid set law against the ticket recursion, checks dense fallback, and verifies the capacity counterexample on a rational grid.
