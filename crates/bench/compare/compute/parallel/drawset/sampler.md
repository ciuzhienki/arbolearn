# Exact Rejection Sampling in One Batch

[draw.py](draw.py) draws from a fixed vector of bounded integer weights. Each result includes the winning indices and their exact integer weights. The routine assumes a positive integer draw count, Python integers satisfying `0 <= lo[i] <= w[i] <= hi[i]`, and positive total lower mass. Each `rng.randrange(stop)` must supply a fresh uniform integer in `[0, stop)`.

```python
from random import Random
from draw import plan, evaluate, teacher_exact

rng = Random(42)
p = plan(lo=(1, 2, 3, 5), hi=(3, 4, 3, 9), k=4, rng=rng)
w = (2, 3, 3, 6)
scores = {i: w[i] for i in p.needs}
r = evaluate(plan=p, scores=scores, rng=rng)
assert r.weights == tuple(w[i] for i in r.winners)
exact = teacher_exact(plan=p, scores=scores)
```

## Which Rows Need Scores?

The `scores` mapping holds integer weights. Each evaluator reads `scores[i]` once for every index in the sorted, deduplicated `p.needs`. A complete mapping also works. Every ticket with unequal bounds requires a weight, even if its position guarantees acceptance. Equal bounds supply a known weight at no charge by default. A missing key in an ordinary dictionary raises `KeyError`. Invalid bounds, draw counts, and queried weights raise `ValueError`. The caller remains responsible for weights outside the batch.

Rounding can map several raw model scores to one integer weight. Ignoring the score when weighting actions can do the same. If the caller needs the raw scores of winners, pass a boolean mask as `plan(..., hidden_scores=mask)`. Mark each missing score with `True`. This adds a fixed weight to the query set whenever its label appears. A fixed weight can appear only on a final ticket. The caller must retain each raw score separately and supply the matching integer weight for every index in `p.needs`. Retrieve the corresponding raw scores using `r.winners`.

Exactness applies to the integer target. The caller handles any conversion from real numbers to integers and must use identical weights for dense and sparse comparisons. This sampler implements the rejection path only. It includes no reverse KL tree or GPU scheduler.

## Why the Winners Match Serial Rejection

Let `U = sum(hi)`, `L = sum(lo)`, and `W = sum(w)`. Divide the integers in `[0, U)` into consecutive intervals of lengths `hi[i]`. Within interval `i`, let `a` denote the offset from its start. Serial rejection accepts exactly when `a < w[i]`. Each proposal succeeds at index `i` with probability `w[i] / U`. Renewing on rejection gives winner probability `w[i] / W`.

For each of the `k` draws, planning records labels through the first guaranteed acceptance `a < lo[i]`, inclusive. An interval of zero length cannot be selected. A zero lower bound allows only prefix tickets. Conditional on the ordered labels and their bands, each prefix residual `a - lo[i]` is independently uniform in `[0, hi[i] - lo[i])`. Evaluation redraws these residuals until the first true acceptance, defaulting to the last ticket. This yields the serial law.

To couple the implementations exactly, give the evaluator the original residuals from each serial draw. The serial draw stops at its first success and skips any remaining tickets on that draw's tape. It can query fewer distinct scores. Every score it queries occurs in the planned batch.

Fresh lists give independent, identically distributed winners for fixed weights. Reusing a plan fixes its lists. Fresh residuals then give conditional independence, and the shared lists can still correlate successive evaluations. Use a new plan for every independent batch.

## Teacher and Work

`r.teacher` averages the conditional winner distributions over the lists. Start each list with unit surviving mass. At a prefix label `i`, allocate the fraction `(w[i] - lo[i]) / (hi[i] - lo[i])` of surviving mass to that label. Add the remainder at the final ticket, aggregating repeated labels. Integration continues after a sampled win.

Binary64 rounding can drop tiny positive entries, even for an actual winner. Consult `r.winners` for the sample and `p.needs` for the queries. Only integer comparisons determine the winners. Use `teacher_exact` for small reference checks. Its `Fraction` denominators can grow rapidly on long lists.

Both `p.tickets` and `r.tickets` include every guaranteed final ticket. Their expectation is `k * U / L`. Termination holds almost surely. If `L < U`, list lengths have no finite worst case. This implementation keeps every ticket and has no memory cap or fallback. Truncating lists can bias winners. If `L = 0`, planning raises `ValueError`. A caller handling this case separately can query all rows with positive upper bounds and draw directly when `W > 0`.

For a subset of rows requiring queries, let `A` be the total lower mass outside it and `B` the total upper mass inside it. A proposal ends a list safely with probability `A / U`, hits the subset with probability `B / U`, or renews. The entire batch avoids it with probability `(A / (A + B)) ** k`.

With `n` rows, `t` tickets, and `m` distinct queries, planning costs `O(n + t log(n + 1) + m log(m + 1))`, evaluation costs `O(t + m)`, and storage costs `O(n + t)` under unit-cost arithmetic and expected constant time for dictionary operations and random draws.

Run `python3 -BS test_draw.py -v` in this directory. The synthetic checks enumerate a small integer model, check a joint distribution for two lists, compare serial tapes for up to 362 labels, and test both large integer ratios and underflow.
