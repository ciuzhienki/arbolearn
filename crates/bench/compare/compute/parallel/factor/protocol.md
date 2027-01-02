# Four Operators on Shared Evidence

This is a mechanism test of the [architecture](../../../../../../docs/alpha/research.md). The generated model calls must end before the evaluator starts. The four rules may produce different policies and different values on the same graph. Neither speed nor a win against a tuned planner is a condition for testing the next stage.

## Claims

1. A [generator](generation.md) can finish its work without a policy update. The same bytes then suffice for prior evaluation, hard improvement, forward KL, and reverse KL. Check all state values, action scores, probabilities and local readouts against an [independent reference](semantics.md). No solver may call the model, change the graph, or depend on which rule runs first.
2. For a complete finite model with correct continuation values and zero internal prediction votes, hard improvement agrees with backward induction. With limited support, the corresponding claim concerns only the supported model. In a two-step example, compare a lane view, a merged view, and an enumeration. Require a difference in the first two views on identical observations and agreement between the last two for a Markov key. Supply a history-dependent counterexample.
3. On the deterministic example from [Section 5 of Howard and Frankston](https://proceedings.mlr.press/v306/howard26a.html), check the recursive result with 1,003 credits against the two binary closed forms. Move to maximization without a penalty with the same votes, then remove the votes under full enumeration. Record the three values separately.

## Test Domain

Use deterministic, public construction rules. No tuning, seeds, hidden split, clock threshold, or claim of statistical power applies to these identities. [Existing unit tests](test_reference.py) and the [packed tests](test_packed.rs) cover rejected inputs. Include the following in the independent executable comparison.

- A leaf with empty action and outcome arrays, a 64-transition chain, signed and stochastic transitions, shared children, multiple roots, skipped levels, and terminal branches.
- One, two, seventeen, and sixty-five supported actions. Include a finite menu with missing support and a larger allocated tree with nonuniform priors.
- Full and sampled models, with and without pooling observations. Check that lane continuation action scores coincide across the four rules.
- Equal maxima, a prior as small as the least positive binary64 number, and opposite extreme scores at a comparable penalty. These numerical regressions were known during implementation.

Allow absolute error `2e-12` in probabilities and the same tolerance times `max(1, |reference|)` in values and scores. Require finite results, nonnegative policies normalized to within the same tolerance, and a positive mass at every represented action for reverse KL. Check each readout against the first maximum in its own arrays. Log every cross-implementation change in slot and the reference gap. A changed readout is never an exact agreement. Stop for diagnosis if the gap exceeds twice the comparison tolerance. Max must still emit its complete one-hot policy. Any difference there fails the probability comparison even at a numerical tie.

A disagreement is grounds for a minimal reproducer and correction followed by all checks again. It does not refute the architecture. Agreement on these cases is a prerequisite to measuring the [packed worker](packed.md), sharing numerical work, or testing a parallel backend. It supplies no general floating-point error bound. For performance, compare against independent solvers that already share their predictions and allow a user to run just one rule.
