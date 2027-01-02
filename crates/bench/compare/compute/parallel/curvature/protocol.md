# Can Local Curvature Control a Long Recursion?

## Scope

The [variational identity](../duality/reference.md) gives a convex raw value and an exact slope on each fixed positive support. The [first scan](../temporal/protocol.md) concerned two states. Test whether the value identity implies a general bound with no explicit factor for the number of levels. Use any finite acyclic model with fixed scores from immediate rewards and nonnegative transition probabilities. Each row has its own fixed positive penalty and normalized, strictly positive prior. Predictions and stopping are allowed as transitions to fixed terminals.

## Claims Under Review

These are analytic conjectures. Their motivating examples and proposed proofs precede this record. There is no statistical holdout.

1. Bound the directional second derivative by a constant times variance under the derivative weights. Check both the simple constant `2/(λ min p)` and a proposed sharp constant using the two smallest masses. Derive the latter by two routes. Check a binary equality case, unequal priors, and a limiting case with more actions.
2. Bound the unknown optimum above and below by solving linear recursions after evaluating the current approximation. Verify the path law, a deterministic equality, excessive slack from transition noise, a correction with a known centering vector, and the need for a common exponential scale. Report the representation cost and the need to control overflow.
3. Starting with a lower solution, test whether the maximum error m of the next exact tangent evaluation is at most `m − (1 − exp(−Cm))/C` where C is the largest row constant. Include a limiting example and test the roles of the slope, sign, and input. Identify the distinction between this update and a new policy readout.
4. State the strongest conclusion justified for a fixed model. Full search, wall time, generalization and a default change require separate evidence.

Prove general claims or exhibit explicit failures. Use independent finite examples, rational reconstruction where possible, and transcendental checks at high precision. Check the links to prior work without claiming priority. A counterexample retires its specific statement. A usable, inexpensive bound warrants a later accuracy and cost test against simpler residual checks. Do not infer a speed advantage from a shorter dependency chain.
