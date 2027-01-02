# Can a Mesh Preserve a Bellman Transfer?

This is a mathematical check of a proposed approximation. The hypotheses and examples below came from algebra. Freeze them before running the examples. Use only exact rational checks on small inputs. No random draws, timing runs, or new evaluations of the [earlier models](../temporal/protocol.md).

## Target

A finite sequence of two-state decisions has horizon H = 2ᵏ. Each state has an arbitrary finite nonempty menu. Rewards, transition probabilities, positive priors, and positive penalties are fixed. Continuation is undiscounted. Propagate the raw expectation under the optimizer of expected payoff less the penalty times KL from the prior to the policy. Let x be the next value difference. Represent an entire block by its two values F₀(x), F₁(x) with input (0,x). Carry their difference D for decisions.

1. Prove or refute a curvature bound independent of block length. Keep the convexity of the two coordinates and bound changes in D even when its slope changes sign.
2. Compose adjacent blocks on a balanced tree. Sample at equally spaced knots and interpolate linearly after every composition. Require proved input ranges and account for their construction. Compare fixed spacing h with spacing `h / 2^floor(j/2)` at height j, starting at zero for a leaf. Test whether the second schedule bounds all difference errors by `2Ch²/3` when `Ch ≤ 1`, with C a curvature constant. Count storage and work as functions of h and H.
3. Assess action gaps, policy errors, and full values separately. Check whether interpolation is associative, whether clipping can suggest false contraction, and whether the same guarantee covers absolute values. Give a lower bound for piecewise linear approximation and compare the costs with serial induction and affine scans. A proof of a smaller dependency depth alone cannot establish a speedup.

## Cases Specified in Advance

Use a terminal difference of zero. State zero has two identical actions with probability 1/2 of reaching state one. State one has probabilities 1/4 and 3/4. Use zero rewards, equal priors and penalty 1023/1024. The interval is [−1/8,1/8] for all layers, initially one cell. Check whether after a scan the estimated difference stays at 1/1024 but the state zero value from reading the original actions at these estimated inputs has error `(H−1)/2048`. Check H = 1, 2, 4, 8, and 16.

For association insert a central knot. Compose the nonlinear example with `x/2 − 1/32` and the constant 1/16 on the same grid, under both groupings. For the boundary test use `x/2` outside the grid. Require explicit rejection when a query leaves its interval. Include a scan of varying maps with signed slopes and independently verified truth. Report all failures. Keep the examples separate from a test of a general numerical solver.
