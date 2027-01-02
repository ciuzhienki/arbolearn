# A One-Sweep Bound on Rival Actions

## What Can Stop

A greedy synchronous sweep maps continuation V to W, with terminal entries zero. The public result returns the previous continuation, the actions from the next check, its residual, and the number of accepted sweeps. Early action agreement cannot replace this stopping rule.

For exact arithmetic and a constant discount g, each score increment lies between g times the smallest and largest components of W minus V. Include zero among those components if task discounts vary. The range of the next increments is therefore at most g times the previous range. In the variable-discount case include zero at every step. For g below one, the sum of all future ranges is bounded by g times the current range divided by (1 − g). A larger gap can identify permanent losers in the exact recursion. This approach has no general finite bound at g equal to one. Even at smaller discounts, lasting ties may prevent an entire policy from being certified. The ideal tail bound alone does not guarantee the original floating point trajectory.

Use a **single observed** change instead. At a state keep every current maximum and any legal slots between the first and last maximum. Keep an upper bound B for the scores of all other actions. Recompute the retained interval using the ordinary scorer. Let U bound how much any old score could increase. If the best new retained score strictly exceeds the upper bound for B + U, omit the other scores this time. Otherwise recompute the rest. An earlier tied slot replaces both the choice and score, including the sign of zero.

On a complete scan the best strictly smaller score bounds all actions outside the newly retained interval. On a successful shortcut take the larger of that score and the propagated ceiling. Counting a scanned loser inside the new interval can only weaken a future test. This proves the invariant by induction. No action is permanently deleted. Recomputing the winner allows common drift to cancel, even when all values decrease.

## Numerical Headroom

Assume correctly rounded binary64 operations, round-to-nearest, gradual underflow, no reordering of operations, and finite validated models. Use the machine coefficient d already computed by multiplying g by the task discount. Monotone rounding gives 0 ≤ d ≤ g. The real reference score is the average of exact affine returns r + dV with the stored probabilities normalized by their exact mass. For a single outcome use unit weight as in the production code.

Let e be 2⁻⁵² and R the maximum absolute reward or continuation encountered, at least the smallest positive normal. Starting with e, take the maximum b over all stochastic laws of n times e and the absolute difference between one and the ordinary sequential floating sum of n weights. If b reaches 1/64 or R exceeds MAX/16, keep all scores. Both tests provide numerical headroom. Neither is a tuning choice. The inspection starts after the original first sweep and covers its accepted values.

All rounded prefixes of a probability sum are nonnegative and at most the final rounded sum. In the enabled region they are below two, and one addition loses at most e in absolute value. Subtraction of one near one is exact, and n times e is representable there. The true mass P therefore differs from one by at most 2b and lies between 31/32 and 33/32. Stored empirical probabilities need not sum to exactly one.

## Error in One Score

Rounding a quantity of magnitude at most 4R costs at most 2eR in absolute error, including gradual underflow. Thus one fused affine return with magnitude at most 2R costs at most 2eR. A zero discount returns the reward.

- If all rounded returns are equal, the first return differs from the normalized real average by at most 2eR. The same bound holds for deterministic outcomes.
- The ordinary weighted sum pays at most 2eRP < 3eR for rounded affine returns, plus at most 2eR for each weighted product and each prefix addition. The magnitude of any exact prefix before rounding or after the addition is bounded by 2RP + 3eR + 4neR < 3R by induction. The single outer weight is one. Normalization adds at most 2R times the deviation of P from one, at most 4bR.
- The exact recovery branch in `src/root/_joint.rs` sums at most two products of four binary64 factors per outcome, with a single outer weight of one. Each sign accumulator receives a total magnitude below 2PR < 3R. Its unit is 2⁻⁴²⁹⁶, requiring at most 5,321 bits here, within the 133 words of 64 bits per sign in `src/root/_binary.rs`. Each product of four 53-bit factors needs at most 212 of 256 bits. All fields checked by `add_action` are finite, so this branch succeeds and its final rounding costs at most 2eR, plus the same 4bR for normalization. The last rescue for overflowing raw sums is unreachable within the bounds.

Every path therefore costs at most (8b + 3e)R against the reference. Two calls may use different paths and cost together at most 22bR. Multiplication of b by 32 is exact. Round the product of 32b and R upward by one representable step.

## Direction and Fallback

Take the maximum of rounded differences W minus V, including zero if any task discount differs from one. Terminals contribute zero directly. Round upward once to obtain h. The reference score increment is at most g times h. A negative h requires all coefficients to equal g, which the zero candidate enforces. Fuse the multiplication and addition of the positive slack, round upward once, and round the final addition to B upward again. Only strict inequality can skip a challenger.

A large newly computed value cannot affect another score in the same synchronous sweep. The radius check disables shortcuts for every subsequent sweep if that value exceeds the limit. Any overflowing difference triggers dense work. No skipped score can hide an error from the original implementation. The remaining limit and residual checks occur before swapping continuations, as before. The extra state consists of a last legal position and a bound. The original choice buffer stores the first legal position until final conversion to action IDs.
