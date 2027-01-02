# Can Two or Three Vectors Recover a Suffix at an Unknown Stop?

## Scope

Freeze the questions and checks before evaluating the calculations. This is a deterministic mechanism study. Use no seeds, fitted weights, training observations, outcome data, or reserved archives. The [earlier stop ranges](../triangle/protocol.md) and [fixed readouts](../holdout/protocol.md) specify clocks alone. The question concerns reconstructing a requested parameter vector. Choosing a window, estimating return, and changing training are outside scope.

Supply one vector x at initialization and after every successful update. At stop T the learner holds x(T) directly. Permit two or three additional parameter vectors and a constant number of scalars. Count all other access to the old path as extra storage or computation, including earlier outputs, replay, and use of optimizer or target state. Do not rewind training. Store a summary of x(0) through x(T−1). When training continues, include x(T) before it is overwritten. Querying alone cannot advance the clock.

## Comparisons

Enumerate every integer T from 252 through 335 and separately from 504 through 671. Give all integers within a range equal weight. No stopping date enters an online update. For each T independently reconstruct the [nine dates](../triangle/running.rs) by allocating integer remainders in descending order with earlier indices winning ties. Require distinct increasing dates, last date T, and sum 6T. Include these requested averages.

- Uniform over nine dates, or only the final five or seven.
- Exponential over all nine with incoming fraction 1/4 after taking the first model at full weight.
- A dense suffix over the last ceiling of (T + 1)/2 vectors, including the current one.
- The full mean and the full triangular average with weights proportional to i + 1, including initialization.

Compare the current vector, full mean, triangular average, and triangle on every 14th update starting at zero. Compare two and three polynomial moments with a free current vector, using the discrete least squares projection on the older indices. A separate accumulator with advance knowledge of each requested schedule provides a zero-error control.

For each target w and approximation a report the mean over stops of squared coefficient error divided by squared coefficient norm. This is the ratio of expected squared errors to the second moment of the desired average for independent scalar inputs of mean zero and common positive variance, conditional on a fixed stop independent of the inputs. Give each stop equal weight after forming its ratio. Include a bound on this metric for any linear summary and linear output with the same vector budget for the four sparse targets. Restrict past inputs to dates strictly before 251 or 503, grant all later inputs for free, and bound the largest eigenvalue of the restricted Gram matrix by nonnegative row ratios after eight power iterations. Check against the actual projection errors. No statistical significance test applies.

## Positive and Negative Checks

1. Verify exact recovery on affine paths with two vectors and on quadratic paths with three. Require constant paths, the mean, and the triangle as exact controls. Check initial short histories, interrupted and restarted summaries, and repeated queries.
2. Maintain total squared residual in one scalar. Check its identity against a separate direct fit, verify the error bound for every dense suffix on short paths, and attain it with two indistinguishable residual paths. Use exact arithmetic for the checks and the coefficient ratios.
3. Test the isolated stops 252, 255, ..., 273 and 504, 507, ..., 546. Verify disjoint older dates. Give a worst-case bound for arbitrary scalar inputs in [−1, 1] with fixed linear information, even diagnostics, and any decoder. Include a finite-bit counting bound for general deterministic summaries with 227 parameters.
4. Test alternating signs at 336 and 672, with a previous parameter at every update. Separate the sparse clock from a dense suffix. Report storage, read and write requirements, the effect of rounding, and conditions for an action certificate.

Reject universal recovery if the isolated stops require more history than the stated budget. Retain the approximation for a possible numerical study only if the bound can certify equality of a greedy action under explicit score assumptions. A small coefficient error or a smooth positive control alone cannot justify a deployment change.
