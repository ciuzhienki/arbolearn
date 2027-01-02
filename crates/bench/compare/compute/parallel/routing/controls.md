# Additional Controls before Simulation

The [original protocol](protocol.md) stays fixed, including its key, thresholds, and 360 comparisons. This note follows independent design review. There has been no run of the paired simulator. The two exact examples and the earlier replication controls are known.

## What Can the Gates Establish?

- The first gate tests math. The expectation of Fixed also preserves order. An upper bound of about 0.004 already guarantees the pooled error criterion for Random at B = 2,048. The comparison with Mean in this gate diagnoses distortion from noise. A pass alone gives no evidence that routing beats deterministic multiplication.
- Keep the single-request gate for spending on engineering. Require all paired intervals in the stated subset to favor Random for both error and return. A difference in squared error only tests the direction. Also test the claim of at least 20% less root mean square error using `error²(Random) − 0.64 error²(control)`, with 180 separate simultaneous comparisons. Report where the precision is insufficient. Return is affine in the score. Its direction may conflict with closeness to the target.
- Treat the 30 structural zero contrasts at n = 1 as exact ties. Retaining them in the correction is conservative. For each interval report a separate Hoeffding check for bounded differences. For squared error use bounds zero and `max(target, 1 − target)²` per method. Use the actual payoff range for return. These checks require independent repetitions and can be wide even when the paired normal approximation gives narrow intervals.

## Pooling

Add One, the exponential of the mean of all B outcomes at the first proposal. It has the same number of returns and one proposal. Compare every pooled limit to this control, Fixed, and Series as well as Mean. Check how a constant shift of every return changes Random when the target remains unchanged. Use constant 1/2 and constant 1.

As a separate opportunity test, pool the unnormalized contributions of consecutive groups of 16 independent requests. This gives 256 disjoint pools at each condition. Each method spends 16B returns. Report error and compare the squared error of Random with each of the four matched-return controls in one family of 240 paired contrasts. Count a finite pooling advantage only for a negative upper endpoint of the normal interval and at least a 20% point estimate of error reduction against the named control in root mean square units. Also report the Hoeffding check. Record any advantage over all four. Shared task laws, rates, budgets, and controls do not supply independent replications.

## Coupling and Outputs

Index counter draws by condition, trial, source, proposal index, and draw number. Use the same first m draws per label where requested by both designs. Route slots independently and sort by proposal before generating returns. The number of returns generated for a proposed label in this paired simulator is the maximum used by any method. The first proposal also supplies One. This reuse leaves the marginal costs of a deployed method unchanged. Record both the shared and separate counts.

Aggregate in binary64 and keep the same summation order. Each worker record contains the unused label count, extra draws used to couple Random with the three equal-width rules, extra draws used to include One, missed upper region, and three values per method. The values are score, effective sample size, and mean unnormalized weight. The latter two diagnostics permit a separate check of pooling and concentration. No clocks enter the comparison.
