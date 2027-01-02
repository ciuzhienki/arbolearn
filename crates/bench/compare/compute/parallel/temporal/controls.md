# Does the Derivative Explain the Gain?

This supplement precedes the first comparison of schedules. Reviewers saw the [protocol](protocol.md), and the independent serial solutions were available for numerical checks. No simultaneous updates have been scored. Keep the original thresholds and cases. Report the following stronger checks separately.

## Opportunity to Change a Policy

The two persistent models have little variation in the slope. Reversing the labels of the successor states interchanges their transition tables. Count Stay and Flip together as one mechanism when judging generality. In all cases report how many greedy actions differ between the initial guesses and exact solution, and the largest change of slope. A zero count limits evidence about policy switches.

Add Switch at all four horizons and all three penalties. Use probabilities (0, 1, 1, 0) in the original order, uniform priors, and rewards `s b(t) − a/2` where

```text
b(t) = sign / 16 + ((13t mod 11) − 5) / 256
sign = 1 for even floor(t/17), −1 otherwise.
```

At a hard maximum, D adds b to the input clipped to [−1/2, 1/2]. This introduces two changes in slope. Also repeat Wait with penalty `1/(4H)` to hold the ratio of price to penalty fixed. In both additions the terminal difference remains one. These 16 extra models are diagnostic.

## Additional Controls

Use the original schedules for two more scans. Both pass a line through the current point on D. Posterior uses the slope obtained by replacing the derivative weights with the policy. Midpoint uses the difference between the two arithmetic means of the transition probabilities, ignoring both prior and scores. Neither has the support guarantee of a true tangent. Both use the same affine scan and local payoffs. Only Newton needs the derivative weights. On Wait, repeat Newton with all inputs initialized to one. This tests dependence on the initial guess.

A schedule with k updates costs k + 1 local waves including readout. To avoid an empty comparison, add a Jacobi control with H−1 updates. Its readout is the serial solution with the common offsets evaluated by scan. The difference inputs follow **exactly** the serial recursion in binary64 because each completed suffix is stationary. Reuse those inputs to assess it. Charge all H waves and H² paired solves to the control. In any claim of a Newton advantage at up to eight updates, additionally score Jacobi at k = 3, 5, 6, and 7. Real implementations can also recompute the last k steps independently at every decision to avoid synchronization between Jacobi waves.

For each primary k in {4, 8}, test a separate case for engineering. Require the original potential gate at k. In addition, require a single penalty at which both longer Switch models have all of the following properties.

1. At least one initial greedy choice changes, and Newton qualifies at k.
2. Neither alternative scan qualifies at any registered schedule up to k. Jacobi fails at every integer count through k.
3. The work count below is at most 24 times that of serial induction.

A failure here limits the case for investing in this derivative specifically. A cheaper scan or a special hard rule can still warrant further work. None of these cases establishes a GPU speedup or independent generalization.

## Error and Cost Accounting

Use `K = max_{a,b} |P(1,a) − P(0,b)|` over **all** pairs. With input error bound e from the next level, the local action gap error is at most `w = |P(s,1) − P(s,0)| e`. Use `min(1,w/λ)` for the probability error. Bound every absolute value error by the sum over levels of `e max_{s,a} P(s,a)`. An uncertain choice has a computed absolute gap at most w. Separate structural ties with identical reward and probability in both actions. Test these real arithmetic formulas against the independent reference, allowing only the original discrepancy tolerance. Count exact floating point ties separately when they differ from the reference.

For a depth h = log₂ H, an affine scan computes H−2 compositions and H−1 applications. The offset scan can use sums alone. Each readout uses one offset scan, one error scan, and a reduction with H−1 joins. Count one unit for each paired local solve, affine composition, application, sum in a scan, and final join. An update for Jacobi only needs the local solves. An update for any scan needs those solves and one affine scan. Use H units for serial induction and count derivative evaluations separately. This is a structural comparison. A square root, a multiply, and a memory load have different costs. At k = 4 or 8 the original depth and local solve limits at the larger horizons follow arithmetically. The added work limit corresponds to the cost of six scan updates plus the readout in this counting scheme. It admits four updates and excludes eight even if all choices agree. Report both counts alongside the measured errors.
