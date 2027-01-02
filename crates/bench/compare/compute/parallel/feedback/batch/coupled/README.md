# Fewer Backward Calls from the Same Paid Scores

Two independent posterior lists suffice for **one positive and one negative update**. With K even, at most K slots need the backward pass. In real arithmetic the forward KL gradient remains unbiased and the [two sharp uniform error constants](endpoints.md) survive. For K odd the same bounds cost up to K+3 slots. The number of forward queries is still random. It can reach the whole menu.

The [joint sampler](joint.md) reconstructs both roles' decisions from a compressed request in expected linear work after planning. This enables [one matched pair](edge.rs) per two lists. Its variance guarantee uses a [computer-assisted proof](certificate.md) for the unsigned mass. Alternatively, compute the full conditional mean in quadratic paid width and [compress each sign separately](endpoints.md#lower-error-with-the-same-signed-support-budget). That construction optimizes conditional coordinate error under the two sign caps. For features the order can depend on geometry. See [connections to earlier work](related.md).

## Checks against the Plan

The [proof search](plan.md) found a counterexample to the first sufficient condition. [Keeping the Jensen remainder](repair.md) repaired it. Two independent expansions agree on 8,636,355 integer coefficients. A [separate moment check](moments.py) starts from the actual joint rejection law with counts (1,2,3), ratios of score weights (2,4,9) divided by a common threshold and thresholds 1, 3, 4, and 12. Both the original and added terms matched the six-position expressions exactly.

After freezing the [implementation checks](validation.md), the [exact calculation](joint.py) matched 62,074 nonzero joint masses in 13,659 discovery blocks across 1,088 cases. The two-list check also matched all 16,186 joint outcomes. For two equally likely labels with bounds [1,2], scores (2,1) and (1,2), both labels known and terminal zero, the ordered answer (0,1) has probability 1/3. Ending a gap after one hidden hit gives 1/4. Erasing all hidden hits gives zero. The largest expected number of attempts to choose the edge on this grid was 1024/149, below the uniform bound of 16.

The [signed check](sparse.py) covered 47,624 terminal histograms with discovery blocks on 730 even-K cases. It exercised 14,634 heavy slots. On 25,691 records the sign cap increased the conditional second moment. This affected the integrated risk on 38 menus. Of the 730 cases, 600 had strictly positive matched-pair variance. Conditioning and then compressing lowered the coordinate error on all 600. The tests share menus and are exact arithmetic checks, without any population claim.

The [Rust replay](reproduce.md) matched an independent Python interpreter on 17,440 requests with 195,496 lists, 55,555 unequal accepted pairs, and 61,628 emitted updates. Both CPUs agreed on all 8,047,104 bytes through width 65,536 and D up to 37,031. Maximum relative mass error was below 2.40e−16 against correctly rounded fractions and 2.73e−16 against exact fractions. This finite check gives no universal bound on floating point error.

### What the Roles Contribute

[Conditioning on the unordered labels](exchange.md) attains the local constant even when the unnormalized scores differ by a constant factor. The [uniform bound](uniform.md) controls the excess in terms of the largest relative discrepancy. Its factor tends to one independently of the prior, score scale, width, and list count. A [global bound](allocation.md) trades the constant for fewer retained slots. The one-slot shortcut can exceed the target even before compression. Whether the integrated calculation reaches the sharp bound at the minimal cap everywhere remains open for K ≥ 3.

The [planned](exchange-plan.md) exact comparison, `python3 -BS exchange.py`, used 53,194 multisets across 40 finite and 20 local cases. Integration reduced error strictly on 28 cases and tied on 32. The shortcut cost more than the raw complete statistic on 36. Run `python3 -BS uniform.py` for 12,288 role laws, 40 finite cases, and the rare-label counterexample at K=2 through 5. These checks use no external data.

### Decision

Continue as a research implementation in a disposable library copy. Integer decisions require independent uniform random words. The finite generator supplies reproducible tests. The output is a signed derivative for fixed scores and will generally contain negative entries. Keep action selection, label examples, and public APIs unchanged. With a common signed budget, [the least local support](bounds/support-results.md) is ⌊K/2⌋+1 at the same coordinate constant. Total mass can fluctuate. The [learner](learn/README.md) checks equal queries and backward budgets on new games. The [order estimator](../erase/README.md) uses a different conditioning set and has a separate variance and timing test.
