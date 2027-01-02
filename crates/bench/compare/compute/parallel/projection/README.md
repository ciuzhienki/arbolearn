# Estimating the Gain from Sparse Replies

Given four posterior draws, how much better is the posterior's expected model score than the prior's? The [example](../../../../../../examples/posterior/main.rs) now reports an estimate of this change with each training record. A caller that only needs actions or a value can keep using `Teacher`. The library's default search is unchanged.

## Decision

For a single request with expensive replies, use the [two-stage estimate](stages/implementation.md) in the example. It needs the scores already paid for, no additional draws, and no fitted anchor. Across two test panels it reduced mean squared error relative to all three tuned controls. The [protocol](protocol.md) separates this estimation problem from improving a policy or obtaining higher environment return.

When the replies are ready and cheap, the simplest tuned control had the better product of time and error. With repeated identical roots and fixed deterministic replies, first consider a dense cache. These results do not justify replacing a search backup or paying to make additional requests.

## How It Works

The [probability argument](stages/proof.md) pairs a posterior estimate with a prior estimate. The latter still has the right expectation conditional on the information used for the former. Pair differences cancel a common score shift. The algorithm integrates over unobserved list boundaries and uses the order of discovery in both directions. It estimates the change directly. Subtracting two accurate averages can lose this cancellation.

With monotone multipliers, the estimate is nonnegative in exact arithmetic. This property alone says little about error. For example, [coupling the two actions](pairs/proof.md) can remove all downward moves without improving the marginal law of the action taken. On the test requests the [four ordinary pairs per request](../../../../measurements/samples.md) (`tables/work.tsv`) had 19,159 downward moves. The coupled pairs had zero, with only 3,190 upward moves. `ForTraining::with_coupling` changes the conditioning for the reported play probability. It is optional.

The [implementation](../../../../../../examples/posterior/sampler/improvement.rs) groups multipliers by powers of two and accumulates moments. There are at most 64 groups. Direct pair evaluation near cancellation can take quadratic time. Rescaling helps with tiny scores. Two signed estimates in opposite directions can still round to the wrong sign near zero. Do not use the sign of a nearly zero result as a safety test.

## Paired Comparisons

The [six fixed controls](../../../../measurements/samples.md) (`anchors.tsv`) come from one validation block per task. Each test panel contains 3,072 Stations requests and 9,216 Go requests. Go uses the previous positions with fresh draws. Stations uses fresh maps from the same generator. The two tasks share neither the same cost model nor the same source of variation.

Values below are ratios of totals for `Stages2` over the named control. Each error is mean squared error. A read includes only the work after preparing the lists and responses. The product uses the sum of the block products. Lower is better.

| Task and Panel | Error / Joint2 | Error / Joint4 | Error / Joint8 | Read / Joint8 | Read / Joint4 | Read Product / Joint2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Stations A | 0.827 | 0.856 | 0.872 | 0.526 | 0.962 | 1.554 |
| Stations B | 0.819 | 0.860 | 0.872 | 0.533 | 1.010 | 1.569 |
| Go A | 0.725 | 0.780 | 0.802 | 0.456 | 0.877 | 1.231 |
| Go B | 0.645 | 0.652 | 0.652 | 0.478 | 0.917 | 1.169 |

Of [32 tests](../../../../measurements/samples.md) (`tables/tests.tsv`), 26 passed after correction. Each error comparison won at least 21 of 24 blocks. All four read products failed. Comparing read time with Joint4 on Stations also failed, with 18 and 12 wins where 20 were required. The [estimator table](../../../../measurements/samples.md) (`tables/gains.tsv`) keeps all five anchor choices, the other scan counts and the [last-list method](flow/proof.md). Stages4 and Stages8 had lower pooled errors in all four cells at the expense of extra scans. The largest individual absolute error for Stages2 was 0.1593 on Go B, block 21, request 331.

### Including the Model

On Stations the end-to-end service includes planning the queries, calling the model, calculating the gain, and returning four samples. Against Joint8 its time ratio was 0.927 in both panels, with 24 wins each. Against Joint2 the **product** ratios were 0.861 and 0.862, with 24 and 23 wins. Simultaneous median intervals were [0.766, 0.928] and [0.792, 0.912]. The worst block ratio was 1.071. Stages2 alone took longer than Joint2 on average, 22.67 versus 21.74 µs in A and 25.47 versus 24.25 µs in B. The product describes averaging independent unbiased estimates. It gives no guarantee for a fixed deadline.

The full training record cost 0.748 and 0.798 times the cost of recomputing all replies per request. Its worst ratio was 1.076. The latter control returns samples and a mean without the extra training fields. With four requests per root, rebuilding a full table once took only 10 to 12 µs per request. Coupling met the 10% overhead limit in 24 and 23 blocks. The [timing table](../../../../measurements/samples.md) (`tables/time.tsv`) gives nanoseconds per request. Its block column locates the largest within-block spread, which need not be the block with the highest mean time.

## Which Policy to Train

A good score estimate need not give a good student update. The [policy diagnostics](../../../../measurements/samples.md) (`tables/policy.tsv`) compare one update from the prior on each menu. The unbiased increment has a [cost floor](stages/proof.md) when increments vanish outside paid actions. A signed target that changes unpaid probabilities can escape this restriction. Neither form guarantees a useful step. In Go A and B the increment step raised cross-entropy on 88 and 106 requests and lowered model score on 57 and 69. The [historical replay](../../../../measurements/samples.md) (`tables/history.tsv`) separates two causes. Of 516 and 617 earlier Budget failures at step four, 261 and 283 started with a nonpositive slope. A smaller positive step along that direction cannot repair them.

For a conservative **single menu update**, [redistribution](../../../../../../examples/posterior/sampler/coupling.rs) keeps the total prior mass on paid actions and distributes it according to their posterior weights. It preserves unpaid probabilities. This maximizes the worst-case reduction in reverse divergence. It cannot raise teacher cross-entropy or reduce expected monotone model score in exact arithmetic. This biased policy differs from drawing the exact posterior.

The [forward solution](theory/proof.md) instead maximizes guaranteed cross-entropy reduction. The [integer certificate](certify.md) succeeded on 24,286 of 24,576 test requests. The others used redistribution. Neither method showed any decline beyond `10⁻¹²` on these panels. The proof includes an example where the forward solution **does** lower expected model score. Both conservative methods left average cross-entropy gains on the table relative to imputing the sample mean. These are individual distributions. A shared model, optimizer, and actual environment require separate evidence.

## Verification

See [ordinary checks, archive review, and the report correction](reproduce.md). The [commitments](commitments.sha256) and [disclosed keys](../../../../measurements/samples.md) (`reveal.txt`) determine the schedule. The original host records precede the correction of a missing table lookup. An independent calculation from the records matched the seven tables, including the control choices. High-precision checks of 2,450 first-packet estimates differed by at most `2.5 × 10⁻¹⁶`. The [two CPU receipts](../../../../measurements/samples.md) (`portable.tsv`) match on 192 synthetic cases. They do not establish cross-platform timing or general bitwise equivalence.
