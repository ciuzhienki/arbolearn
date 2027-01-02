# A Bounded Signed Label from the Same Queries

## Question

Can the four exact scored draws in the [posterior example](../../../../../../examples/posterior/main.rs) also yield a more precise estimate of the logit gradient? Keep the old single-batch contract, the random stream for play, and the bounded scalar estimate. Require one common scale for unpaid prior counts and at most one replacement per paid action. Keep parameter updates, strength, and default search selection outside this comparison.

Use a fixed menu with positive integer prior counts `p`, `L = 6171993`, `H = 45605201`, and deterministic integer multipliers `m` in that interval. Write `P = ∑ p`, `u = p/P`, and `π ∝ p m`. For a fixed student with probabilities `r`, evaluate the gradient `r − Y` against `r − π`. Its squared error is `||Y − π||²`. Only linear use of the label preserves this expectation. In particular a realized signed label need not specify a valid probability distribution or a bounded training objective.

## Comparisons

1. **Winner** uses the empirical frequencies of the four independent winners.
2. **Fill** keeps the known multipliers, fills every missing multiplier with the mean over distinct paid actions, multiplies by the prior, and normalizes. Accept bias in this control.
3. **Signed** uses the [previous four-fold correction](../gradients/gradient.py) with literal tickets. Use the optimized coefficient calculation from the earlier [worker](../gradients/worker.rs). Replace only its payoff with the same fast bounded estimate as the new version.
4. **Budget** uses the [integer running mean with a debit limit](oracle/proof.md). At each discovery charge the positive excess of the preceding imputation over the new multiplier. Start with `H − L` units. Use no debit for the first label. Count the pilot discoveries in this same process. Compute the projected label for every cyclic rotation of the four lists and for the reversal of each concatenated word. Reverse before dropping repeated labels. Average these eight correlated estimates.
5. **Dense** uses the exact normalized integer weights, rounded to binary64. This oracle needs the whole menu.
6. **Prior** leaves the student at its starting distribution.

Charge the four sparse estimates the same paid union. Recreate a literal word for the Signed control by filling each gap of the endpoint word independently. Let `C` contain labels whose first endpoint precedes the gap and whose last endpoint follows it. At each trial insert `i ∈ C` with probability `p_i(H − L)/(PH)` and end the gap with the remaining probability. Each extra ticket must continue. Its raw likelihood relative to an empty gap is this same factor. Summing the geometric series normalizes the gap, independently of the other gaps. Check that compressing the result recovers every endpoint word.

This coupling gives the old method the correct marginal label law. Its extra digits are independent of the final action draws. Do not infer the old joint distribution of the label and the played action from these paired measurements. The live Original control below generates its own literal tickets and uses them for both outputs.

## Inputs and Allocation

Use the [commitments](commitments.sha256) and the full collection [source inventory](sources.sha256). Bind the three independent 32-byte keys by SHA-256 before collecting validation. The test keys stay out of the source tree until both panels finish. Use the first eight bytes of SHA-256 of the key followed by the ASCII purpose as a big-endian unsigned integer. See the [schedule](frozen.py).

- Use one validation block and two test panels, A and B, of 24 blocks each. For zero-based block `b` use `0x74000000` plus the low 24 bits of purpose `map-{b}`. Check uniqueness. Sort task names by `order-{b}-{task}`. Use three streams per job with purposes `{task}-{b}-{suffix}` for suffixes `draw`, `gaps`, and `timing`.
- **stations** uses the frozen [network](../neural/training.md) and the [existing input code](../endpoints/measure/input.rs). Select 32 distinct starts on each new map. Use all 32 actions. Give the teacher the same rank prior as before. New maps test changed dynamics within this generator.
- **boards** reuses the [opened Go positions](../conditioning/protocol.md) as lookups. Use 48 positions for validation and both sets of 48 for each test panel. Blocks in the same panel reuse exactly the same positions. Only the draws change. No game, new network call, or claim about unseen boards enters the study.
- Make 16 independent requests per root. Use all roots and requests. Compare the labels within each request and also average the 16 labels on each root. Count the paid union across requests separately. This shows how much a fixed teacher could reuse. No timing or error threshold treats those requests as independent blocks.

Use validation only for choosing the size of one diagnostic step per method and task. Start at `r = u`. For step `t`, add `t(Y − u)` to the logits. Report the decrease in exact-target cross-entropy using natural logarithms, the number of decreases below `−10⁻¹²`, and the worst change. Search `0, 1/16, 1/4, 1, 2, 4, 8, 16`. Select the highest mean gain with ties going to the smallest step. Save these choices before opening either panel. Retain all rates and the unit step. Measure an isolated change of logits without fitting a network.

## Readouts and Service

Pin one CPU and compile optimized Rust with overflow checks. Record processor, feature flags, compiler, and source digests. Shuffle methods, then repeat in reverse. Use the first pair as warmup and sum the elapsed nanoseconds of the second pair. Divide by twice the request count. Keep the warmup records for inspection. Do not trim slow blocks. Report distributions of block means and the worst block. They do not measure individual latency percentiles.

Readout clocks start with prepared packets, replies, and the old masks and normalized inputs. Charge output allocation and disposal. **Scalar** estimates just the bounded mean. **Legacy** estimates just the prior signed label. **Two** computes both with separate traversals. **Biased** uses Fill plus the same scalar. **Joint** computes Budget and the scalar in the same traversals. The old method gets its full lists and some preprocessing for free. This comparison isolates readout work.

On Stations also time five complete calls on identical starts. Include the planner, random draws, successor scoring, label construction, and consumption of the outputs. Exclude process startup, weight loading, common feature and menu preparation, dense truth construction, accuracy checks, expansion to dense student gradients, and updates of model parameters.

- **Teacher** uses the sparse example with four scored draws and the bounded scalar.
- **Record** wraps the training teacher in the ordinary collector. Return the four draws, the same bounded scalar, the sparse signed target, and the conditional probability of the first winner. Use zero exploration. No other live control pays to record this probability.
- **Original** directly generates literal lists, scores the paid union, draws winners, and returns the older signed target with the same scalar algorithm. Check its winners, ticket count, scalar, and random stream against the previous literal service outside timing. It uses the same random seeds with different consumption, so charge its actual rows.
- **Full** scores all 32 actions through the planner and uses the dense cumulative sampler for four draws and a mean. It need not export the gradient.
- **Cache** includes the same dense setup once per root and reuses that table for all 16 requests, in order. Do not charge this control for rebuilding on every request.

## Evaluation

In each panel run these seven tests. Separate the precision and cost claims. A failed timing comparison does not affect an identity about the expectation. No vote across unrelated controls sets a default.

| Scope | Numerator | Denominator | Strict Upper Limit |
| --- | --- | --- | ---: |
| Stations error | Budget | Signed | 0.85 |
| Go error | Budget | Signed | 0.85 |
| Stations readout time | Joint | Two | 1.15 |
| Go readout time | Joint | Two | 1.15 |
| Stations service time | Record | Teacher | 1.35 |
| Stations service time | Record | Full | 0.95 |
| Stations service time | Record | Original | 1.15 |

Use the single-request mean squared error within each block for the two precision tests. Count strict wins on paired ratios. Charge ties as losses. Multiply the upper binomial tail under probability one half by 14, capped at one. Use a family error rate of 0.05. A test needs 19 of 24 wins. Report the median, the fifth and twentieth order statistics for simultaneous two-sided median intervals, the ratio of totals, and the worst block. Sign inference assumes independent blocks. Reversed execution reduces order effects. Common machine load can still correlate the timing signs. The thresholds above one test acceptable overhead.

Report the worst single packet, its location, negative mass, and the range of entries. Estimate squared bias using cross terms from distinct requests on the same root. Subtract the sum of squared errors from the squared norm of the sum of errors and divide by `16 × 15` before averaging across roots. Retain negative estimates. Give descriptive paired block bootstrap intervals for this estimate and the differences in error and selected gain against Signed and Fill. Draw 8,192 replicates of 24 blocks with replacement, using Python 3.11, seed 20261231, and zero-based sorted ranks 204 and 7987.

Compute the [nonnegative lower bound](../costfloor/lower.md) on the equally weighted menus of each panel and task. Each coordinate may independently take any multiplier in the stated full interval. Require the correct expectation throughout that box and no side information on the unknown replies. For each action the payment probability is

```text
1 − [ (P − p_i)L / ((P − p_i)L + p_i H) ]⁴.
```

Round each probability up to a multiple of `2⁻⁷²` before summing. Pool the budget across menus. Verify the dual certificate with integer arithmetic and round the reported lower bound down to units of `10⁻¹⁵`. Count each Go position just once. This bound covers any nonnegative label with those guarantees, even when it allocates queries differently. It allows adaptive queries. It does not constrain a biased fill, a signed label, a known parametric model with information on unpaid coordinates, or a reused table. Keep the comparison with empirical errors descriptive.

## Checks before Interpretation

Verify the paid counts and compressed words, scalar bits, random stream, mass, and debit bound. Record both old and new labels for the first request of every job. Recompute them with the previous Python control and an independent rational projection. Require absolute differences below `10⁻¹¹`. Replay all job outputs other than elapsed times. Check separate exact small examples and compare the synthetic CPU packets on x86-64 and AArch64. These checks cannot prove general floating-point equivalence. The analytic guarantees use exact arithmetic and independent random digits.
