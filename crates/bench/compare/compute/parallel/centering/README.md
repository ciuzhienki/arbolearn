# A Signed Training Signal from Four Scored Draws

Use this [example](../../../../../../examples/posterior/main.rs) when a fixed scorer can evaluate only part of the menu and the learner needs a gradient of cross-entropy in logits. It returns the original four scored actions, the [bounded value](../endpoints/README.md), a signed target for that gradient, and the conditional mass of the executed action. Search defaults and public library interfaces stay unchanged.

**Decision.** Keep the method experimental. It reduced squared error against the earlier signed correction on every test block. One biased estimate was even more precise on individual requests. The new correction sometimes caused larger increases in cross-entropy. It has no guarantee of a good individual update.

## What the Teacher Returns

The [sampler](../../../../../../examples/posterior/sampler.rs) requests a union of actions before seeing their replies. The four winners are independent draws from the normalized integer weights `p_i m_i`. Averaging over hidden histories gives the scalar and the separate [training signal](../../../../../../examples/posterior/sampler/gradient.rs). They share eight orders of discovery. This takes linear work in the number of paid labels after sampling, since each of four lists retains at most two occurrences of each label.

The [proof](oracle/proof.md) treats each new label as a correction to an estimate based on earlier discoveries. At every prefix the algorithm imputes a common multiplier at missing actions. It starts with an allowance of `H − L`. The next imputation uses the smaller of this allowance and the mean excess over `L` rounded down, plus `L`. A lower reply consumes the difference. Exact integer bookkeeping avoids losing the last unit on a nearly exhausted allowance.

The label `Y` sums to one. Its total negative mass is at most `1 − L/H` on every path. In exact arithmetic `E[Y] = π` for the integer target. Hence `r − Y` estimates the logit gradient for a fixed student distribution `r`. The stored representation needs the original action order and prior for replay. Checking the total and paid counts cannot identify changed weights among unpaid actions. Negative entries rule out sampling from this label or passing it as an ordinary probability target. Clipping and nonlinear optimizer updates need their own analysis.

At 256 uniform actions with nearly flat scores the [finite bound](oracle/proof.md#a-finite-risk-separation) puts every Budget packet below 0.000613748 in squared error. Every nonnegative estimator with the correct expectation over the entire multiplier box and at most the same expected number of queries has risk above 0.0093814339 there. The proof assumes that replies can change independently. Knowing in advance that the box is narrow changes this problem.

## Results

The [protocol](protocol.md) froze three keys and fourteen comparisons. Each panel used 24 new Stations maps and 24 sets of random draws on 96 previously studied Go positions. Each root received 16 requests. Compare blocks, not individual requests. The two panels contain 98,304 requests in all.

| Task and Panel | Expected Rows | Nonnegative Floor | Signed | Budget | Fill | Budget after 16 | Fill after 16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stations A | 11.08 | 1666.77 | 167.83 | 124.35 | 62.73 | 7.93 | 35.82 |
| Stations B | 11.05 | 1646.59 | 167.70 | 124.36 | 62.62 | 7.74 | 35.99 |
| Go A | 9.21 | 165.63 | 224.31 | 156.35 | 107.52 | 10.04 | 46.93 |
| Go B | 9.60 | 456.28 | 136.47 | 99.91 | 63.02 | 6.09 | 29.13 |

Values after the row counts are squared Euclidean error in millionths. The [floor](../../../../measurements/samples.md) (`tables/floor.tsv`) is a lower bound on expected error under the observation model. The other entries are [measured errors](../../../../measurements/samples.md) (`tables/labels.tsv`). The floor applies only to one request at the stated expected charge. Both signed methods allow negative entries. Fill allows bias. It won all 96 single-request blocks against Budget but retained a [measurable bias](../../../../measurements/samples.md) (`tables/intervals.tsv`) after averaging.

### Performance and Failures

The [fourteen tests](../../../../measurements/samples.md) (`tables/comparisons.tsv`) all passed at a family error rate of 0.05. Some test tolerable overhead. The median ratios of Budget error to Signed error were 0.742 and 0.745 on Stations and 0.693 and 0.722 on Go. Every block met the 0.85 limit. The worst packet on Stations A still rose from 0.002171 to 0.002352. On Go B both methods reached 0.078206.

On Stations the [complete recording service](../../../../measurements/samples.md) (`tables/timing.tsv`) took 28.18 and 29.87 microseconds per request on average. Scoring all 32 actions each time took 39.60 and 40.91 microseconds. Recording was slower than the sparse teacher alone in every block and slower than the original literal service in 43 of 48 blocks. The latter skips the behavior record. The worst ratio against that control was 1.552. Readout alone took a median 1.051 and 1.031 times the two separate traversals on Stations and 0.973 and 0.998 times on Go. The timings exclude materializing a dense student gradient and optimizing the model.

The [paid union](../../../../measurements/samples.md) (`tables/charges.tsv`) across 16 Stations requests covered almost 99% of the slots. A dense table cached once per root, including construction, took 2.67 and 2.75 microseconds per request. Prefer that route for a fixed reusable teacher. Go timings use lookups and do not measure network service.

The [validation choices](../../../../measurements/samples.md) (`rates.tsv`) gave both signed methods step four. On Stations, Budget increased the mean gain over Signed by about 0.000012 using natural logarithms. On Go the increases were 0.000033 and 0.000018. But the [individual steps](../../../../measurements/samples.md) (`tables/steps.tsv`) on Go went backwards 516 and 617 times with Budget, versus 478 and 476 with Signed, out of 36,864 in each panel. The worst changes were −0.07334 and −0.01305 versus −0.01900 and −0.00332. At step one Budget still regressed 281 and 310 times versus 278 and 282. Decreasing the error of a gradient estimate does not ensure a better finite step. The study did not test a shared learner, playing strength, or new games.

## Integration Limits

Configure exploration on `ForTraining` before passing it to `Collector::new`. The [context](../../../../../../examples/posterior/behavior.rs) fixes the observed endpoints and replies. It integrates the first winner over hidden tickets and final acceptance draws. The first word can exclude other legal actions. Uniform exploration on the complete legal list can supply positive mass there. A hard exclusion belongs outside this list. The final action can differ from the first scored draw.

The conditional mass can differ from the marginal target, even for two actions. At extreme bounds a positive mass can fall below the range of binary64. The [adapter](../../../../../../examples/posterior/service.rs) adds the uniform component before restoring the scale. With 19 equal prior counts and seed 20 the outer mixture alone would need an intermediate below the floating-point range. The inner mixture records 0.25/19. A uniform term that itself rounds to zero is rejected. Never drop failed packets and claim the original expectation.

The [reproduction guide](reproduce.md) covers ordinary checks, the two CPU executables, and the full replay. The [recorded choices](../../../../measurements/samples.md) (`reveal.txt`) open all three [commitments](commitments.sha256).
