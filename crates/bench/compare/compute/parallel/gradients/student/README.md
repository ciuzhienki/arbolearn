# What the Shared Student Learned

The [one-step gains](../README.md) did not establish an advantage for a shared learner. The [primary comparison](protocol.md) passed against the prior alone. Keep this learner as a diagnostic. Stop tuning it on these games.

## Fresh Evaluation

Reuse the two earlier test panels as 192 training positions and the earlier validation set as 48 rate-selection positions. Before collecting the next 32 games, freeze [all 280 fits](models.sha256) and [the selections](../../../../../measurements/samples.md) (`selection.tsv`). Each fit sees each training position once. The seven teachers share eight seeds and five nonzero rates, with an extra no-update choice. No inference uses a successor call. The [new histories](../../../../../measurements/samples.md) (`tables/service.tsv`) use the same network and rules. These are 96 new positions in a familiar task.

| Method | Rate or Exponent | Cross-Entropy Decrease | Expected Mover Score |
| --- | ---: | ---: | ---: |
| Prior | 1 | 0 | −0.021874 |
| Prior raised to a fitted power | 1.016495 | 0.000474 | −0.021024 |
| Winners | 0.01 | 0.000299 | −0.021289 |
| Integrated tickets | 0.01 | 0.000302 | −0.021273 |
| Imputation | 0.01 | 0.000490 | −0.020788 |
| Signed, original order | 0.003 | 0.000410 | −0.021216 |
| Signed, integrated orders | 0.003 | 0.000418 | −0.021197 |
| Prior prefix | 0.01 | 0.000399 | −0.021092 |
| Full teacher | 0.003 | 0.000428 | −0.021172 |

The [paired comparisons](../../../../../measurements/samples.md) (`tables/games.tsv`) average three turns and eight fits before comparing the 32 games. The signed improvement over the prior had a descriptive 95% interval of [0.000260, 0.000577]. Its difference from the fitted power was −0.0000554 [−0.0000941, −0.0000166]. Intervals against imputation and the prefix include zero. See [all outcomes and variation across seeds](../../../../../measurements/samples.md) (`tables/results.tsv`). These intervals condition on the fitted networks. The scores come from one evaluator. No play outcomes enter the comparison.

## Why the Move Never Changed

All methods chose a best-scoring action on 37 of 96 positions. Their mean score regret was 0.03527. No mode changed. Even the full teacher's student had the same limitation.

A [post hoc check](ranking.py) explains this. For fixed root features, set `t = log p_i`. In a hidden unit the varying part is `a t/8 + b exp(t)`. Multiplying the rectified unit by c contributes a derivative of zero or `c(a/8 + b p_i)`. Its lower bound is the least of zero and the two endpoint derivatives at probabilities zero and one. Start at one for the prior logit, then sum these lower bounds. This works across activation boundaries by continuity.

Using exact fractions for the exported coefficients, [the bound](../../../../../measurements/samples.md) (`tables/ranking.tsv`) was positive for every fit. It was at least 0.65509 overall and 0.86837 for the signed method. Thus every fitted logit function strictly preserves the prior order in real arithmetic. This certificate concerns these weights. It leaves floating-point ties and other learners open. A future decision test needs features that distinguish actions beyond their prior probabilities.

## Cost and Numerical Checks

The [trainer](train.rs) takes an extra forward pass to form a detached regression target with the desired logit derivative. Discard it immediately after the update. The largest binary32 gradient discrepancy was below 9.5 × 10⁻⁹. Independent evaluation of all exported validation gains differed by at most 6.19 × 10⁻⁹. The [cost table](../../../../../measurements/samples.md) (`tables/cost.tsv`) includes training and validation times separately.

One signed fit averaged 1,772.625 distinct successor queries across 192 roots. The full teacher would need 50,151. Replay reused the same saved network outputs across the fits. All methods retained 50,151 training action rows and used full validation menus. The smaller query count does not remove the dense part of the training step. Median times across the signed fits were 6.93 ms for training and 0.72 ms for validation on the measured CPU. These times exclude packet generation and external network queries.
