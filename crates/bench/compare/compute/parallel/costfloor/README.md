# How Much Work Does an Unbiased Teacher Need?

We revisited the 48 [board menus](../boards/README.md) after seeing their scores. The [plan](plan.md) compares two ways to use the same expected number of distinct successor queries. The first keeps the prior mass outside a scored prefix and interpolates between adjacent prefix lengths. It accepts bias. The second may query any rows and put mass anywhere, but each output must be nonnegative and have the correct expectation for every permitted score vector.

## Result

The table shows mean squared vector error. Each row covers the same 48 development roots. Costs count distinct scored successors across all `K` draws for a root. The prefix column rounds up. The remaining error bounds and the necessary cost round down.

| Beta | K | Budget | Prefix | Separate Budgets | Shared Budget | Necessary Cost |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 3.924 | 0.00017018412 | 0.01333094732 | 0.00540218809 | 11.48643 |
| 1 | 4 | 9.673 | 0.00004570739 | 0.00109177356 | 0.00031360188 | 16.52447 |
| 4 | 1 | 76.087 | 0.00000700019 | 0.00000270830 | 0.00000081115 | 41.85768 |
| 4 | 4 | 145.028 | 0.00000108334 | 0.00000013125 | 0.00000000763 | 70.89044 |

At β = 1 and K = 4 the per-root bound excludes a match on 35 of 48 roots. Even allowing transfers of the full expected budget across roots, the lower bound exceeds the prefix error by a factor of 6.86. Matching this error would require at least 70.8% more expected queries than the original 9.67268. That increase is necessary. Whether it suffices remains open. At β = 4 the pooled calculation gives no exclusion for the panel as a whole.

## Why There Is a Gap

If two worlds differ only in one hidden score, a procedure missing that row sees the same history in both. Nonnegative outputs limit how much expected mass it can assign on a miss. The difference between a hit and a miss forces variance. [The first proof](lower.md) sums these constraints and prices the total query budget with one multiplier. [The second proof](proof.md) uses covariance and encloses the relaxed optima independently.

[The complete matrix](../../../../measurements/samples.md) (`matrix.tsv`) includes 16 aggregates. The fields `budget_up` and `prefix_up` bound expected work and interpolated error. The fields `floor_down`, `pooled_down`, and `necessary_down` give the three certified quantities. The next columns count strict individual gaps and indicate exclusions under the two budget rules. The final five columns are comparisons rounded to nine significant digits. They describe the prior, independent sample labels, ticket labels, signed correction, and the support constraint.

## Scope and Checks

The admissible box must allow one score to reach its specified endpoint while all other scores and all free observations stay fixed. A known model relation, a shared cache, or free side information can break this assumption. Signed gradients and targets averaged over examples follow different constraints. The proof does not predict training loss, playing strength, or latency. For a different objective see the [action comparison](../move/README.md).

Run `python3 -BS crates/bench/compare/compute/parallel/costfloor/test_cert.py` and `python3 -BS crates/bench/compare/compute/parallel/costfloor/verify.py --self-test` without records. Run `scripts/test/compute boards` to authenticate the four board inputs, reproduce the matrix, and check its 224 numeric entries independently. This reuses the original model outputs and makes no new network calls.
