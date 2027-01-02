# Keeping a Mean Function in One Small Network

**Stop before training.** On two uncertain-capacity examples, a streaming projection of checkpoint scores beats every tested fixed suffix of parameters, even with optimal channel alignment for squared parameter distance. It loses to the direct empirical score at nine batches and sometimes to a simpler equal-memory compression. The [development protocol](protocol.md) set stronger requirements for both mechanism and practical value. Neither passed.

## What Changes

Averaging a threshold is different from averaging the costs after applying that threshold. For one scalar state with known bounds and one hidden ReLU layer, each checkpoint already defines a continuous piecewise linear function. At receipt, accumulate the integrals of that function against a fixed linear spline basis. At any stop, solve a system with only three nonzero diagonals. The solution can be emitted as one ReLU network of the original width. There is no need to keep old models, probe states, extra labels, a validation split, or a second inference network. All checkpoint weights here are uniform.

The [streaming implementation](spline.py) uses two local corrections around each hinge and updates a difference array. It costs O(H) arithmetic per H-unit checkpoint and O(H) once at a stop. Its persistent state has 2H + 2 scalar values. For a stream of unknown length, keep a separate count and divide the final coefficients by it. It needs O(H) temporary values at a stop. A deployed one-output model uses one intercept and H slopes if its knots are implicit. A regular H-unit layer works too. This construction needs a known input interval and a specified uniform measure. It does not give the same implementation cost in many dimensions.

The [proof](proof.md) shows why the output is invariant to moving the same function between channel orders or reciprocal positive scales. We added neither perturbation to the main test. A fixed spline can lose narrow or misplaced features. A perfect deterministic original network can become worse.

## Independent Decision Fixture

Each of T batches buys H fresh capacity observations. Its checkpoint score at load x is the mean of max(x − C, 0) over its H capacities C. The outside price and load are independent and uniform on [0, 1]. The decision chooses the cheaper of the outside price and a local service with expected charge 1/4 plus half a score. Regret integrates the actual cost difference over prices where the policy errs. This equals one eighth of the integrated squared score error on these laws.

The two contracts consume identical histories. Under individual service, each job faces one capacity draw. Under pooling, the charge applies to the shortfall at average capacity. The right target is respectively the mean hinge or the hinge at the mean. No algorithm can learn the contract from capacity draws alone. The assessment gives the correct objective to the scorer and reports both decision laws for all rules. The checkpoints are exact sample cost functions from independent batches. Successive optimizer iterates from a production task would generally be correlated.

The two primary laws have five possible capacities. Smooth assigns equal probability to j/6 for j from one to five. Skew puts relative weights 1, 1, 2, 4, and 8 on those capacities. Wide uses 1/4 and 3/4 equally. Point always gives 5/12. The full [matrix](../../../../measurements/samples.md) (`matrix.tsv`) contains 48 expected comparisons, with no random sampling error.

## Nine Batches, Individual Service

Regret in millionths of one cost unit. Lower is better. Each width buys nine times that width in observations, so compare methods within a row.

| Population | Width | Raw | Sorted | Fixed Bound | Grid | Cell | Project | All |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Smooth | 2 | 339.9 | 234.6 | 117.2 | 214.8 | 188.8 | 174.2 | 161.6 |
| Smooth | 3 | 279.4 | 147.3 | 73.8 | 111.6 | 114.7 | 109.9 | 107.7 |
| Skew | 2 | 171.6 | 134.7 | 78.6 | 220.8 | 123.2 | 134.3 | 100.7 |
| Skew | 3 | 142.9 | 89.1 | 51.8 | 85.6 | 73.8 | 74.3 | 67.1 |
| Wide | 2 | 447.4 | 325.5 | 217.0 | 307.4 | 180.8 | 217.6 | 180.8 |
| Wide | 3 | 379.6 | 219.4 | 147.7 | 137.0 | 120.6 | 132.9 | 120.6 |
| Point | 2 | 0 | 0 | 0 | 100.5 | 0 | 40.1 | 0 |
| Point | 3 | 0 | 0 | 0 | 54.3 | 0 | 25.8 | 0 |

- **Raw and Sorted** give each method the best suffix length among one through nine. Selection is separate for each population and contract. Both choose nine in all four primary cells. Sorted aligns each batch by capacity. Sorting maximizes the sum of matched weight products in this layer. There are no incoming or outgoing scale changes.
- **Fixed Bound** is a lower bound on regret for all common deterministic convex time weights and all within-batch permutations. It provides an analytical test for ruling out all these schedules at once. The bound leaves room for other time schedules to beat Project in all four primary cells. It is loose. A success on Wide at width three is secondary.
- **Grid** uses the mean checkpoint scores at H + 1 uniform knots and interpolates. **Cell** retains the mass and mean capacity per equal interval and emits one hinge per occupied interval. Both have linear work and constant-in-time storage. Cell needs only two scalars per interval plus a total count. Project beats Grid in four primary cases and Cell in two.
- **All** averages every sample cost directly. It is the exact unrestricted squared-loss minimizer on the observed sample functions. A finite histogram suffices on these examples. With five publicly known locations its five counts use less persistent storage than Project at either width. It may need more hinges than the small deployed network. With arbitrary continuous observations its exact memory can grow with the history. No claim here covers every trainable loss or a general neural optimizer.

Even against Sorted the gain can be very small. On Skew at width two the difference is about 0.00000039. On Point, every checkpoint already gives the right answer. Project introduces an error by replacing a single off-grid threshold with a fit on a fixed basis.

## Changing the Order of Settlement

The pooled contract favors the simple estimator that keeps only the sum and count of capacities. With nine batches and width two on Smooth, regret in millionths is **187.3 for Mean, 359.4 for Project, and 377.7 for All**. At width three on Skew it is **58.5, 177.8, and 184.4**, respectively. This is a change in the payoff definition with precisely the same observations. A learner with access to the contract can directly use its known structure.

## When Could It Beat Every Fixed Time Average?

The original screen ends at nine batches. The following calculations are secondary deductions from the existing probability laws. They change no development gate.

For the individual contract let B be the permanent projection bias measured in regret, V/T the projected sampling variance, and U/T the direct empirical regret. Then Project beats All exactly when T is below (U − V) / B in these cases. An independent lower bound on parameter averages follows from sorting, the integrated bias, and the variance on the interval where all channels are active. The [derivation](proof.md#a-lower-bound-for-every-fixed-convex-schedule) covers every fixed convex time rule with arbitrary within-checkpoint permutations on the supplied weights. The [rational calculation](certificate.py) verifies the projection and bound without the original three-diagonal solver.

| Population | Width | First Guaranteed Batch Count | Advantage Over All Requires T Below |
| --- | ---: | ---: | ---: |
| Smooth | 2 | 20 | 181/108 |
| Smooth | 3 | 19 | 7/3 |
| Skew | 2 | 99 | 2431/5090 |
| Skew | 3 | 20 | 305/413 |
| Wide | 2 | 10 | 7/8 |
| Wide | 3 | 8 | 19/75 |

The first threshold is sufficient. A gain at an earlier point is possible. None of these guaranteed ranges overlaps the condition for beating the unrestricted empirical loss fit. Point has no positive threshold. The [exact coefficients](../../../../measurements/samples.md) (`limits.tsv`) use fractions. The bound excludes checkpoint-specific rescaling, varying the shared schedule across neurons, adaptive time weights, and retraining. Restricting memory or deployed width can matter more than a small change in training loss.

## Relation to Prior Work

[The work on shallow networks](https://www.frontiersin.org/journals/artificial-intelligence/articles/10.3389/frai.2022.889981/full) and [the work on parameter redundancy](https://arxiv.org/abs/2207.14609) give the spline view of one-dimensional ReLU functions and their redundant parameters. [Git Re-Basin](https://arxiv.org/abs/2209.04836) studies merging after aligning hidden units. Its [assignment implementation](https://github.com/samuela/git-re-basin/blob/main/src/weight_matching.py#L190-L201) motivates the permutation control. It reduces to sorting in this fixture because only the hidden biases differ between units.

[Nguyen and colleagues, RegMean++, TMLR 2026](https://arxiv.org/pdf/2508.03121) account for the propagation of representations across layers in regression-based model merging. Their [official implementation](https://github.com/nthehai01/RegMean-plusplus) describes the calibration inputs for vision tasks. [Nam and colleagues](https://proceedings.mlr.press/v162/nam22a.html) study the choice of student and inputs for ensemble distillation. The present small calculation uses the exact output integral under an assumed load law. It tests no performance claim from those papers. No novelty claim is made for converting ReLU networks to splines or for least-squares projection.

In the local research program, [Visibility](../visibility/README.md) shows that short logs can hide decision-relevant dependencies. The [opportunity study](../../parallel/opportunity/README.md) found that a simple exchange matched an expensive exact method. [Contrast](../contrast/README.md) and [Components](../components/README.md) distinguish the information available in two responses from the utility of an actual fitted policy. Here the same three concerns motivate an explicit contract, a same-cost Cell control, and direct integration of decision regret. The [existing learning example](../learn.rs) uses a shallow ReLU layer, but it has multiple inputs. A bank per known line costs storage per line. This screen provides no basis to change that learner.

## Reproduction and Budget

The tests and the full comparison use the Python 3.11 standard library or later. Run these commands in this directory on one CPU.

```sh
python3 -BS test_screen.py
python3 -BS review.py
```

The [review](review.py) checks the frozen protocol and both output digests, recomputes the 48 comparisons and eight certificates in memory, and compares them with the tables. It needs no input files from an experiment archive or network.

[The calculation](screen.py) uses convolution of joint order statistics for Sorted, a single distribution for Mean and Raw, multinomial histograms for Cell, and linear bias and variance identities for the two fixed bases. The entries are finite sums in floating point. [Independent checks](test_screen.py) enumerate ordered two-batch records, integrate decision losses across affine pieces, check orthogonality, verify invariance under positive scales and permutations, and test the lower bound against a rule choosing its permutation after seeing the sample. The rational check independently verifies all individual-contract Project, All, and bound entries within 1e−11.

The primary 48-cell calculation took about 3.2 seconds with Python 3.11.18 on a single shared logical CPU and 2.7 seconds with Python 3.15.3. The four tests took about 1.4 and 1.2 seconds. The two Python versions wrote byte-identical tables. These are reproduction costs. No timing claim for a production policy follows.

No additional training or remote budget is recommended for these fixtures. A future test would need a real scalar deployment interval, known scoring measure, noisy moving thresholds, and a binding inference constraint that rules out both a direct histogram and an equally cheap mean estimate. Before training, bound the available gain from the synthetic laws and include the adaptive Cell representation. End the investigation if a cheap direct score table remains admissible and dominant.
