# Paired Score Improvement and Single Policy Updates

## Question

Given the exact sparse teacher's four draws and **the same paid replies**, can a short readout estimate the score change more accurately and cheaply than the best fixed control chosen on validation? A second question concerns the use of that change in training. Can one update avoid sacrificing teacher cross-entropy or expected model score on an individual menu?

Keep the [default search](../../../../../../docs/alpha/parallel.md#what-is-ready) and the action law fixed. There is no new fit, tree traversal or self-play. The measured change is the difference of two expectations of a fixed model score. It does not measure subsequent game return.

## Inputs and Separation

Use the previous [Stations weights and Go menu files](../centering/protocol.md). For an integer prior `p`, let `u=p/∑p` and `π ∝ p m`. Use the same quantization and bounds `L=6171993` and `H=45605201`. Each request commits to four independent ticket lists before receiving any multipliers or scores. Scores lie in `[−1,1]`. Each distinct action costs one row per request. Keep replies fixed for all comparisons. Only evaluation and the dense controls have access to scores outside the paid set.

The development work used Stations map 1974, the previous validation boards, and synthetic menus. It selected the split rule, two directions, five anchors, and the numerical fallback. It also found the limitations in the [finite-step examples](stages/proof.md) and [rounding cases](stages/implementation.md). Separate historical diagnosis uses the open Go tapes from the earlier study. No historical job is a fresh block.

[Commit](commitments.sha256) to independent 32-byte keys for validation, A, and B. Use the [schedule](scope.py) and the previous seed function. Map seeds have prefix `0x75`, distinct from those of the earlier training comparison. Each block shuffles the two tasks and has three independent tapes per task for draws, filling hidden gaps for the earlier Signed control, and clocks. The coupling coin uses the original request stream after all four winners. Use the prior collector's 32 random starts per Stations map.

| Panel | Blocks per Task | Stations Roots per Block | Go Positions per Block | Requests per Root |
| --- | ---: | ---: | ---: | ---: |
| Validation | 1 | 32 | 48 | 16 |
| A | 24 | 32 | 96 | 4 |
| B | 24 | 32 | 96 | 4 |

Go uses positions already evaluated in earlier studies. The 24 blocks vary draws on a fixed panel of positions. Stations uses new map keys within the same generator. No result tests a new game or an unseen model. Keep the validation choices on disk before opening the test keys.

## Estimators

The dense reference for score vector `Q` is `(π−u)·Q`. Compute squared error per request. Preserve signed error, the worst absolute error and its location, the number of negative estimates below `−10⁻¹²` and the number within `10⁻¹²` of zero. The latter count uses a strict inequality. The [clock](measure/time.rs) excludes calculation of truth and error.

- **Raw, Move, Ordered, Pair** use the [same-list proposals](pairs/proof.md). Pair conditions on an unordered pair. These estimators average over four lists. Keep the number of actual lower scores, higher scores and multiplier changes under ordinary and coupled play. They compare two joint laws with the same posterior marginal.
- **Cross** averages the 12 ordered pairs from distinct lists, one first ticket `i` and another list's winner `j`. The estimate is `(m_j−m_i)(Q_j−Q_i)/(m_j+m_i)`. It averages over which label supplied the independent posterior sample, given the unordered observations.
- **ValueFirst** subtracts the mean of the four first scores from the earlier [bounded value](../endpoints/README.md).
- **Joint2, Joint4, Joint8** subtract an estimate of the prior mean. Give every label a fixed multiplier to get the prior, then share the [single traversal](measure/control.rs) with the posterior. For each task and traversal count choose the anchor with lowest validation error from Low, Unit, Middle, Quarter, High in that order. These use `L`, `2²⁴`, `L+floor((H−L)/2)`, `L+floor((H−L)/4)` and `H`. Preserve every control. Validation clocks use Unit. Test clocks use the selected anchors. Verify all eight-direction results against two separate calls. **Double** times those two calls at the selected eight-direction anchor.
- **Flow8** uses the [last-list recursion](flow/proof.md). **Stages2, Stages4, Stages8** integrate the [joint two-stage estimate](stages/implementation.md). Pick Stages2 as the primary candidate before the test. Two directions use the first list boundary, four add the opposite boundary, and eight use all four cyclic offsets. Each offset reads both forward and backward. No scheme receives extra labels.

## Updates and Limits

From prior logits, measure the reduction of `KL(π||student)` in natural units and the change in the student's expected model score. Report the number of decreases below `−10⁻¹²` and the worst change on each axis. Also report the probability of a highest-scoring action, including ties, and regret against the highest score. Use the full policy for these quantities. Estimates need not outperform a single sampled action on a particular trial.

- **Prior** and **Dense** use `u` and `π`. **Fill** uses the paid multipliers and imputes their unweighted arithmetic mean elsewhere.
- **Step, Signed, Budget, Increment** take a logit step `η(Y−u)`. Step uses Fill as its target. Signed and Budget keep the [old estimators](../centering/README.md) and [fixed steps](../../../../measurements/samples.md) (`../centering/rates.tsv`), four for both signed methods. Step uses eight on Stations and four on Go. Increment uses four and `Y = u + D` from Stages2. Compute it by evaluating individual paid unit vectors outside the timing runs. Match their dot product to the direct estimate. Record error of `Y` before the step, negative mass and the cost floor for an unbiased increment restricted to paid labels. This floor does not cover all signed methods.
- **Reverse** and **Forward** use the [two robust projections](theory/proof.md). **Certified** tries the [integer proposal](certify.md), falling back to Reverse if it fails. Require no cross-entropy regression beyond tolerance for all three methods, no score regression for Reverse, agreement of the Forward gain with its known value, and agreement with every issued lower bound. Report the frequency and unconditional average of issued bounds, assigning zero to fallback. This is a menu update. A shared learner would require its own experiment.

For each regressing logit step classify a nonpositive initial slope `(π−u)·(Y−u) ≤ 0` separately from overshooting with positive slope. Concavity implies that the first class cannot be fixed with a smaller positive step along that direction. Replay the 48 previous Go blocks at steps one and four, with 16 requests per position. Require the previous means, worst changes, blocks and regression counts before interpreting that breakdown.

## Clocks and Inference

Use a release build with overflow checks, one code generation unit, AVX2 and FMA on the designated x86-64 host. Pin the process to CPU 4. Randomize the methods in each round, time the order and its reverse, discard the first round and retain both directions of the next two. Use their mean cost per request. Keep max/min spreads. A timing unit represents a complete block divided by request count.

The readout starts with prepared lists, aligned replies, paid counts, and total weight. Include allocations and disposal. Reverse times construction of the redistribution. Forward and Certified time calculation of the missing multiplier or certificate only. These three clocks exclude sampling, dense normalization, and student updates.

On Stations, **LiveStages** and the three **LiveJoint** controls include plan generation, a planner query on paid actions, preparation for the readout, the gain estimate, and the same four samples. **Teacher** returns the bounded value and samples. **Record** adds the Budget label, Stages2 gain, prior reference and conditional play probability through the collector. **Coupled** changes the joint law and conditioning for play. Both use zero exploration. **Full** returns the four samples and mean after scoring all actions on each request. **Cache** includes construction of that full table once per root. Compare each model counter with the expected initial calls, successor batches, and rows. Go timings concern lookup data only.

Use these primary comparisons in each panel. A product is block mean squared error times the corresponding mean time per request. It describes the cost of averaging independent estimates on fixed menus. The product of block means is descriptive of this workload and need not equal mean cost times error on each individual menu.

| Scope | Quantity | Numerator | Denominator | Strict Ratio Limit |
| --- | --- | --- | --- | ---: |
| Both tasks | Error | Stages2 | Each of Joint2, Joint4, Joint8 | 1 |
| Both tasks | Readout | Stages2 | Joint8 | 0.75 |
| Both tasks | Readout | Stages2 | Joint4 | 1 |
| Both tasks | Readout product | Stages2 | Joint2 | 1 |
| Stations | Service | LiveStages | LiveJoint8 | 1 |
| Stations | Service product | LiveStages | LiveJoint2 | 1 |
| Stations | Service | Record | Full | 0.95 |
| Stations | Service | Coupled | Record | 1.10 |

Each of 32 comparisons counts strict wins among 24 paired blocks. Use the upper binomial tail under probability one half. Multiply by 32 and cap at one. Require adjusted `p ≤ 0.05`, which needs 20 wins. Report the median, fifth and twentieth order statistics for simultaneous two-sided median intervals, ratio of totals, and worst ratio with its block. The simultaneous bound is `64 Pr(Binomial(24,0.5) ≥ 20) < 0.05`. Inference assumes independent blocks. Shared host load may correlate timing signs. Decide separately on each comparison. Keep failed claims, numerical limits, and all validation rows.

Verify the [sealed sources](sources.sha256), the ordinary exact checks, the CPU receipts and every recorded non-clock result. The review also checks exact conditional values on the first packet of block zero of each task and panel. No test confers general default status.
