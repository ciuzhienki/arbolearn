# Can a Small Summary Recover a Suffix?

**Keep the fixed streaming average when the dates and weights are known.** For an unannounced stop, two time moments can reproduce any weighted average of an affine parameter path. A third handles quadratic paths. On an arbitrary path, even recovering the same nine-date mean at every possible stop can require 84 or 168 vectors of linear information. The [proof](bounds.md) also covers limited storage outside the linear model.

This study concerns reconstruction of a specified model. It does not select a window, train a policy, query a simulator, or measure return. The [protocol](protocol.md) and its [digest](protocol.sha256) precede the calculations. The full matrix rank check is a separate deduction after that protocol.

## Why the Dates Matter

[Triangle](../triangle/README.md) compared two familiar tasks at unexpected stops. The full triangular weights and the nine scheduled reads had the same mean date. They agreed on linear paths. Their learned policies could still differ. Across either stop, the triangle suffered a return loss of at least 0.025 against the previously tuned control on 19 of 224 Recovery histories and 10 of 224 Throughput histories. The [holdout comparison](../holdout/README.md) also used nine reads. Its development choices used exponential averaging at a known short budget and the last seven reads at a known long budget. Both choices have simple [streaming implementations](../average.rs) given their dates in advance.

Here a separate schedule applies at each of the 84 early and 168 late deadlines. A summary may know the set of possible times but receives no advance notice of the actual deadline. At T the current model is still available. The summary represents only dates 0 through T−1.

- U9 uses all nine [scheduled dates](../triangle/running.rs) with equal weights.
- S5 and S7 take the last five and seven. E4 starts with the first snapshot and gives each subsequent snapshot weight ¼ of the updated average.
- Half uses every model in the final half of the history, rounding the count up. Mean and Triangle also use all updates and initialization. Copy uses a triangular average over initialization and multiples of 14 only.

## How Much of the Requested Average Is Missing?

The table reports **relative squared coefficient error**. If inputs are independent, have mean zero and the same variance, this equals mean squared reconstruction error divided by the second moment of the requested scalar average at each fixed deadline. The table averages those ratios over all deadlines within the range. Zero means exact recovery. Values can exceed one. Actual training weights are correlated. No independence or random stopping assumption enters the [bounds for individual paths](bounds.md).

| Stop | Request | Current | Mean | Triangle | Copy | Two Moments | Three Moments | Lower Bound for Any Three Linear Vectors |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Early | U9 | 8.0000 | 0.9692 | 0.9590 | 1.4742 | 0.8598 | 0.8556 | 0.6518 |
| Early | S5 | 4.0000 | 0.9829 | 0.9659 | 1.2530 | 0.7777 | 0.7774 | 0.4830 |
| Early | S7 | 6.0000 | 0.9761 | 0.9602 | 1.3618 | 0.8302 | 0.8290 | 0.5941 |
| Early | E4 | 4.3015 | 0.9774 | 0.9602 | 1.3377 | 0.5684 | 0.5683 | 0.3061 |
| Early | Half | 146.5 | 0.4991 | 0.1667 | 8.4851 | 0.1244 | 0.1244 | n/a |
| Late | U9 | 8.0000 | 0.9846 | 0.9795 | 1.2423 | 0.8744 | 0.8723 | 0.7080 |
| Late | S5 | 4.0000 | 0.9914 | 0.9829 | 1.1296 | 0.7889 | 0.7888 | 0.5310 |
| Late | S7 | 6.0000 | 0.9880 | 0.9801 | 1.1851 | 0.8437 | 0.8431 | 0.6457 |
| Late | E4 | 4.3015 | 0.9887 | 0.9801 | 1.1728 | 0.5779 | 0.5779 | 0.3368 |
| Late | Half | 293.5 | 0.4996 | 0.1667 | 8.6537 | 0.1247 | 0.1247 | n/a |

The final column rounds bounds down and requires linear decoding. The [enumerator](clocks.py) also prints two-vector bounds and the Mean and Triangle controls. Both moment summaries recover both controls exactly. A subscriber who knows the requested dates and weights in advance has zero coefficient error with one accumulator. These results use exact arithmetic before reporting.

A periodic counterexample uses x(i) = (−1)ⁱ. At T = 336 and 672 all nine dates are even. U9 and Copy both return 1. Three moments give 0.1091 and 0.1101. Their error radii are 5.67 and 8.08. The certificate correctly withholds a guarantee but can be very loose on a particular path.

## When Would This Be Useful?

For a smooth trajectory, a [residual certificate](bounds.md#an-error-certificate-for-every-query) can prove that a greedy action survives reconstruction. A large residual or a near tie can leave the decision unresolved. In that case the summary cannot recover discarded weights on demand. An application needing exact results can subscribe to a few specified schedules from the start, save the snapshots, or use a directly maintained online average. For an unknown stop there is no evidence here that a reconstructed model improves on a directly maintained model.

For the 227 parameters in Triangle, two and three single-precision vectors occupy 1,816 and 2,724 bytes, plus a clock and a scalar residual. Double precision doubles the vector storage. A fused update reading each old moment once, writing it once, and reading one outgoing parameter vector would move at least 4,540 and 6,356 logical bytes in single precision. Export adds another pass and space for the requested inference model. Optimizer and target states retain their own meanings. These are storage and traffic estimates. No implementation timing or finite-precision safety guarantee follows.

## Related Methods

[Le Roux](https://arxiv.org/pdf/1902.05083) develops growing exponential and window averages for tail averaging. [Two-Tailed Averaging](https://arxiv.org/abs/2209.12581) maintains adaptive windows with periodic loss checks. [A study of language models](https://arxiv.org/abs/2602.03702) studies schedules for open-ended training. Those objectives can succeed even when precise reconstruction of a different schedule fails.

[HiPPO](https://arxiv.org/abs/2008.07669) studies online polynomial projections of history. [A study of diffusion models](https://arxiv.org/abs/2312.02696) reconstructs an exponential moving average after training. Its [coefficient solver](https://github.com/NVlabs/edm2/blob/main/training/phema.py) combines input profiles. The [reconstruction program](https://github.com/NVlabs/edm2/blob/main/reconstruct_phema.py) reads saved snapshots. Here every historical vector available for reconstruction counts against memory. The additional questions concern the discrete Arbolearn clock, the exact uncertainty given the moments, and the cost of retaining enough information across all its possible stops.

## Reproduce

Run the standard library checks with Python 3.11 or newer. Exact rational arithmetic makes this a small reference implementation, with storage in bits that can grow with time. No measurements or model files are required.

```sh
cd crates/bench/compare/compute/history/suffix
sha256sum -c protocol.sha256
python3 -BS test_moments.py
python3 -BS clocks.py
python3 -BS rank.py
```
