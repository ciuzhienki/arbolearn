# Estimator Results

The [study](README.md) starts from constant student scores. Each error column averages over all 336 positions and 128 tries, with zero on unpaid coordinates of each estimate. Conditional compression uses the minimum extra squared norm from the light coordinates. Realized compression uses the emitted three-slot vector. The precision increment is measured separately. KL columns give changes in `nats` from one unit step in independent logits. Smaller is better. Support counts nonzero entries. The dense and zero baselines use no compression.

| `β` | Estimate | Coordinate MSE | Conditional | Realized | Squared Norm | Conditional | Realized | KL | KL after Thinning | Support Raw / Thin |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | Zero | 6.49655e-06 | --- | --- | 0.00128829 | --- | --- | 0 | --- | 0.000 |
| 1 | Dense | 0 | --- | --- | 0 | --- | --- | -0.00112723 | --- | 261.060 |
| 1 | Mean | 1.79334e-06 | 3.7527e-06 | 3.79277e-06 | 0.000361483 | 0.000747118 | 0.00075416 | -0.00110839 | -0.00109528 | 9.296 / 2.889 |
| 1 | Order | 1.37554e-06 | 3.40276e-06 | 3.41495e-06 | 0.000276917 | 0.000676121 | 0.000679057 | -0.0011155 | -0.00110386 | 9.296 / 2.889 |
| 1 | Linear | 1.79337e-06 | 3.75272e-06 | 3.79278e-06 | 0.000361488 | 0.000747122 | 0.000754163 | -0.00110839 | -0.00109528 | 9.296 / 2.889 |
| 1 | Cross | 7.97683e-06 | 8.65557e-06 | 8.6652e-06 | 0.00162466 | 0.00175258 | 0.00175415 | -0.00103766 | -0.0010326 | 3.294 / 2.488 |
| 1 | Roles | 7.88912e-06 | 8.54896e-06 | 8.55249e-06 | 0.0016082 | 0.00173253 | 0.00173303 | -0.00103623 | -0.0010318 | 3.294 / 2.488 |
| 2 | Zero | 2.22414e-05 | --- | --- | 0.00440297 | --- | --- | 0 | --- | 0.000 |
| 2 | Dense | 0 | --- | --- | 0 | --- | --- | -0.0038588 | --- | 261.060 |
| 2 | Mean | 1.32353e-06 | 1.03787e-05 | 1.04206e-05 | 0.000273673 | 0.0020518 | 0.00205691 | -0.00385636 | -0.00381307 | 25.130 / 2.980 |
| 2 | Order | 8.97739e-07 | 1.00575e-05 | 1.00708e-05 | 0.000184494 | 0.00198556 | 0.0019869 | -0.00385604 | -0.00381379 | 25.130 / 2.980 |
| 2 | Linear | 1.32358e-06 | 1.03787e-05 | 1.04207e-05 | 0.000273684 | 0.0020518 | 0.00205693 | -0.00385636 | -0.00381306 | 25.130 / 2.980 |
| 2 | Cross | 2.23871e-05 | 2.58553e-05 | 2.58402e-05 | 0.00466901 | 0.00532319 | 0.00532003 | -0.00359983 | -0.00358031 | 3.544 / 2.515 |
| 2 | Roles | 2.17131e-05 | 2.49904e-05 | 2.49596e-05 | 0.00454097 | 0.0051586 | 0.00515388 | -0.00360713 | -0.00358917 | 3.544 / 2.515 |

## Cost per Position

Microseconds per position from the median of 12 paired block means with both orders pooled inside each pair. The full columns include plan construction and the paid table gather, shared by all methods. The table covers the Rust work intervals in [experiment.rs](experiment.rs). Each gradient time includes the result allocation. Compression starts after the benchmark copies the gradient to preserve both outputs. Timings exclude that copy, serialization, and teardown. The process totals in [reproduction](reproduce.md) include these costs. Teacher evaluations come from a table in this diagnostic.

| CPU | `β` | Estimate | Plan | Gather | Gradient | Full | Compression | Full with Compression |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| HW1 | 1 | Mean | 3.419 | 0.260 | 2.297 | 5.974 | 0.513 | 6.510 |
| HW1 | 1 | Order | 3.419 | 0.260 | 15.119 | 18.913 | 0.537 | 19.450 |
| HW1 | 1 | Linear | 3.419 | 0.260 | 4.008 | 7.683 | 0.515 | 8.204 |
| HW1 | 1 | Cross | 3.419 | 0.260 | 1.086 | 4.769 | 0.247 | 5.005 |
| HW1 | 1 | Roles | 3.419 | 0.260 | 1.362 | 5.034 | 0.242 | 5.269 |
| HW1 | 2 | Mean | 5.077 | 0.450 | 11.891 | 17.435 | 1.014 | 18.437 |
| HW1 | 2 | Order | 5.077 | 0.450 | 70.167 | 75.697 | 1.055 | 76.762 |
| HW1 | 2 | Linear | 5.077 | 0.450 | 8.495 | 14.061 | 1.014 | 15.092 |
| HW1 | 2 | Cross | 5.077 | 0.450 | 1.601 | 7.139 | 0.333 | 7.467 |
| HW1 | 2 | Roles | 5.077 | 0.450 | 1.879 | 7.441 | 0.332 | 7.772 |
| HW4 | 1 | Mean | 5.369 | 0.359 | 4.055 | 9.890 | 0.918 | 10.818 |
| HW4 | 1 | Order | 5.369 | 0.359 | 23.044 | 28.498 | 1.055 | 29.553 |
| HW4 | 1 | Linear | 5.369 | 0.359 | 7.625 | 13.138 | 0.927 | 14.052 |
| HW4 | 1 | Cross | 5.369 | 0.359 | 2.065 | 7.946 | 0.475 | 8.426 |
| HW4 | 1 | Roles | 5.369 | 0.359 | 2.512 | 8.253 | 0.450 | 8.720 |
| HW4 | 2 | Mean | 8.770 | 0.480 | 21.505 | 30.390 | 1.863 | 32.267 |
| HW4 | 2 | Order | 8.770 | 0.480 | 111.381 | 121.098 | 2.091 | 123.292 |
| HW4 | 2 | Linear | 8.770 | 0.480 | 15.134 | 24.414 | 1.901 | 26.283 |
| HW4 | 2 | Cross | 8.770 | 0.480 | 3.087 | 12.532 | 0.641 | 13.178 |
| HW4 | 2 | Roles | 8.770 | 0.480 | 4.077 | 13.633 | 0.669 | 14.302 |

For [the paired decision](README.md#resources-and-decision), calculate ratios inside pairs before taking the median. The second-largest paired ratio in each cell guards against a favorable aggregate hiding a slow order.
