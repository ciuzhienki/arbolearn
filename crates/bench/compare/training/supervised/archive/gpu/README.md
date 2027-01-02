# Supervised Updates on NVIDIA A16

Five runs on the same GPU compared Burn with JAX. All 252 process pairs in the timing table passed both numerical checks. Each case used the same seed 41 across its 12 fresh process pairs. Each run paired its own Burn and JAX workers. The runs happened at different times, so comparisons across runs are descriptive.

## Fixed Inputs at Width 32

In the [latest run](../../../../../measurements/index.md#supervised-archive), Burn had lower P50 and P95 times in all 12 pairs for each classification workload. In wide regression, Burn had lower times in 4 of 12 pairs at each percentile. The central eight ratios span one for both P50 and P95. These results establish neither a consistent advantage nor equivalent performance for regression.

The `bound32` and [original `rolling32`](../../../../../measurements/index.md#supervised-archive) runs used the same arguments and fixtures but different Burn executables. The new [recording code](../../../../../../burn/src/_capture/groups/sequence.rs) copies fixed examples into private slots once when a recording contains a single group. That applies separately to the first update and the 32 timed updates. Each replay still refreshes the schedule, weights, and Adam moments. The 129-update check has four groups after its first update, so it refreshes inputs for every group. Its longer path complements the separate check of the measured 33-update fit.

### Worker Order

The rank table sorts the 12 Burn/JAX ratios for each metric. Rank 3 is the third smallest and rank 10 is the third largest. They describe the observed spread without assigning a confidence level. Burn First and JAX First give medians across the six pairs in each measurement order. The final column counts ratios below one in those two orders.

In `bound32` regression, the P50 ratio was 1.0247 with Burn first and 1.0044 with JAX first. In that order, the medians of the Burn block medians were 1.4814 and 1.4815 ms. JAX recorded 1.4472 and 1.4739 ms. Six pairs per order cannot identify a cause. The pooled regression P95 was lower for Burn, while the median paired P95 ratio was 1.0051. Pooling takes one percentile over all 372 samples. Pairing gives equal weight to each pair's ratio.

## Earlier Runs

* The [regular run](../../../../../measurements/index.md#supervised-archive) used ordinary supervised updates. The [gradient run](../../../../../measurements/index.md#supervised-archive) replayed one CUDA gradient graph per update. Burn had a lower median time in all 72 pairs that waited after each update. JAX had a lower median time in all 72 pairs that waited once per group.
* The [width 8 run](../../../../../measurements/index.md#supervised-archive) and original width 32 run replayed complete updates on a fixed sequence. Burn had a lower median time in all 24 soft classification pairs. JAX had a lower median time in all 48 hard classification and regression pairs.

### Original Width Comparison

Only `rolling8` and `rolling32` enter the unpaired width comparison. They used the same executable, Python sources, input rows, and starting weights. Burn recorded higher pooled P50 and P95 times at width 32 for all three workloads. For each workload, even the lowest Burn process median at width 32 exceeded the highest at width 8. The JAX process medians covered overlapping ranges in all three workloads.

The widths were tested at different times. The controller paired each Burn process with a JAX process in that run. No pair spans both widths, so the width comparison uses unpaired summaries. These observations cannot separate a width effect from changes in hardware or system load. They describe one GPU and one seed and provide no calibrated performance verdict.

The change table reports `100 × (width32 / width8 − 1)` for each worker's pooled P50 and P95. The request columns subtract the median first request at width 8 from the corresponding median at width 32. Burn's median first request was 27.76 to 38.48 ms longer in the later run.

## Timing

Each timed case used 12 fresh process pairs. Each worker ran first in six pairs. Both processes stayed alive while their timed blocks ran in turn. Each block supplied 31 samples of 32 updates. Both workers reset their parameters and Adam state before each sample and performed one update before starting the timer.

* P50 and P95 give elapsed milliseconds for Burn / JAX. The [pooled statistics](../../../../../../device/bench/_regression/paired.py) use all 372 samples per worker. P95 uses [nearest rank](../../../../../../device/bench/_timing.py) 354. Rows per second equal `32 × batch × 1e9 / pooled_median_ns`. Batch sizes are 17 for hard classification, 128 for regression, and 1 for soft classification.
* The paired columns give the median of 12 Burn/JAX time ratios. Each ratio uses the two workers' own block medians or P95 values. The latter use rank 30 of 31. The last column counts pairs below one for P50 / P95. In the regular run, soft classification in step mode had one exception at P95. Pair 7 had a ratio of 1.127.
* The [completion schedules](../../README.md#choose-the-completion-boundary) include reading all losses and waiting for the final model and Adam state. Step mode reads a loss and waits after each update. Group mode uses one Burn `fit_prepared`, `CudaUpdate::fit`, or `Sequence::finish` call. The JAX worker uses one scan. Both workers keep 16 batches resident in step mode and stage 33 batches with repetitions in group mode. Their storage layouts and private buffers differ. Setup, compilation, graph capture, data packing, evaluation, and communication fall outside the timers.

The first request table covers the three fixed sequence runs. The controller measured `first_call_ns` once per process around `[33, 3, false]`. The interval includes communication, any compilation or graph recording during the call, and three complete 33-update warmups. It excludes process launch and the initial exchange of configuration and data. The minimum, median, and maximum use 12 requests per side in Burn / JAX order. The last column gives the median of the 12 within-pair Burn/JAX ratios. They cannot isolate compilation cost or establish total startup latency. The first two runs omitted this field. Their `setup_ns` counters cover different work and cannot serve as a baseline for these requests.

| Case | Mode | P50 | P95 | Rows per Second | Paired P50 | Paired P95 | Lower Burn Counts |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ce-odd-group | regular | 10.562 / 1.226 | 11.377 / 1.398 | 51,504 / 443,881 | 7.349 | 7.650 | 0 / 0 |
| ce-odd-group | gradient | 6.434 / 1.220 | 7.347 / 1.364 | 84,555 / 446,048 | 5.106 | 5.102 | 0 / 0 |
| ce-odd-group | rolling8 | 1.219 / 1.168 | 1.244 / 1.232 | 446,353 / 465,873 | 1.039 | 1.011 | 0 / 3 |
| ce-odd-group | rolling32 | 1.416 / 1.166 | 1.450 / 1.235 | 384,208 / 466,719 | 1.218 | 1.182 | 0 / 0 |
| ce-odd-group | bound32 | 1.128 / 1.185 | 1.144 / 1.249 | 482,176 / 459,204 | 0.948 | 0.916 | 12 / 12 |
| ce-odd-step | regular | 14.695 / 16.144 | 15.779 / 17.135 | 37,019 / 33,698 | 0.898 | 0.885 | 12 / 12 |
| ce-odd-step | gradient | 7.948 / 16.695 | 8.353 / 17.483 | 68,445 / 32,584 | 0.477 | 0.476 | 12 / 12 |
| mse-wide-group | regular | 6.846 / 1.436 | 7.460 / 1.650 | 598,262 / 2,853,035 | 4.781 | 4.783 | 0 / 0 |
| mse-wide-group | gradient | 6.982 / 1.469 | 8.329 / 1.639 | 586,635 / 2,787,936 | 4.617 | 4.185 | 0 / 0 |
| mse-wide-group | rolling8 | 1.565 / 1.415 | 1.581 / 1.484 | 2,617,712 / 2,893,758 | 1.109 | 1.079 | 0 / 0 |
| mse-wide-group | rolling32 | 1.749 / 1.440 | 1.856 / 1.546 | 2,341,951 / 2,843,524 | 1.210 | 1.182 | 0 / 0 |
| mse-wide-group | bound32 | 1.481 / 1.454 | 1.502 / 1.539 | 2,766,278 / 2,817,852 | 1.020 | 1.005 | 4 / 4 |
| mse-wide-step | regular | 11.129 / 12.854 | 11.599 / 13.360 | 368,050 / 318,664 | 0.868 | 0.867 | 12 / 12 |
| mse-wide-step | gradient | 5.690 / 12.774 | 5.969 / 13.350 | 719,890 / 320,652 | 0.443 | 0.448 | 12 / 12 |
| soft-tiny-group | regular | 5.612 / 1.034 | 5.853 / 1.100 | 5,703 / 30,945 | 5.437 | 5.353 | 0 / 0 |
| soft-tiny-group | gradient | 5.102 / 1.037 | 5.359 / 1.097 | 6,272 / 30,860 | 4.899 | 4.920 | 0 / 0 |
| soft-tiny-group | rolling8 | 0.747 / 1.024 | 0.822 / 1.082 | 42,840 / 31,258 | 0.731 | 0.714 | 12 / 12 |
| soft-tiny-group | rolling32 | 0.918 / 1.035 | 1.018 / 1.102 | 34,863 / 30,929 | 0.887 | 0.871 | 12 / 12 |
| soft-tiny-group | bound32 | 0.654 / 1.101 | 0.685 / 1.271 | 48,915 / 29,075 | 0.593 | 0.549 | 12 / 12 |
| soft-tiny-step | regular | 10.463 / 12.789 | 11.009 / 13.933 | 3,059 / 2,502 | 0.798 | 0.798 | 12 / 11 |
| soft-tiny-step | gradient | 5.791 / 12.905 | 6.858 / 13.494 | 5,526 / 2,480 | 0.448 | 0.454 | 12 / 12 |

### Ratios by Rank and Worker Order at Width 32

| Case | Mode | Metric | Rank 3 | Median | Rank 10 | Burn First | JAX First | Lower Burn by Order |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ce-odd-group | rolling32 | P50 | 1.2052 | 1.2184 | 1.2321 | 1.2189 | 1.2184 | 0 / 0 |
| ce-odd-group | rolling32 | P95 | 1.1723 | 1.1822 | 1.2009 | 1.1929 | 1.1767 | 0 / 0 |
| ce-odd-group | bound32 | P50 | 0.9417 | 0.9485 | 0.9685 | 0.9484 | 0.9542 | 6 / 6 |
| ce-odd-group | bound32 | P95 | 0.9097 | 0.9160 | 0.9302 | 0.9160 | 0.9183 | 6 / 6 |
| mse-wide-group | rolling32 | P50 | 1.1979 | 1.2104 | 1.2266 | 1.2030 | 1.2177 | 0 / 0 |
| mse-wide-group | rolling32 | P95 | 1.1796 | 1.1819 | 1.2197 | 1.1819 | 1.1961 | 0 / 0 |
| mse-wide-group | bound32 | P50 | 0.9973 | 1.0197 | 1.0454 | 1.0247 | 1.0044 | 1 / 3 |
| mse-wide-group | bound32 | P95 | 0.9786 | 1.0051 | 1.0189 | 1.0043 | 1.0060 | 2 / 2 |
| soft-tiny-group | rolling32 | P50 | 0.8764 | 0.8872 | 0.8988 | 0.8959 | 0.8795 | 6 / 6 |
| soft-tiny-group | rolling32 | P95 | 0.8408 | 0.8707 | 0.8838 | 0.8748 | 0.8645 | 6 / 6 |
| soft-tiny-group | bound32 | P50 | 0.5728 | 0.5928 | 0.6009 | 0.5939 | 0.5879 | 6 / 6 |
| soft-tiny-group | bound32 | P95 | 0.5290 | 0.5487 | 0.5903 | 0.5703 | 0.5371 | 6 / 6 |

### Unpaired Changes from Width 8 to 32

| Case | Burn P50 | Burn P95 | JAX P50 | JAX P95 | Burn Request | JAX Request |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ce-odd-group | +16.17% | +16.56% | -0.18% | +0.25% | +27.76 ms | -17.29 ms |
| mse-wide-group | +11.77% | +17.42% | +1.77% | +4.21% | +36.86 ms | +169.96 ms |
| soft-tiny-group | +22.88% | +23.84% | +1.06% | +1.83% | +38.48 ms | +17.13 ms |

### First Request in Milliseconds

| Case | Mode | Minimum | Median | Maximum | Median Paired Ratio |
| --- | --- | ---: | ---: | ---: | ---: |
| ce-odd-group | rolling8 | 425.85 / 4,250.84 | 431.96 / 4,330.07 | 458.84 / 4,373.79 | 0.1000 |
| ce-odd-group | rolling32 | 444.33 / 4,223.05 | 459.72 / 4,312.78 | 471.02 / 4,387.52 | 0.1067 |
| ce-odd-group | bound32 | 457.39 / 4,319.18 | 462.77 / 4,394.90 | 644.21 / 4,534.09 | 0.1057 |
| mse-wide-group | rolling8 | 288.73 / 17,445.73 | 297.61 / 17,722.18 | 307.47 / 17,933.69 | 0.0167 |
| mse-wide-group | rolling32 | 329.17 / 17,590.23 | 334.47 / 17,892.14 | 339.14 / 18,232.22 | 0.0187 |
| mse-wide-group | bound32 | 333.94 / 17,802.05 | 340.69 / 18,078.44 | 445.86 / 18,169.41 | 0.0189 |
| soft-tiny-group | rolling8 | 365.06 / 1,298.10 | 369.75 / 1,315.40 | 375.80 / 1,339.64 | 0.2808 |
| soft-tiny-group | rolling32 | 404.51 / 1,300.97 | 408.23 / 1,332.54 | 415.19 / 1,427.22 | 0.3075 |
| soft-tiny-group | bound32 | 412.12 / 1,317.43 | 422.53 / 1,405.19 | 554.86 / 1,450.82 | 0.3109 |

### Process Memory and Numerical Checks

| Case | Mode | Peak RSS | Device Sample | Checks | Loss Gap | Parameter Gap | Score Gap |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ce-odd-group | regular | 436.30 / 950.40 | 74.00 / 328.00 | 12 / 12 | 1.9073e-06 | 1.2219e-06 | 1.4067e-05 |
| ce-odd-group | gradient | 438.51 / 952.11 | 88.00 / 328.00 | 12 / 12 | 1.9073e-06 | 1.2219e-06 | 1.3828e-05 |
| ce-odd-group | rolling8 | 442.03 / 951.07 | 102.00 / 328.00 | 12 / 12 | 1.9073e-06 | 1.2219e-06 | 1.3828e-05 |
| ce-odd-group | rolling32 | 445.06 / 948.87 | 106.00 / 328.00 | 12 / 12 | 1.9073e-06 | 1.2219e-06 | 1.3828e-05 |
| ce-odd-group | bound32 | 467.70 / 952.06 | 106.00 / 328.00 | 12 / 12 | 1.9073e-06 | 1.2219e-06 | 1.3828e-05 |
| ce-odd-step | regular | 435.83 / 944.81 | 74.00 / 328.00 | 12 / 12 | 1.9073e-06 | 1.2219e-06 | 1.3828e-05 |
| ce-odd-step | gradient | 437.73 / 942.48 | 88.00 / 328.00 | 12 / 12 | 1.9073e-06 | 1.2219e-06 | 1.3828e-05 |
| mse-wide-group | regular | 417.76 / 993.11 | 76.00 / 328.00 | 12 / 12 | 6.2585e-07 | 1.0729e-06 | 4.1723e-06 |
| mse-wide-group | gradient | 418.37 / 994.44 | 94.00 / 328.00 | 12 / 12 | 6.1095e-07 | 1.0729e-06 | 4.1723e-06 |
| mse-wide-group | rolling8 | 419.48 / 994.86 | 108.00 / 328.00 | 12 / 12 | 6.1095e-07 | 1.0729e-06 | 4.1723e-06 |
| mse-wide-group | rolling32 | 422.65 / 992.48 | 112.00 / 328.00 | 12 / 12 | 6.1095e-07 | 1.0729e-06 | 4.1723e-06 |
| mse-wide-group | bound32 | 445.00 / 992.09 | 112.00 / 328.00 | 12 / 12 | 6.2585e-07 | 1.0729e-06 | 4.1723e-06 |
| mse-wide-step | regular | 417.80 / 967.31 | 76.00 / 328.00 | 12 / 12 | 6.1095e-07 | 1.0431e-06 | 4.1723e-06 |
| mse-wide-step | gradient | 418.43 / 965.90 | 94.00 / 328.00 | 12 / 12 | 6.1095e-07 | 1.0431e-06 | 4.1723e-06 |
| soft-tiny-group | regular | 443.80 / 942.16 | 74.00 / 328.00 | 12 / 12 | 4.2915e-06 | 9.8348e-07 | 6.0797e-06 |
| soft-tiny-group | gradient | 430.68 / 941.29 | 88.00 / 328.00 | 12 / 12 | 4.2915e-06 | 9.8348e-07 | 6.0797e-06 |
| soft-tiny-group | rolling8 | 431.93 / 938.52 | 102.00 / 328.00 | 12 / 12 | 4.2915e-06 | 9.8348e-07 | 6.0797e-06 |
| soft-tiny-group | rolling32 | 434.41 / 940.83 | 106.00 / 328.00 | 12 / 12 | 4.2915e-06 | 9.8348e-07 | 6.0797e-06 |
| soft-tiny-group | bound32 | 456.41 / 941.21 | 106.00 / 328.00 | 12 / 12 | 4.2915e-06 | 9.8348e-07 | 6.0797e-06 |
| soft-tiny-step | regular | 428.34 / 930.50 | 74.00 / 328.00 | 12 / 12 | 4.2915e-06 | 9.8348e-07 | 6.0797e-06 |
| soft-tiny-step | gradient | 430.11 / 930.62 | 88.00 / 328.00 | 12 / 12 | 4.2915e-06 | 9.8348e-07 | 6.0797e-06 |
| ce-odd-group | smoke | 461.32 / 942.61 | 74.00 / 328.00 | 1 / 1 | 1.9073e-06 | 1.2219e-06 | 1.3828e-05 |
| ce-wide-group | smoke | 445.41 / 984.24 | 76.00 / 328.00 | 1 / 0 | 0.00022703 | 0.0044236 | 0.010686 |
| mse-odd-group | smoke | 446.24 / 945.42 | 74.00 / 328.00 | 1 / 1 | 9.5367e-07 | 8.6427e-07 | 3.2187e-06 |
| mse-wide-step | smoke | 440.98 / 964.93 | 76.00 / 328.00 | 1 / 1 | 6.1095e-07 | 1.0431e-06 | 3.9935e-06 |
| soft-tiny-step | smoke | 443.93 / 928.27 | 74.00 / 328.00 | 1 / 1 | 4.2915e-06 | 9.8348e-07 | 6.0797e-06 |
| ce-odd-group | gradient-smoke | 461.85 / 949.58 | 88.00 / 328.00 | 1 / 1 | 1.9073e-06 | 1.2219e-06 | 1.3828e-05 |
| ce-wide-group | gradient-smoke | 443.97 / 1004.79 | 94.00 / 328.00 | 1 / 0 | 0.00022703 | 0.0044236 | 0.010686 |
| mse-wide-step | gradient-smoke | 442.30 / 963.88 | 94.00 / 328.00 | 1 / 1 | 6.1095e-07 | 1.0431e-06 | 4.1127e-06 |
| soft-tiny-group | gradient-smoke | 446.38 / 938.36 | 88.00 / 328.00 | 1 / 1 | 4.2915e-06 | 9.8348e-07 | 6.0797e-06 |
| ce-odd-group | rolling8-smoke | 463.34 / 944.18 | 102.00 / 328.00 | 1 / 1 | 1.9073e-06 | 1.2219e-06 | 1.3828e-05 |
| ce-wide-group | rolling8-smoke | 445.93 / 984.44 | 108.00 / 328.00 | 1 / 0 | 0.00022703 | 0.0044236 | 0.010686 |
| mse-wide-group | rolling8-smoke | 442.57 / 983.58 | 108.00 / 328.00 | 1 / 1 | 6.1095e-07 | 1.0431e-06 | 4.1723e-06 |
| soft-tiny-group | rolling8-smoke | 447.79 / 937.11 | 102.00 / 328.00 | 1 / 1 | 4.2915e-06 | 9.8348e-07 | 6.0797e-06 |

### Failed Checks at 129 Updates

| Case | Pairs | Misses | First Step | Peak Step | Loss Gap | Parameter Gap | Score Gap | Labels Changed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| smoke ce-wide-group | 1 | 22 | 90 | 123 | 0.000227034 | 0.00442356 | 0.0106859 | 2 |
| gradient-smoke ce-wide-group | 1 | 22 | 90 | 123 | 0.000227034 | 0.00442356 | 0.0106859 | 2 |
| rolling8-smoke ce-wide-group | 1 | 22 | 90 | 123 | 0.000227034 | 0.00442356 | 0.0106859 | 2 |

The memory columns give the largest [process readings](../../../control.py) in MiB for Burn / JAX. Peak RSS covers the worker lifetime through the final numerical check, including libraries, setup, and evaluation. The device column takes the maximum of one [GPU residency sample](../../../../../../device/bench/_isolated.py) per worker after both workers finish. All pairs reported both counters. The readings cannot establish a GPU peak or a simultaneous combined footprint. Burn recorded 4 MiB more device residency in `rolling32` than in `rolling8`. The two width 32 runs had identical device samples for each workload. Burn reported 106 MiB for classification and 112 MiB for regression. JAX reported 328 MiB. The maximum Burn RSS per workload was 22.00 to 22.63 MiB higher in `bound32` than in `rolling32`.

The first count under Checks gives the number of pairs that passed the initial, one-update, and 33-update checks together. The second gives the number that passed the separate 129-update check. The gaps are maximum absolute differences over all checkpoints and pairs for training loss, parameters, and held-out scores. The [comparison](../../_review.py) uses f32 with `5e-6 + 5e-5 × abs(reference)` for each value. JAX supplies the reference between workers. A separate f64 calculation checks the first batch.

Within every measured block the training losses repeated exactly. Across fresh processes and all five runs, Burn returned the same loss traces and held-out metrics per case. The two width 32 runs also had identical JAX classification traces and metrics. Across these two runs, the largest JAX regression loss spread at any step of the 129-update traces was 5.96e-8. The final held-out RMSE varied by at most 1.57e-9. The archive has no full parameter or score vectors to test for exact equality. All classification pairs in the timing table agreed on predicted labels at update 129.

The five [regular smoke tests](../../../../../measurements/index.md#supervised-archive) and four [gradient smoke tests](../../../../../measurements/index.md#supervised-archive) used one process pair and two repeats per case. The four [width 8 smoke tests](../../../../../measurements/index.md#supervised-archive) used one pair and three repeats per case. Neither width 32 run included separate smoke tests. The smoke tests contribute no timing samples to the comparisons. All three wide classification tests returned exit 0 because their short checks passed. In each longer check 22 losses exceeded tolerance. The first was at step 90, with Burn at 0.77358907 and JAX at 0.77363575. The absolute gap of 4.66704e-5 exceeded 4.36818e-5. Step 123 had the largest gap. After update 129 the workers disagreed on two predicted classes, although both classified 301 of 512 rows correctly. The snapshots cannot identify the first operation that diverged.

## Execution

The host used two logical CPUs, 0 and 1, selected by the controller. The A16 driver was 580.178.04. The [package record](versions.txt) includes JAX 0.12.2 and NumPy 2.5.5. Both workers used checked gradients, f32, seed 41, 16 cyclic training batches, and an Adam rate of 0.004. Burn used eager CUDA with vendor matrix products. JAX used the highest matrix precision and native powers with advance GPU memory reservation disabled.

The [gradient recording](../../README.md#record-a-cuda-gradient) covers the forward and backward computations. Each update still copies live inputs and parameters into dedicated storage, replays the graph, and performs Adam and validation outside the graph. The measured interval includes that work. The two completion schedules differ in host calls and synchronization. These whole training times cannot isolate GPU kernel latency.

The `rolling8`, `rolling32`, and `bound32` rows cover only grouped completion. Each [fixed sequence](../../../../../../burn/src/_capture/groups/sequence.rs) starts from the supplied model and zero Adam moments. One separate update runs before the timer. Its weights and both moments initialize the next 32 updates. Starting at Adam step two, the worker replays a graph four times at width 8 or once at width 32. Each replay carries the weights and moments forward. JAX uses one scan at either width. The worker returns all 32 losses at one completion point. This mode restarts a fit on fixed resident batches. It cannot resume an arbitrary live optimizer or accept a new stream of training data during replay.

The workers each ran three warmups, then another three immediately before their own measured block. All 1,008 SM clock readings for the five timing panels were 1755 MHz. These readings bracket worker requests that also include communication and evaluation. They cannot establish continuous frequency or device isolation.

The archives retain the original program and script hashes. The common JAX network and Adam source hash matched throughout. Both original widths used the same revised `jax_peer.py` with an optional diagnostic network. The latest worker also supports optional profiling. Both options remained off. The latest [controller](../../panel.py) and [numerical checks](../../_review.py) accepted custom worker names and used the defaults `rust` and `jax`. The manifest includes [variants.py](../../variants.py) and [windows.py](../../windows.py). Only the separate two-Rust-worker experiment in `variants.py` changes the seed per pair.

## Repeat the Workloads

The build options below omit Cargo's default features. All runs pass `--cuda --seed 41 --pairs 12 --repeat 31`. The program digests distinguish the two width 32 implementations. The historical `rolling8` and `rolling32` results require the older executable. Rebuilding the current code selects the new input handling automatically.

| Mode | Cargo Features | Additional Options |
| --- | --- | --- |
| `regular` | `cube-blas,cube-loss,cube-adam` | Step or `--group` |
| `gradient` | `cuda-graph,cube-blas,cube-loss,cube-adam` | `--gradient` with step or `--group` |
| `rolling8` | `profile-rolling,cube-blas` | `--group --rolling 8` |
| `rolling32` | `profile-rolling,cube-blas` | `--group --rolling 32` |
| `bound32` | `profile-rolling,cube-blas` | `--group --rolling 32` |

The following Bash commands use the latest configuration and [the historical exit codes](../../README.md#exit-codes) for the A16 reader. Its raw directory checks and `--create` option reproduce v1 archives. To collect a [new v2 archive](../README.md#pack-new-reports), omit `--legacy-exit` and use the shared packer. Adjust the executable location for a shared target directory. A rebuild may produce a different digest.

```bash
set -e
folder=crates/bench/compare/training/supervised
cargo build --locked --release --manifest-path crates/burn/Cargo.toml --no-default-features \
    --features profile-rolling,cube-blas --example supervised
out=a16-bound32
mkdir "$out"
worker="$out/supervised"
cp crates/burn/target/release/examples/supervised "$worker"
sha256sum "$worker" "$folder"/*.py > "$out/hashes"
for name in ce-odd-group mse-wide-group soft-tiny-group
do
    IFS=- read -r objective size schedule <<< "$name"
    code=0
    crates/bench/compare/.venv/bin/python3 -B "$folder/panel.py" "$worker" "$objective" "$size" \
        --legacy-exit --cuda --seed 41 --pairs 12 --repeat 31 --group --rolling 32 > "$out/$name.json" || code=$?
    printf '%s\n' "$code" > "$out/$name.exit"
    [[ $code -le 1 ]]
done
```

## Verify Offline

Use Python and the standard library from the repository root. The [reader](review.py) decompresses each panel and uses the [shared verifier](../archive.py) to recover every original JSON digest, numerical verdict, timing statistic, and memory summary. The controller stores only summaries and first mismatches for dense parameters and predictions.

```sh
dir=crates/bench/compare/training/supervised/archive/gpu
python3 -BS "$dir/review.py" --readme
```

Use the following options with the eight original directories to check all 34 JSON reports and exit files byte for byte. The reader checks the device, worker versions, completion schedules, fixtures, and JAX sources. It requires identical worker digests for `rolling8` and `rolling32` and a different Burn executable for `bound32`. It pairs measurements only within each run.

```sh
python3 -BS "$dir/review.py" --readme \
    --regular regular-directory --smoke smoke-directory \
    --gradient gradient-directory --gradient-smoke gradient-smoke-directory \
    --rolling8 rolling8-directory --rolling8-smoke rolling8-smoke-directory \
    --rolling32 rolling32-directory --bound32 bound32-directory
```

For a new archive, put the package record in a fresh directory and replace `--readme` with `--directory new-directory --create`. Existing archives must match. To extract individual reports, decompress any archive with gzip and use the [shared extraction command](../README.md#verify-offline) on the resulting JSONL.

| Input | SHA-256 of Uncompressed Data |
| --- | --- |
| Regular | `610f59d76bf378b388272d9b439a993f34930cd867e5981691c31a8a03154927` |
| Gradient | `ca3b072843d1f5c29e9cbc031b52028598646a455489de22a4d3813243136f11` |
| Rolling 8 | `19540696293a0066b6ebbccba5fd04e020e6fa0c815daa885dbd577ae79c66da` |
| Rolling 32 | `e0e74ceca6756f2c93d39ae23c3dd367fda3161b69ae30aa593e86a24e05b49d` |
| Bound 32 | `e01d99d507bcca9148ba43f279a4c09b59e3c6f470323136e702f33fbedcbfb6` |
| Smoke | `6945ba2962131e8d25df6a4a28a5e3682920d2457b81de74c2505d69dadcd695` |
| Gradient smoke | `169b8f8eb22b572cc170b23b04a235adcd9b49f65638ce59188103a626a74655` |
| Rolling 8 smoke | `abbe3982605c5ef3388a3caa11dc75fe52c3323b231c3bc17fa6b9384c28f704` |
| Versions | `3223eebf3107714c1c709ac922e3bfc7e467412e851d82b14300341e9e3e7f81` |
