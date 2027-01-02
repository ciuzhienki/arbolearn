# Resident Supervised Updates on an A16

Burn with packed inputs completed 32 updates faster than JAX on both classification tasks in every pair. Wide regression remained slower on median latency in ten of 12 pairs. In the latter task the median paired P50 ratio was 1.040 and the P95 ratio was 1.031. Binding all 32 inputs in advance brought the P50 ratio to 1.008 with wins in five of 12 pairs. These data leave a small regression gap at width eight. They do not establish parity across devices or training workloads.

## Measurement

The [protocol](../../controls/columns/protocol.md) uses one release executable and the same JAX scan for all three layouts. Each cell has 12 independent process pairs with a fixed fixture at seed 41. Each worker goes first six times. Each process measures 31 intervals. The intervals include the checked losses and completion of all updates, with resident data and a separate prefix update. The workers reset the student and Adam moments for every fit. The test excludes host streaming and continuation from an arbitrary trained optimizer.

Each pair of numbers in the tables lists Burn / JAX unless stated otherwise. `plain8` stages individual tensors for four groups of eight, `columns8` packs two fields per group, and `bound32` fixes all examples in a single recording. Use the [direct layout controls](../../controls/columns/README.md) to estimate the effect of changing layouts. Each JAX process here belongs to its own pair.

P50 and P95 are pooled latencies in milliseconds. Throughput counts training rows. The paired columns give medians of the twelve within-pair ratios. The lower counts refer to P50 / P95 separately. Each worker's P95 uses rank 30 of 31. Pooled and paired estimates can point in different directions, as they do for P95 on wide regression at width eight.

| Case | Layout | P50 | P95 | Rows per Second | Paired P50 | Paired P95 | Lower Burn Counts |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ce-odd | plain8 | 1.293 / 1.298 | 1.342 / 1.414 | 420,583 / 419,210 | 1.001 | 0.955 | 6 / 11 |
| ce-odd | columns8 | 1.188 / 1.300 | 1.213 / 1.413 | 457,947 / 418,602 | 0.911 | 0.855 | 12 / 12 |
| ce-odd | bound32 | 1.176 / 1.334 | 1.210 / 1.481 | 462,458 / 407,922 | 0.890 | 0.815 | 12 / 12 |
| mse-wide | plain8 | 1.637 / 1.558 | 1.674 / 1.723 | 2,501,556 / 2,628,213 | 1.048 | 0.984 | 1 / 8 |
| mse-wide | columns8 | 1.495 / 1.435 | 1.530 / 1.559 | 2,739,170 / 2,854,265 | 1.040 | 1.031 | 2 / 3 |
| mse-wide | bound32 | 1.511 / 1.490 | 1.538 / 1.694 | 2,710,992 / 2,748,222 | 1.008 | 0.967 | 5 / 9 |
| soft-tiny | plain8 | 0.762 / 1.043 | 0.981 / 1.173 | 42,005 / 30,686 | 0.731 | 0.744 | 12 / 12 |
| soft-tiny | columns8 | 0.644 / 1.047 | 0.661 / 1.125 | 49,684 / 30,566 | 0.614 | 0.589 | 12 / 12 |
| soft-tiny | bound32 | 0.629 / 1.040 | 0.644 / 1.103 | 50,866 / 30,772 | 0.604 | 0.590 | 12 / 12 |

## Setup and Memory

Setup and the first request are process medians in milliseconds. The first request includes communication, lazy work such as compilation or recording, and three warmup fits. It excludes process startup. The two memory columns give the maximum observed host RSS and sampled device residency in MiB. Sampled device memory includes runtime and pool overhead and can miss peaks. Clock readings in MHz cover the ends of the timing blocks.

| Case | Layout | Setup | First Request | Peak RSS | Device Sample | Clock Range |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| ce-odd | plain8 | 265.24 / 368.51 | 469.80 / 4,458.98 | 442.18 / 950.95 | 102.00 / 328.00 | 1755 / 1755 |
| ce-odd | columns8 | 263.19 / 361.24 | 485.36 / 4,529.41 | 446.10 / 951.16 | 102.00 / 328.00 | 1755 / 1755 |
| ce-odd | bound32 | 267.37 / 371.65 | 470.92 / 4,615.04 | 445.00 / 951.73 | 106.00 / 328.00 | 1755 / 1755 |
| mse-wide | plain8 | 336.53 / 369.96 | 311.42 / 18,439.48 | 419.86 / 993.27 | 108.00 / 328.00 | 1755 / 1755 |
| mse-wide | columns8 | 315.78 / 348.22 | 315.55 / 18,039.71 | 419.79 / 993.70 | 114.00 / 328.00 | 1755 / 1755 |
| mse-wide | bound32 | 319.99 / 357.84 | 354.87 / 18,318.35 | 423.02 / 993.21 | 112.00 / 328.00 | 1755 / 1755 |
| soft-tiny | plain8 | 232.91 / 350.68 | 393.71 / 1,366.42 | 431.85 / 942.51 | 102.00 / 328.00 | 1755 / 1755 |
| soft-tiny | columns8 | 235.71 / 347.66 | 423.80 / 1,374.80 | 435.43 / 941.86 | 102.00 / 328.00 | 1755 / 1755 |
| soft-tiny | bound32 | 233.48 / 347.00 | 416.47 / 1,360.07 | 434.62 / 941.17 | 106.00 / 328.00 | 1755 / 1755 |

## Numerical Agreement

All 108 pairs passed the [checks](../../_review.py) at 0, 1, 33, and 129 updates. The three gaps are the largest absolute differences across these checks. The final two columns report median held-out metrics at step 129. Classification uses cross-entropy and accuracy, regression uses root mean squared error and mean absolute error. All runs use the same three fixtures, so agreement across processes is weak evidence for generalization.

| Case | Layout | Failed through 33 | Failed at 129 | Loss Gap | Parameter Gap | Score Gap | CE or RMSE | Accuracy or MAE |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ce-odd | plain8 | 0 | 0 | 1.9073e-06 | 1.2219e-06 | 1.3828e-05 | 0.555970 / 0.555969 | 0.761719 / 0.761719 |
| ce-odd | columns8 | 0 | 0 | 1.9073e-06 | 1.2219e-06 | 1.3828e-05 | 0.555970 / 0.555969 | 0.761719 / 0.761719 |
| ce-odd | bound32 | 0 | 0 | 1.9073e-06 | 1.2219e-06 | 1.4067e-05 | 0.555970 / 0.555969 | 0.761719 / 0.761719 |
| mse-wide | plain8 | 0 | 0 | 6.1095e-07 | 1.0729e-06 | 4.1723e-06 | 0.243070 / 0.243070 | 0.192682 / 0.192682 |
| mse-wide | columns8 | 0 | 0 | 6.1095e-07 | 1.0729e-06 | 4.1723e-06 | 0.243070 / 0.243070 | 0.192682 / 0.192682 |
| mse-wide | bound32 | 0 | 0 | 6.1095e-07 | 1.0729e-06 | 4.1723e-06 | 0.243070 / 0.243070 | 0.192682 / 0.192682 |
| soft-tiny | plain8 | 0 | 0 | 4.2915e-06 | 9.8348e-07 | 6.0797e-06 | 1.088743 / 1.088743 | 0.437500 / 0.437500 |
| soft-tiny | columns8 | 0 | 0 | 4.2915e-06 | 9.8348e-07 | 6.0797e-06 | 1.088743 / 1.088743 | 0.437500 / 0.437500 |
| soft-tiny | bound32 | 0 | 0 | 4.2915e-06 | 9.8348e-07 | 6.0797e-06 | 1.088743 / 1.088743 | 0.437500 / 0.437500 |

## Order and Variability

Rank 3 and rank 10 bound the central eight ratios. The next two columns after the median split the ratios by which worker ran first. The last column gives the number of Burn wins in the same order. On wide regression the median P50 gap for packed inputs had the same direction in both orders.

| Case | Mode | Metric | Rank 3 | Median | Rank 10 | Burn First | JAX First | Lower Burn by Order |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ce-odd | plain8 | P50 | 0.9793 | 1.0011 | 1.0074 | 0.9956 | 1.0011 | 3 / 3 |
| ce-odd | plain8 | P95 | 0.9117 | 0.9550 | 0.9687 | 0.9574 | 0.9500 | 5 / 6 |
| ce-odd | columns8 | P50 | 0.8997 | 0.9109 | 0.9278 | 0.9102 | 0.9121 | 6 / 6 |
| ce-odd | columns8 | P95 | 0.8393 | 0.8550 | 0.8715 | 0.8455 | 0.8616 | 6 / 6 |
| ce-odd | bound32 | P50 | 0.8666 | 0.8900 | 0.9006 | 0.8970 | 0.8788 | 6 / 6 |
| ce-odd | bound32 | P95 | 0.7859 | 0.8148 | 0.8359 | 0.8014 | 0.8242 | 6 / 6 |
| mse-wide | plain8 | P50 | 1.0306 | 1.0479 | 1.0720 | 1.0611 | 1.0358 | 0 / 1 |
| mse-wide | plain8 | P95 | 0.9560 | 0.9840 | 1.0061 | 1.0044 | 0.9676 | 2 / 6 |
| mse-wide | columns8 | P50 | 1.0293 | 1.0397 | 1.0574 | 1.0483 | 1.0378 | 1 / 1 |
| mse-wide | columns8 | P95 | 0.9979 | 1.0314 | 1.0411 | 1.0314 | 1.0174 | 1 / 2 |
| mse-wide | bound32 | P50 | 0.9667 | 1.0080 | 1.0242 | 1.0048 | 1.0080 | 3 / 2 |
| mse-wide | bound32 | P95 | 0.8825 | 0.9669 | 1.0027 | 0.9737 | 0.9365 | 4 / 5 |
| soft-tiny | plain8 | P50 | 0.7252 | 0.7309 | 0.7498 | 0.7332 | 0.7305 | 6 / 6 |
| soft-tiny | plain8 | P95 | 0.7214 | 0.7442 | 0.8048 | 0.7442 | 0.7442 | 6 / 6 |
| soft-tiny | columns8 | P50 | 0.6104 | 0.6145 | 0.6187 | 0.6145 | 0.6131 | 6 / 6 |
| soft-tiny | columns8 | P95 | 0.5684 | 0.5890 | 0.5982 | 0.5892 | 0.5835 | 6 / 6 |
| soft-tiny | bound32 | P50 | 0.5997 | 0.6043 | 0.6110 | 0.6087 | 0.6006 | 6 / 6 |
| soft-tiny | bound32 | P95 | 0.5841 | 0.5897 | 0.5979 | 0.5922 | 0.5862 | 6 / 6 |

The JAX logs contained one delay kernel timeout warning in the packed hard classification panel. We retained all trials. The [XLA CUDA timer](https://github.com/openxla/xla/blob/main/xla/stream_executor/cuda/cuda_timer.cc#L76-L92) issues this warning while measuring device events. The [JAX peer](../../jax_peer.py) uses a separate host clock around the scan, loss read, and completion. The log count does not identify a trial or phase, so any effect on compilation or algorithm choice remains unknown. The [Nsight traces](../../profiling/columns/README.md) were collected outside these runs.

## Audit

The [reader](review.py) verifies the three uncompressed result streams, the release executable and worker identities, the protocol, and the tables. From the repository root run the following commands with the Python standard library.

```sh
d=crates/bench/compare/training/supervised/archive/columns
python3 -BS "$d/review.py" --readme
python3 -BS "$d/test_review.py"
```

SHA-256 digests refer to the protocol, the [installed versions](versions.txt), and the uncompressed records.

```text
db273aeaf72cf8ea3f1079be3cf59c1777977b6c14b8d79f08cf33b7ff48b3d6 protocol.md
3223eebf3107714c1c709ac922e3bfc7e467412e851d82b14300341e9e3e7f81 versions.txt
0497c8ce557ce74d9ba3ae67603e66f9d5e517d8e7ff39924cefb5bdf103ed00 plain8.jsonl
d96eb6a4a94efab97d105456794cec88caf6a4b199ac0156d0934b01ce4d0b2e columns8.jsonl
77b6f121193715238a6f08b921c8570c1aac189765188d5935f05dad75f29fcc bound32.jsonl
```
