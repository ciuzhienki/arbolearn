# Hidden Layer Normalization on Sparse Replay

**Keep the public defaults. Stop this fixed recipe.** Adding a learned LayerNorm to immediate Q learning hurt Throughput at both stops, even against the same learner without that layer. The size and direction of the effect on Recovery remain uncertain. The extra layer also took more time than the successor projection it could save against delayed Double DQN.

## What Changed

N1 uses one hidden LayerNorm before ReLU and the latest online network for detached one-step targets. It eliminates the choice of a target delay. The [worker](main.rs) uses the public `Dqn` with a copy after each update, so the learner and its checkpoint still include the target. M1 uses the same rule without normalization. Both use Adam at 0.004. Each deploys a single model.

The [protocol](protocol.md) specifies seven training arms. M14 and N14 repeat the comparison at a 14-step delay. MD and ND use Double DQN at that delay. Default retains the public learning rate of 0.001 and 100-step Double DQN period, overriding only the task discount. U is an additional policy from MD. It averages nine snapshots at dates that require knowing the stop in advance. No arm used new validation labels or selected among policies.

## Return on the 30 Observed Starts

Each task used 64 independent histories. All arms saw the same replay and starting dense parameters within a history. The early and late stops occurred between 252 and 335 updates and between 504 and 671 updates respectively. The [policy table](../../../../measurements/samples.md) (`policies.tsv`) reports nominal intervals, worst returns, and action diagnostics for every arm.

| Task | Stop | N1 | M1 | N14 | M14 | MD | ND | Default | U |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Recovery | Early | 0.98091 | 0.98427 | 0.97581 | 0.98308 | 0.98362 | 0.97618 | 0.97692 | 0.98848 |
| Recovery | Late | 0.97537 | 0.98605 | 0.97923 | 0.98724 | 0.98727 | 0.97815 | 0.97959 | 0.99622 |
| Throughput | Early | 0.06992 | 0.09984 | 0.06888 | 0.09765 | 0.09622 | 0.06637 | 0.08978 | 0.10532 |
| Throughput | Late | 0.07365 | 0.09699 | 0.06881 | 0.09661 | 0.09701 | 0.06933 | 0.09863 | 0.10811 |

The following [paired differences](../../../../measurements/samples.md) (`pairs.tsv`) subtract M1 from N1. The approximate normal and paired bootstrap intervals use a 95% family level with Bonferroni correction across 44 means. A severe loss is a return change of −0.025 or worse.

| Task | Stop | Mean | Normal Interval | Bootstrap Interval | Severe Losses | Worst |
| --- | --- | ---: | --- | --- | ---: | ---: |
| Recovery | Early | −0.00337 | [−0.02071, 0.01398] | [−0.02036, 0.01415] | 16 | −0.11513 |
| Recovery | Late | −0.01069 | [−0.03006, 0.00869] | [−0.02879, 0.00880] | 24 | −0.11964 |
| Throughput | Early | −0.02991 | [−0.04602, −0.01381] | [−0.04612, −0.01418] | 32 | −0.12113 |
| Throughput | Late | −0.02334 | [−0.03969, −0.00698] | [−0.03999, −0.00759] | 28 | −0.13501 |

On Throughput the decline persisted when both arms waited 14 updates between copies. N14 minus M14 was −0.02877 early and −0.02780 late. Both adjusted intervals excluded zero at both stops. The interactions between normalization and delay were −0.00115 and +0.00446. Their intervals included zero. These data point to trouble with the full normalized architecture under this training recipe. The extra 64 affine parameters and the change in gradient scale prevent isolating the cause. N1 also fell against Default by 0.01985 and 0.02498. That comparison changes four settings together.

A narrower positive signal appeared against delayed **normalized** learners. On late Throughput, N1 gained 0.00484 against N14 and 0.00432 against ND. Their adjusted intervals still included zero. Severe losses occurred six and seven times respectively. On Recovery, N1 gained 0.00509 against N14 early and fell 0.00386 late. These results provide little reason to change the copy period in isolation.

## Risk at Unannounced Stops

Across the two stops, [43 of 64 Throughput histories](../../../../measurements/samples.md) (`joint.tsv`) lost severely to M1 at least once. Seventeen did so twice. Recovery had 31 such histories and nine with losses at both stops. The 24 [default comparisons](../../../../measurements/samples.md) (`filters.tsv`) combine two tasks, two stops, and six controls. Only five passed the exploratory mean filter. [None](../../../../measurements/samples.md) (`summary.tsv`) had zero severe losses. This joint screen decides whether to pursue confirmation. Zero losses in one group would still leave a one-sided 95% upper risk bound of 4.57%.

A concrete case comes from the worst late Throughput difference against M1, offset 35 at step 635. At coordinate one, stage zero, and condition one, replay showed only action zero. N1 chose action one and M1 chose zero. The expected returns following each complete policy from that state were −0.06620 and 0.33957. Later actions differed too. This example illustrates the remaining risk from unobserved choices. It does not identify a single cause. Both policies often ventured outside the training mask, at 69.2% of starts for N1 and 68.3% for M1 on late Throughput.

## Work and Runtime

The [work table](../../../../measurements/samples.md) (`traffic.tsv`) counts 74,701 distinct batches across both tasks. The seven arms performed 522,907 updates on 15,687,210 optimizer rows. Uninterrupted audit fits added 8,638 updates. M1 and N1 each projected 3,735,050 rows. MD and ND each projected 5,126,550 including 1,391,500 extra selector rows. The grouped learner already shares a prediction immediately after a copy within a transaction. With immediate copies N1 made 74,701 logical target updates, compared with 5,274 for ND.

[Median times](../../../../measurements/samples.md) (`costs.tsv`) below cover cumulative grouped training through the late stop and one batch of 30 deployed predictions. The training clock includes target operations and completed loss reads. Preparation, policy snapshots, checkpoint recovery, and reference exports have separate columns.

| Task | Measure | N1 | M1 | N14 | M14 | MD | ND | Default |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Recovery | Training (ms) | 333.91 | 209.21 | 332.35 | 202.17 | 231.14 | 364.17 | 226.90 |
| Throughput | Training (ms) | 315.70 | 198.37 | 311.34 | 193.61 | 214.96 | 344.24 | 215.67 |
| Recovery | Prediction (µs) | 56.92 | 41.90 | 58.19 | 42.37 | 32.98 | 58.96 | 41.48 |
| Throughput | Prediction (µs) | 56.16 | 41.03 | 57.61 | 42.57 | 33.14 | 57.00 | 40.37 |

N1 saved some time relative to ND and took about 60% longer than M1. A change in forward row count alone cannot predict the cost of normalization and its gradient. All methods made one deployed forward call. Normalization increased model storage from 908 to 1,164 bytes in float32 and median checkpoint size from 8,716 to 11,532 bytes. U additionally needed a 1,816-byte accumulator for each active window. Its predictions came from a single ordinary MLP.

The CPU collection used four single-threaded processes on Linux x86-64 with [HW3](../../../../measurements/hardware.md), glibc 2.39, and Python 3.13.18. The worker used Rust 1.101.0 and the default CPU features of Burn 0.22.1 in a locked offline release build. Collection took 66.20 seconds, including 251.13 child CPU seconds and 2.74 coordinator CPU seconds. Host contention was unknown. Each arm occupied each position nine or ten times per task. The short inference timers and the different order of captures for MD limit timing comparisons. The [private plan speedup](../instant/README.md) has a different cost boundary.

## Checks and Reproduction

[The commitments](../../../../measurements/samples.md) (`lock.tsv`) bind the worker, seeds, packet, protocol, and source inventories. The independent reader reproduced all 184,320 deployed scores within tolerance. Its largest absolute difference was 0.00001451. Greedy choices agreed on all 61,440 rows. Forward probability flow and backward induction agreed for every policy. On the first history of each task all seven arms retained identical loss sequences, weights, targets, and forecasts across checkpoint recovery. These checks cover the two observed tasks and one CPU build. They give no assurance under changed dynamics or wider deployment.

Run the analytical checks from the repository root. The worker tests also check actual projection counts, registered parameter updates, dense weight orientation, and matching immediate Double backups.

```sh
g=crates/bench/compare/compute/history/normalize
python3 -BS "$g/test_normalize.py"
```

With the measured source snapshot and the three archived files restored, check all recorded results without training.

```sh
python3 -BS "$g/study_normalize.py" --records "$g/records"
```

To collect fresh runs of the committed jobs from that snapshot, use a populated offline Cargo cache. The new worker digest, compressed bytes, and timings may change. The uncompressed observations and deterministic tables must agree.

```sh
mkdir -p archives/lab
w=$(mktemp -d "$PWD/archives/lab/normalize-repeat.XXXXXXXX")
export CARGO_TARGET_DIR="$w/target" CARGO_BUILD_JOBS=1 CARGO_NET_OFFLINE=true
export RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 -BS "$g/build_normalize.py" "$w/build"
python3 -BS "$g/test_normalize.py" --worker "$w/build/worker"
python3 -BS "$g/study_normalize.py" --build "$w/build" --workers 4 --records "$w/records" --retrained
```
