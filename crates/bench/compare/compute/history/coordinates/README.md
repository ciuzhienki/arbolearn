# Choosing a Unit for Replay Rewards

Keep the current learner. A fixed return origin and scale made training insensitive to the four exact reward encodings in this [screen](protocol.md). It improved the mean of each history's worst return against both tuned controls in every task and budget. **Six of eight** worst-return comparisons passed. Only **four of eight** original-unit comparisons cleared the separate lower bound requirement. Matching each encoding to the same encoding in a control exposed severe losses on five distinct test histories.

## Policy Quality

Each row uses 32 paired histories on a known task, with 96 unseen starting states per history. Both stops share a training path. A trains on raw rewards, B divides by the largest absolute reward in the prefix, and C removes a discount-adjusted origin and divides by the largest absolute residual. D rounds C's scale up to a power of two. The unit labels O, P, R, and E denote original money, cents, a change of return origin, and eighths respectively. All scores below are in original units.

[Independent selection](../../../../measurements/samples.md) (`selection.tsv`) chose a fixed learning rate and readout per task, method, and unit on the same six-point grid. C used a nine-checkpoint parameter mean at 0.004 for Recovery and 0.016 for Throughput. A and B used 0.016 throughout, with A sometimes taking the last model. The [policy matrix](../../../../measurements/samples.md) (`policies.tsv`) includes stage-zero return, action regret, hit rate, ranking, gap error, and the share of greedy choices that changed from O. The misses column counts histories at least 0.025 below optimal return.

| Task | Steps | A in O | A in P | B in O | B in R | C in All Units | D in O | C Misses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Recovery | 96 | 0.845366 | 0.774726 | 0.845366 | 0.842814 | 0.844474 | 0.843770 | 11 |
| Recovery | 192 | 0.850115 | 0.845291 | 0.850115 | 0.852817 | 0.851320 | 0.851344 | 4 |
| Throughput | 96 | 0.007669 | −0.008436 | 0.010477 | 0.005151 | 0.012473 | 0.008755 | 12 |
| Throughput | 192 | 0.016533 | −0.006337 | 0.018245 | 0.012103 | 0.019232 | 0.016613 | 3 |

In the [paired comparisons](../../../../measurements/samples.md) (`pairs.tsv`), take the minimum over units within each method and history, then subtract the control from C. The next table reports these changes, one-sided lower bounds, and the number of histories with a matched severe loss in **any** unit. Bounds subtract three paired standard errors, a conservative critical value for the 16 planned one-sided comparisons under a Student approximation. They condition on this development selection. The sample gives limited information about rare losses.

| Task | Steps | Gain over A | Lower | Severe vs A | Gain over B | Lower | Severe vs B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Recovery | 96 | 0.069748 | 0.058346 | 3 | 0.005059 | −0.004346 | 1 |
| Recovery | 192 | 0.010218 | 0.004400 | 1 | 0.004111 | −0.003194 | 1 |
| Throughput | 96 | 0.025742 | 0.016029 | 0 | 0.012278 | 0.004120 | 0 |
| Throughput | 192 | 0.026105 | 0.020452 | 1 | 0.009653 | 0.003819 | 0 |

The `pass` column tests one mean. Deployment also requires `any_severe` to be zero in every primary comparison. The `severe` count on a worst-return row compares two minima that can come from different units. No such pair of minima lost 0.025 to A or B. In matched units 13 losses of at least 0.025 clustered on four Recovery histories and one Throughput history. For example, at step 192, Throughput panel b offset 12 scored −0.032193 with C against 0.011510 with A in R, a loss of 0.043703. Recovery panel b offset 15 lost 0.027874 in O at 96 updates to both A and B. These two controls were identical there.

The descriptive `worst_mean_delta` chooses a single worst unit per population after averaging across histories. At 96 steps the Recovery gain over B shrinks from 0.005059 to 0.001660. In Recovery at 192 steps the gain over D changes from 0.001657 to −0.000024. When an application knows the conversion, it can undo it before training and recover the original-unit baseline exactly under the same arithmetic. Both Recovery bounds against that baseline missed the −0.0025 floor. An invariant path does not ensure a better policy.

At the common 0.004 rate with a uniform mean, C's original-unit mean exceeded A's and B's at all four stops. Yet C lost at least 0.025 to A in one or more units on 11 of 32 Throughput histories at 96 steps. Its return there was −0.002141 against 0.012473 after tuning C. The change of coordinates leaves a consequential rate choice. These fixed-rate results are descriptive.

## Verification and Cost

The [source lock](../../../../measurements/samples.md) (`lock.tsv`) preceded all fits. Python independently replayed every outcome and checked the rational projections and packed rewards at each distinct level. The prefix contained 720 training rows per history. No later test observation exceeded its corresponding prefix range. The worker reused identical rational maps at the same rate. Ten additional validation fits independently verified C across all four units and D across O, R, and E. Every loss and readout agreed. The online, target, and two Adam moment tensors matched at six times including the first target copy and the next step. A separate scalar forward pass on the recorded checkpoint subsets differed by at most 0.00000589.

These are exact integer money ticks with dyadic discounts. The signed 64-bit intermediates suit this range. With a discount of 0.95 and a return shift of one million, mixing the unrounded and f32 discounts leaves about 0.01192 of spurious immediate reward. [Ordinary tests](test_review.py) cover that failure and prefixes with no identifiable scale.

The [panel totals](../../../../measurements/samples.md) (`panels.tsv`) cover 92 histories, 529,920 sampled transitions, and 207,360 separate selection draws. Physical training used 1,780 fits, 341,760 updates, and 10,252,800 transition rows after reuse. Each deployed choice uses one 227-parameter MLP. A single uniform readout needs 227 running f64 sums, or 1,816 bytes. The paired research run kept two accumulators and read 15 distinct checkpoints. A single stop needs nine reads. C needs two frozen scalars and prefix identity for reuse. A live collector would need to retain the first 720 rows until freezing. The experiment retained all 5,760 rows to share the tape.

[Selected timings](../../../../measurements/samples.md) (`costs.tsv`) are cumulative per logical arm. Equivalent arms share the first physical fit. At 192 updates C in O averaged 2.44 µs to estimate the map, 0.333 ms for reward conversion, and 27.65 ms for transition packing and training. A in O used 0.247 ms for conversion through the same integer code. The two uniform imports and batched queries together averaged 0.065 ms for C. Last always ran first. These are descriptive measurements on a shared host.

Four single-threaded workers ran on [HW2](../../../../measurements/hardware.md) under Linux, glibc 2.39, and Python 3.12.3. Collection took 13.44 s at 132 fits per second. Workers used 51.14 CPU seconds and coordination used 1.11. That is 97.2% utilization in the measured collection windows and 12.6% using the same work over 103.83 s from provisioning request to shutdown. The latter interval included transfers, 3.57 s of remote checks, and command gaps. Peak child memory reached 29,876 KiB. This is the largest child high-water mark over each collector process's lifetime. It cannot be summed across workers or panels.

## Reproduction

Run ordinary tests without archives. To check all observations, use the [measured sources](../../../../measurements/README.md) and restore the eight [record files](records.sha256) under `records/`. A missing or changed archive fails review.

```sh
g=crates/bench/compare/compute/history/coordinates
python3 -BS "$g/test_review.py"
python3 -BS "$g/review.py" --records "$g/records"
```

For fresh training, use the same sources with cached Cargo dependencies and no record files. The measurement used Rust 1.101.0 with the default Burn CPU and search features. Equal-length neutral replacements removed local diagnostic paths from the remote executable. A rebuilt binary, timings, and compressed bytes may vary. The [observation digests](observations.sha256) and deterministic tables must agree. Different floating-point reductions can break that strict check.

```sh
set -euo pipefail
g=crates/bench/compare/compute/history/coordinates
mkdir -p archives/lab
w=$(mktemp -d "$PWD/archives/lab/coordinates-repeat.XXXXXXXX")
export CARGO_TARGET_DIR="$w/target" CARGO_BUILD_JOBS=2 CARGO_NET_OFFLINE=true
python3 -BS "$g/build.py" "$w/build"
python3 -BS "$g/review.py" --build "$w/build" --records "$w/records" --workers 4
python3 -BS "$g/review.py" --records "$w/records" --retrained
```
