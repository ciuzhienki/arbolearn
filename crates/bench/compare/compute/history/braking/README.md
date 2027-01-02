# A Cart Learns a New Thrust Price

**Stop at development.** Keep the current optimizer and target choices. The moving gradient query Y beat all three immediate controls on mean ordinary return. It lost to every controller with a separate target. The most competitive fixed average scored 1.0435, compared with 0.9422 for Y. No validation seed was opened.

## Decisions on Eight Paired Histories

The rates below maximize the equal-weight mean of the three ordinary cells in the development grid. All rows except Y and the final comparison deploy the last iterate. H50 and its exponential readout share a fit. The latter won a wider search over 48 combinations. These figures include selection on the same eight histories. They are useful for screening, with no independent estimate of a winner's advantage.

| Controller | Rate | Early | Late | Repriced | Mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| Y with full mean | 0.30 | 1.2920 | 1.3568 | 0.1778 | 0.9422 |
| SGD | 0.10 | 1.2207 | 1.3291 | 0.1278 | 0.8925 |
| Momentum | 0.30 | 1.3750 | 1.2610 | −0.0430 | 0.8643 |
| H1 | 0.001 | 1.2341 | 1.2629 | 0.1318 | 0.8763 |
| H50 | 0.001 | 1.3835 | 1.4298 | 0.2646 | 1.0260 |
| H100 | 0.001 | 1.3312 | 1.4416 | 0.3536 | 1.0421 |
| Soft | 0.001 | 1.3672 | 1.3760 | 0.1769 | 0.9734 |
| H50 with exponential average | 0.001 | 1.3816 | 1.4499 | 0.2991 | 1.0435 |

At the same rate of 0.30 and with the same mean readout, ordinary SGD beat Y at both stops with the original price. Its shifted return dropped to −0.1292. Y did better after repricing. Its own fast iterate was a poor readout at this rate, averaging just 0.4955 across all three cells. All four Adam selections used the lowest available rate. Y and momentum used the highest. The grid limits any claim about optimal rates.

Comparing Y only with H50 at the example's original rate of 0.004 would reverse the main conclusion. With this offline sampling protocol that H50 configuration averaged 0.8288. The tuned H50 last iterate reached 1.0260.

## When the Witness Misleads

From all 32 protected starts after repricing, Y chose the optimal initial coast and stopped in two steps with zero regret up to rounding. H100 also chose the correct first action throughout but sometimes used thrust on step two. Yet from ordinary resets, Y timed out on 55.08% of shifted episodes and H100 on 41.99%. Y lost at least 0.025 on five of eight shifted tapes against H100. Its worst paired difference was −0.7554. The mean loss of 0.1758 already blocked advancement without any timing check.

Before repricing, success on the same protected starts also concealed a problem. Both policies stopped on every late episode, while their optimal first-action hit rates were 43.75% for Y and 93.75% for H100. The witness challenges a specific decision under an unusual combination of position and speed. All 32,768 collected rows cleared its exclusion filter. The screen found no evidence about the effect of discarding common inputs.

## What It Cost

Y needs 1,560 bytes of persistent parameter vectors for training, half of H100's 3,120 including the Adam moments. Both serve a single 780-byte parameter vector. The median paired training-time ratio of Y to H100 was 0.954. This was the maximum among the twelve competitive control readouts, including when controls received their optional averages for free. It missed the 0.90 cost threshold. Separate medians need not have the same ordering as the median of paired ratios.

One development run completed 224 fits, 162,736 updates, 10,415,104 current rows, and 14,122,720 live successor projections. Workers took 3.016 seconds of elapsed time and 2.316 CPU seconds in total on logical CPU 8 at nice 15. The collector including input and action checks took 16.399 seconds elapsed and 14.934 CPU seconds. Worker CPU use was about 77% of one core. Shared host activity was not measured. The timing offers no guarantee of isolated throughput. The final private release build reused cached dependencies and took 14.33 seconds in Cargo, separate from training.

The archive contains ten files totaling 2,290,880 bytes. Strict review took 10.79 seconds. It verified all record hashes, replayed 3,330,755 steps, and checked 63,460 greedy actions under the default sampling rule. Development failed before the condition for a full scalar pass. The second stage stayed closed.

## Interpretation

The [scalar analysis](../feedback/mechanism.md) motivated Y. It mixes a fast iterate with its running mean **before** computing the bootstrap and gradient. The mixture changes the learning path. A mean applied only at deployment preserves the original trajectory. All seven controllers use one 195-parameter network per action decision. The Burn MLP schedule supplies the replay format, legal action order, Huber gradient, and Adam step. A private example implements the other updates. The CPU plan serves as a reference on synthetic batches. This is a finite replay experiment with a known intervention. It cannot establish results for the public online trainer or other backends.

The [protocol](protocol.md), [pre-fit changes](revisions.md), and [lock](lock.sha256) define the stopping rules. The [witness](witness.md) identifies two small rectangles where the first optimal action changes with thrust price. The policy sees the same two input coordinates before and after the change. Reusing priced rows is valid because the transition and termination laws stay fixed. New dynamics could invalidate old rows. The model never trains on the protected observations at either end of a transition, but the behavior trajectories may cross them. This is local interpolation with known withheld inputs. The experiment does not test an unseen dynamics family.

## Reading the Tables

- [Tuning](../../../../measurements/samples.md) (`tuning.tsv`) reports each candidate's ordinary discounted return. L is the last vector, M the running mean, and E the exponential average. Selection uses the three cells with equal weight. For Y only M participates. For the controls all three readouts can block an advance.
- [Selected policies](../../../../measurements/samples.md) (`summary.tsv`) and [paired differences](../../../../measurements/samples.md) (`paired.tsv`) use one training tape as the unit. Positive delta favors Y. The severe count measures tapes on which Y loses at least 0.025 in mean return within that cell. The minimum difference can be positive. The last two columns of the policy table apply only to the protected starts. They measure optimal first action and return regret for the whole deployment.
- [Fit costs](../../../../measurements/samples.md) (`costs.tsv`) charge each actual trajectory once. The current and live projection columns count rows. Loss is the mean of pre-update batch losses across the unique prefix and both tails. Aggregates of these moving-target losses are descriptive. The single-row evaluation uses explicit f32 arithmetic and the CPU plan's action-head reduction. Serving with a different matrix shape or backend can change near ties.
- [Readout costs](../../../../measurements/samples.md) (`deployment.tsv`) show persistent parameter bytes including required optimizer state. The shared harness adds a gradient and query, two activation blocks for 64 rows, target values, replay inputs, a saved branch, and up to nine readout snapshots. Median ratios use individual paired times. A ratio under one favors Y. Optional averages are free to the controls in the stricter comparison. Each clock wraps a small operation. They do not directly predict production speed without timers.
- [Worker resources](../../../../measurements/samples.md) (`resources.tsv`) separate data collection, packing, repricing, initialization, and total worker process time. Elapsed times exclude report generation, compression, and verification. Child RSS is the maximum high-water mark of any reaped child since the collector started. It cannot be summed. The [decision table](../../../../measurements/samples.md) (`gates.tsv`) reports which conditions held across all eligible readouts.

## Reproduction

Use Python 3.11 or later for ordinary tests and archive review. Run at the repository root in the pinned source tree. The tests need no compiler, records, or download. The strict reviewer requires every collected record, checks the original worker and exact byte digests, rebuilds the tape and packed initialization, and replays every evaluation step. Its default also checks greedy actions for two ordinary and two protected starts per readout. Add `--all` to verify every decision against the stored f32 parameters.

```sh
g=crates/bench/compare/compute/history/braking
python3 -BS "$g/test_braking.py"
python3 -BS "$g/review.py" --records "$g/records"
```

For new fits use the cached dependencies from `crates/burn/Cargo.lock` and a Linux CPU. The [builder](build.py) creates a fresh isolated copy with one program for all controllers. Supply a shared compatible Cargo target directory to reuse dependencies. The fresh review checks numerical fingerprints independently of executable bytes and timing fields. Exact floating-point observations may vary across machines. Changed times can affect the cost decision. The archive remains the source of the recorded timing comparisons.

```sh
mkdir -p archives/lab
w=$(mktemp -d "$PWD/archives/lab/braking-repeat.XXXXXXXX")
export CARGO_TARGET_DIR="$w/target" CARGO_BUILD_JOBS=2
python3 -BS "$g/build.py" "$w/cpu"
cpu=$(python3 -BS -c 'import os; a=os.sched_getaffinity(0); print(8 if 8 in a else min(a))')
taskset -c "$cpu" nice -n 15 python3 -BS "$g/collect.py" --keys "$g" --worker "$w/cpu/worker" --phase development --records "$w/records"
python3 -BS "$g/review.py" --records "$w/records" --retrained
```

The [synthetic Rust checks](checks.rs) cover the three hard-copy clocks, bias-only gradients, the protected action switch, and exact controller recovery inside a copy interval. They do not serialize ancillary averages on disk. The query after resetting x to z still computes the f32 weighted sum and can differ from z by rounding. The independent audit reconstructs the original replay and discounted rewards, including price effects in evaluation. A three-action synthetic check covers training repricing. There is no separate digest of the packed repriced rewards. Replay of model decisions does not establish the training path that created the weights.
