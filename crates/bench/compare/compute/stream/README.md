# One Stream of CPU Models

The [protocol](protocol.md) tests nine-checkpoint averaging on new seeds for the same three finite tasks as the [previous study](../../training/quality/refresh/decisions/selection/size/README.md). It uses the original [Burn driver](../../../../burn/bench/q_control.rs), the optional CPU plan, and the [shared averaging code](../history/average.rs). The [other experiment](../history/protocol.md) asks whether a rule transfers to new states and tasks. This study cannot establish that.

## Results

Uniform averaging beat the newly selected single checkpoint on mean return in all six Huber comparisons. Only three cleared the severe-loss limit. The table gives paired gains, simultaneous Student intervals, and counts out of 384 blind fits per row. Each row uses the same training budget as its reference. The reference could have stopped at its selected step.

| Task | Updates | Selected Step | Gain | Interval | Losses | Severe | Pass |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Cliff | 768 | 576 | 0.3622 | 0.1767 to 0.5476 | 14 | 5 | No |
| Cliff | 1,536 | 1,152 | 0.1903 | 0.0815 to 0.2992 | 0 | 0 | Yes |
| Lake | 768 | 768 | 0.0192 | 0.0128 to 0.0256 | 103 | 15 | No |
| Lake | 1,536 | 1,536 | 0.0216 | 0.0171 to 0.0262 | 62 | 0 | Yes |
| Inventory | 768 | 256 | 0.4979 | 0.3981 to 0.5977 | 35 | 0 | Yes |
| Inventory | 1,536 | 256 | 0.4603 | 0.3567 to 0.5638 | 58 | 2 | No |

Severe losses use the average over live starts. They exceed 1 on cliff or inventory and 0.05 on lake. The [reset-start check](../../../measurements/samples.md) (`checks/starts.tsv`) can expose failures that miss this threshold. The risk limit applies to a pair of fits. Failing the test does not establish a risk above 5%.

Neither adaptive rule passed any of its [18 comparisons](../../../measurements/samples.md) (`checks/gates.tsv`). The tuned fixed choice was the last seven reads on the lake and the short cliff run. The other cells favored uniform averaging in selection. Stability lost on mean return in all six cells against these choices. Its effective window averaged only 1.91 reads on short inventory runs. On long cliff runs it won zero times, lost 47 times, and lost as much as 13.74. In a descriptive split after training, the 790 windows ending with one read accounted for 260 of 337 severe losses across the six cells. Window length depends on the trajectory. This split cannot establish causality.

Stability also had lower means with both corrected upper bounds below zero in all six comparisons with the development weights and five of six with exchanged schedules. Confidence fell below the tuned fixed rule on the short cliff run and both lake runs by the same criterion. The other comparisons provide no evidence of equivalence. The sum of the nine coefficient variances stayed below 0.004 in each Huber cell.

As a descriptive check, ranking improved the lake's uniform mean by 0.0379 and 0.0038 despite higher late Huber loss. Centering left the cliff return near −20 at both budgets. A nine-pass Q average gave the same mean return as the uniform parameter average on long cliff runs, yet 350 of 14,208 actions differed. Short cliff runs favored the nine-pass mean by 0.0283.

Keep the existing learner defaults. For these finite tasks, test a fixed online average against a validation-selected checkpoint and fixed windows before spending more on probes. The [numerical and cost review](checks/README.md) gives failure cases, separate uncertainty checks, and the limits of the independent audit.

## Reading the Tables

- [Primary comparisons](../../../measurements/samples.md) (`summary.tsv`) cover Huber with two training budgets. Each row uses 384 paired seeds. Adjacent seeds exchange schedules and form 192 independent clusters. A positive difference favors the method. The two panel means, simultaneous Student intervals, and percentile checks must all agree for `positive`. The `passes` column adds the severe-loss limit. A repeated reference can give identical contrasts. All 48 count in the correction.
- [All readouts](../../../measurements/samples.md) (`metrics.tsv`) include centered Huber and ranking. Return uses all live starts. The `start` column uses only reset. The metrics compare pairs of legal actions in each state's own order. Each row gives the paired difference from the Huber readout of the same name and the counts against the fixed readout for that loss. The optimal reference uses value iteration. Each policy uses 256 discounted steps.
- [Schedules](../../../measurements/samples.md) (`schedules.tsv`) report the mean final coefficients in chronological order. Each `ema` suffix is the reciprocal incoming fraction. Each `swa` suffix counts late snapshots. The effective number of reads is the reciprocal sum of squared coefficients, averaged over fits. The exchange controls keep the schedule distribution unchanged and assign each schedule to a different fit.
- In the [numerical checks](../../../measurements/samples.md) (`numerical.tsv`), `exact_ties` through `different_windows` describe stability. The primary comparison uses floating-point thresholds. The [integer diagnostic](sensitivity.md) follows separately. The remaining columns compare the two uniform averages. Across 6,912 windows, their largest Q difference was 0.00000763 and none of their policies differed.

## Costs and Reproduction

The primary collection used 576 sets of seeds, excluding the separate integer replay. Each generated three immutable problems. Three losses reused each replay. The shorter duration reused the long prefix. This took 218,529,792 sampled transitions, 655,589,376 training rows, and 7,962,624 updates across 5,184 fits. Each fit included 18 dense probes, then 30 averaged model evaluations during development or 34 thereafter, including the numerical control. This totals 266,112 forward calls outside the optimizer. The 338,688 scored readouts include overlapping checkpoints and nine-pass references computed from shared probes.

The [cost columns](../../../measurements/samples.md) (`metrics.tsv`) give a first estimate for a single deployment. Use the [cost breakdown](../../../measurements/samples.md) (`checks/costs.tsv`) to distinguish early stopping, matched training, and partner expenses. `earliest_stop` and `standalone_rows` show how much training the requested model needs. All experimental fits continued through step 1,536. `probes` counts the dense reads needed to construct the average. A partner schedule requires an independent reference fit. `forwards` and `inference_bytes` count uncached evaluations and single-precision parameters for a new state. `training_bytes` counts the extra retained parameter or accumulator payload during a full run, including the 68-byte header for the shared accumulator. The breakdown lists that header separately. This excludes temporary copies, vector headers, Adam, the online model, and the frozen target.

Collection used Rust 1.101.0, Python 3.15.3, and two single-threaded workers on shared [HW4](../../../measurements/hardware.md). The clocks span each panel from worker launch through the final compressed write. Total elapsed time was 737.48 seconds, with 1,410.33 worker CPU seconds and 58.80 controller CPU seconds. These measurements include process startup, training, scoring, and recording. They exclude compilation, fitting the fixed controls, and offline verification. Other work overlapped on the host. The timings describe collection cost.

### Offline Review

The synthetic tests need Python 3.11 or later with its standard library. Run the remaining commands in the restored study tree with the two record groups. A missing panel, changed input, or unexpected file fails the review. No training runs during review.

```sh
set -euo pipefail
d=crates/bench/compare/compute/stream
r="$d/records"
python3 -BS "$d/test_review.py"
python3 -BS "$d/test_ties.py"
python3 -BS "$d/checks/test_diagnostics.py"
python3 -BS "$d/review.py" --records "$r/main" | diff -u "$d/summary.tsv" -
python3 -BS "$d/ties.py" --records "$r" | diff -u "$d/checks/ties.tsv" -
python3 -BS -m scripts.measurement.rounded stream --records "$r" | diff -u "$d/checks/gates.tsv" -
python3 -BS "$d/replay.py" --records "$r/main" | diff -u "$d/checks/replay.sha256" -
```

### Train from Source

Use the Rust and Python tools with a populated Cargo cache. The [source export](../../../../../scripts/measurements.py) restores the measured project description without any records. The [build script](build.py) copies the CPU example into a fresh private crate. It attaches a test module and checks the inputs before and after compilation. The [collector](collect.py) fixes two finalists on development, settles each choice on validation, then evaluates two new panels. The [seed file](../../../measurements/samples.md) (`seeds.tsv`) opens the [local commitment](commitment.sha256). The checksums establish reproducibility with the supplied files. They do not provide independent custody.

```sh
set -euo pipefail
d=bench/compare/compute/stream
mkdir -p archives/lab
out=$(mktemp -d "$PWD/archives/lab/stream.XXXXXXXX")
export CARGO_TARGET_DIR="$PWD/crates/burn/target" CARGO_INCREMENTAL=0
python3 -BS scripts/measurements.py sources --output "$out/source"
cd "$out/source"
python3 -BS "$d/build.py" "$out/primary"
python3 -BS "$d/checks/recovery.py" "$out/recovery"
"$out/primary/worker" stream:: --test-threads=1
python3 -BS "$d/replay.py" --worker "$out/primary/worker" | diff -u "$d/checks/replay.sha256" -
for panel in development validation a b; do
  python3 -BS "$d/collect.py" "$out/primary/worker" "$out/main" "$panel" --jobs 2
done
python3 -BS "$d/review.py" --records "$out/main" --retrained --write "$out/results" | diff -u "$d/summary.tsv" -
python3 -BS "$d/integer.py" "$out/integer"
python3 -BS "$d/ties.py" --records "$out" --worker "$out/integer/worker" --retrained | diff -u "$d/checks/ties.tsv" -
```

The first four development seeds produced identical output on x86-64 and AArch64. The AArch64 worker used a cross build with `cargo-zigbuild` for `aarch64-unknown-linux-gnu` and [HW1](../../../measurements/hardware.md). To repeat this comparison on a second architecture, run the first worker check and [replay](replay.py) there. The [reference digest](checks/replay.sha256) covers 2,518,828 uncompressed bytes from 36 fits and 2,232 readouts. The two recovery and scheduling tests passed on both architectures.
