# Averaging Frozen Targets at Equal Mean Age

**Both tasks stopped at the screen.** With the same input age at every update and uniform inference, averaging three target inputs changed mean return by −0.000312 on Recovery and +0.000706 on Throughput relative to the delayed midpoint. Neither met the [registered criteria](protocol.md#development-stop). Keep hard copies configurable. These results leave open the performance of immediate targets and other learning rates.

## What Changed

The [protocol](protocol.md) fixes one visible action per state while allowing every legal action in Double DQN backups and greedy deployment. We used the [Burn CPU plan](../../../../../burn/bench/q_control/plan/cpu/decision.rs) in a private copy. We paired initialization, transitions, and observed actions across seven fits for each seed. The same trajectory supplied both budgets.

At equal replacement times, M installs a checkpoint seven steps old. S averages the current weights with the two snapshots seven and fourteen steps old. F takes the current weights alone. E averages only the endpoints. All four begin at step 28 and repeat every 14 steps. H28 copies the current weights every 28 steps, so it matches S in mean age **over the full trajectory**. Immediately before the last update at each readout, H28 has age 27 and S has mean age 20. See the [checks and interpretation](audit.md).

U uniformly averages nine **online** snapshots for inference. Stars denote [choices](../../../../measurements/samples.md) (`selected.tsv`) fixed on [64 development seeds](../../../../measurements/samples.md) (`development.tsv`) per task before screening. S, M, F, and H28 each had 16 candidate readouts. H* searched 64 choices across four delayed clocks. This gave H* more chances to find a good solution and to benefit from chance variation on development. P* chose among three planners fitted to the observed transitions. E used only U. Each method deploys one model or planner.

## Screen on Observed Starts

These are [exact policy returns](../../../../measurements/samples.md) (`policies.tsv`) on the 30 training starts, averaged over **128 new fits** per task. The screen has independent seeds and familiar states. The [admission decision](../../../../measurements/samples.md) (`admission.tsv`) left the unseen-state panels closed.

| Task | Steps | S with U | M with U | F with U | H28 with U | S* | H* | P* |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Recovery | 336 | 0.99455 | 0.99472 | 0.99495 | 0.99485 | 0.99487 | 0.99473 | 0.98719 |
| Recovery | 672 | 0.99690 | 0.99735 | 0.99802 | 0.99734 | 0.99820 | 0.99802 | 0.98719 |
| Throughput | 336 | 0.10839 | 0.10764 | 0.10736 | 0.10913 | 0.10724 | 0.10954 | 0.07406 |
| Throughput | 672 | 0.11210 | 0.11143 | 0.11204 | 0.11303 | 0.11221 | 0.11322 | 0.07499 |

Pooling the two horizon differences within each fit gives standard errors of 0.000241 and 0.000394 for S versus M with U. Recovery fell against all three main controls. Throughput fell by 0.000836 against H28 with U. Its gain over M fell short of the 0.000894 threshold. Both tasks missed the mean filter even before considering severe losses.

The [paired changes](../../../../measurements/samples.md) (`screen.tsv`) count a severe loss at or below −0.025. Against M with U, S had zero then two severe losses on Recovery and one at each horizon on Throughput. Its severe gains numbered zero, zero, three, and zero respectively. Against H28 on Throughput, S had four then three severe losses and only one then zero severe gains. Both tasks therefore missed the separate [tail diagnostic](audit.md). S* beat P* in mean return in all four cells but lost severely on 31, 25, 13, and 9 of 128 fits. The worst paired fall against P* on short Recovery was 0.144. These descriptive screens cannot establish population safety or absence of benefit.

[Training records](../../../../measurements/samples.md) (`fits.tsv`) show that 63.9% to 69.4% of live backups used unobserved successor actions across screen cells. Each fit contributes 20 live backups per update. The policy table uses the fraction of the 30 deployed actions outside the training mask. Pair agreement and top-gap error use neural scores only. A dash denotes unavailable planner scores.

The [exploratory follow-up](post/README.md) isolates the two existing training lengths, changes only the inference rule, and examines a few observed gradients. These results did not influence selection.

## Cost and Checks

Development and screening used 2,688 neural fits. They shared 7,741,440 distinct training observations, processing 54,190,080 optimizer rows. Development alone used another 7,741,440 evaluation samples. The [protocol](protocol.md#costs-and-reproduction) counts candidate policies. At one horizon a fixed neural deployment needs one pass over 30 starts. Development used 97 such passes per seed and horizon, the screen ten. The local and quadratic planners share 90 action backups. Pooling adds 18. Each table performs 30 action selections. The plans at the two horizons reuse the cumulative counts.

An inference accumulator costs 1,816 bytes for 227 doubles. The final neural weights occupy 908 bytes in single precision. S and E each use an additional 1,816 bytes during training, M adds 908. The comparison harness can hold up to fourteen inference accumulators per clock because horizons overlap. These are parameter payloads. Runner buffers, allocator overhead, and replay are additional.

[Instrumented times](../../../../measurements/samples.md) (`costs.tsv`) cover two single-threaded workers on [HW8](../../../../measurements/hardware.md), glibc 2.39 and Python 3.12.3. Screen medians for the 672-step optimizer ranged around 5.7 ms per fit. S spent a median 71 µs on target updates and F spent 58 µs. Clocks for optimizer, target updates, exports, and capture accumulate through each horizon. Averaging and prediction clocks refer to the specified window. Exports use the union of 15 dates and read both networks. The setup clock covers generation, scheduling, and planning for the full trajectory. Nested clocks overlap. Costs describe this instrumented experiment only.

| Phase | Collection Seconds | Worker CPU Seconds | Coordinator CPU Seconds | Largest Child KiB |
| --- | ---: | ---: | ---: | ---: |
| Development | 6.253 | 9.628 | 2.605 | 36,412 |
| Screen | 9.991 | 17.705 | 1.920 | 29,052 |

The coordinator compresses outputs. The high-water mark describes a single child. The complete first development review took 47.90 s including 19.28 s for balanced labels and 2.41 s to score policies. A second review processed both stages in parallel in 48.72 s, using 89.42 CPU seconds. Screen policy scoring took 1.79 s of that work. Setup, transfer, and compilation are separate. The private release build reused dependencies and took 302 s with one build job and Rust 1.101.0. No custom Rust flags were set. We replaced local diagnostic paths in the transported test binary with equal-length neutral identifiers before testing and [recording its digest](worker.sha256).

Every archive check regenerates every mask, outcome, planner policy, and backup support count. On the first fit of each task in each stage it checks retained target arithmetic and scalar forecasts, plus all 20 backup decisions at 19 following steps per clock. H28 alone has a full standard fit as a separate reference. In-process checkpoint tests carry both optimizer moments and target history, with the same prepared replay. See [audit limits](audit.md).

## Reproduce

From the project root use Python 3.11 or newer on Linux. The small tests need no archive or Cargo dependencies. Full record review requires all six files in the [record list](records.sha256). Place them in the restored records directory or set `r` to its location.

```sh
g=crates/bench/compare/compute/history/lag
r="$g/records"
python3 -BS "$g/test_lag.py"
python3 -BS "$g/recheck.py" --records "$r" | diff -u "$g/admission.tsv" -
python3 -BS "$g/post/follow.py" --records "$r" | diff -u "$g/post/history.tsv" -
```

For independent retraining use the matching [source](source.sha256) and [Rust inputs](rust.sha256) with dependencies cached for offline Cargo. The [seed commitments](seeds.sha256) open only development and screening. The following commands train from source with no archived records. The retrained review checks every deterministic table and the [full observation digests](observations.sha256). Timing and binary identity can differ. Different arithmetic on other CPU targets can change decisions and fail this strict comparison.

```sh
g=crates/bench/compare/compute/history/lag
mkdir -p archives/lab
w=$(mktemp -d archives/lab/lag.XXXXXXXX)
export CARGO_TARGET_DIR="$PWD/$w/target" CARGO_BUILD_JOBS=1
python3 -BS "$g/build.py" "$w/build"
"$w/build/worker" lag:: --test-threads=1
python3 -BS "$g/drive.py" "$w/build" --workers 2 --records "$w/records" --retrained
python3 -BS "$g/recheck.py" --records "$w/records" --retrained
```
