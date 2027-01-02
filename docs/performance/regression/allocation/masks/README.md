# Checking Prior Weights on CPU

A dense shortcut reduced the median cost of scanning ordinary positive rows by 59% to 68% across three CPUs. Its advantage disappeared when a mask near the end of the row forced the scanner to start again. Scan 98 kept the sum across masks and improved both game workloads on all three machines. The [full search comparison](full.md) also includes model calls, writing the tree, selection, and backup. The timings below cover the prior scan alone.

## Three Changes to the Same Loop

The [control](../../../../../crates/device/bench/masks/control.rs) validates each slot and updates the legal count, the position after the last legal action, the peak, and the total mass. Every candidate sums legal weights in their original order.

- [Scan 97](../../../../../crates/device/bench/masks/97.patch) adds weights until the first negative slot. It restarts the full scan on a mask, a zero sum or a sum outside the safe range. On AMD, masking only the final action raised P50 by 22% to 49% across the six widths.
- [Scan 98](../../../../../crates/device/bench/masks/98.patch) checks for the mask sentinel only when `w >= 0` is false. This rejects NaNs and all negative values except `-1`. It consults the peak only when the sum leaves the scale uncertain. An infinite sum can come from finite inputs. The peak distinguishes overflow from an invalid positive infinity.
- [Scan 99](../../../../../crates/device/bench/masks/99.patch) uses the same mask check and keeps the peak in the main loop, testing it for infinity once at the end. This avoids a separate pass for unusual weights.

For width `A > 0`, a positive sum in `[2 A × MIN_POSITIVE, MAX / (2 A)]` guarantees a scale of one. A sum of nonnegative terms bounds each addend. At most 2³¹ additions in binary64 cannot double the sum of all-subnormal weights, even with upward rounding at every step. The lower bound therefore ensures a normal weight. Outside these bounds, scan 98 follows the control's peak test and sums the scaled terms again when required. Zero mass takes the uniform decision fallback. A chance row with legal actions requires positive mass.

## Game Positions and Masks

The [probe](../../../../../crates/device/bench/masks/probe.rs) uses seed 20261227 and the repository's game implementations. Uniformly random legal play generated 550 rows in 64 games of [tic-tac-toe](../../../../../src/_testing/tictactoe.rs) and 506 rows in eight games of [Othello](../../../../../src/_testing/othello.rs). Each game includes the terminal position. The action masks covered 44.9% and 87.5% of slots, respectively. Othello includes a pass action. Each legal action has weight one.

Each cell gives **P50/P95** candidate time divided by control time. A ratio below one favors the candidate. Dense covers six synthetic widths of 2, 5, 17, 65, 129 and 1,021. Masked covers 24 cases at those widths with the first slot, last slot, second half, or every seventh slot masked. We take the median across cases in each group. Faster and Slower count significant changes out of all 62 cases for each metric, including the stress cases below.

| CPU | Scan | Tic-Tac-Toe | Othello | Dense | Masked | Faster | Slower |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Arm | 97 | 0.738/0.713 | 0.975/0.950 | 0.374/0.380 | 0.928/0.928 | 27/26 | 33/27 |
| Arm | 98 | 0.516/0.508 | 0.682/0.664 | 0.587/0.583 | 0.576/0.578 | 60/58 | 0/0 |
| Arm | 99 | 0.683/0.642 | 0.958/0.929 | 0.782/0.790 | 0.811/0.819 | 52/52 | 10/8 |
| AMD | 97 | 0.997/1.046 | 1.093/1.109 | 0.414/0.390 | 1.116/1.171 | 11/8 | 35/25 |
| AMD | 98 | 0.647/0.644 | 0.944/0.939 | 0.467/0.440 | 0.470/0.446 | 53/50 | 4/1 |
| AMD | 99 | 0.617/0.621 | 0.916/0.943 | 0.550/0.533 | 0.548/0.562 | 57/51 | 0/0 |
| Intel | 97 | 1.006/1.062 | 0.977/0.971 | 0.324/0.314 | 1.127/1.102 | 18/12 | 34/26 |
| Intel | 98 | 0.676/0.629 | 0.781/0.801 | 0.360/0.368 | 0.439/0.449 | 58/54 | 2/1 |
| Intel | 99 | 0.717/0.724 | 0.833/0.843 | 0.775/0.758 | 0.743/0.730 | 52/47 | 0/0 |

## Zero and Extreme Weights

Terminal means every action is masked. Zero means all actions are legal with zero weight. Tiny uses positive subnormal weights. Huge includes the largest finite binary64 value. Mixed cycles through terminal, zero, partially masked, and dense rows. The cycles can be incomplete because the probe bounds the work per sweep.

| CPU | Scan | Mixed | Terminal | Zero | Tiny | Huge |
| --- | --- | --- | --- | --- | --- | --- |
| Arm | 97 | 0.819/0.823 | 1.351/1.344 | 1.118/1.157 | 1.092/1.079 | 1.078/1.073 |
| Arm | 98 | 0.613/0.618 | 0.943/0.942 | 0.584/0.576 | 0.838/0.835 | 0.819/0.817 |
| Arm | 99 | 0.792/0.792 | 1.244/1.249 | 0.750/0.757 | 0.878/0.864 | 0.846/0.846 |
| AMD | 97 | 0.976/0.914 | 1.064/1.113 | 1.411/1.369 | 1.134/1.135 | 1.259/1.237 |
| AMD | 98 | 0.500/0.504 | 0.992/0.967 | 0.459/0.425 | 0.992/0.946 | 0.796/0.743 |
| AMD | 99 | 0.592/0.596 | 0.977/0.967 | 0.530/0.577 | 0.913/0.889 | 0.755/0.763 |
| Intel | 97 | 0.928/0.943 | 0.935/0.968 | 1.289/1.248 | 1.017/1.014 | 1.197/1.187 |
| Intel | 98 | 0.453/0.455 | 0.833/0.852 | 0.357/0.366 | 0.979/0.985 | 0.737/0.711 |
| Intel | 99 | 0.723/0.683 | 0.825/0.862 | 0.763/0.671 | 0.992/0.986 | 0.847/0.815 |

The group medians hide some losses. At width two with huge weights, scan 98 needed the extra pass and the P50/P95 ratios were 1.180/1.221 on AMD and 1.118/1.080 on Intel. AMD also showed a 9.5% P50 increase on width-two terminal rows. The other significant P50 increases for 98 were 1.9% to 2.4% on tiny weights. Scan 99 avoided significant losses on both x86 hosts, but increased the Arm median for terminal rows by 24%.

## Measurement and Correctness

We ran Rust 1.100.1 on 27 December 2026 UTC, pinning one logical CPU on each of [HW1](../../../../../crates/bench/measurements/hardware.md), [HW2](../../../../../crates/bench/measurements/hardware.md), and [HW7](../../../../../crates/bench/measurements/hardware.md). Every variant ran in a separate binary with its own copy of the control. The runs compare each variant to its paired control. Cross-machine and cross-binary differences can include load and code layout effects.

Each binary checked 3,528 boundary rows and all 5,316 workload rows before timing. Both decision and chance scans agreed bit for bit on validity, support, scale, mass and the end of the legal span. On valid rows we also compared normalized priors at binary64 and after conversion to binary32. Workload fingerprints matched on all nine runs. The timing loop measures decision scans in batches, with generation and correctness checks outside the timer.

Each case has 16 paired blocks in shuffled case order. Execution order alternates between control first and candidate first. Within a pair each arm makes 41 calls with equal work. Divide the 21st and 39th ordered durations by their control counterparts and take the median of the 16 ratios for each statistic. The exploratory two-sided sign tests use Holm correction at 0.05 over 124 comparisons per binary. Ties count against both directions. This differs from the [one-sided regression gate](../../../regression.md#how-the-gate-decides).

## Check the Current Scan

On Linux, choose an available logical CPU in place of 3. The [runner](../../../../../crates/device/bench/masks/run.sh) uses Bash, `taskset`, and `rustc` with edition 2024 support. For a quick correctness check it compiles the [current kernel](../../../../../crates/device/src/kernel/prior.rs) and the archived control together. This path uses debug assertions to compare both data fingerprints against the original runs and skips timing. It needs neither Python nor Cargo.

```bash
work=$(mktemp -d)
bash crates/device/bench/masks/run.sh 3 "$work/check" --check
```

For a timed comparison of the current code, keep the live source snapshot with the results. The reader checks its digest against the run log. A compiler can merge identical functions, so use a run of equivalent code only to check correctness. The compiler can also change the layout of surrounding code in a full search.

```bash
bash crates/device/bench/masks/run.sh 3 "$work/live" --live
python3 -BS docs/performance/regression/allocation/masks/replay.py --raw "$work/live"
```

## Reproduce the Three Comparisons

The [Arm](../../../../../crates/bench/measurements/samples.md) (`arm.csv`), [AMD](../../../../../crates/bench/measurements/samples.md) (`amd.csv`) and [Intel](../../../../../crates/bench/measurements/samples.md) (`intel.csv`) snapshots keep each case's two median ratios and the counts of faster and slower blocks. The [reader](replay.py) checks the combined digest, reconstructs the tests, and prints both tables. The individual call times stay in the local run directory.

```bash
reader=docs/performance/regression/allocation/masks/replay.py
python3 -BS "$reader"
```

Timed runs use `sha256sum`. To rerun the three comparisons together, install GNU `patch` as well. The runner copies the game and random number modules from this checkout and builds each candidate from the archived control. The scanner snapshots omit the unit tests, which the timing binaries exclude. Only comments changed in the remaining scanner code. The probe adds fingerprint assertions for the quick check.

```bash
work=$(mktemp -d)
bash crates/device/bench/masks/run.sh 3 "$work/run"
python3 -BS "$reader" --raw "$work/run" --csv "$work/summary.csv"
```
