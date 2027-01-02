# When a Single Winner Suffices for Later Sweeps

Use [`Mdp::value_iteration`](../../../../../../../src/rl/mdp/_lookahead.rs) for a complete synchronous maximization. The default now checks whether it can safely drop losing actions for the rest of this solve. On fitted inventory this reduced the median time from 3.95 to 0.33 ms on Arm and from 6.32 to 0.55 ms on x86-64. These are warm CPU times on the two [test machines](../../../../../measurements/hardware.md). Models, tolerances, stopping rules, and output checks were identical. The [full matrix](matrix.md) separates each panel, comparator, and workload.

| Choose | Behavior | Additional Storage for Screening on These Machines |
|---|---|---:|
| `value_iteration` | Prove a winner for all later checks on eligible discounted models | Up to 48 bytes/state with a table-size cap |
| `dense_value_iteration` | Evaluate every action on every check | None |
| `screened_value_iteration` | Recheck the bound at every step, including at discount one | Up to 48 bytes/state |

All three use the first maximum, start at zero, and return the same continuation, accepted count, actions, and residual. No value is cached across solves. The fixed dense method uses a simpler scan than the former production implementation. Tree search, general decision rules, and finite-horizon lookahead keep their own execution paths.

## Decision and Limits

The [two earlier attempts](../default/README.md) at enabling one-step screening automatically missed their gates. A different [proof](proof.md) uses changes in values within sets of states with a common successor class. Large shifts shared by the whole class cancel from action comparisons. The bound covers **every subsequent computed check**, even if the solver stops before convergence. It includes rounding error and keeps all scores finite, including those omitted. The solver recomputes the selected action's score from the current continuation in the original order. An unproved row retains a full scan.

After ten accepted sweeps, require more updates available, 0 < γ < 1, the latest residual times γ above tolerance, at least four action slots, and more stochastic actions than states. Inspect the outcome table once. With terminals or varying discounts, use a global range including zero. Decline the extra allocation above an eighth of the model payload or on reservation failure. Retry the proof at doubling depths on unresolved rows. Between attempts, skip rivals only when at least one score per state on average can be spared. These rules control cost. Only the strict margin authorizes skipping a score. See the [development probe](development.md), [implementation](../../../../../../../crates/mdp/src/solve/_fixed.rs), and [counterexamples](../../../../../../../crates/mdp/src/solve/_fixed/_tests.rs).

### Four Main Applications and Three Challenges

Each interval of medians below spans the two CPUs and both main panels, or both CPUs for an independent case. The largest upper endpoint covers both comparisons with full scans. The last column gives the median fraction of scores skipped where work counts are available. Ratios below one favor the new default. D is the previous production solver. Full is the average of two calls to the new dense path. Cost includes setup, optional allocation, failed attempts, final check, and destruction. Times exclude initial model construction, warming, the separate work counters, and reference calculations.

| Application | Automatic / D | Automatic / Full | Largest Upper Endpoint | Median Scores Saved |
|---|---:|---:|---:|---:|
| Stock | 0.0827 to 0.0884 | 0.0820 to 0.0868 | 0.0910 | 91.62% |
| Cycle | 0.3908 to 0.3981 | 0.4042 to 0.4106 | 0.4113 | 63.89% |
| Queue | 0.1798 to 0.2230 | 0.1772 to 0.2197 | 0.2247 | 79.01% |
| Overhaul | 0.2372 to 0.2414 | 0.2347 to 0.2388 | 0.2533 | 76.94% |
| Radio | 0.3600 to 0.3722 | 0.3601 to 0.3680 | 0.3745 | Uncounted |
| Vent | 0.1701 to 0.1870 | 0.1646 to 0.1801 | 0.1877 | Uncounted |
| Lease | 0.9994 to 1.0021 | 1.0100 to 1.0105 | 1.0128 | Uncounted |

The four designated applications beat both controls in every ten-group block. Radio passed the required independent application gate. Vent added a new periodic model. All 40 vent policies had zero improvement under exact rational policy evaluation. The maximum bound on absolute value error was 8.43 × 10⁻⁹. The within-shift span after ten updates was at most 1.26 × 10⁻⁷ while the global span always exceeded 2.04. Lease forced 163,040 changes of the preferred payment across horizons. Both parities passed and the largest absolute errors in the values and residual were below 5.26 × 10⁻¹⁴. Automatic screening added about 1% against the new dense path there.

**Keep the explicit method available.** Its one-step proof is useful when an all-future proof is too conservative. On Outlier the automatic proof inspected every model and saved no scores. It took 7.03 to 7.64 times as long as explicit screening at the panel medians. The lower bounds for automatic / explicit also exceeded one on both machines in every panel for Cutoff, Even, Fresh, Lake, Narrow, Overhaul, Sparse, Ties, and Variable, and in the independent panel for Locate, Radio, and Route. Prefer a measured fixed choice on a recurring workload. No timing comparison with a different stopping criterion is implied. The [prior work](proof.md#prior-work-and-the-contract) and the [original one-step trial](../README.md) describe those distinctions.

### Tail Risk and Independence

The [main protocol](protocol.md) froze two 50-group panels of 24 cases. A separate [challenge](blind/protocol.md) used 40 groups of eight cases with two new dynamics. The same seed appears on both CPUs and across tasks, with one observation per case and group from nine paired forward and reverse orders. No trial was dropped for its time. Nine main tasks have one distinct size and result signature each. These repeated clocks add no evidence about a wider population of models. The seed commitments have no external custodian.

| Panel and CPU | Groups ≥1.10 vs D | Worst | Order Pairs ≥1.10 | Worst | Single Orders ≥1.10 | Worst |
|---|---:|---:|---:|---:|---:|---:|
| Main HW1 | 0 / 2,400 | 1.024 | 1 / 21,600 | 1.157 | 3 / 43,200 | 1.367 |
| Main HW4 | 1 / 2,400 | 1.116 | 209 / 21,600 | 1.701 | 437 / 43,200 | 2.107 |
| Challenge HW1 | 0 / 320 | 1.030 | 0 / 2,880 | 1.086 | 1 / 5,760 | 1.188 |
| Challenge HW4 | 0 / 320 | 1.034 | 133 / 2,880 | 1.671 | 205 / 5,760 | 1.919 |

The sole slow group was HW4, panel B, Outlier 32. Five of its nine pairs reached 1.10. Its median duplicate ratio was 0.999974. The duplicate intervals excluded one on HW1 A/Ties and B/Overhaul and HW4 B/Early. All three endpoints stayed within 1% of one. None excluded one in the challenge. Rounding up to four decimal places, the largest upper endpoints against either dense control were 1.0131 and 1.0356 in the main panels, 1.0121 and 1.0129 on the challenge. Those endpoints describe medians. Individual calls can be much slower.

Under independent stable groups the union bounds for two-sided intervals are 0.034643 across 384 main intervals at ranks 12 and 39 and 0.043492 across 64 challenge intervals at ranks 10 and 31. The combined bound is 0.078134. An additional **post hoc** check widened only the challenge ranks to 9 and 32. This gives a combined bound of 0.046302 and the same decisions. Clocks can be serially dependent. Workers ran on pinned CPUs. Other cores on HW4 also handled compilation and functional tests during part of the run. Time ratios are conditional on those systems.

### Rejected Arithmetic Change

The [separate test](zero/README.md) reused six earlier cases. Skipping the fused increment for zero with sufficient slack saved time on Edge on HW4, with median 0.549 and upper endpoint 0.555 vs the original explicit method. HW1 gave 0.995 and 1.016. The condition required an upper endpoint below 0.90 on both. Retain the original operation. The repetition cost 25.62 s on HW1 and 43.88 s on HW4. This comparison preceded both final clocks and the rejected change is absent from the default and explicit paths.

## Reproduction

Run the historical commands below from a [copy made before the crate split](../../../../../measurements/README.md#test-data). The current solver lives in [its own crate](../../../../../../../crates/mdp/src/solve.rs). The [paired comparison](../../../../partition/README.md) measures the change.

Use Rust 1.101, Python with the standard library, Git, and a fresh directory. One pinned core per host suffices. The recorded dual build took 108.53 s elapsed. The binaries use the [same source inventory](protocol.md#registration-after-the-separate-check). The historical compiler input is reconstructed only inside the scratch directory. Both hosts passed directed checks and 4,032 differential solves with all four implementations against a public-score oracle. A rebuild from the integrated source reproduced both x86-64 binaries byte for byte.

```bash
set -eu
d=crates/bench/compare/compute/width/screening/permanent
p=$(mktemp -d)
mkdir -p "$p/blind/packet/records" "$p/packet/records"
python3 -BS - "$p" <<'PY'
from pathlib import Path
import sys
p = Path(sys.argv[1])
(p / "north.seed").write_bytes(bytes.fromhex("2504b01842dbe80a265217c0ba473fe541998a822c5f3d38824c82e6a8c22e70"))
(p / "south.seed").write_bytes(bytes.fromhex("9086c0a12ee98d8058e7fd445fbca6b9c22a76132de8586950b858fda09e7454"))
(p / "blind/opening.hex").write_text("3dbb6d71c555582bee20f8bb766f293ab4a60de7b3b2236a254421de75a94ab9\n")
PY
python3 -BS "$d/confirm.py" "$p/north.seed" "$p/south.seed" > "$p/schedule"
python3 -BS "$d/blind/review.py" schedule --opening "$p/blind/opening.hex" > "$p/blind/schedule"
python3 -BS "$d/prepare.py" "$p/bin"
python3 -BS "$d/blind/stage.py" > "$p/blind/driver.rs"
rustc --edition=2024 -O -Cstrip=symbols "$p/blind/driver.rs" \
    --extern base="$p/bin/libarbolearn-base.rlib" \
    --extern prior="$p/bin/libarbolearn-prior.rlib" -o "$p/blind/worker"
"$p/bin/differential"
cpu=$(python3 -BS -c 'import os; print(min(os.sched_getaffinity(0)))')
case "$(uname -m)" in
    aarch64) out=packet/records/arm.tsv ;;
    x86_64) out=x86.tsv ;;
    *) exit 2 ;;
esac
taskset -c "$cpu" "$p/bin/clock" < "$p/schedule" > "$p/$out"
taskset -c "$cpu" "$p/blind/worker" < "$p/blind/schedule" > "$p/blind/$out"
```

Build natively on each host or pass `--arm-linker` to `prepare.py` with an installed Arm target and add the matching target and linker options to `rustc`. Collect both tables of each name into the same layout under `"$p"`. The [independent reader](audit.py) checks all three openings, the 140 unique group seeds, permutations, and exact ratios. It lists every slow group, pair, and order for all four contrasts in `slow.tsv`. The [numerical reader](blind/review.py) also solves every challenge independently.

```bash
python3 -BS "$d/confirm.py" "$p/north.seed" "$p/south.seed" \
    "$p/x86.tsv" "$p/packet/records/arm.tsv" > "$p/report.tsv"
python3 -BS "$d/blind/review.py" check "$p/blind/packet/records/arm.tsv" \
    "$p/blind/x86.tsv" --opening "$p/blind/opening.hex" --detail > "$p/blind/report"
python3 -BS "$d/audit.py" "$p" "$p/audited"
```

The main run used at most 110,592 additional bytes for 2,304 states. Child process RSS includes the reference models and timing controls. Keep original tables outside the source tree. SHA-256 includes timings and will change with a fresh clock.

| Worker | Elapsed Seconds | User + System Seconds | Peak KiB | Raw Table SHA-256 |
|---|---:|---:|---:|---|
| HW1 main | 906.53 | 906.33 | 28,616 | `a5da7247cdea9ebc80b3374634a6cf4eb841fb134b8b23eac0461e595ebcd74d` |
| HW4 main | 1,473.18 | 1,464.67 | 28,728 | `fd1d2ddaca281b348b2c7b71eb3853d639b0eff04abf0d2acdcb5771251a75e8` |
| HW1 challenge | 34.74 | 34.74 | 6,608 | `e429f1202238edcf9e24eef342b48bced8b02dc79cba12add72c37be08975340` |
| HW4 challenge | 59.26 | 58.98 | 3,628 | `d0b5b891f7fc1def73dbdb44849e5f4a84ddc7787b0ec76f17eb00059f7516d8` |
| HW1 zero | 25.62 | 25.61 | 6,608 | `0c93aecdafee4192217236359f5386c2945600958557c784e6336c5322cad8bc` |
| HW4 zero | 43.88 | 43.56 | 3,640 | `47461b0ae89dc19d3cfd61d7ff30a2ec27aaf5ec708ec64d9961b25904c5aa2a` |

The independent reader's canonical non-clock digests agree across hosts. They are `d225d7315dd98f0639f7de5be12e9e1df115c2c74b4c9e0a3393b5949e47ed4a` for the main trials and `1cf1636827e277623e4f70e558f80103b373b4bbf982ecb62ce6404a97f6a449` for the challenge. The 448-row interval file has digest `13808ceb02ca99e3717cca3cdf64c93cdd10c617bf60f7554af387029437c210`. Recompute the rounded matrix from `cells.tsv`, `groups.tsv`, and `details.txt` in the audit directory.

After auditing the original `mdp-screening` records in `"$p"`, compare the regenerated matrix with the published one. Fresh measurements have different timings.

```bash
python3 -BS "$d/matrix.py" "$p/audited" | cmp - "$d/matrix.md"
```
