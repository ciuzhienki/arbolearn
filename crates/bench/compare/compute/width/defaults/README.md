# The Search Default on Fresh Othello Endgames

## Design

We paired every method on the same random positions with 11 empty squares and valued the first move under optimal continuation. Read [the design](protocol.md) and the [shared search definitions](method.rs) for the measurements, corrections, and stopping rules. The [control tasks](../controls/) supply the wide menus and an independent transfer candidate. This game measures a narrow part of that evidence. It can distinguish cap two or four from full coverage. It cannot separate caps 16 and 32 here.

- T16 uses the library's Sequential Halving, Tracking, and Standardized settings under deterministic play. Training noise stays off for every method. T0 applies Tracking at the root too. Ta is the existing adaptive width rule. G16 changes the value transform. R, U, V, P, and Q vary the interior allocator.
- Z takes the prior recommendation with seeded tie resolution. F distributes the visit budget across independent continuations and reads out sample means with a prior tie break. The first sample at a child is shared with the tree. This flat allocation is a strong comparator under this rollout model.
- Uniform has flat weights. Informed pays for a one-step corner and mobility heuristic at each menu. Both share the board-keyed continuation values. Payoffs range from -1 to 1 in the original mover's coordinates.

[Development and validation](../../../../measurements/samples.md) (`ranking.tsv`) used 512 boards each. Local kept T16 with Uniform at 32 and chose U16 at 128, Q2 with Informed at 32, and P4 at 128. The four cells together gained 0.0210 on validation at 81.26% of the default's time. The common Global winner was T16. We exchanged [selection hashes](../../../../measurements/samples.md) (`transfer.tsv`) before examining blind results and took Q32 unchanged from the control tasks. [The screen](../../../../measurements/samples.md) (`screen.tsv`) extended Local and Transfer to 4,096 boards in each of two independent panels. The Global analysis used only the first 512 of each. [Repeated names](../../../../measurements/samples.md) (`aliases.tsv`) retained their places in all 90 corrections. No sample size was chosen using test results.

## Decision

Keep T16 as the common play rule. No candidate met all [three gates](../../../../measurements/samples.md) (`gates.tsv`). The strongest leads on this task were narrow PUCT searches with the stronger prior. Their gains shrank on fresh boards, and too often a changed decision turned a win into a loss.

The [paired results](../../../../measurements/samples.md) (`paired.tsv`) below are for the extended comparisons against T16. Each row uses 8,192 boards. The overall gain averages four changes on each board before inference. Intervals are descriptive paired normal 95% intervals. The last column is the simultaneous one-sided lower limit from the protocol's bounded mixture.

| Policy | Prior | Visits | Choice | Gain | Interval | Lower |
| --- | --- | ---: | --- | ---: | --- | ---: |
| Local | Uniform | 32 | T16 | 0 | [0, 0] | -0.00565 |
| Local | Uniform | 128 | U16 | -0.00061 | [-0.00778, 0.00656] | -0.01661 |
| Local | Informed | 32 | Q2 | 0.01208 | [0.00340, 0.02077] | -0.00698 |
| Local | Informed | 128 | P4 | 0.01099 | [0.00293, 0.01904] | -0.00664 |
| Local | Both | Both | Selected by cell | 0.00562 | [0.00209, 0.00914] | -0.00264 |
| Transfer | Both | Both | Q32 | 0.00256 | [-0.00094, 0.00607] | -0.00567 |

U16 lost its validation gain and changed sign across panels. Its lower limit against F also fell just below the allowed -0.01, at -0.01011. In both Informed cells, Local passed the -0.01 return margin against both controls and saved time. The corrected lower limits still admit a loss. Transfer cleared the return margin in Uniform at 128 and Informed at 32 only. The numerical bound for a structural duplicate remains conservative. Its actual difference is zero by construction.

### Harm among Changed Decisions

Every distinct comparison passed the full-population severe harm limit but failed the two conditional limits. See [all counts and one-sided bounds](../../../../measurements/samples.md) (`harm.tsv`). Severe harm means turning a T16 win into a loss. The reverse column counts the opposite event. Entries use the same harm count with three different denominators. Many changed actions leave the exact result unchanged.

| Local Rule | Wins Lost | Reverse | Per Board | Among Move Changes | Among Payoff Changes |
| --- | ---: | ---: | ---: | ---: | ---: |
| U16 | 101 | 93 | 101/8192 | 101/1456 | 101/317 |
| Q2 | 126 | 165 | 126/8192 | 126/2376 | 126/446 |
| P4 | 100 | 142 | 100/8192 | 100/2612 | 100/408 |

For P4 the observed fraction among changed moves was 3.83%, but its adjusted upper limit was 5.21%. This failed to establish the 5% protection. The observed fraction among changed payoffs was already 24.51%. In panel A at board 15, P4 chose square 38 for a loss and T16 chose 1 for a win. At board 34, P4 chose 60 for a win while T16 chose 42 for a loss. [The cases](../../../../measurements/samples.md) (`cases.tsv`) use zero-based indices and the first tie for each extreme. Structural duplicates have no conditional denominator. Only their identity can establish zero harm.

### What Changes the Decision?

[Prior-only play](../../../../measurements/samples.md) (`prior.tsv`) improved by 0.22266 with Informed, with a one-sided 95% lower limit of 0.15679. The stronger-prior label refers to this population. [The grid](../../../../measurements/samples.md) (`grid.tsv`) uses the same 1,024 short-panel boards for all methods. These component gains against T16 are exploratory.

| Change | Uniform 32 | Uniform 128 | Informed 32 | Informed 128 |
| --- | ---: | ---: | ---: | ---: |
| T0 | -0.0098 | -0.0039 | 0.0146 | -0.0068 |
| T2 | -0.0791 | -0.1133 | 0.0068 | -0.0166 |
| T4 | -0.0342 | -0.0566 | 0.0146 | 0.0156 |
| Ta | -0.0020 | 0 | 0.0029 | 0 |
| R16 | -0.0254 | -0.0098 | 0.0010 | -0.0127 |
| U16 | 0.0020 | 0.0088 | 0.0059 | -0.0137 |
| V16 | 0.0078 | 0.0254 | 0.0059 | -0.0107 |
| P16 | -0.0049 | -0.0010 | -0.0195 | -0.0078 |
| Q16 | -0.0127 | 0.0078 | 0.0078 | -0.0186 |
| G16 | -0.0244 | -0.0508 | -0.0010 | -0.0322 |
| F | -0.0430 | 0.0078 | -0.0898 | -0.0527 |
| Z | -0.1885 | -0.2441 | -0.0518 | -0.0957 |

Trimming to four candidates changed sign with the prior. At 32 visits it dropped all optimal actions on 74 of 1,024 Uniform boards and on 12 Informed boards. At 128 visits Ta covers the same legal set as T16 by definition. Regularized and the alternative value transform showed no consistent advantage. Both selected PUCT methods change width and allocation together, so the extended comparison cannot assign the gain to either change alone.

[The full comparisons](../../../../measurements/samples.md) (`measured.tsv`) separate coverage from final choice. Q2 sampled an optimal action on 7,811 boards and played one on 7,502. T16 covered all 8,192 and played one on 7,445. Q2 lost 0.07385 from missed coverage and 0.06384 in selection within its visited set. T16 lost 0.14978 entirely in selection. P4 missed all optimal moves on 75 boards but gained 56 final hits over T16. Counts for Z have no visited-set interpretation and appear as dashes. F covered every action, yet at 128 visits with Informed it averaged 0.09863 versus 0.15417 for T16. F also took only 72.65 microseconds versus 231.35. The comparison fixes visits without equalizing wall time.

### Where the Severe Losses Occurred

This [post hoc diagnostic](../../../../measurements/samples.md) (`explain.tsv`) partitions the lost wins by the best exact payoff among actions the candidate actually visited. An independent solver supplied these payoffs after the decision. The tree may have sampled a winning action without recognizing it.

| Candidate | Reference | Boards | Lost Wins | Loss Best | Draw Best | Win Best |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Q2 | T16 | 8,192 | 126 | 71 | 2 | 53 |
| P4 | T16 | 8,192 | 100 | 15 | 1 | 84 |
| Q2 | Q16 | 8,192 | 126 | 76 | 3 | 47 |
| P4 | P16 | 1,024 | 6 | 2 | 0 | 4 |

P4 already visited a winning move in 43 of 51 severe losses in panel A and 41 of 49 in B. These 84 choices cannot be explained by missing every winning move. They could reflect too little evidence, poor value estimates, or a faulty final ranking. Test these possibilities on fresh boards by keeping the same tree and comparing its recommendation with the best visited mean value and the most visited action. Record the value gaps and visits before consulting exact labels. The current records lack those statistics, so they cannot establish that a new readout would fix the errors.

Q2 had less room for a readout change. Every visited action lost on 71 boards. A draw as the best visited action splits the two lost points evenly between coverage and choice. The last two rows hold the interior rule fixed. Q16 shares Transfer's full observations. P16 uses only the common grid because the extension contains P16 only when P4 already covers the legal menu. Counting those aliases alone would favor agreement. In the diagnostic file, gain is a sum over all boards. Missed and within are lost points on severe cases only.

## Cost and Limits

Local spent 81.17% and Transfer 82.29% of total T16 time summed across all boards and cells. These descriptive totals overweight long calls. The decision used [separate cell and panel ratios](../../../../measurements/samples.md) (`cost.tsv`) and [paired time limits](../../../../measurements/samples.md) (`clock.tsv`). The limits at lags 8 and 16 agreed on every pass or failure. The timing test for savings passed for U16, Q2, P4, and all four Transfer comparisons. The structural duplicate gave Local no saving in Uniform at 32. At 128 with Informed, P4 averaged 176.58 microseconds and 116.83 evaluator calls, down from 231.35 and 123.60. The visit averages were 127.91 and 127.98. The elapsed difference thus includes substantial changes in work per visit.

We used one pinned CPU on [HW1](../../../../measurements/hardware.md) under Linux with glibc 2.43. No other experiment ran there during collection. Both blind panels ran back to back on CPU 2, with one-minute load averages of 0.22, 0.42, and 0.63 at the three boundaries. Method order was shuffled within each board. Normal approximations for extreme timing tails remain sensitive to longer host drift. Menu time includes a nested clock read and all prior calculations. We did not subtract that instrumentation.

[The physical ledger](../../../../measurements/samples.md) (`ledger.tsv`) counts each execution once. Z and F have no tree evaluator calls. Their explicit rows count a menu plus any flat rollouts. Each tree evaluator call covers one row, including the initial evaluation. Steps count rollout moves and F's first placements. Extra moves construct the heuristic. Tree traversal is included in elapsed time. Sum these costs separately. Do not add the repeated controls or aliases from the comparison tables.

| Panels | Decisions | Visit Cap | Visits | Rows | Tree Calls | Decision Seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Development and validation | 123,884 | 9,746,880 | 9,742,806 | 9,544,269 | 9,210,445 | 15.400 |
| Two blind panels | 231,459 | 18,701,024 | 18,698,130 | 18,358,674 | 15,702,418 | 26.349 |

Proof stops left 6,968 visits unused. [Drawing and labeling](../../../../measurements/samples.md) (`work.tsv`) took 0.027 and 1.774 seconds separately. The decisions included 55,775,801 one-step prior moves. There was no fitted prior or training run. The ledger excludes compilation, compression, selection, synthetic tests, and independent verification. The exact solver serves only as an offline judge. This endgame result leaves open whether a solver would be the best way to play.

## Reproduce

Run the following commands from the repository root with a complete workspace checkout. Cargo needs the example files declared by workspace members, including those under crates/validation. Use the [recorded toolchain](../../../../measurements/samples.md) (`tools.tsv`) for closest reproduction. Python requires only the standard library. The ordinary checks need no measured records. First export the measured source revision into a new directory. This restores the exact halving implementation before the later opening optimization and leaves the checkout untouched. Continue in that exported directory for both review modes.

~~~sh
set -eu
here=bench/compare/compute/width/defaults
mkdir -p archives/lab
work=$(mktemp -d "$PWD/archives/lab/default-replay.XXXXXXXX")
python3 -BS scripts/measurements.py sources --study compute-defaults --output "$work/source"
cd "$work/source"
python3 -BS -m unittest discover -s "$here"
python3 -BS "$here/build.py" --work "$work" --check
python3 -BS "$here/guard.py"
~~~

For a full archive review, set `records` to the absolute path of the directory containing the four original compressed panels. Missing data fails the command. This repeats selection, checks external and local locks, replays all board paths with an independent solver, and recalculates all 14 result tables. The second command checks the separate post hoc breakdown.

~~~sh
python3 -BS "$here/review.py" --source --work "$work" --records "$records"
python3 -BS "$here/explain.py" --source --records "$records"
~~~

A new run needs no archive. The [revealed salts](../../../../measurements/samples.md) (`seeds.json`) match the [original commitments](../../../../measurements/samples.md) (`commitments.json`). The published training and extension decisions retain the host's original time ratios. Use Bash for the pipeline below.

~~~bash
set -euo pipefail
python3 -BS "$here/build.py" --work "$work"
mkdir "$work/new"
for p in dev validation blind-a blind-b
do
  python3 -BS "$here/stage.py" --source --records "$work/new" --jobs "$p" |
    "$work/defaults" | gzip -n -6 > "$work/new/$p.tsv.gz"
done
python3 -BS "$here/review.py" --source --work "$work" --fresh "$work/new"
~~~

The fresh check compares [decision hashes](../../../../measurements/samples.md) (`decisions.tsv`) with only the last two clock fields removed from each line. For a short processor check use `--prefix DIR` on a directory with the first 32 complete boards of each panel. Both checks independently solve all scored actions in their input. They make no claim about matching timing. Use `build.py --arm` with `--work`, the AArch64 Rust target, and Zig for the original cross-build. Executable bytes can vary with the build path.

We checked [all 9,216 roots](../../../../measurements/samples.md) (`overlap.tsv`) for duplicate board masks and observed none. A separate x86-64 build in a clean source subset with Python 3.12.12 replayed all four panels. All 364,559 lines, including 355,343 decisions, matched after dropping the two timing columns. The second solver confirmed all 64,290 labels on both runs. Python 3.12.12 also reproduced the original 14 tables with the original clocks. The [source](source.sha256), [selection](selection.sha256), and [transfer](blind.sha256) locks precede the test runs. We fixed the [analysis programs](analysis.sha256) after collection and before inspecting test results. The [compressed hashes](records.sha256) identify the original records. None of these local commitments has independent time attestation.
