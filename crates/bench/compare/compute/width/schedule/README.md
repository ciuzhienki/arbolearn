# Can a Longer Halving Schedule Improve a Short Search?

**Keep the current default.** A longer schedule improved mean payoff at the same visit limit in all twelve comparisons. Only five also met the work limit. With fewer visits, the longer schedule ran faster on one Arm machine. It improved mean payoff in three of four Othello settings and one of two exploratory Hex settings. All 18 comparisons exceeded the [registered limit on turning wins into losses](protocol.md#inference-and-limits).

## What Changed at the Same Visit Limit?

A larger declared budget can delay elimination even when the search stops at the same number of visits. For example, with six legal moves and 64 visits, the [nominal first round](../../../../../../src/alloc/_halving.rs) gives each move three visits. Declaring 96 visits gives each five. In either case we can stop after 64. Proofs may end play earlier. Different visits within the graph can also change the number of moves simulated in a rollout.

With only two legal moves there is no earlier round to extend. In a check after collection, all 1,825 such Othello positions had the same recommendation under the two schedules at each matched cap. All Hex positions had nine legal moves. The Hex comparison cannot establish how the effect varies with the number of legal moves.

We compared **Long** against **Native** at the full cap B, and **Trim** against **Short** at 15B/16. Both Long and Trim planned for 3B/2. Each ordinary control planned for its actual cap. We used optimal continuation to score moves on fresh random endgames, with two independent panels per task. The [groups](../../../../measurements/samples.md) (`groups.tsv`) had no repeated boards. Moves differed in exact payoff on 17,154 of 40,960 Othello positions with nine empty squares, 17,138 of 40,960 with ten, and 7,819 of 16,384 Hex positions. Hex on a five by five board with nine empty squares was an exploratory transfer test.

Each gain below is mean payoff under the longer schedule minus payoff under the corresponding ordinary schedule. The work columns give the **largest percentage increase in rollout steps across the two panels**. We required visits, evaluation rows, and rollout steps each to stay within 2% above the control on each panel. Only rollout steps exceeded that tolerance.

| Task | B | Long Gain | Long Extra Steps | Trim Gain | Trim Extra Steps |
| --- | ---: | ---: | ---: | ---: | ---: |
| Othello 9 | 32 | 0.01318 | 2.11% | 0.01143 | 2.21% |
| Othello 9 | 64 | 0.01069 | 2.04% | 0.00964 | 2.43% |
| Othello 10 | 32 | 0.01069 | 1.84% | 0.01079 | 1.87% |
| Othello 10 | 64 | 0.00818 | 1.85% | 0.00737 | 2.21% |
| Hex | 32 | 0.01038 | 0.74% | 0.02869 | 1.57% |
| Hex | 64 | 0.02307 | 4.27% | 0.03125 | 5.08% |

All twelve [paired comparisons](../../../../measurements/samples.md) (`paired.tsv`) had positive gains on both panels and passed the two-sided Holm test across 18 comparisons at 0.05. At 32 visits, Othello 10 and Hex also met the work condition at both caps. Long on Othello 10 at 64 visits met it at the full cap alone. The other seven gains reflect a change in both the schedule and the measured work. They do not establish gains at matched work.

## Can Fewer Visits Retain the Gain?

Here Trim competes with Native at the original full cap. Gains use the same correction as above. The time savings include setup, the complete search, reading the recommendation, and releasing the graph. The time ranges are approximate simultaneous 95% intervals over 18 ratios using four lags. The payoff limits in `paired.tsv` are marginal. The Holm correction applies to the probabilities. A positive saving means lower elapsed time for Trim.

| Task | B | Gain | Adjusted Probability | Time Saved | Interval for Savings |
| --- | ---: | ---: | ---: | ---: | ---: |
| Othello 9 | 32 | 0.00764 | 0.000974 | 6.94% | 6.81% to 7.07% |
| Othello 9 | 64 | 0.00698 | 0.000752 | 7.55% | 7.45% to 7.65% |
| Othello 10 | 32 | 0.00850 | 0.000381 | 6.87% | 6.70% to 7.04% |
| Othello 10 | 64 | 0.00291 | 0.270 | 7.74% | 7.65% to 7.83% |
| Hex | 32 | 0.00378 | 0.270 | 7.03% | 6.81% to 7.24% |
| Hex | 64 | 0.01843 | 0.000000339 | 11.94% | 11.45% to 12.42% |

Trim met the work requirement against Native everywhere. It used about 6.25% fewer actual visits per panel on Othello and 5.52% to 5.58% fewer on Hex. Proofs explain why actual savings can differ from the nominal reduction. At 64 visits on Hex, Native solved 8,618 positions before or at the cap, averaging 39.25 visits. Trim solved 8,319 and averaged 37.06. Despite the lower visit count, Trim took up to 0.55% more rollout steps there. Time savings survived both alternative lag choices.

The timing pattern extends to equal caps. Even Long at the full cap ran 0.85% to 1.18% faster on Othello and 0.97% and 6.06% faster on Hex at 32 and 64. On Hex at 64 this occurred alongside up to 4.27% more rollout steps. These descriptive ratios cannot separate the effects of the schedule, proofs, and cost per step.

The payoff gains for Othello 10 at 64 and Hex at 32 were inconclusive. The power estimate used differences between full searches and offers no guarantee of detecting smaller gains after reducing visits.

## What the Mean Conceals

For Trim against Native we counted individual changes from a winning move to a losing move and the reverse. A pool becomes a severe loss case if any one of its eight games changes from win to loss. Recovery counts remain separate. The threshold is 5% per pool, equivalent to about 0.639% per game under independent games with identical risk. The final column is the one-sided exact upper bound with simultaneous coverage across 18 comparisons.

| Task | B | Wins Lost | Losses Recovered as Wins | Severe Loss Pools | Recovery Pools | Risk Upper Bound |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Othello 9 | 32 | 773 (1.89%) | 888 (2.17%) | 732 | 823 | 15.70% |
| Othello 9 | 64 | 570 (1.39%) | 702 (1.71%) | 539 | 667 | 11.77% |
| Othello 10 | 32 | 773 (1.89%) | 935 (2.28%) | 718 | 874 | 15.42% |
| Othello 10 | 64 | 722 (1.76%) | 756 (1.85%) | 692 | 720 | 14.89% |
| Hex | 32 | 222 (1.35%) | 253 (1.54%) | 216 | 235 | 12.56% |
| Hex | 64 | 305 (1.86%) | 456 (2.78%) | 292 | 417 | 16.52% |

The safeguard allowed 213 severe loss pools out of 5,120 on Othello and 75 out of 2,048 on Hex. All 18 comparisons exceeded their allowances. Each also recovered more wins than it lost across individual games. The safeguard measures the chance of encountering a large reversal even when the net change favors the new schedule. The [case list](../../../../measurements/samples.md) (`cases.tsv`) gives the first occurrence of the largest drop for each comparison, using zero-based panel-local pool and slot indices within each task. Every largest drop was two payoff units. In panel A of Hex, pool 4, slot 3, the archived decision rows for Native and Short at budget 64 show that both proved a win on square 10 after 48 and 46 visits respectively. Long at 64 visits and Trim at 60 both chose losing square 0. Even substantial average gains can accompany losses on positions the original schedule solved.

## Experiment and Timing

The [earlier Othello comparison](../endgame/README.md) suggested that even with equal visits, changing the declared budget can change move quality. Sequential Halving uses that budget to set elimination quotas. Here we capped the number of candidates at 16, used uniform priors and zero noise, kept Tracking in the graph with standardized values, and ran every comparison from a fresh graph. The [worker](schedule.rs) made one continuous call with packet size one and read the chosen move from the drained search. A proof could end a search early.

| Method | Declared Visits | Visit Cap at B of 32 | Visit Cap at B of 64 |
| --- | --- | ---: | ---: |
| Native | B | 32 | 64 |
| Short | 15B/16 | 30 | 60 |
| Long | 3B/2 | 32 | 64 |
| Trim | 3B/2 | 30 | 60 |

All eight runs at a root shared the same search seed and the same random continuation at each evaluated state. We kept roots whose legal moves all led to identical results with perfect play. A winning move pays 1, a draw 0, and a loss -1 from the mover's perspective. Regret is the difference between the best payoff and that of the chosen move. Inference uses paired means over independent pools of eight games. Within each pool we balanced execution order so each treatment occupied each position once and followed every other treatment once.

We measured one worker pinned to logical CPU 2 on a four-core [HW1](../../../../measurements/hardware.md) Linux system. The guest exposed neither clock frequency nor the frequency governor. We kept every observation, including warmup and outliers. We completed both panels in one attempt. The primary executable used Rust 1.101.0 for `aarch64-unknown-linux-gnu`, with the release library and `rustc --edition=2024 -O`. Zig 0.17.1 linked against the GNU target for glibc 2.31. The guest used glibc 2.43. We repeated the same jobs with a single worker on [HW4](../../../../measurements/hardware.md), using the native x86-64 build. All 98,304 game records and 786,432 decisions matched after removing only clock fields. Only the ARM run supplies timing evidence.

Collection used 34,368,095 visits, 34,524,790 evaluation rows including roots, and 309,046,463 rollout steps including passes. The independent solvers checked 653,801 legal move labels. Across all trials we measured 0.278 seconds to draw positions, 12.820 seconds for the original offline solutions, and 45.698 seconds for the timed decisions including disposal. We used Python 3.15.3 for analysis.

The [matrix](../../../../measurements/samples.md) (`matrix.tsv`) gives cumulative nanoseconds from setup through search, through the recommendation, and through disposal. The final clock includes status checks and dropping the graph. It excludes task generation, exact solution, record export, and verification. We used the ratio of total times, pairing pools before estimating uncertainty. The [timing table](../../../../measurements/samples.md) (`timing.tsv`) includes separate panel ratios and simultaneous intervals at lags zero, four, and sixteen. We centered residuals within each panel and never paired timing errors across a panel boundary. The [protocol](protocol.md#execution-and-clocks) specifies the variance estimate. The observations come from one host and run. They cannot establish speed on other machines, with longer dependence, or under different contention.

## Reproduction

The [registration](../../../../measurements/samples.md) (`registration.json`) binds the measured sources, protocol, ARM executable, and two seed commitments. We checked the worker and job list digests on the collection host. The archive preserves the worker digest but cannot independently establish which process produced each record. The [revealed salts](../../../../measurements/samples.md) (`seeds.json`) regenerate the job order. We withheld the outcomes locally until both panels finished. There was no outside custodian. The [three archived files](records.sha256) include the raw records and both registration inputs.

### Check the Recorded Measurements

From the repository with the measurement package available, run `scripts/test/compute schedule`. It prepares a separate source tree with the measured package description and checks both panels. The [reader](review.py) regenerates every job, verifies each move with the independent [Othello](../endgame/oracle.rs) and [Hex](hex_check.rs) solvers, and reconstructs the costs, comparisons, and timing intervals. It does not need to run search again.

For a manual check use Python 3.11 or later and Rust 1.91 or later. Set `records` to a directory containing the three restored files outside the source folders. The example assumes a separate copy under `archives/lab`.

```sh
set -eu
mkdir -p archives/lab
records="$PWD/archives/lab/schedule/records"
work=$(mktemp -d "$PWD/archives/lab/schedule.XXXXXXXX")
python3 -BS scripts/measurements.py sources --output "$work/src"
d="$work/src/bench/compare/compute/width/schedule"
python3 -BS "$d/test_schedule.py"
python3 -BS "$d/review.py" --records "$records"
```

### Repeat All Decisions

Start from the repository root on Linux. The [build script](build.py) uses a local cache of locked Cargo dependencies and Clippy for its tests. It takes the Othello generator and leaf evaluator directly from the [earlier worker](../endgame/endgame.rs), checking its digest first. Use an available logical CPU. The example takes the first CPU in the current affinity mask.

```sh
set -eu
mkdir -p archives/lab
work=$(mktemp -d "$PWD/archives/lab/schedule.XXXXXXXX")
python3 -BS scripts/measurements.py sources --output "$work/src"
d="$work/src/bench/compare/compute/width/schedule"
python3 -BS "$d/build.py" --work "$work/build" --check
python3 -BS "$d/build.py" --work "$work/build"
worker="$work/build/schedule"
python3 -BS "$d/design.py" --register "$worker" \
  --records "$work/data" --seeds "$d/seeds.json"
python3 -BS "$d/design.py" --records "$work/data" > "$work/jobs.tsv"
cpu=$(python3 -BS -c 'import os; print(min(os.sched_getaffinity(0)))')
taskset -c "$cpu" "$worker" < "$work/jobs.tsv" > "$work/run.tsv"
gzip -n -3 -c "$work/run.tsv" > "$work/data/schedule.tsv.gz"
python3 -BS "$d/review.py" --records "$work/data" --out "$work/report"
cmp "$d/cases.tsv" "$work/report/cases.tsv"
cut -f1-12 "$d/matrix.tsv" > "$work/reference.tsv"
cut -f1-12 "$work/report/matrix.tsv" | diff -u "$work/reference.tsv" -
cut -f1-29 "$d/paired.tsv" > "$work/reference.tsv"
cut -f1-29 "$work/report/paired.tsv" | diff -u "$work/reference.tsv" -
```

Use `--arm` with the build script to produce `schedule-arm` from an x86-64 host with the Rust `aarch64-unknown-linux-gnu` target and Zig. Run that executable on ARM. To draw fresh panels, omit `--seeds` and skip comparison with the measured draw. Times, executable digests, and compressed file digests can change across runs.

To compare every move and work count with the archived run, keep `d` and `work` from the repeat and set `records` to the separate archive directory.

```sh
records="$PWD/archives/lab/schedule/records"
python3 -BS "$d/review.py" --records "$records" \
  --repeat "$work/data/schedule.tsv.gz"
```
