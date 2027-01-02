# Parallel Search with a Trained Othello Evaluator

**Stop both parallel candidates at development.** With the [same convolutional network](training/README.md), recursive improvement K1 reduced mean regret against direct inference by 0.016 at 32 visits and 0.031 at 128 on the second panel. Its batch times were 19 and 57 times as high. Both flat methods did worse than direct inference. The 16 [screens](../../../../measurements/samples.md) (`screen.tsv`) cleared their time limits but missed both quality limits against both trees. Cheaper controls also vetoed every candidate. Leave the two independent panels closed and the default unchanged. This comparison does not establish which tree is best.

The [protocol](protocol.md) fixed the comparisons before measuring play. The first four development roots were available for implementation checks. These data support a decision about the next experiment. They do not support an estimate of performance on a new task or independent model.

## Decisions and Cost

The first six columns use 128 positions from the second half of the historical development set, in four groups of 32. Every position has 14 empty squares and distinct legal outcomes. A hit earns the best win, draw, or loss score. Regret is the average gap to this score. A severe error loses a winnable position. The last column gives the median for separate requests for the first 16 positions. Times are in milliseconds and include a new root prediction where applicable. They exclude one-time model preparation.

| Method | Limit | Hits | Regret | Severe | Rows per 128 | Mean Time per Batch | Single Root |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Prior Z | 0 | 91 | 0.500 | 27 | 128 | 0.40 | 0.359 |
| One step A | All moves | 92 | 0.477 | 25 | 1,250 | 2.31 | 0.724 |
| Exact CPU D | Full solution | 128 | 0 | 0 | 0 | 41.58 | 0.481 |
| T16 | 32 | 101 | 0.336 | 16 | 4,224 | 15.98 | 12.232 |
| M16 | 32 | 101 | 0.352 | 18 | 4,224 | 15.91 | 12.214 |
| M4 | 32 | 100 | 0.367 | 19 | 4,224 | 14.57 | 12.089 |
| F8 | 32 | 81 | 0.648 | 36 | 4,224 | 6.13 | 3.467 |
| K1 | 32 | 92 | 0.484 | 26 | 4,224 | 7.61 | 1.501 |
| T16 | 128 | 105 | 0.281 | 13 | 16,512 | 60.45 | 47.569 |
| M16 | 128 | 104 | 0.305 | 15 | 16,512 | 60.34 | 48.671 |
| Q4 | 128 | 100 | 0.367 | 19 | 16,512 | 58.01 | 48.582 |
| F4 | 128 | 89 | 0.523 | 28 | 16,512 | 20.87 | 2.015 |
| K1 | 128 | 94 | 0.469 | 26 | 16,512 | 22.96 | 2.229 |

[All decisions and clocks](../../../../measurements/samples.md) (`decisions.tsv`) include the first half of that set. The [winners](../../../../measurements/samples.md) (`selected.json`) there were M4 at 32 visits and Q4 at 128. These are the greedy backup and PUCT at 1.25 with four candidates. Neither beat T16 on the second half. On the first half even direct inference had less regret (0.414) than T16 (0.438 and 0.422). Combining the halves gives 0.383 and 0.332 for the preselected greedy backup M16 against 0.387 and 0.352 for T16. Pooling would favor methods selected on the first half. Selection used all 15 tree controls, including Tracking, Regularized, and two exploration settings each for UCT and PUCT. Every reported search spent its full transition limit on the second half. During selection P16 and P4 each reached two terminal nodes and reused a terminal once at 128 visits. The exact solver's internal moves have no search limit and no neural cost.

[Paired outcomes](../../../../measurements/samples.md) (`contrasts.tsv`) show that K1 gained on two roots and lost on 13 against T16 at 32 visits. At 128 the counts were four and 16. The worst loss at each budget was the full two points. For example, on zero-based position 10 at 32 visits, K1 allocated six credits to winning slot 8. Its final policy assigned about 0.115 to slot 8 and 0.546 to losing slot 57. It played 57. T16 visited both moves and played 8. Coverage of an optimal action leaves ranking unresolved.

At 128 visits both T16 and K1 covered all optimal moves. With at most 16 candidates and few legal moves, this comparison gives little leverage on coverage. The returned target put about 0.775 and 0.695 of its mass on these moves respectively. M16 put 0.797 on them but chose one fewer optimum than T16. Directly using the target mass to rank planners would reverse that pair. No student was trained. F returns a point target and A does too. Their target mass is just their hit rate.

## What Pays for the Network?

The [observed frontier](../../../../measurements/samples.md) (`frontier.tsv`) considers measured configurations at or below the same cost or regret. It is descriptive and includes the methods used to choose a comparison. For batch time, T16 at 32 visits cost less and achieved lower regret than either parallel alternative at 128. One step cost about 30% of K1 at 32 visits with the same hit count. Its total regret was one point lower. The ordering reversed on the first half. For K1 against T16, batch time ratios were 0.524 and 0.424 across orders at 32 visits, and 0.366 and 0.395 at 128. Each order covered four groups.

Solving the full endgame cost less than T16 at 128 visits. On the 16 positions timed individually, only direct inference beat the exact solver's median. The solver averaged 0.630 ms there and 1.30 ms per root across the 128 batched positions. The individual 95th percentile, 1.93 ms, is the largest of just 16 values. Check the solver first for this service. These timings need not transfer to earlier game positions or another sample.

The screen uses quality on all 128 roots even for individual latency. For F4 at 128 visits, regret was 0.523 overall and 0.250 on the 16 timed roots. The cheapest method with at least its quality changes from Z to D when using this subset. The frontier shows both comparisons in `at_quality` and `timed_set_at_quality`. For individual requests `relative_cost` divides the two medians. The added `paired_cost` uses the screen's median of within-pair ratios for those same methods. The subset and ratio checks are descriptive additions after collection.

The default at 128 visits submitted 516 blocking predictions for four batches. K1 submitted 86 and F4 submitted 68. Each processed 16,512 positions, including the roots. Summing distinct positions within each request gives 11,795 for F4, 15,521 for T16, and 15,906 for K1. The concentration of repeated positions affected F4 most. The [shape checks](../../../../measurements/samples.md) (`shapes.tsv`) cover just four distinct boards. All 240 cross-device decision pairs agreed on actions, visits, depths, and transitions. Of the 528 raw network outputs compared across two batch sizes, 494 differed at the bit level.

[Process totals](../../../../measurements/samples.md) (`runs.tsv`) include separate label work, calibration, tuning, warm audit calls, and both timed orders. [HW4](../../../../measurements/hardware.md) showed mean utilization of 33.7% over 118 board samples during the second service process. The sampled high was 144 MiB, with 11 MiB in use beforehand. Its peak host resident set was 689,860 KiB. These measurements mix services. They cannot show equal peak memory, equal GPU work, or energy per method. The [historical fit](training/README.md) is common to all neural methods. The exact solver needs no training. It shares its solver implementation with label generation.

## Reproduce

Use Python 3.11 or later. Ordinary tests run with `scripts/test/parallel` and need no weights or GPU. Use `scripts/test/compute endplay` to verify the complete archived study in the matching source snapshot. The review checks the frozen weights, recomputes two forward passes in double precision, and reconstructs every decision contrast and gate from the transcripts. It does not repeat GPU operations or regenerate minimax labels.

For fresh timings use the measured sources, the [network inputs](training/README.md), an offline Burn cache, the [CUDA build environment](../waves/build.py), cuDNN, and GNU time on Linux. The restored archive supplies the three verified input files. Use one available logical CPU. Only the two opened seed commitments are public. This reproduction cannot unlock later panels.

```bash
q=crates/bench/compare/compute/parallel/endplay
mkdir -p archives/lab
w=$(mktemp -d "$PWD/archives/lab/endplay.XXXXXXXX")
input=$q/records/input
cpu=$(python3 -BS -c 'import os;print(min(os.sched_getaffinity(0)))')
export CARGO_TARGET_DIR="$w/target" CUDARC_CUDA_VERSION=12080
export RAYON_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -BS "$q/build.py" --work "$w/exe" --mode cuda --check
python3 -BS - "$q" "$w" <<'PY'
import json, sys
from pathlib import Path
q, w = map(Path, sys.argv[1:])
for stage, secret in json.loads((q / "reveals.json").read_text()).items():
    (w / f"{stage}.seed").write_text(secret + "\n")
PY
taskset -c "$cpu" python3 -BS "$q/run.py" --worker "$w/exe/worker" \
  --input "$input" --keys "$w" --limit dev-b --output "$w/records"
python3 -BS "$q/review.py" --records "$w/records" --fresh --out "$w/tables"
```

The collector preserves its stage claims. Use `--resume` with identical arguments only after a complete stage receipt. An interrupted stage remains incomplete. Retain it separately. A fresh timing can differ. The original attempt determines the screen.
