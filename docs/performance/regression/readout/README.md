# Root Policies and Prior Weights

A fixed prior needs weights even when it ignores scores. Visit counts and a maximum over scores need no prior. The selector now reports these two requirements separately. Discrete search, tabular policies, finite lookahead, and sampled search can skip unused weights. Repeated proposals still occupy separate slots. A constrained update also shares the score range of its positive support with the cost calculation.

We checked the [change](../../../../crates/bench/compare/settled/readout/collect.patch) with the same [probe](../../../../crates/bench/compare/settled/readout/probe.rs) on two Linux hosts, using Rust 1.100.1 with optimization level 3 and one code generation unit. Before timing, each build printed 290,188 lines of labels, values, cost components, audit decisions, and errors. The two builds produced the same bytes on both architectures. The checks include masks, duplicate actions, signed zeros, invalid parameters, and small positive priors. This comparison predates the separate correction for extreme `f64` priors.

## Results

For each build we measured 31 blocks per operation in a fresh process. Each block times a loop over one prepared report. The P95 is the nearest rank among block averages. We alternated which build ran first in 24 pairs and rotated the eight sampled widths through each position and all three rule orders. For each width we took the median of the paired before/after time ratios. This table gives the median of those eight numbers. Higher than one means faster.

| Sampled Report | Arm Median | Arm P95 | `x86_64` Median | `x86_64` P95 |
| --- | ---: | ---: | ---: | ---: |
| Visits | 1.025 | 1.024 | 1.039 | 1.029 |
| First maximum | 1.047 | 1.064 | 1.127 | 1.098 |
| Soft prior | 1.037 | 1.036 | 1.003 | 1.026 |

The [Arm data](../../../../crates/bench/measurements/samples.md) (`arm.csv`) and [x86-64 data](../../../../crates/bench/measurements/samples.md) (`x86.csv`) include all widths from 3 to 10,000 slots, two dense controls, and one sparse control. `faster_med` and `faster_p95` count the pairs with lower times. The prior result on x86-64 varied from 0.990 to 1.017 across widths. Some sparse controls also changed direction. These timings describe readout alone on shared hosts. They give little evidence for small changes, especially in the tail.

## Repeat the Check

Run from the repository root with Python 3.10 or newer, GNU patch, and `rustc`. The driver copies Rust sources into a new directory. For current sources with `--applied`, it reverses the later retained patch, then reverses and reapplies the readout patch with zero fuzz. Both builds use the sources without the later retained patch and differ only by the readout patch. After building, the driver reapplies retained and checks every Rust source byte against the input. The archived readout patch remains unchanged; the driver adapts one context line in its working copy for the `_scores` module. For historical sources that do not contain retained, specify `--source historical` explicitly. Use `--prepare-only --applied` to check the patch round trip without compiling, or `--pairs 0` to compile both variants and check their outputs without timing. For timing, pick an idle CPU in the allowed mask.

```sh
work=$(mktemp -d)
cpu=$(python3 -BS -c 'import os; print(max(os.sched_getaffinity(0)))')
python3 -BS crates/bench/compare/settled/readout/run.py . "$work/readout" --applied --cpu "$cpu" --pairs 24
```

The output directory holds the two binaries, their label files, `pairs.csv` and `summary.csv`. The latter has the same columns as the archived results.
