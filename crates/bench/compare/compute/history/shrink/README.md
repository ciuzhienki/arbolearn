# Testing a Blend of Two Parameter Averages

**Keep uniform averaging as a simple experimental reference for interpolation.** Neither adaptive nor constant mixing improved enough on uniform to justify promotion. The [first study](../README.md) also found that uniform lost to single checkpoints on direct transfer from Reserve to Service. These [new comparisons](protocol.md) hold out seeds only. All tasks were known. The budgets share a fit.

## Paired Returns

Each model needs one inference pass. Uniform averages nine checkpoints. The earlier fixed winner averages the last seven on Dispatch at 336 updates and uses an exponential average with coefficient 0.25 elsewhere. Both mixtures move from uniform toward that fixed endpoint. Adaptation uses sampled evidence from the current fit.

[Development](../../../../measurements/samples.md) (`development.tsv`) tested 22 constant fractions per task and budget using exact returns on training contexts. For Service the search weighted Dispatch and Reserve equally, using exponential averaging on both. Service contributed no tuning data. We locked [coefficients](../../../../measurements/samples.md) (`selected.tsv`) before [validation](../../../../measurements/samples.md) (`validation.tsv`).

The table gives mean differences across 4,096 pairs in units of 0.001 return.

| Task | Updates | Uniform Minus Fixed | Blend Minus Uniform | Blend Minus Fixed | Adaptive Minus Uniform | Adaptive Minus Fixed | Adaptive Minus Blend |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dispatch | 336 | −0.013 | +0.192 | +0.180 | +0.104 | +0.092 | −0.088 |
| Dispatch | 672 | +0.507 | +0.029 | +0.536 | +0.023 | +0.530 | −0.006 |
| Reserve | 336 | −0.013 | +0.167 | +0.154 | +0.075 | +0.062 | −0.092 |
| Reserve | 672 | +0.376 | +0.020 | +0.396 | −0.011 | +0.365 | −0.031 |
| Service | 336 | +0.223 | +0.084 | +0.307 | +0.057 | +0.280 | −0.028 |
| Service | 672 | +0.654 | +0.077 | +0.731 | +0.033 | +0.687 | −0.045 |

The [36 primary contrasts](../../../../measurements/samples.md) (`contrasts.tsv`) use a conventional threshold of 0.0005, one fiftieth of a severe loss. The error budget splits equally between mean intervals and risk bounds. With zero severe losses the adjusted upper bound is 0.194%.

- **27 cases of practical parity** had both adjusted intervals inside ±0.0005 and severe loss bounds below 1% in both directions. Both intervals excluded zero in 11 cases. At 336 updates all three constant blends beat uniform by small amounts. Adaptation trailed the blend in every cell, with an adjusted normal interval of [−0.000179, −0.000004] on Reserve at 336 updates.
- **Eight unresolved comparisons** all favored alternatives to the fixed endpoint. Both intervals were positive, but the practical threshold remained in doubt.
- **One useful gain** came from 75% uniform and 25% exponential on Service at 672 updates against exponential alone. Panel means were +0.000685 and +0.000778. The adjusted normal interval was [0.000561, 0.000902], the bootstrap interval was [0.000561, 0.000907], and the severe loss bound passed. The gain over uniform was only 0.000077.

Two Service estimates approached the threshold against exponential alone. The adaptive lower bounds at 672 updates were 0.00050052 and 0.00049842. The constant upper bounds at 336 updates were 0.00049457 and 0.00049362. The bootstrap leaves only 22 draws in each tail. [Post hoc repeats](../../../../measurements/samples.md) (`boundary.tsv`) with seeds 6171 and 6172 kept both bootstrap endpoints below 0.0005.

Against uniform, adaptation [won 2,338, tied 20,071, and lost 2,167](../../../../measurements/samples.md) (`contrasts.tsv`) on interpolation, with no severe losses. The [matrix](../../../../measurements/samples.md) (`matrix.tsv`) also reports regret, agreement, optimal hits, and gap errors. [Other splits](../../../../measurements/samples.md) (`descriptive.tsv`) had 18 severe losses in 24,576 comparisons with changed dynamics and 106 in 16,384 during direct transfer. See the [worst pairs](../../../../measurements/samples.md) (`cases.tsv`).

## What the Evidence Measures

The [signal](../../../../measurements/samples.md) (`calibration.tsv`) ranked the endpoints poorly. Its correlation with the realized fixed advantage ranged from 0.008 to 0.081. Signs agreed in 41.2% to 48.3% of cases, counting ties as matches only when both values were zero. Fixed won on 4,375 of 10,374 positive signals (42.2%) against 40.9% overall. Predicting zero gave smaller root mean square error in every cell, using paired variances from the normal intervals.

The [exchange check](../../../../measurements/samples.md) (`descriptive.tsv`) found mean gains of 0.000008 to 0.000071 over taking a neighboring seed's weight. Differences from using the development mean weight ranged from −0.000019 to +0.000021. These comparisons are descriptive.

Each checkpoint freezes proxy decisions and a common continuation value. Each new batch scores their one-step difference before training. Proxy decisions disagreed with the averaged models on 1.1% to 2.5% of training states. The common continuation can introduce persistent bias. Identical interval means give zero variance across intervals even with a shared error. Multi-stage returns on held-out states also differ in scale. Empirical coverage was 70% to 89%.

Positive noise alone can favor the fixed endpoint. With standard normal noise `Z` and known unit variance, the expected fixed fraction `max(0,Z)²/(1+Z²)` is about 0.172. Observed mean fractions ranged from 0.125 to 0.145.

[Post hoc analysis](../../../../measurements/samples.md) (`intervals.tsv`) found a timing mismatch in the five exponential cells. After checkpoints two through five the exponential average was older than uniform. At deployment its mean age was 2.70 checkpoints against 4.00. The last seven checkpoints averaged one checkpoint younger than uniform throughout measurement. No fresh evidence follows checkpoint nine. Of 10,374 positive signals, 3,082 had [means of zero or less over the last three intervals](../../../../measurements/samples.md) (`drift.tsv`). Exact one-step expectations cover only the first pair of each blind panel per task.

## Work and Storage

Across 12,800 CPU fits the [worker](worker.rs) made 8,601,600 updates on 774,144,000 sampled transitions. Each checkpoint stores 30 training predictions. Sharing the three checkpoints common to both budgets reduced 18 probes to 15 per fit. The paired readouts share these 450 rows, 20,160 online rows for training, and 500 target rows. The ten audit fits add 40 target rows each. No new forward passes enter adaptation.

| Updates | Fixed Rule | Intervals | Sweeps per Interval | Paired State Comparisons |
|---:|---|---:|---:|---:|
| 336 | Last seven | 6 | 28 | 5,040 |
| 336 | Exponential | 7 | 28 | 5,880 |
| 672 | Exponential | 7 | 56 | 11,760 |

Adaptation retains two 1,816-byte parameter vectors until the fraction is known, three 720-byte score vectors, and seven 24-byte entries for interval statistics. This totals 5,960 numerical bytes per budget before metadata and temporary buffers. A fixed average uses 1,816 bytes plus 68 serialized metadata bytes.

The paired experiment shares both parameter vectors and all probes. A standalone constant blend with known endpoint and fraction `λ` could accumulate one vector without probes. Weight checkpoint `j` by `(1−λ)/9 + λ f_j` for normalized fixed weights `f_j`. This identity holds in exact arithmetic. Rounding can differ.

Collection ran on the shared machine [HW4](../../../../measurements/hardware.md) with `x86_64`, three worker processes, Rust 1.101.0, Python 3.15.3, and the [collector flags](collect.py). Joining and compressing the four panels took 28.93 seconds in total. Selecting the coefficient on development histories took 7.08 seconds. These timings include contention. No timing comparison is intended.

## Reproduce

Use Python 3.11 or newer and Rust 1.91 or newer. The [source manifest](source.sha256) includes the shared learner, task definitions, evaluator, and previous development choices. Its paths start at the parent directory. Run ordinary tests offline from the project root.

```sh
study=crates/bench/compare/compute/history
mkdir -p archives/lab
work=$(mktemp -d "$PWD/archives/lab/shrink.XXXXXXXX")
(cd "$study" && sha256sum --quiet -c shrink/source.sha256)
python3 -BS "$study/shrink/test_review.py"
rustc --edition 2024 --test "$study/shrink/worker.rs" -o "$work/tests"
"$work/tests"
```

To review the original observations, set `records` to the parent study's record directory. The [reviewer](review.py) verifies every digest, checks every mixture coefficient, and computes the policy tables directly from the two stored parameter vectors. For ten audit fits, the first seed of each task and panel, it also reconstructs the probes, sampled evidence, and final adaptive predictions independently. Missing inputs cause a failure. No training runs during review.

```sh
python3 -BS -m scripts.measurement.rounded shrink --records "$records/shrink"
python3 -BS -m scripts.measurement.rounded intervals --records "$records/shrink"
python3 -BS -m scripts.measurement.rounded intervals --records "$records/shrink" --boundary
```

To regenerate all observations without the archive, use an empty directory. A second run with two workers and Python 3.12 reproduced all four uncompressed payloads and the selected coefficients byte for byte. The compressed files differed. The retraining check allows different metadata and compression while verifying the original payloads and decisions.

```sh
python3 -BS "$study/shrink/collect.py" --records "$work/records" --jobs 3
python3 -BS -m scripts.measurement.rounded shrink --records "$work/records" --retrained
```

## Supplementary Recovery Check

The ten audit fits restored the optimizer, target, and averages at update 299, retaining probes and interval statistics in memory. A [separate test](restart.rs) also saves those fields and both averaging clocks. Each task uses two seed pairs. A fresh process per pair reads 22 snapshots over a pipe, including empty and completed states. All 132 restorations matched uninterrupted runs byte for byte. File durability, corruption, and portability across versions or platforms remain untested. Compile through standard input to preserve the frozen worker.

```sh
(
  cd "$study/shrink"
  { cat worker.rs; printf '\n#[cfg(test)] mod restart;\n'; } |
    rustc --edition 2024 --test -C opt-level=2 - -o "$work/restart"
)
"$work/restart" --exact restart::full_state
```
