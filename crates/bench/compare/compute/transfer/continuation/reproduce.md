# Reproduce the Reporting Comparison

Use the repository root for these commands. The [protocol](protocol.md) covers the measured policies, error budget, and decision rules.

## Ordinary Tests

The Python tests need only the standard library. They cover unseen actions, known continuation values, ties, the cold start, and the statistical gates. No archive is required.

```sh
d=crates/bench/compare/compute/transfer/continuation
python3 -BS "$d/test_review.py"
```

Building the collector also runs the [Rust tests](tests/worker.rs). Across all 170 keys, the synthetic trials check that the instrumented search and fresh sessions in [the earlier simulator](../drift/game.rs) produce the same visits. An end-to-end synthetic test checks both budgets, both guess biases, observed scores, and integrated scores.

The separate [structural check](tests/test_structure.py) uses no measured records. The first command covers examples. The second compares both direct rules with their closed forms at every combination of fitted counts and histories.

```sh
python3 -BS "$d/tests/test_structure.py"
python3 -BS "$d/tests/test_structure.py" --all
```

## Review Saved Records

Use the [offline importer](../../../../measurements/README.md#import-and-use-records-offline) with the local attachment for `compute-continuation`. The earlier drift archive is unnecessary.

```sh
python3 -EsB scripts/data fetch --group compute-continuation
scripts/test/compute continuation
```

With the four files in a separate directory and the measured source versions in the checkout, run the [reader](review.py) directly. Replace the last argument with the record directory.

```sh
d=crates/bench/compare/compute/transfer/continuation
python3 -BS "$d/review.py" --every-world --records archives/lab/example/records
```

The standard review checks inventories, batch order, fitted counts, transition counts, action totals, and policy scores. It derives the simulation choices from the recorded visits and sums. [Python](scoring.py) evaluates all 256 paths over X, cues, and reports under both private guesses, using integer numerators. [Rust](evaluate.rs) propagates probabilities forward. Validation uses only the recorded games. The reader independently solves the fitted model using the [earlier dynamic program](../drift/model.py), repeats validation, and checks every summary.

The additional `--every-world` pass [regenerates every paired world](worlds.py), including the extra guesses for Wide. It checks both candidate reports and all five paired differences. For Random, the check uses cancellation of common future payoffs after the next switching cost. This pass does not reconstruct the internal EXP3-IX tree. Repeating collection regenerates the actual search sessions.

## Collect Again

Use a checkout that matches [the measured inputs](source.sha256). For an isolated copy, use `scripts/measurements.py sources --current`. The default export restores an older description in `src/lib.rs`. Check the input inventory from the repository root and the selection inventory from the study directory.

```sh
d=crates/bench/compare/compute/transfer/continuation
sha256sum --strict --quiet -c "$d/source.sha256"
(cd "$d" && sha256sum --strict --quiet -c selection.sha256)
mkdir -p archives/lab
work=$(mktemp -d archives/lab/continuation.XXXXXXXX)
python3.12 -BS "$d/collect.py" --stage all --records "$work/records"
python3.12 -BS "$d/review.py" --every-world --records "$work/records"
```

Each collection needs a new directory. To run the two phases separately using the same shell variables, collect and verify development and validation first. Join all four files only after both blind panels finish.

```sh
python3.12 -BS "$d/collect.py" --stage tune --records "$work/tune"
python3.12 -BS "$d/review.py" --tune --records "$work/tune"
python3.12 -BS "$d/collect.py" --stage blind --records "$work/blind"
mkdir "$work/joined"
cp "$work/tune/"*.tsv.xz "$work/blind/"*.tsv.xz "$work/joined/"
python3.12 -BS "$d/review.py" --every-world --records "$work/joined"
```

The [builder](collect.py) appends [moment extraction](moments.rs) to a private copy of the earlier simulator. The resulting Rust module has SHA-256 `cd8c5e2bc6f9b8c408ac375d411540eed15b48ce7ad4f78d1a5a6e30fb9f4c41`. It compiles the search feature with `rustc --edition 2024 -C opt-level=3 -C codegen-units=1`. The source inventory includes all 140 files reported by the library dependency scan and 16 study inputs.

## Record Layout

The panel name identifies the phase. Each row contains 99 tab-separated fields without a header. Field numbers start at one.

| Fields | Contents |
|---|---|
| 1 to 6 | Seed, schedule, batch starting at zero, games already seen, recovered ones among guesses, and cues matching X |
| 7 | Eight completed games in hexadecimal. Each byte holds X in bit four, the three cues in bits three to one, and a flag for the opening match in bit zero. |
| 8 to 13 | Counted transitions for the shared search, Random, Aligned at eight visits, Aligned at sixteen visits, Fixed, and additional Wide trials |
| 14 and 57 | Search moments and paired differences for the two budgets |
| 15 to 56 and 58 to 99 | Fourteen triples giving return per stage, probability of a final mistake, and probability of a final mistake with the correct action never tried |

Each block of moments encodes 170 keys in hexadecimal. Each key starts with one byte counting visits to action one, followed by seven signed 16-bit integers in big-endian order. The first two give total rewards in eighths for each report. The remaining five give paired total differences for Immediate, Random, Aligned, Fixed, and Wide. Subtract the reward for report zero from the reward for report one. The [reader](scoring.py) lists the 14 policies in order. Each set of seven integers refers only to trials available at its own budget.

## Measured Environment

We used Rust 1.101.0, Python 3.12.12, and `liblzma` 5.8.3 with XZ preset 3 under x86-64 Linux on [HW4](../../../../measurements/hardware.md). A single Rust worker and its Python compressor shared one logical CPU. We reused the executable across the two phases. The build and tests took 46.0 seconds. Development and validation took 6.7 seconds, followed by 11.2 seconds to reconstruct the validation choices. Both blind panels together took 55.6 seconds on a shared host. These are elapsed times under contention.

The source inventory had SHA-256 `c1751af8b00c2a2436e1dc69c2444734e8f4cce1ef44d352d713b9417a0b1557`. After validation we froze the [selection inventory](selection.sha256) with SHA-256 `10e56ece3c49ac9169d5e55854ce7c60a677b89f23a82b96cbf0ec2e1932e600`. A private laboratory copy held the original random draws. There were no restarts. We copied the [revealed values](../../../../measurements/samples.md) (`seeds.tsv`) into the working sources only after both panels finished. The four files total 10,717,852 bytes. Review checks both the [compressed digests](records.sha256) and [decompressed digests](streams.sha256).

## Accounting

The [collection totals](../../../../measurements/samples.md) (`costs.tsv`) count each schedule and stream once. The two schedules reuse the same blind seeds. Over 1,696 combinations the worker logged 108,544 games costing 759,808 transitions. The first fit in each stream starts without data. Across streams 94,976 games contributed to 13,568 fits. The final batch never enters the model.

The worker counted 349,945,856 simulated transitions. Per batch it used 5,120 each for the shared search, Random, Aligned at sixteen visits, and Fixed. Aligned at eight visits needed 3,008 because its later table could differ, even on common draws. Wide added 2,304 single-step trials. All other choices reuse these evaluations. There were 4,613,120 direct action scores, 2,279,424 continuation lookups, and 379,904 policy evaluations. Selection used 5,120 development and 20,480 validation score lookups. All counts except simulated transitions follow from the design.

The [deployment table](../../../../measurements/samples.md) (`deployment.tsv`) charges each policy for a stream of 64 games. Equal transition budgets do not imply equal draw counts or runtime.

| Rule | Transitions per Batch at Eight Visits | At Sixteen Visits | Additional Work |
|---|---:|---:|---|
| Six EXP3-IX choices | 3,008 | 5,120 | A separate private draw on each rollout |
| Random, Aligned, Cross | 3,008 | 5,120 | Two trials per private draw |
| Fixed | 3,008 | 5,120 | Paired trials and 336 direct scores |
| Immediate | 1,472 | 2,816 | Paired first moves only |
| Wide | 3,008 | 5,120 | More paired first moves at the same keys |
| Greedy | 0 | 0 | 340 direct scores |
| Plan | 0 | 0 | 340 direct scores and 168 continuation lookups |

Mean compares integer totals and counts for the reports tried at each key. Mixed requires sampling during actual play. Offline scoring integrates these probabilities. The cost columns cover fitting, forward simulation, and scoring separately from compilation, compression, synthetic tests, and independent audits. A separate check on 32 synthetic batches used 825,344 simulated transitions before the freeze.

We completed the full Python review with `--every-world` in 455.7 seconds. A separate check of the stored scores repeated validation, the 80 intervals, the 160 binomial bounds, and all decisions. The check used logarithmic binomial coefficients and verified the rounded bounds by evaluating their tails on both sides.
