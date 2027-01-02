# Reproduce the Four-Round Experiment

Run the following commands from the repository root. The [results](README.md) separate the [registered comparison](protocol.md) from the later diagnostic.

## Check the Implementation Offline

The first two tests need only Python 3.11 or later and the source files. The last test instruments a temporary copy of [the simulator](game.rs) under `archives/lab/` and also needs Rust. None reads an archive.

```sh
d=crates/bench/compare/compute/transfer/drift
python3 -BS "$d/test_review.py"
python3 -BS "$d/test_account.py"
python3 -BS "$d/test_account.py" --trace
```

The trace checks all 170 possible reporter histories under three fitted models. It records the actual choices and guesses in 5,184 simulations, sums the undiscounted rewards independently, and compares each root action's visits, mixed probability, and mean return with the library output.

## Review the Records

Import the [local attachment](../../../../measurements/README.md#import-and-use-records-offline) for `compute-drift` and run both readers. Missing or changed records stop the review.

```sh
python3 -EsB scripts/data fetch --group compute-drift
scripts/test/compute drift
```

The [first reader](review.py) regenerates the logged observations, recomputes the forecasts, and verifies that the cumulative opening counts could come from common prefixes. It checks the stored policies by scoring all 256 combinations of the private bit, cues, and reports under both guesses. [Python](model.py) uses integer probability numerators and computes the fitted optimal policy with just the previous report in memory. [Rust](study.rs) recurses on full histories. The reader repeats selection and compares all registered tables. To regenerate the actual search choices, repeat collection.

The [second reader](account.py) counts the work of choosing windows and computes the post hoc policy combinations. It checks the original search and greedy means against the registered results. [Separate fingerprints](supplement.sha256) identify this later analysis and its tests. It has no role in selecting policies or testing the original hypotheses.

## Collect from Source

Use a checkout with the measured version of `src/lib.rs`. For an isolated copy of the current files, use `scripts/measurements.py sources --current`. The default source export restores an older project description. The 151 [input digests](source.sha256) cover the protocol, study scripts, shared random number generator, and source dependencies reported by Rust.

```sh
d=crates/bench/compare/compute/transfer/drift
sha256sum --strict --quiet -c "$d/source.sha256"
(
    cd "$d" || exit
    sha256sum --strict --quiet -c selection.sha256
    sha256sum --strict --quiet -c supplement.sha256
)
mkdir -p archives/lab
work=$(mktemp -d archives/lab/drift.XXXXXXXX)
python3.12 -BS "$d/collect.py" --stage all --records "$work/records"
python3.12 -BS "$d/review.py" --records "$work/records"
python3.12 -BS "$d/account.py" --records "$work/records"
```

The collector uses a new directory for each run. It builds the library with just the search feature, runs the Rust tests, and checks the compiled worker against synthetic cases in Python. To repeat the original phases separately, run the following commands using the same shell variables and a fresh directory for each phase.

```sh
python3.12 -BS "$d/collect.py" --stage tune --records "$work/tune"
python3.12 -BS "$d/review.py" --tune --records "$work/tune"
python3.12 -BS "$d/collect.py" --stage blind --records "$work/blind"
mkdir "$work/joined"
cp "$work/tune/"*.tsv.xz "$work/blind/"*.tsv.xz "$work/joined/"
python3.12 -BS "$d/review.py" --records "$work/joined"
python3.12 -BS "$d/account.py" --records "$work/joined"
```

We froze [selection](selection.sha256) after validation. Its SHA-256 digest was `a9ff3dccf523ef36e24ddcd6ff626479e42f0813378231284ec82201ba598004`. This inventory ties the development and validation streams to the input digests, grid, and choices. We collected both blind panels without a restart using the same compiled worker. The draw file stayed in a private laboratory copy outside the working sources until both panels finished. The [revealed draws](../../../../measurements/samples.md) (`seeds.tsv`) allow anyone to check the two local commitments. There was no external custodian or timestamp.

We used `CPython` 3.12.12, `liblzma` 5.8.3 with XZ preset 3, and Rust 1.101.0 with `--edition 2024 -C opt-level=3 -C codegen-units=1`. A single Rust worker and the Python compressor shared one logical CPU on one [HW4](../../../../measurements/hardware.md) running x86-64 Linux. Development and validation took 33.4 seconds including the build and tests. Selection took another 3.4 seconds. The two blind panels took 48.0 seconds. The full review and the later diagnostic took about 32 and 34 seconds respectively. These timings include contention on a shared host. Both readers also passed on Python 3.15.3.

The four files total 2,897,896 bytes. Full review requires the exact [compressed digests](records.sha256). If a toolchain changes the bytes, compare decompressed files with the [stream digests](streams.sha256) to isolate compression differences.

## Read a Batch

Each file contains one tab-separated row of 41 fields per batch without a header. The panel determines the schedules. The field numbers below start at one.

| Fields | Contents |
|---|---|
| 1 to 6 | Seed, schedule, batch starting at zero, completed games, recovered ones among opening guesses, and correct cues |
| 7 to 9 | Five digits per field giving shares in eighths for Window, Decay, and Adaptive in protocol order |
| 10 | Five window indices starting at zero followed by the full-history share in eighths |
| 11 to 12 | Simulated transitions and 168 digits giving votes for report one at the later keys |
| 13 to 28 | Votes for one at opening limits of 32, 48, 64, 80, 96, 128, 160, and 192 visits for bit zero then bit one |
| 29 | Eight games in hexadecimal, one byte each. Bit four holds X, bits three to one hold the cues in time order, and bit zero records an opening match. |
| 30 to 35 | Four weighted returns for bit and report pairs 00, 01, 10, and 11 followed by Greedy and Plan under the true law |
| 36 to 41 | The same coefficients and direct returns on the eight completed games |

Use the opening fractions to mix the first four coefficients within each bit, then sum across bits. Validation combines observed coefficients with the opening votes and shares. The true law enters offline scoring alone.

## Count the Work

The [collection totals](../../../../measurements/samples.md) (`costs.tsv`) include 4,320 combinations of a stream and schedule. Each starts cold. The collector logged 276,480 games and 1,935,360 transitions. Of these games, 241,920 contributed to later fits. The first fit sees no data. The final eight games in each stream never update the model.

- **Learning.** The 34,560 fits produced 380,160 forecasts from five windows, five decay rates, and full history. The collector computed 1,209,600 squared prediction errors. Each discount update multiplies two counts by the rate before incrementing one count.
- **Search.** The worker reused 192 visits per opening bit and eight per later key across all candidates and both budgets. It ran 5,875,200 sessions with 59,719,680 private guesses and 53,084,160 cue draws. The worker counted and checked 165,888,000 simulated transitions. Other totals follow from the design.
- **Direct decisions and scoring.** The collector evaluated 11,750,400 immediate action scores and 5,806,080 continuations. Each batch required 48 offline scoring calls. Two forced openings and two direct policies ran on four combinations of bit and guess, then on eight logged games. The 1,658,880 calls include recursive integration of all possible continuations with positive probability.
- **Selection.** Each tuned family considered five choices per budget on 384 validation streams. Across four families and two budgets this required 122,880 candidate score lookups over batches. Development used 30,720. The [additional ledger](../../../../measurements/samples.md) (`selection-cost.tsv`) separates this shared work from running Adaptive alone. For each budget, deploying Adaptive alone requires 40 candidate sums using 35 past error terms per stream. Finding eight minima takes 32 comparisons between candidates. The code also starts each minimum with infinity and scans from the longest window to break ties. The ledger counts those tie checks separately. Both deployment rows reuse work from `shared`. Never add them to the shared row. The field `policy_scores` counts candidate lookups during development and validation. Its zeros for A and B reflect frozen choices. Both blind panels still incurred the full scoring cost.

The [deployment costs](../../../../measurements/samples.md) (`deployment.tsv`) charge each policy for its own 64 games. The two opening budgets require 11,776 and 12,800 simulations per stream. These take 24,064 and 31,232 transitions including later moves. Adaptive uses 40 forecasts and 280 squared errors per stream. Window uses eight forecasts. Greedy uses 2,720 immediate scores. Plan also evaluates 1,344 continuations. The allocations share the same simulation budget but have different arithmetic costs. The direct methods exploit known payoffs without simulations.

The post hoc combinations required 30,720 stored blind batches across five schedules. The second reader reports five combinations per batch at each of two budgets. Reusing the all-greedy score saves one evaluation per batch, giving 276,480 calls to compute 307,200 scores. It made no new simulations. The collection totals exclude this diagnostic, compilation, compression, tests, independent verification, and a timing pilot with 884,736 simulations and 2,457,600 transitions under a fixed synthetic model. The pilot supplied no training or validation data.
