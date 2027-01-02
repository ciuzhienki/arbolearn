# Reproduce Validation by Return Bounds

This optional [study](../../../../../../docs/performance/learning/replay/screen/README.md) replays fixed Double DQN policies on the validation starts from the [depth-one experiment](../README.md). Each complete comparison has 32 Direct and 32 Search episodes. No Python dependency is needed for learning, inference, or the Rust certificate.

## Replay from the Archive

Run at the repository root with Python 3.10 or newer. The standard library verifies both numerical modes against their complete evaluation streams. The independent [Rust example](../../../../examples/return_bounds.rs) uses the public bounded-return primitive. Its 14 output columns match the first 14 in the corresponding choices file after parsing the numeric fields, including all binary64 endpoints. Decimal spellings may differ.

```sh
study=crates/bench/compare/learning/replay/screen
out=$(mktemp -d)
echo "$out"
python3 -B -S "$study/test_screen.py"
python3 -B -S "$study/verify.py" "$out"
cargo run -q --locked -p arbolearn-bench --example return_bounds \
    < "$out/records-single.csv" > "$out/rust.csv"
python3 -B -S "$study/verify.py" "$out" --check "$out/rust.csv"
```

- `records-single.csv` contains all 1,632 pairs at width one. `records.csv` uses the original width 32. Both include the pilot. Start IDs are zero-based within a validation seed. The two bound sets require task parameters alone or all initial observations.
- `*.choices.csv` contains the earliest eligible certificate for every fit, scope, and schedule. Choice 0 means Direct, 1 means Search. The counts give the observed prefixes. Each pair of mean endpoints covers the full 32-start panel. The remaining fields report used and full episodes, real actions, simulated transitions, and live leaf rows. `*.summary.csv` pools C and D separately from the pilot. Every zero-saving case remains in the output.
- The schedules `direct` and `direct_both` complete Direct first and check after every Search episode. Only the latter can stop a winning Search early. The schedules `pairs` and `alternating` check both certificates after complete pairs or after each individual episode, respectively.
- `evaluations.csv` reports complete costs and labels for four inference settings. `changes.csv` records each first action divergence per start and contrast, including unchanged returns. `probes.csv` compares the first standard Direct disagreements with exact arithmetic on the frozen parameters. Gaps subtract the value of the singleton choice from the value of the wider choice.

## Regenerate the Evidence

Use the same offline CPU setup as the [original runs](../README.md). The [connector](../connect.patch) operates on a disposable copy of the examples. The optional [Rust collector](../screen.rs) runs under the existing test driver. It leaves the original experiment active when `TRACE_VALIDATION` is unset. Use an available core instead of 2 where necessary.

```sh
(
    set -eu
    bench=crates/bench/compare/learning/replay
    evidence=docs/performance/learning/replay/screen/evidence.jsonl
    out=$(mktemp -d)
    echo "$out"
    git apply --check "$bench/connect.patch"
    git apply "$bench/connect.patch"
    trap 'git apply -R "$bench/connect.patch"' EXIT
    export CARGO_PROFILE_DEV_DEBUG=0 CARGO_PROFILE_TEST_DEBUG=0 CARGO_INCREMENTAL=0
    export RAYON_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    unset QUALITY_PANEL TRACE_BATCH TRACE_WIDTH
    for panel in pilot c d
    do
        TRACE_VALIDATION=1 STEP_PANEL=$panel taskset -c 2 cargo test \
            --manifest-path crates/burn/Cargo.toml --locked --offline -j1 \
            --no-default-features --features cpu,search \
            --example braking --example dispatch quality_ -- --test-threads 1 --nocapture \
            >"$out/$panel.log" 2>&1
    done
    python3 -B -S "$bench/screen/verify.py" "$out" --logs "$out"
    cmp "$evidence" "$out/evidence.jsonl"
)
```

The [archive](../../../../measurements/index.md#learning-replay) contains one JSON line per fit, grouped by pilot, C, and D. Each stores the reset observations, both complete width-32 action streams and sparse replacements for all other runs. Episodes encode reward, step count, end condition, success, simulated transitions, live leaf rows, and action digits in order. Totals record the two reported means and choice in standard wide, standard singleton, explicit wide, and explicit singleton order. Width probes include state, legal actions, trained parameters in export order, scores, probabilities, and sweeps over widths 1 through 32. Each sweep stores the first slot and score vector of each run of identical rows. The collector verifies that expanding the compact record reproduces every field it read. Bitwise reproduction can depend on backend and build.

## Stop a Live Batch

The [width-32 study](../../../../../../docs/performance/learning/replay/screen/batch.md) uses the same 51 fits, with one complete Search followed by one bounded Search on each frozen policy. Rebuild the comparisons from [the compact records](../../../../measurements/index.md#learning-replay) without any training.

```sh
study=crates/bench/compare/learning/replay/screen
out=$(mktemp -d)
echo "$out"
python3 -B -S "$study/test_batch.py"
python3 -B -S "$study/batch.py" "$out"
```

The file `batch.csv` includes all fits, the number of finished episodes, the work on unfinished lanes, and the paired timings. Each compact record stores the number of completed batches in `ticks`, terminal child counts by batch in `terms`, the four final mean bounds, the winning slot, and elapsed nanoseconds in Direct, full Search, and bounded Search order. Each digest covers the decoded raw record in compact JSON with sorted keys. The [verifier](batch.py) reconstructs the full actions and costs from the original wide records, checks the digest, and independently locates the first decisive batch using exact rational sums.

To regenerate the data on a disposable checkout, use the [Rust driver](../batch.rs). The two timers begin after cloning the policy. Times can vary across runs. The verifier compares all decisions and costs with the original trajectories before writing a fresh compact archive.

```sh
(
    set -eu
    bench=crates/bench/compare/learning/replay
    out=$(mktemp -d)
    echo "$out"
    git apply --check "$bench/connect.patch"
    git apply "$bench/connect.patch"
    trap 'git apply -R "$bench/connect.patch"' EXIT
    export CARGO_PROFILE_DEV_DEBUG=0 CARGO_PROFILE_TEST_DEBUG=0 CARGO_INCREMENTAL=0
    export RAYON_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    unset QUALITY_PANEL TRACE_VALIDATION TRACE_WIDTH
    touch crates/burn/examples/braking.rs crates/burn/examples/dispatch.rs "$bench/batch.rs"
    for panel in pilot c d
    do
        TRACE_BATCH=1 STEP_PANEL=$panel taskset -c 0 cargo test \
            --manifest-path crates/burn/Cargo.toml --locked --offline -j1 \
            --no-default-features --features cpu,search \
            --example braking --example dispatch quality_ -- --test-threads 1 --nocapture \
            >"$out/$panel.log" 2>&1
        sed -n 's/^BATCH //p' "$out/$panel.log" >>"$out/raw.jsonl"
    done
    python3 -B -S "$bench/screen/batch.py" "$out" --source "$out/raw.jsonl"
)
```

## Compare All Widths

The [width study](../../../../../../docs/performance/learning/replay/screen/width/README.md) measures complete policy evaluations and replays two stopping schedules on the same trajectories. To reconstruct the measurements and check both schedules without training, run the following at the repository root.

```sh
study=crates/bench/compare/learning/replay/screen
out=$(mktemp -d)
echo "$out"
python3 -B -S "$study/test_width.py"
python3 -B -S "$study/width.py" "$out"
```

- `timings.csv` gives each measured evaluation. Slot zero ran first at that width. The `diff` column counts Direct starts whose actions differ from ordinary width one. The column `different_starts` gives their IDs.
- `cases.csv` gives projected stopping costs in the original order for each fit, cap, and rule. The columns `dlo` and `dhi` bound the Search mean at the stop. The `partial` column includes every real Search step spent on a lane that has yet to finish. Columns `dcalls` and `scalls` count nonempty Direct and Search network calls. Search uses `ticks` policy batches, of which `empty` require no network call.
- `totals.csv` combines C and D by task. Shuffle zero uses the original order. Shuffles 1 through 32 use Python's `Random(seed * 4096 + shuffle).sample(range(32), 32)` for both arms. The console output reports paired timing ratios, calls, and cost thresholds.

To repeat the measurements, reuse the **Stop a Live Batch** shell block on a disposable copy with these three substitutions. Replace `TRACE_BATCH=1` with `TRACE_WIDTH=1`, `s/^BATCH //p` with `s/^WIDTH_COST //p`, and `screen/batch.py` with `screen/width.py`. Use one idle CPU. The [Rust collector](../width.rs) runs the complete panel at each width and leaves the fixed policy unchanged.

Each [compact record](../../../../measurements/index.md#learning-replay) stores the fit ID and the widths in measurement order. Each width precedes four durations in nanoseconds, Direct and Search for the first mode followed by Direct and Search for the second mode. Explicit reductions run first when the sum of the width and fit index is odd. The [decoder](width_cost.py) reconstructs every field using the earlier complete action streams. It verifies a digest over the 64 raw records of that fit. If a new backend changes any trajectory, the comparison fails and the original logs retain that result.
