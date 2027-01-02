# Supervised Quality across Seeds

The three [odd workloads](../README.md) met the numerical tolerance on all 13 seeds. With native JAX powers, wide classification met it on 3 seeds and wide regression on 8. Precomputing the Adam corrections raised those counts to 12 and 11. Three failures remained. All 91 runs contribute to the held-out results below, including the failures.

The two workers improved held-out cross entropy or regression RMSE on every run relative to their own initial values. This result measures learning on these synthetic fixtures. Small differences in mean quality can coexist with disagreements in individual parameters, predictions, and training losses.

The [derivative experiment](gates/switches.md) replays the 52 wide runs. Changing one backward decision in JAX brought 15 of 18 failed runs within tolerance. Two interventions left failures and one failure had no trigger. A separate forward pass located the candidates, so these results cannot establish which branches the original backward passes used.

## Numerical Agreement

Each row covers seed 41 and seeds 401 through 412. The [controller](../panel.py) first checks the initial state and the prefixes of 1 and 33 updates. It checks 129 updates separately, starting from the same state. The archived exit codes reflect only the shorter checks. All three short failures returned 1. The 15 other failures returned 0. The [current default](../README.md#exit-codes) returns 1 for all 18 failures. The seed loop uses `--legacy-exit` to preserve the original status for the archive reader.

The [check for each value](../_review.py) uses `5e-6 + 5e-5 × abs(reference)` in f32. JAX supplies the reference for losses, parameters, and output scores. The first batch also has an independent f64 reference. Label differences count held-out rows with different predicted classes after 129 updates. They play no part in the tolerance check.

| Case | Through 33 | At 129 | Both | Early Failures | Failed at 129 | Label Differences |
| --- | ---: | ---: | ---: | --- | --- | ---: |
| ce-odd | 13 | 13 | 13 | - | - | 0 |
| soft-odd | 13 | 13 | 13 | - | - | 0 |
| mse-odd | 13 | 13 | 13 | - | - | - |
| ce-wide | 12 | 3 | 3 | 410 | 41, 401, 403, 404, 405, 406, 407, 408, 409, 410 | 3 |
| ce-wide-powi | 12 | 12 | 12 | 409 | 409 | 0 |
| mse-wide | 12 | 8 | 8 | 401 | 401, 402, 403, 404, 409 | - |
| mse-wide-powi | 13 | 11 | 11 | - | 402, 409 | - |

### Held-Out Quality After 129 Updates

| Case | Metric | Initial Burn | Burn | JAX | Mean Difference | Paired SE | Largest Absolute Difference |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ce-odd | CE | 1.1608119 | 0.5418962 | 0.5418957 | +5.445e-07 | 3.989e-08 | 8.881e-07 |
| ce-odd | Accuracy | 0.3350361 | 0.7737380 | 0.7737380 | +0 | 0 | 0 |
| soft-odd | CE | 1.1590833 | 0.8847044 | 0.8847044 | +6.976e-08 | 1.16e-08 | 1.94e-07 |
| soft-odd | Accuracy | 0.3350361 | 0.7789964 | 0.7789964 | +0 | 0 | 0 |
| mse-odd | RMSE | 0.7703515 | 0.2856304 | 0.2856302 | +2.313e-07 | 7.235e-09 | 2.746e-07 |
| mse-odd | MAE | 0.6242276 | 0.2246744 | 0.2246743 | +1.812e-07 | 6.391e-09 | 2.288e-07 |
| ce-wide | CE | 2.1220972 | 1.0070883 | 1.0070872 | +1.064e-06 | 8.716e-06 | 7.251e-05 |
| ce-wide | Accuracy | 0.1355168 | 0.5892428 | 0.5890925 | +0.0001502 | 0.0001502 | 0.001953 |
| ce-wide-powi | CE | 2.1220972 | 1.0070883 | 1.0070806 | +7.705e-06 | 7.711e-06 | 0.0001002 |
| ce-wide-powi | Accuracy | 0.1355168 | 0.5892428 | 0.5892428 | +0 | 0 | 0 |
| mse-wide | RMSE | 0.7287740 | 0.2403217 | 0.2403199 | +1.865e-06 | 1.47e-06 | 1.896e-05 |
| mse-wide | MAE | 0.5959936 | 0.1911106 | 0.1911089 | +1.731e-06 | 1.491e-06 | 1.893e-05 |
| mse-wide-powi | RMSE | 0.7287740 | 0.2403217 | 0.2403210 | +7.653e-07 | 5.245e-07 | 5.696e-06 |
| mse-wide-powi | MAE | 0.5959936 | 0.1911106 | 0.1911098 | +7.783e-07 | 7.11e-07 | 9.275e-06 |

Each seed gets one vote. Initial Burn gives the mean before training. Burn and JAX give the means after training. Differences subtract JAX from Burn within each seed before rounding. Paired SE divides the sample standard deviation of those 13 differences by the square root of 13. Seed 41 also appears in the [earlier CPU results](../archive/README.md). The same seeds recur across rows. Treat the standard errors as descriptive.

Each fixture has 512 held-out rows. The common f64 scorer uses normalized target cross entropy and the fraction of correct classes for classification. Regression uses the root mean square and mean absolute errors over all output elements. In native wide classification, seed 41 had two label differences with equal accuracy. Seed 403 had one, with Burn correct on one more row. All other classification runs agreed on every predicted class.

## Where Integer Powers Still Fail

The [JAX peer](../jax_peer.py) normally evaluates Adam powers inside the update. The `powi` rows use [f32 integer powers](../../control_jax.py) to prepare the corrections before the scan. The fixture hashes and Burn records match across both versions for all 26 wide pairs. This comparison changes the JAX calculation. It cannot isolate the first operation responsible for a divergence.

* Wide classification, seed 409. With native powers only the final scores failed. Their maximum gap was 1.72e-5. With integer powers, parameters and scores already failed after 33 updates. The first loss outside tolerance was at step 104. The final maximum score gap reached 0.006151. Held-out cross entropy was 0.97488916 for Burn and 0.97478893 for JAX with identical predicted classes.
* Wide regression, seed 402. All native training losses met tolerance despite the final score and parameter differences. With integer powers, the loss gap at step 113 was 1.13249e-5 against a limit of 7.43122e-6. The final maximum score gap grew from 3.00407e-5 to 0.00296623.
* Wide regression, seed 409. Both versions passed the shorter checks. The first loss outside tolerance moved from step 115 to step 123. The final maximum score gap grew from 0.00138944 to 0.00145125.

## Verify the Results

Run from the repository root. The offline check uses only Python and the standard library.

```sh
dir=crates/bench/compare/training/supervised/quality
python3 -BS "$dir/review.py" --readme
```

The [archive](../../../../measurements/index.md#supervised-quality) has SHA-256 `e9f9d2867ca60b699ce5cda3f271e6a12d1488f560ed49cd1f51649739662b02`. Its first line identifies the workers, build, source hashes, and tolerances. Each remaining line records one seed and case. It keeps the exit code, initial and final quality, fixture hash, logical CPU, and each checkpoint's maximum gaps and first mismatches. Loss steps start at one. Flat indices start at zero. Each worker digest covers its loss traces, quality, and repeat checks at all four checkpoints.

[The reader](review.py) checks the retained mismatches, verdicts, matching Burn records, archive digest, and both tables. To check all saved training losses against the original reports, append `--raw directory` or `--raw original-directory additional-directory`. This repeats the [full checks](../archive/_audit.py) and compares the reduced evidence byte for byte. The archive omits timings and the full traces. The controller retains summaries of dense parameters and scores.

## Repeat the Panel

The run used one logical CPU per process, normal f32 precision, checked gradients, and inline dispatch under JAX 0.12.1. The [group protocol](../README.md#choose-the-completion-boundary) used one fresh process pair and one repeat, with a separate first update, 16 cyclic batches, and Adam at 0.004. The 78 original cases used logical CPU 12. The 13 additional regression audits used CPU 10. All used nice level 13. An extra run on seed 41 waited after each update for wide classification with integer powers. It matched the group records at all four checkpoints and contributes no additional sample.

Use Bash and the comparison Python environment. The archived executable was `supervised267`. A rebuild can differ as the source changes. Adjust the path for a shared Cargo target directory and save new runs separately.

```bash
set -e
export CARGO_PROFILE_DEV_DEBUG=0 CARGO_PROFILE_TEST_DEBUG=0
export CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=1
cargo build --manifest-path crates/burn/Cargo.toml --features cpu-fast --example supervised --release
worker=crates/burn/target/release/examples/supervised
folder=crates/bench/compare/training/supervised
py=crates/bench/compare/.venv/bin/python3
out=supervised-quality
mkdir "$out"
sha256sum "$worker" "$folder"/*.py > "$out/hashes"
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=false OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1

measure_supervised_quality() {
    local cpu=$1 seed=$2 objective=$3 size=$4 flag=$5 code=0
    local name="$seed-$objective-$size-group"
    if [[ $flag == --powi ]]; then name="$name-audit"; fi
    taskset -c "$cpu" nice -n 13 "$py" -B "$folder/panel.py" "$worker" "$objective" "$size" \
        --legacy-exit --group --seed "$seed" --pairs 1 --repeat 1 $flag > "$out/$name.json" || code=$?
    printf '%s\n' "$code" > "$out/$name.exit"
    [[ $code -le 1 ]]
}
for seed in 41 {401..412}
do
    measure_supervised_quality 12 "$seed" ce wide --powi
    measure_supervised_quality 12 "$seed" ce wide ""
    measure_supervised_quality 12 "$seed" ce odd ""
    measure_supervised_quality 12 "$seed" soft odd ""
    measure_supervised_quality 12 "$seed" mse wide ""
    measure_supervised_quality 12 "$seed" mse odd ""
done
for seed in 41 {401..412}
do
    measure_supervised_quality 10 "$seed" mse wide --powi
done
python3 -BS "$folder/quality/review.py" "$out/new.jsonl" --create --raw "$out"
```
