# Joint Classification and Regression on One CPU

**JAX had a lower median and P95 in all 36 grouped pairs.** When the caller needed each loss immediately, Burn had a lower median in 34 of 36 pairs. The widest stepwise case was close. Its paired median favored Burn by 2.4%, while its paired P95 favored JAX in seven of 12 pairs. All 72 pairs passed the numerical checks.

The [Rust worker](../../../../../../burn/bench/supervised.rs) and [JAX worker](../../jax_peer.py) trained one ReLU network with a single Adam update per batch. The objective adds mean cross-entropy over rows to mean squared error over all regression elements. The first class block gives seven counts to the winning class and one to each alternative. Only this block is normalized. The remaining columns retain their raw regression labels.

The batch sizes for `tiny`, `odd`, and `wide` were 1, 17, and 128. The two smaller cases used two classes and one regression output. The largest used four of each. Burn used the same [shared output gradient](../../../../../../burn/src/_loss/columns.rs) executable as the [Flex comparison](../../flex/columns/README.md), with SHA-256 prefix `1b18009efb57`.

## Warm Updates

Each sample timed 32 updates after an initial update with fresh weights and optimizer state. Both workers used resident inputs, checked gradients, and returned all losses. The [step schedule](../../README.md#choose-the-completion-boundary) waited after every update. The group schedule waited once after Burn's `fit_prepared` or the compiled JAX scan. Setup, prediction, and communication were outside the timers.

Entries give Burn / JAX. Median and P95 pool 12 × 31 samples per worker in milliseconds. Rows per Second counts repeated rows at the pooled median. Paired columns give the median of 12 Burn/JAX ratios of block statistics. P95 uses [nearest rank](../../../../../../device/bench/_timing.py) 30 of 31 within blocks and 354 of 372 in the pool. Peak RSS gives the largest process high-water mark in MiB through the 129-update check, including runtime libraries and evaluation.

| Case | Median | P95 | Rows per Second | Paired Median | Paired P95 | Peak RSS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| joint-odd-group | 2.896 / 0.646 | 3.708 / 0.977 | 187,814 / 842,713 | 4.458 | 4.002 | 7.88 / 542.18 |
| joint-odd-step | 2.913 / 4.178 | 4.148 / 6.718 | 186,762 / 130,195 | 0.696 | 0.697 | 8.02 / 530.64 |
| joint-tiny-group | 2.387 / 0.194 | 3.067 / 0.318 | 13,407 / 164,942 | 12.451 | 11.004 | 8.18 / 538.08 |
| joint-tiny-step | 2.490 / 3.331 | 2.996 / 4.324 | 12,853 / 9,606 | 0.741 | 0.698 | 7.27 / 528.59 |
| joint-wide-group | 7.252 / 3.765 | 10.716 / 5.922 | 564,848 / 1,087,857 | 1.914 | 1.916 | 11.67 / 557.31 |
| joint-wide-step | 7.202 / 7.409 | 9.046 / 8.458 | 568,742 / 552,809 | 0.976 | 1.031 | 11.54 / 544.09 |

## Worker Order

The first two columns of ratios split the pairs by which worker ran first. Each gives median Burn/JAX ratios at P50 / P95 over six pairs. Lower for Burn counts ratios below one across all 12 pairs. First Request gives median Burn / JAX round trips in milliseconds for the first three warmup fits together. This includes communication and any deferred compilation after the worker header. Both workers repeated the three warmups immediately before timing.

| Case | Burn First | JAX First | Lower for Burn | First Request |
| --- | ---: | ---: | ---: | ---: |
| joint-odd-group | 4.482 / 3.929 | 4.381 / 4.012 | 0 / 0 | 119.0 / 2106.0 |
| joint-odd-step | 0.698 / 0.702 | 0.689 / 0.637 | 12 / 11 | 132.0 / 1121.5 |
| joint-tiny-group | 9.147 / 10.234 | 12.591 / 11.249 | 0 / 0 | 8.1 / 1608.5 |
| joint-tiny-step | 0.737 / 0.639 | 0.751 / 0.726 | 12 / 11 | 8.6 / 884.1 |
| joint-wide-group | 1.977 / 1.743 | 1.897 / 2.254 | 0 / 0 | 154.3 / 2877.1 |
| joint-wide-step | 0.972 / 1.031 | 0.976 / 1.013 | 10 / 5 | 136.2 / 1452.7 |

The largest shift by order occurred in grouped batches of one. Both orders favored JAX. Each pair used fresh workers on logical CPU 14 of [HW4](../../../../../measurements/hardware.md). No other project tests or builds ran concurrently. Background work could still share the physical core. The records cannot isolate an order effect or attribute a slow block to a particular task.

## Numerical Checks

The [verifier](../../_review.py) checked the initial loss against an independent f64 calculation and compared f32 results at 0, 1, 33, and 129 updates with tolerance `5e-6 + 5e-5 × abs(reference)`. All repeated loss traces matched within each worker. Shorter traces matched their 129-step prefixes. Across schedules, Burn's losses agreed exactly. Only the smallest JAX case differed across schedules. The first difference occurred at update 11 and the largest was 2.39 × 10⁻⁷.

Both workers chose the same classes on all 512 held-out examples at every checkpoint. Correct gives the count at 129 updates. Cross-entropy, root mean squared error, and mean absolute error agree to five decimal places across workers and schedules. The final three columns give maximum absolute Burn/JAX differences across both schedules for the 129 losses, final parameters, and final predictions across **all** columns.

| Shape | Correct | CE | RMSE | MAE | Loss Gap | Parameter Gap | Score Gap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| tiny | 315 | 0.68220 | 0.62667 | 0.49584 | 8.1062e-06 | 1.0133e-06 | 4.53e-06 |
| odd | 447 | 0.51393 | 0.27511 | 0.21716 | 1.6689e-06 | 9.6858e-07 | 3.3379e-06 |
| wide | 388 | 1.14644 | 0.24201 | 0.19159 | 8.3447e-07 | 8.9407e-07 | 2.9802e-06 |

All pairs reused seed 41. They measure timing variability on one host. Learning quality covers one synthetic fixture per shape. The [archive](../../../../../measurements/index.md#supervised-archive) retains loss traces and summaries of parameter and prediction differences. It omits the full parameter and prediction arrays.

## Verify and Repeat

From the repository root, the standard-library [reader](review.py) checks the archive digest, reuses the [archive verifier](../archive.py) to reconstruct every report and checks all three tables. Add `--raw DIRECTORY` to the second command to compare with original files.

```sh
folder=crates/bench/compare/training/supervised
python3 -BS "$folder/archive/joint/review.py"
python3 -BS "$folder/archive/archive.py" "$folder/archive/joint/cpu.jsonl"
```

The command uses [the historical exit codes](../../README.md#exit-codes) for the controller and packer. For [new v2 archives](../README.md#pack-new-reports), omit both `--legacy-exit` flags. The original run used [the comparison environment](../../README.md#run) with JAX 0.12.1, inline CPU dispatch, and the highest f32 matrix precision. Adjust the executable path if Cargo uses a shared target directory.

```bash
set -e
folder=crates/bench/compare/training/supervised
cargo build --locked --manifest-path crates/burn/Cargo.toml --no-default-features \
    --features cpu-fast,search --example supervised --release
program=crates/burn/target/release/examples/supervised
out=joint-cpu
mkdir "$out"
sha256sum "$program" "$folder"/{panel,_fixture,_review,jax_peer}.py \
    crates/burn/bench/supervised.rs crates/burn/src/_loss/columns.rs > "$out/hashes"
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=false RAYON_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
for case in tiny-group odd-step wide-group wide-step odd-group tiny-step
do
    flags=()
    if [[ $case == *-group ]]
    then
        flags=(--group)
    fi
    code=0
    taskset -c 14 crates/bench/compare/.venv/bin/python3 -B "$folder/panel.py" \
        "$program" joint "${case%-*}" --legacy-exit --seed 41 --pairs 12 --repeat 31 "${flags[@]}" \
        > "$out/joint-$case.json" || code=$?
    printf '%s\n' "$code" > "$out/joint-$case.exit"
done
python3 -BS "$folder/archive/archive.py" "$out/cpu.jsonl" --pack "$out" --legacy-exit
```
