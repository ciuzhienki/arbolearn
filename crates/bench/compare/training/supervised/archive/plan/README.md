# CPU Execution Plan for Supervised Updates

**The Rust plan had a lower median in all 168 eligible process pairs and a lower P95 in 162.** The six exceptions to the P95 result came from wide regression and wide soft classification. In wide hard classification, all 12 pairs passed through update 33 and failed the 129-update check. The [archive](../../../../../measurements/index.md#supervised-archive) retains those failures. Their timings stay out of the comparison.

The [Rust worker](../../../../../../burn/bench/supervised.rs) selects the experimental [CPU plan](../../../../../../burn/bench/supervised/plan.rs) only with `--cpu-plan`. Burn exports the initial weights and prepares the Flex batches. The plan runs a fixed two-layer ReLU network with shared [matrix operations and Adam state](../../../../../../burn/src/_matrix/fit.rs), explicit gradients, and reusable buffers. Each call copies the state to a working buffer and commits it only on success. The worker imports the resulting weights into Burn for evaluation. The [ordinary Burn results](../joint/README.md) cover a different training path.

## Warm Updates

The [workloads](../../README.md#run) use batches of 1, 17, and 128 for `tiny`, `odd`, and `wide`. The objectives cover hard classification (`ce`), soft classification (`soft`), regression (`mse`), and the sum of mean soft cross-entropy per row and mean squared error per regression element (`joint`). The Rust and [JAX](../../jax_peer.py) workers share initial f32 parameters and rows. Each sample starts with zero Adam moments and clock, uses a learning rate of 0.004, and completes one update before timing the next 32.

* `group` keeps the prefix and the next 32 batches resident, cycling through 16 distinct batches. One `CpuFit::fit` call or one JIT-compiled `jax.lax.scan` completes all 32 updates. Both sides check gradients and wait for all losses and state before stopping the timer.
* `step` keeps 16 distinct batches resident. Both sides check and finish each update before proceeding. Rust calls `CpuFit::fit([batch])` and JAX dispatches one compiled step from Python. The timing includes those calls and waits. Only `joint` used both schedules.

Rust compiled ahead of time. JAX 0.12.1 used inline CPU dispatch, the highest f32 matrix precision, and its native Adam powers. Each worker ran three warmup fits twice before measurement. Setup, input preparation, evaluation, and communication fall outside the warm timings. The step results include Python overhead. Grouping gives a closer comparison of complete compiled loops.

Entries give Rust / JAX. Median and P95 pool 12 × 31 samples per worker in milliseconds. Rows per Second counts all `32 × batch` rows at the pooled median. Paired columns give the median of 12 Rust/JAX ratios of block statistics. P95 uses [nearest rank](../../../../../../device/bench/_timing.py) 30 of 31 within blocks and 354 of 372 in the pool. Peak RSS gives the largest process high-water mark in MiB through evaluation at 129 updates, including runtime libraries and JAX compilation. The Rust build ran separately.

| Case | Median | P95 | Rows per Second | Paired Median | Paired P95 | Peak RSS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ce-odd-group | 0.231 / 0.634 | 0.272 / 0.929 | 2,352,941 / 857,957 | 0.364 | 0.368 | 7.41 / 542.99 |
| ce-tiny-group | 0.050 / 0.191 | 0.089 / 0.313 | 646,262 / 167,105 | 0.265 | 0.292 | 7.19 / 536.54 |
| ce-wide-group | numerical mismatch | - | - | - | - | 11.14 / 556.37 |
| joint-odd-group | 0.227 / 0.650 | 0.304 / 0.824 | 2,395,231 / 836,297 | 0.354 | 0.358 | 7.45 / 542.39 |
| joint-odd-step | 0.238 / 4.344 | 0.425 / 6.928 | 2,285,465 / 125,229 | 0.056 | 0.062 | 6.95 / 531.38 |
| joint-tiny-group | 0.050 / 0.188 | 0.059 / 0.274 | 645,168 / 170,483 | 0.267 | 0.246 | 7.10 / 538.67 |
| joint-tiny-step | 0.051 / 3.272 | 0.063 / 4.409 | 623,733 / 9,779 | 0.016 | 0.016 | 6.80 / 529.84 |
| joint-wide-group | 3.339 / 3.616 | 3.648 / 5.160 | 1,226,773 / 1,132,854 | 0.932 | 0.936 | 11.11 / 558.18 |
| joint-wide-step | 3.419 / 7.613 | 5.710 / 10.790 | 1,198,021 / 538,058 | 0.452 | 0.481 | 10.88 / 545.15 |
| mse-odd-group | 0.200 / 0.623 | 0.246 / 0.918 | 2,714,659 / 873,105 | 0.322 | 0.324 | 7.24 / 531.95 |
| mse-tiny-group | 0.047 / 0.180 | 0.052 / 0.219 | 681,163 / 177,464 | 0.260 | 0.246 | 7.00 / 527.09 |
| mse-wide-group | 3.133 / 3.510 | 4.680 / 4.931 | 1,307,556 / 1,166,954 | 0.897 | 0.905 | 11.01 / 543.31 |
| soft-odd-group | 0.228 / 0.630 | 0.248 / 0.660 | 2,389,046 / 863,454 | 0.361 | 0.365 | 7.43 / 543.23 |
| soft-tiny-group | 0.049 / 0.194 | 0.060 / 0.271 | 648,292 / 164,886 | 0.254 | 0.247 | 7.19 / 537.28 |
| soft-wide-group | 3.447 / 3.649 | 3.970 / 4.217 | 1,188,115 / 1,122,517 | 0.951 | 0.956 | 11.15 / 556.16 |

### Failed Checks at 129 Updates

| Case | Pairs | Misses | First Step | Peak Step | Loss Gap | Parameter Gap | Score Gap | Labels Changed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ce-wide-group | 12 | 22 | 90 | 123 | 0.000227034 | 0.00442352 | 0.0106869 | 2 |

The [numerical check](../../_review.py) uses `5e-6 + 5e-5 × abs(reference)` against JAX for losses, parameters, and scores. It checks the first loss independently in f64. All 180 pairs passed at 0, 1, and 33 updates, so all 15 archived commands returned zero. The [current default](../../README.md#exit-codes) also requires the 129-update check and returns 1 for wide hard classification. The example reproduces the historical codes with `--legacy-exit` on both commands. Omit both flags for [new v2 archives](../README.md#pack-new-reports). Repeated losses matched exactly within each worker and shorter traces matched the corresponding prefixes.

Every failed pair missed tolerance on the same 22 losses. At update 90 the first loss gap was 0.00004667 against an allowance of 0.00004368. The maximum loss gap came at update 123. Final parameters and scores also exceeded tolerance. Both workers classified 301 of 512 examples correctly, yet chose different classes on two rows. The saved summaries do not locate the first parameter divergence between checkpoints.

## Worker Pairs and Held-Out Quality

To reproduce Lower Median / P95, sort each worker's 31 `times_ns` values within each eligible pair. Count how often Rust took less time at ranks 16 and 30 separately. Rust had a lower median in all 132 eligible grouped pairs and a lower P95 in 126. Both values favored Rust in all 36 stepwise pairs, which covered only the joint objective.

First Request gives median Rust / JAX milliseconds for the first three warmup fits together, including communication and any deferred compilation after setup. Each pair used fresh processes. Each side ran first six times. The controller set single-thread limits and pinned both workers to one logical CPU on [HW4](../../../../../measurements/hardware.md) with `taskset -c 14`. Background work could share the physical core.

Correct gives the number of correct classifications among 512 held-out examples after 129 updates. CE, RMSE, and MAE give cross-entropy, root mean squared error, and mean absolute error. Each quality cell shows a single value where both workers agree at the displayed precision. Classification uses only the class columns. Every pair repeats seed 41. This measures timing variation on one synthetic fixture per workload. The [study across seeds](../../quality/README.md) uses a separate implementation and cannot establish generalization for this plan.

| Case | Lower Median / P95 | First Request | Correct | CE | RMSE | MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ce-odd-group | 12 / 12 | 104.45 / 1968.20 | 390 | 0.55597 | - | - |
| ce-tiny-group | 12 / 12 | 0.60 / 1519.82 | 231 | 1.03997 | - | - |
| ce-wide-group | - | - | 301 | 1.02783 / 1.02789 | - | - |
| joint-odd-group | 12 / 12 | 111.73 / 2144.70 | 447 | 0.51393 | 0.27511 | 0.21716 |
| joint-odd-step | 12 / 12 | 113.81 / 1136.64 | 447 | 0.51393 | 0.27511 | 0.21716 |
| joint-tiny-group | 12 / 12 | 0.59 / 1590.24 | 315 | 0.68220 | 0.62667 | 0.49584 |
| joint-tiny-step | 12 / 12 | 0.50 / 838.26 | 315 | 0.68220 | 0.62667 | 0.49584 |
| joint-wide-group | 12 / 12 | 116.98 / 2632.29 | 388 | 1.14644 | 0.24201 | 0.19159 |
| joint-wide-step | 12 / 12 | 133.26 / 1490.05 | 388 | 1.14644 | 0.24201 | 0.19159 |
| mse-odd-group | 12 / 12 | 103.80 / 1607.13 | - | - | 0.29502 | 0.23323 |
| mse-tiny-group | 12 / 12 | 0.56 / 1152.18 | - | - | 0.64964 | 0.52531 |
| mse-wide-group | 12 / 8 | 120.90 / 1884.09 | - | - | 0.24307 | 0.19268 |
| soft-odd-group | 12 / 12 | 101.25 / 1952.64 | 391 | 0.88971 | - | - |
| soft-tiny-group | 12 / 12 | 0.59 / 1543.38 | 224 | 1.08874 | - | - |
| soft-wide-group | 12 / 10 | 116.37 / 2390.19 | 297 | 1.91991 | - | - |

## Verify and Repeat

Run the [offline check](review.py) from the repository root with the Python standard library. It verifies the archive digest, reconstructs all 15 reports with the [archive reader](../archive.py), and checks all tables. Add `--raw DIRECTORY` to the second command to compare the original reports and exit codes byte for byte.

```sh
folder=crates/bench/compare/training/supervised
python3 -BS "$folder/archive/plan/review.py"
python3 -BS "$folder/archive/archive.py" "$folder/archive/plan/cpu.jsonl"
```

For a new run, use the comparison environment or install the CPU packages below in a fresh environment. The offline build assumes Cargo already has the locked dependencies. Adjust the executable path for a shared target directory.

```bash
set -e
folder=crates/bench/compare/training/supervised
python3.12 -m venv plan-env
py=plan-env/bin/python3
"$py" -m pip install jax==0.12.1 numpy==2.5.5
unset RUSTFLAGS
CARGO_INCREMENTAL=0 cargo build --offline --locked --manifest-path crates/burn/Cargo.toml \
    --release --no-default-features --features cpu-fast,search,mlp-plan --example supervised
program=crates/burn/target/release/examples/supervised
out=plan-cpu
mkdir "$out"
sha256sum "$program" "$folder"/{panel,_fixture,_review,jax_peer}.py \
    crates/burn/bench/supervised{.rs,/plan.rs} crates/burn/src/{_matrix/fit,_loss/host}.rs > "$out/hashes"
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=false RAYON_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
for case in joint-tiny-group joint-odd-group joint-wide-group ce-wide-group \
    mse-odd-group soft-tiny-group joint-wide-step joint-odd-step joint-tiny-step \
    soft-wide-group ce-tiny-group mse-wide-group ce-odd-group mse-tiny-group soft-odd-group
do
    IFS=- read -r objective shape mode <<< "$case"
    flags=(--cpu-plan)
    if [[ $mode == group ]]
    then
        flags+=(--group)
    fi
    code=0
    taskset -c 14 "$py" -B "$folder/panel.py" "$program" "$objective" "$shape" \
        --legacy-exit --seed 41 --pairs 12 --repeat 31 "${flags[@]}" > "$out/$case.json" || code=$?
    printf '%s\n' "$code" > "$out/$case.exit"
done
python3 -BS "$folder/archive/archive.py" "$out/cpu.jsonl" --pack "$out" --legacy-exit
```
