# Supervised Updates on One CPU

The [CPU archive](../../../../measurements/index.md#supervised-archive) covers six workloads with two completion schedules each. Ten cases met both numerical checks. For those cases Burn had a lower median time in all 60 process pairs that waited after each update. JAX had a lower median time in all 60 pairs that waited once per group. The two wide classification cases failed the longer check. Their raw samples remain in the archive.

These observations apply to one host and one seed. The repeats measure latency variation. They give no independent samples of learning quality or calibrated performance verdict.

## Results

The values on either side of a slash are Burn and JAX, in that order. The [workloads](../README.md) use batches of 1, 17, and 128 rows for `tiny`, `odd` and `wide`. Hard and soft classification use `ce` and `soft`. Regression uses `mse`.

* Median and P95 give milliseconds for 32 completed updates per sample. The [summary](../../../../../device/bench/_regression/paired.py) pools 12 × 31 samples per side. The [nearest rank](../../../../../device/bench/_timing.py) for P95 is 354 of 372. Rows per second equal `32 × batch × 1e9 / median_ns`, including repeated rows.
* Each paired column gives the median of 12 Burn/JAX time ratios. Each ratio uses the two workers' own 31 samples for the indicated statistic. P95 uses rank 30 of 31. A value below one means less time for Burn.
* The final column gives the largest [process RSS high-water mark](../../audits/control.py) among 12 workers per side, in MiB. All 144 pairs reported both marks. They cover setup, runtime libraries, training, and evaluation through the longer check. The two maxima need not coincide. Resident and anonymous memory in the archive are later point samples. These counters overlap.

| Case | Median | P95 | Rows per Second | Paired Median | Paired P95 | Peak RSS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ce-odd-group | 2.229 / 0.647 | 2.521 / 0.904 | 244,006 / 840,842 | 3.469 | 3.249 | 8.69 / 542.25 |
| ce-odd-step | 2.262 / 4.108 | 3.278 / 5.438 | 240,527 / 132,426 | 0.550 | 0.560 | 8.37 / 531.38 |
| ce-tiny-group | 1.870 / 0.197 | 3.130 / 0.391 | 17,110 / 162,371 | 9.441 | 9.627 | 7.83 / 535.80 |
| ce-tiny-step | 2.051 / 3.927 | 3.280 / 6.232 | 15,603 / 8,149 | 0.551 | 0.556 | 7.49 / 525.79 |
| ce-wide-group | numerical mismatch | - | - | - | - | 11.79 / 555.45 |
| ce-wide-step | numerical mismatch | - | - | - | - | 11.49 / 541.31 |
| mse-odd-group | 2.600 / 0.611 | 2.818 / 0.735 | 209,248 / 890,505 | 4.253 | 3.993 | 8.04 / 531.27 |
| mse-odd-step | 2.722 / 4.054 | 4.720 / 7.207 | 199,856 / 134,191 | 0.678 | 0.674 | 7.69 / 521.98 |
| mse-wide-group | 6.265 / 3.467 | 6.654 / 3.828 | 653,770 / 1,181,470 | 1.808 | 1.788 | 11.95 / 543.06 |
| mse-wide-step | 6.340 / 7.028 | 7.334 / 8.237 | 646,025 / 582,788 | 0.898 | 0.887 | 11.62 / 529.94 |
| soft-tiny-group | 1.802 / 0.187 | 2.156 / 0.216 | 17,758 / 171,484 | 9.741 | 9.757 | 7.81 / 536.49 |
| soft-tiny-step | 1.864 / 3.284 | 2.635 / 3.604 | 17,163 / 9,744 | 0.568 | 0.585 | 7.43 / 525.92 |

### Failed Checks at 129 Updates

| Case | Pairs | Misses | First Step | Peak Step | Loss Gap | Parameter Gap | Score Gap | Labels Changed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ce-wide-group | 12 | 22 | 90 | 123 | 0.000227094 | 0.00442352 | 0.0106869 | 2 |
| ce-wide-step | 12 | 22 | 90 | 123 | 0.000227094 | 0.00442352 | 0.0106869 | 2 |

Each row counts pairs with the same failure statistics. Misses count training losses outside tolerance per trace. The first and peak steps index losses from one. The gaps are maximum absolute differences across losses, final parameters, and final evaluation scores, respectively. The last column counts different predicted classes on 512 held-out rows.

All 12 archived exit codes were zero because the original controller checked only through step 33 for the exit code. The [current default](../README.md#exit-codes) returns 1 for the two failures at step 129. The reproduction command uses `--legacy-exit` to preserve the historical status. The archive requires `matched` and `trajectory_match` for timing summaries. The [numerical comparison](../_review.py) uses f32 closeness with `5e-6 + 5e-5 × abs(reference)` for each entry. JAX supplies the reference for comparisons between workers. Each worker's first training loss also has an independent f64 reference.

In both wide classification cases, the largest loss gap through step 33 was 1.91e-6 and all predicted classes agreed. All 24 longer traces first crossed the loss tolerance before update 90, at batch index 9 of 16. Burn returned 0.7735894918 and JAX returned 0.7736358047. The gap of 4.63128e-5 exceeded 4.36818e-5. At update 123 the losses were 0.8712500334 and 0.8710229397. After update 129 both workers classified 301 of 512 rows correctly despite two label differences. Held-out cross entropy was 1.02783122 and 1.02788989.

The same failure occurred under both schedules. Parameter and score snapshots cannot locate the first divergent operation. These records alone cannot attribute the discrepancy to Adam powers or matrix rounding.

## Verify Offline

Run from the repository root with Python and the standard library. The command prints and verifies both tables without starting either worker.

```sh
dir=crates/bench/compare/training/supervised/archive
python3 -BS "$dir/archive.py" "$dir/cpu.jsonl" --readme "$dir/README.md"
python3 -BS "$dir/test_archive.py"
```

The first line stores the case list and original SHA-256 digests under file names. Each case retains its exit code and report digest. Consecutive records reference identical evidence within that case by profile number. Every pair keeps its worker order, setup counters, clock samples, raw nanoseconds, and memory readings.

[The verifier](_audit.py) checks the completion schedule, seed order, worker settings, and loss records. Every repeat had zero loss drift here, so the last trace represents every repeat. The controller retains quality metrics, maxima, and first mismatches for the final parameters and evaluation scores. Only those summaries are available for verification. The verifier rebuilds timing and memory summaries and checks each reconstructed report against its original digest. Add `--raw directory` to compare every byte with the original reports and exit files. Use `--extract new-directory` to recover them.

## Pack New Reports

Use the defaults of both [panel.py](../panel.py) and [archive.py](archive.py). Keep each complete report and its actual exit code as `NAME.json` and `NAME.exit` in one directory per execution configuration. The same archive can include multiple seeds, objectives, shapes, and completion schedules. Give each case a distinct name. Keep the CPU plan and eager execution in separate directories.

```sh
dir=crates/bench/compare/training/supervised/archive
python3 -BS "$dir/archive.py" new.jsonl --pack reports
python3 -BS "$dir/archive.py" new.jsonl --raw reports
```

The default format `supervised-pairs-v2` lists both `matched` and `trajectory_match` in the header's `exit_checks`. Exit 0 requires every pair to pass both checks. Exit 1 retains a numerical failure, including one confined to step 129. An execution error with exit 2 lacks a complete comparison. Successful packing confirms that the recorded codes agree with the evidence. A valid archive can contain failures.

To reproduce the historical `supervised-pairs-v1` format, pass `--legacy-exit` to **both** the controller and the packer as shown below. This format checks the exit code through step 33 and still verifies the separate 129-step verdict. The reader selects the rule from the header, including when verifying with `--raw`. It never infers the rule from the observed statuses.

## Repeat the CPU Run

The [HW4](../../../../measurements/hardware.md) run used logical CPU 14 with normal scheduling priority. No other builds or heavy tests from this project ran alongside it. The two workers were alive together and took turns measuring. Each worker went first in six pairs. JAX 0.12.1 used inline CPU dispatch, the highest matrix precision, and native Adam powers. Both workers used f32, checked gradients, seed 41, and a learning rate of 0.004.

Each worker ran three warmups and another three immediately before its measured block. Every sample reset the model and Adam, then performed one update before timing. The `step` timer included 32 loss reads and waits. The `group` timer covered one Burn `fit_prepared` call or one JAX scan, including all losses and a final wait. The [timing protocol](../README.md#choose-the-completion-boundary) excludes packing, compilation, evaluation, and communication. The longer check used separate storage in group mode.

The following Bash commands give the build, environment, and case order. Use the comparison Python environment and adjust the worker path for a shared Cargo target directory. A new run gets its own archive.

```bash
set -e
cargo build --locked --manifest-path crates/burn/Cargo.toml --features cpu-fast --example supervised --release
worker=crates/burn/target/release/examples/supervised
folder=crates/bench/compare/training/supervised
py=crates/bench/compare/.venv/bin/python3
out=supervised-cpu
mkdir "$out"
sha256sum "$worker" "$folder"/*.py > "$out/hashes"
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=false OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1
for name in ce-odd-{step,group} mse-wide-{group,step} soft-tiny-{step,group} \
            ce-wide-{group,step} mse-odd-{step,group} ce-tiny-{group,step}
do
    IFS=- read -r objective shape mode <<< "$name"
    flag=
    if [[ $mode == group ]]; then flag=--group; fi
    code=0
    taskset -c 14 "$py" -B "$folder/panel.py" "$worker" "$objective" "$shape" \
        --legacy-exit --seed 41 --pairs 12 --repeat 31 $flag > "$out/$name.json" || code=$?
    printf '%s\n' "$code" > "$out/$name.exit"
done
python3 -BS "$folder/archive/archive.py" "$out/new.jsonl" --pack "$out" --legacy-exit
```

Pack each device and build separately. The same command accepts complete GPU reports with matching exit files. Missing counters stay null. GPU residency is a point sample after both workers finish. It cannot measure peak device memory.
