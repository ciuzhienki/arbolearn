# Gradient Validation Inside the CUDA Graph

Moving the gradient check into Adam removed **32 separate kernel executions** in every 32-update sequence. The host still submitted four CUDA graphs and eight direct refresh kernels. Each graph replay executed eight fewer nodes. This explains where the work changed. Use the separate [paired Rust measurements](../../controls/guard/README.md) for latency and the [JAX comparison](../../archive/guard/README.md) for relative performance.

## Kernel Activity

Each row represents one Nsight Systems capture on an A16. The reference runs a separate gradient check. The optimized worker checks the gradient as Adam loads it. Both replay four groups of eight updates on the same packed inputs. Checks and Adam count kernel executions inside the graph. The three time columns sum kernel durations in microseconds. All Kernel Time includes direct refreshes.

| Case | Build | Graph Kernels | Checks | Adam | Check Time | Adam Time | All Kernel Time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ce-odd | reference | 548 | 32 | 32 | 53.088 | 68.736 | 1088.181 |
| ce-odd | optimized | 516 | 0 | 32 | 0.000 | 69.248 | 1036.023 |
| mse-wide | reference | 548 | 32 | 32 | 53.824 | 76.861 | 1442.032 |
| mse-wide | optimized | 516 | 0 | 32 | 0.000 | 77.759 | 1388.401 |
| soft-tiny | reference | 420 | 32 | 32 | 54.814 | 65.727 | 586.425 |
| soft-tiny | optimized | 388 | 0 | 32 | 0.000 | 70.720 | 536.352 |

The 32 Adam kernels together took 0.512 µs longer on hard classification, 0.898 µs longer on regression, and 4.993 µs longer on soft classification. The separate checks had taken 53 to 55 µs. Total kernel time fell by 52.158, 53.631, and 50.073 µs respectively. These sums describe GPU activity in one trace per build and case. Profiling can affect execution.

## Submissions, Transfers, and Waits

All six sequence captures showed the same host operations and memory totals.

- The host issued 12 launch calls. Two direct refreshes preceded each graph launch. The graph kernel counts above exclude these eight refreshes.
- Four copies returned the 32 f32 losses to the host in 128 bytes. The range contained no host-to-device or device-to-device copies.
- Two event waits and one context wait appeared in each capture. A context wait can occur after the profiler stop call.
- Driver records showed 44.126 MiB of peak device storage and 8 MiB of pinned host storage. These values can include pooled buffers. The warmed ranges contained no CUDA allocation calls, module loads, host callbacks, or graph setup.

Intervals with no recorded GPU activity between the first and last kernels or transfers varied substantially. In regression their sum was 501.916 µs for the reference and 279.806 µs for the optimized build. Those gaps alone cannot identify a scheduling cost or its cause.

## Numerical Checks

The [capture boundary](../README.md#capture-boundary) covers updates 2 through 33, the final read of all 32 losses in four copies, and completion. Every process performed six warmup fits before the observed fit. The prefix and the final validation predictions were outside the range.

Each capture also checked eager Burn, gradient replay, and sequence replay against the [JAX scan](../../jax_peer.py) on the same export. All passed. The two Rust builds produced identical comparison records across all three tasks. The largest absolute gaps against JAX were below 2.63 × 10⁻⁶ for losses, 4.77 × 10⁻⁷ for parameters, and 5.73 × 10⁻⁶ for validation scores. No predicted class changed.

## Verify the Captures

The [reference archive](../../../../../measurements/index.md#supervised-profiling) and [optimized archive](../../../../../measurements/index.md#supervised-profiling) keep the profile summaries, worker hashes, profiler version, exit codes, and the checked order and duration of each refresh and graph. The uncompressed SHA-256 digests follow.

```text
reference b5a099dbcfdb2c223bb6f63c0aba3b3e48ac5eb5c8e33fffd48a819b6dfa3c82
optimized 9fed07db56429091d44050fd2bfaf821498489ecaea5d640a4d44a2b01113dfd
```

Run the [comparison](compare.py) and [fault tests](test_compare.py) from the project root with the Python standard library. Pass the original capture root to `compare.py` to repeat the SQLite checks and verify the archived bytes.

```sh
d=crates/bench/compare/training/supervised
python3 -BS "$d/profiling/guard/compare.py" --readme
python3 -BS "$d/profiling/guard/test_compare.py"
```

## Collect New Traces

Use the same two executables as the [Rust comparison](../../controls/guard/README.md) at `$bin/reference/supervised` and `$bin/optimized/supervised`. Both traces use the JAX worker from the direct JAX comparison. The original host used driver 580.178.04, JAX 0.12.2, and Nsight Systems 2026.5.2.448-265239295993v0.

On an idle A16, set `out` to a fresh directory. Follow the [layout capture format](../columns/README.md#collect) for `columns8` only. Keep the raw profiles private because profiler metadata can include local paths.

```sh
set -eu
d=crates/bench/compare/training/supervised
py=crates/bench/compare/.venv/bin/python3
mkdir "$out"
for arm in reference optimized; do
    root="$out/$arm"
    worker="$bin/$arm/supervised"
    mkdir "$root"
    nsys --version > "$root/nsys.txt"
    sha256sum "$worker" "$d/capture.py" "$d/_fixture.py" "$d/jax_peer.py" \
        "$d/panel.py" "$d/_review.py" "$d/variants.py" "$d/windows.py" > "$root/workers"
    for case in ce-odd mse-wide soft-tiny; do
        mkdir "$root/$case"
        dest="$root/$case/columns8"
        status=0
        "$py" -B "$d/capture.py" "$worker" "${case%-*}" "${case#*-}" \
            "$dest" --width 8 --seed 41 --columns || status=$?
        printf '%s\n' "$status" > "$dest.exit"
    done
done
```

The reader needs each `columns8.exit`, `columns8/profile.json`, and `columns8/sequence.sqlite` along with the two manifests per build. A new collection has different timestamps and durations. To check it independently while preserving the archived results, use the same reader in memory.

```sh
python3 -BS - "$d/profiling/guard" "$out" <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import compare

root = Path(sys.argv[2])
data = {
    arm: compare.verify.source(root / arm, pairs=compare.PAIRS)
    for arm in compare.ARMS
}
print(compare.audit(data))
PY
```
