# Restore the Recorded Student Sources

These steps are optional. Use them to compare a [new run](reproduce.md#build-the-gpu-worker) with `heads91`, `shared84`, or `matched80`. Each label selects a Rust implementation **and** a JAX worker. Cargo features alone cannot select the earlier code.

## Before the GPU Build

Start in the root of a fresh disposable copy of the `heads91` source tree. In the same Bash session as the GPU build, set `label=shared84` or `label=matched80` to restore an earlier run. Leave `label` unset to verify `heads91`. The commands check each stage as they go back through the revisions.

```bash
set -e
label=${label:-heads91}
report=docs/performance/burn/updates/continuous/residual
revert_student_change() {
  git apply --check -R "$report/source/$1.patch"
  git apply -R "$report/source/$1.patch"
}
python3 -BS "$report/sources.py" heads91
case "$label" in
  heads91) ;;
  shared84|matched80)
    revert_student_change shared84-to-heads91
    revert_student_change jax84-to-heads91
    python3 -BS "$report/sources.py" shared84
    if [[ $label == matched80 ]]; then
      revert_student_change matched80-to-shared84
      python3 -BS "$report/sources.py" matched80
    fi ;;
  *) exit 1 ;;
esac
```

Reversing the [output head change](source/shared84-to-heads91.patch) restores the Burn modules from `shared84`. Reversing the [activation change](source/matched80-to-shared84.patch) then restores `matched80`. The patches remove module declarations. They leave two unused files on disk in `shared84` and three in `matched80`.

Reversing the [JAX patch](source/jax84-to-heads91.patch) restores the same Python worker for both older runs. It keeps the original input arrays and the previous fit's parameters alive for longer. Use this version for timing and profiling those runs. The host driver keeps its current checks of the executable, input, and results.

## What the Check Covers

The [checker](sources.py) uses the bytes sent to [HW5](../../../../../../crates/bench/measurements/hardware.md). It verifies each of the following sets separately.

- Burn includes `crates/burn/Cargo.toml`, `crates/burn/examples/othello.rs` and the Rust, CUDA, and header files under `crates/burn/src`, `crates/burn/bench`, `crates/burn/examples/othello`, and `crates/bench/compare/src/othello`. It skips the unused files described above. The counts for `heads91`, `shared84`, and `matched80` are 255, 253, and 252.
- JAX covers `__init__.py`, `student.py`, and `worker.py` under `crates/bench/compare/python/othello_fit`.

The checker sorts relative paths and writes one UTF-8 line per file into a SHA-256 digest. Each line consists of the lowercase SHA-256 of the file, two spaces, the path, and a line feed.

The surrounding MCTS and device crates, dependencies, lockfiles, compilers, other Python modules, and GPU libraries fall outside these checks. Verify the [input records](reproduce.md#verify-the-input-bytes) separately and record the digest of each new executable.

## Before the ReLU Audit

Only `shared84` needs a further change. After timing and profiling it, restore the newer Python files for the [derivative probes](audit.md#reproduce-the-check). This matches the separate audit run. The updated objective accepts the probe's activation callback. Keep the same Rust executable. The audit checks the new worker's final weights and loss history against its own timed results.

```bash
if [[ $label == shared84 ]]; then
  git apply --check "$report/source/jax84-to-heads91.patch"
  git apply "$report/source/jax84-to-heads91.patch"
fi
```
