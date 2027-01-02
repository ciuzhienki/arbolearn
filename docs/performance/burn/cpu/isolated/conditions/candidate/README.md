# Repeating the Two Double DQN Comparisons

All eight Rust/JAX timing metrics met the 5% slowdown margin on these two replays. **The combined check remained inconclusive** because the same Rust binary compared against itself showed large pooled P95 shifts on Lake.

The [earlier study](../README.md#independent-process-pairs) left three training metrics unresolved. The replay and JAX worker fingerprints match that run. The Rust binary changed from `1d764d6cdec1` to `c1c3c741d01a`, the order seeds changed and each comparison grew from 16 to 24 pairs. No optimization targeted the CPU schedule. This repeat cannot attribute a change to the binary.

## Process Pairs

Each pair ran two fresh processes sequentially on logical CPU 2 with balanced starting order. Each process ran training first. For each operation it made 11 warmup calls and then spent at least 75 ms on additional calls. The timed blocks contained 41 fits or 1,601 resident predictions. Each fit used 16 updates, batch 96, hidden width 128 and a target copy every eight updates. JAX 0.12.1 used inline CPU dispatch, a fully unrolled scan on Cliff and a static fit on Lake.

[Timings](../../../../../../../crates/bench/measurements/samples.md) (`timings.csv`) include first calls and warmed throughput. The paired columns give medians of within-pair Rust/comparator ratios. Each pooled column divides the two P95s over all calls for that task and operation.

| Task | Comparator | Pairs | Paired Fit P50 / P95 | Pooled Fit P95 | Paired Prediction P50 / P95 | Pooled Prediction P95 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Cliff | JAX | 24 | 0.8100 / 0.8268 | 0.8645 | 0.3866 / 0.3449 | 0.5409 |
| Lake | JAX | 24 | 0.6159 / 0.6141 | 0.6288 | 0.1779 / 0.1662 | 0.1696 |
| Cliff | Rust A/A | 12 | 1.0002 / 0.9952 | 0.9968 | 1.0092 / 1.0080 | 1.0118 |
| Lake | Rust A/A | 12 | 0.9988 / 1.0041 | 1.2480 | 0.9904 / 0.9847 | 0.7681 |

The [evidence](../../../../../../../crates/bench/measurements/samples.md) (`evidence.csv`) uses [simultaneous 95% intervals](../../../../../regression/pairs.md) for four metrics per report. On Lake A/A the training P95 interval was 0.9785 to 1.1322. Omitting one pair at a time moved the pooled training P95 ratio across 1.0392 to 1.3819 and prediction P95 across 0.5874 to 1.5595. All reported results retain every pair.

## Tail Concentration

[CPU observations](../../../../../../../crates/bench/measurements/index.md#burn-cpu-isolated) bracket 288 timed blocks. Both frequency readings stayed near 2.3 GHz. The counters on CPU 10 (the SMT sibling) measure activity in coarse ticks and cannot identify a process.

- On Cliff Rust/JAX, nine of 24 training blocks per side recorded busy sibling ticks. Those blocks contained all 50 calls per side at or above the pooled P95. They fell in pairs 10 to 18 for Rust and 10, 12 to 17 for JAX. Neither Cliff A/A worker recorded any busy sibling ticks.
- On Lake Rust/JAX, Rust block 21 contributed 40 of 50 training tail calls and recorded two busy ticks out of seven. Rust block 11 contributed 1,324 of 1,923 prediction tail calls with only one observed sibling tick, idle. The samples cannot establish the cause of the tails.

Median first fits took 103 / 8,527 ms on Cliff and 100 / 6,350 ms on Lake (Rust / JAX). [Peak worker RSS](../../../../../../../crates/bench/measurements/samples.md) (`memory.csv`) reached 10.43 / 799.71 MiB and 9.72 / 702.13 MiB respectively, including runtime. Maximum absolute gaps were 4.53e−6 for Q, 3.82e−6 for loss and 2.39e−7 for weights. Mean and starting-state returns matched. Repeated processes on a single seed provide no independent policy replications.

## Reproduction

Use Bash from the repository root and the comparison environment with JAX and jaxlib 0.12.1. Check the local topology before selecting a CPU. The archived runs used sibling set `2,10`.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export JAX_PLATFORMS=cpu RAYON_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH JAX_ENABLE_X64
py=$PWD/crates/bench/compare/.venv/bin/python3
b=crates/bench/compare/training
dir=$(mktemp -d)
cargo build --release --manifest-path crates/burn/Cargo.toml --locked --no-default-features \
    --features cpu-fast,mlp-plan --example q_control --target-dir "$dir/build"
bin=$dir/build/release/examples/q_control
cat /sys/devices/system/cpu/cpu2/topology/thread_siblings_list
run_panel() {
    local name=$1 blocks=$2 task=$3 seed=$4 rc=0
    shift 4
    taskset -c 2 "$py" -B "$b/control.py" "$bin" --engine schedule \
        --task "$task" --method double --seed 27557 --workers 1 \
        --steps 16 --batch 96 --hidden 128 --sync 8 --first-operation train \
        --isolate-workers --blocks "$blocks" --warmup 11 --warmup-ms 75 \
        --repeat 41 --infer-repeat 1601 --order-seed "$seed" --diagnostics \
        --gate --check-trace --json "$dir/$name.json" "$@" || rc=$?
    printf '%s %s\n' "$name" "$rc"
    if ((rc > 1)) || ! test -s "$dir/$name.json"; then exit 2; fi
}
run_panel control-cliff 12 cliff 105739 --reference "$bin"
run_panel full-cliff 24 cliff 105977 --jax-cpu-dispatch inline --jax-unroll 0
run_panel static-lake 24 lake 106153 --jax-cpu-dispatch inline --jax-static
run_panel control-lake 12 lake 106279 --reference "$bin"
reports=("$dir"/{full-cliff,static-lake,control-cliff,control-lake}.json)
export_panel() {
    "$py" -BS "$b/control_table.py" --phase host-candidate "$@" "${reports[@]}"
}
export_panel > "$dir/timings.csv"
export_panel --memory > "$dir/memory.csv"
export_panel --cpu-conditions > "$dir/cores.csv"
"$py" -BS "$b/control_evidence.py" --margin 0.05 "$dir"/{full-cliff,static-lake}.json \
    --aa "$dir/control-cliff.json" --aa "$dir/control-lake.json" > "$dir/evidence.csv"
```

Adding `--check` to the last command returned 3 with the controls and 0 with both `--aa` arguments omitted. The [offline checker](../check.py) can verify the 16 paired ratios directly from the archive. Pooled tails and omission diagnostics require the per-call JSON.

```bash
cd docs/performance/burn/cpu/isolated/conditions
python3 -BS - <<'PY'
import csv
from check import verify
with open("candidate/cores.csv", newline="") as cores, open("candidate/evidence.csv", newline="") as evidence:
    verify(list(csv.DictReader(cores)), list(csv.DictReader(evidence)))
PY
```
