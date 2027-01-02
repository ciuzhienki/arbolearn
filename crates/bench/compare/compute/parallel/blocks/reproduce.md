# Reproduce the Block Solvers

## Offline Checks

Run from the repository root. No accelerator, network, or saved measurement is needed for these checks.

```bash
d=crates/bench/compare/compute/parallel/blocks
(cd "$d" && sha256sum --strict --quiet -c sources.sha256)
python3 -BS -m unittest discover -s "$d/kernel"
python3 -BS "$d/test_limits.py"
```

To check the [archived observations](../../../../measurements/README.md), use `scripts/test/compute blocks`. An [archive check](evidence.py) also verifies the recorded host binary fingerprints. The [review](review.py) requires all three records. It checks the execution sequence, controls, measurements, input commitments, and published aggregates on the CPU. A digest identifies a retained table. It cannot recover discarded floating point fields. Missing or modified input is an error. This path does not time a second run.

## Build the Host Executables

Both studies ran on Linux x86-64 with [HW4](../../../../measurements/hardware.md), Rust 1.101.0 and Python 3.11.18. Use Bash, GNU core utilities, `taskset` and a CPU with AVX2 and FMA. The four-chain control uses one host thread. Use a new directory for each run. Start here also when [checking the corrections](../bitwise/reproduce.md).

```bash
set -euo pipefail
d=crates/bench/compare/compute/parallel/blocks
mkdir -p archives/lab
w=$(mktemp -d "$PWD/archives/lab/blocks.XXXXXXXX")
flags=(--edition=2024 -Copt-level=3 -Ctarget-feature=+avx2,+fma -Ccodegen-units=1 -Dwarnings)
rustc "${flags[@]}" "$d/host/prepare.rs" -o "$w/prepare"
rustc "${flags[@]}" "$d/host/host.rs" -o "$w/host"
(cd "$w" && sha256sum prepare host)
```

The local fingerprints recorded before collection were as follows. A toolchain or build path change can affect these hashes.

```text
2210c473fa0fc6248202c2de88295f7c33089a591abf74c74fcc328fb41615e0  prepare
595af01fdca5d284f1b5830065f20434b7b05b658fdc65b920936efdf63f53f1  host
```

A separate host simulation on Linux requires a C++17 compiler with `ucontext`. It checks the [constructed limits](limits.md) against the kernel and the Rust scorer.

```bash
g++ -std=c++17 -O2 -ffp-contract=off -mfma -Wno-unknown-pragmas \
    "$d/kernel/block_sim.cpp" -o "$w/block_sim"
python3 -BS "$d/test_limits.py" "$w/block_sim" "$w/host"
```

## Collect Another Hardware Sample

Use the same shell after building the host executables. The [runtime](kernel/runtime.py) loads `libcuda.so.1` and `libnvrtc.so.12` and requires `nvidia-smi` for sampling. The run used HW4, compute capability 7.5, driver 620.85.02 and NVRTC 12.8. One host thread was pinned to logical CPU 5 at nice 15. The machine had other work and no reserved clocks. The [schedule](protocol.md) interleaves the solvers and measures the synchronized delivery endpoints separately. The device and the host checks share the session. Do not interpret average utilization as occupancy.

```bash
export CUDA_CACHE_PATH="$w/jit"
mkdir "$CUDA_CACHE_PATH"
nice -n 15 taskset -c 5 python3 -BS "$d/kernel/collect.py" "$w" "$w/records"
python3 -BS "$d/review.py" --records "$w/records" --output "$w/tables"
```

The [inputs](../../../../measurements/samples.md) (`../horizons/blind.txt`) and code reproduce a particular panel. New timing, resource, and binary metadata are expected. Durations in the tables are microseconds unless the field gives another unit. Keep fresh observations and summaries in the working directory. Compare the resulting gates and exceptions with the [original report](README.md) before making a new claim.
