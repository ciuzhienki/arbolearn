# CUDA Stream Ordering for Vendor Calls

The [shared call site](../../../burn/src/_cube/vendor.rs) plans a layout on the caller and binds fresh storage on the CUDA service. **The binding and the write must share a submission.** Both matrix products and spatial filters use this path. No device-wide wait is required.

## Reproduce the Ordering Test

Use an eager CUDA device with at least two physical streams. Run on an idle device without launch blocking or a profiler.

```sh
cargo test --manifest-path crates/burn/Cargo.toml --release --locked \
    --no-default-features --features cube-blas --lib \
    binding_and_write_share_one_service_call -- \
    --ignored --nocapture --test-threads=1
```

The [test](../../../burn/src/_cube/vendor/ordering.rs) forces the following sequence on the service. This removes dependence on host thread scheduling.

1. Stream A owns a source tensor. In the control, it also acquires the destination.
2. Stream B consumes the older source. CubeCL waits on an event from A and updates its record of how far B has followed A.
3. A queues a bounded host callback, a producer marker and a four-byte write. In the new path A acquires its destination during this same service call.
4. B resolves the destination and records a consumer marker. After that marker completes, the test queries the producer marker. Only A reads back the written value.

With CubeCL 0.11.4, `MultiStream::apply_analysis` records the origin stream's current cursor when B waits on the source. If A binds the destination before that wait, the cursor can already include the destination. The later write alone need not advance the slice cursor. B can therefore miss the dependency on the write. See `cubecl-server/src/stream/event.rs` in that release.

On [HW5](../../measurements/hardware.md) with driver 580.82.07, the consumer overtook the producer in **4 of 4** control trials and **0 of 4** trials with deferred binding. Two passes alternated the order ABBA. A zero in both arms makes the control inconclusive. Check whether the upstream event protocol changed before modifying the test. The 150 ms callback makes ordering visible. Its duration has no bearing on production latency.

## Debug Builds on Linux

The CUDA dependency graph includes CubeCL's LLVM backend even when launching no kernels. On AArch64 with Rust 1.100.1 and the locked dependencies, GNU BFD reported unresolved LLVM native initialization and ORC JIT symbols while linking the `othello` test harness. Changing just the final linker to the LLD executable supplied with Rust allowed both parser and serialization tests to run. A dependency optimization override alone did not resolve the error.

For this specific failure on a host using a GCC-compatible linker driver, the following builds only the requested harness with the extra arguments. It leaves system LLVM and the other targets alone.

```sh
set -eu
host=$(rustc -vV | awk '/^host:/ {print $2}')
linkers=$(rustc --print sysroot)/lib/rustlib/$host/bin/gcc-ld
test -x "$linkers/ld.lld"
features=profile-rolling,resident,cube-lt,mlp-plan,cube-dnn,search
report=$(mktemp)
trap 'rm -f "$report"' EXIT
cargo rustc --locked --manifest-path crates/burn/Cargo.toml --profile test \
    --no-default-features --features "$features" --example othello \
    --message-format=json -- -Clink-arg="-B$linkers" -Clink-arg=-fuse-ld=lld >"$report"
program=$(python3 -BS - "$report" <<'SCRIPT'
import json, sys
with open(sys.argv[1]) as source:
    (program,) = (
        row["executable"] for row in map(json.loads, source)
        if row["reason"] == "compiler-artifact" and row.get("executable")
        and row["target"]["name"] == "othello" and row["profile"]["test"]
    )
print(program)
SCRIPT
)
"$program" student_trace_
```

These two tests can run on a CPU. The stream test above requires a real CUDA device.
