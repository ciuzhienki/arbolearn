# Test CUDA Snapshots and Row Views Separately

A read from a cloned tensor can return values written after the read, even on a packed tensor with no slicing. On [HW5](../../measurements/hardware.md), `burn-cubecl 0.22.1` returned **4 instead of 3** when the caller obtained `TensorData`, incremented another alias, waited for that write, and only then inspected the bytes. An aligned slice in the original dependency gave the same result.

## Why the Order Matters

[Burn reads a tensor](https://docs.rs/crate/burn-cubecl/0.22.1/source/src/ops/base.rs) by converting its handle into a binding. The binding keeps the allocation alive. The [in-place mutation check](https://docs.rs/crate/cubecl-runtime/0.11.4/source/src/memory_management/handle.rs) counts handles. Once the read returns, another handle can appear unique and overwrite the buffer. [CubeCL's lazy reader](https://docs.rs/crate/cubecl-runtime/0.11.4/source/src/client.rs) explicitly requires the source to stay unchanged until first access. Reading the snapshot during test setup hides the failure.

The [snapshot patch](cuda-snapshot.patch) keeps the handle until the read returns. It eagerly reads shared storage and keeps the asynchronous runtime's existing eager behavior. On the ordinary threaded runtime the exclusive case still defers the copy. This may increase peak host memory when saving many shared tensors. The tests cover sequential aliasing on one GPU. They do not establish the cost of checkpointing a large network or behavior across devices.

## Reproduce on a Private Copy

Use a CUDA device, a working driver and the Rust toolchain for this repository. Start at the repository root. Set `src` to the directory of an unmodified `burn-cubecl-0.22.1` source package. The commands work on a temporary copy and start with the project's lockfile.

```sh
root=$PWD
scratch=$(mktemp -d)
cp -R "$src" "$scratch/crate"
cp "$root/burn/Cargo.lock" "$scratch/crate/"
cd "$scratch/crate"
patches="$root/crates/bench/compare/cubecl"
export CARGO_TARGET_DIR="$scratch/target" CARGO_PROFILE_TEST_DEBUG=0
export CARGO_BUILD_JOBS=2 CARGO_INCREMENTAL=0
run_cases() {
    cargo test --no-default-features --features std,cuda,fusion --lib "$1" \
        -- --ignored --nocapture --test-threads=1
}
git apply --check "$patches/cuda-snapshot.patch" "$patches/cuda-prefix.patch"
git apply --include=src/ops/mod.rs "$patches/cuda-snapshot.patch"
run_cases cuda_snapshot_tests
```

The first run adds only the tests. Check for the two assertions above before continuing. A build error or unavailable device cannot reproduce them.

```sh
git apply --include=src/ops/base.rs "$patches/cuda-snapshot.patch"
run_cases cuda_snapshot_tests
git apply "$patches/cuda-prefix.patch"
run_cases ::cuda_
```

| Change on HW5 | Passed | Failed |
| --- | ---: | ---: |
| Add three snapshot tests to the unmodified implementation | 1 | 2 |
| Guard shared reads | 3 | 0 |
| Add complete row views and two layout tests | 5 | 0 |

The exclusive test checks that the bytes still reside on the device before first access. The filter selects only the named test modules. It does not run the ignored tests for multiple GPUs.

## Limit the Slice Optimization

The [row patch](cuda-prefix.patch) permits an unaligned **end** when a CUDA float tensor keeps the same aligned start and all inner dimensions. A matrix must cover its full physical pitch, including last-row padding. Packed higher ranks also qualify. Tests check a nested view, copy-on-write, packed and padded rows, a packed three-dimensional tensor, and fallback for unsuitable layouts. Separate probes on the new prefix reproduced the same delayed read error before applying the snapshot fix.

The project keeps both dependency changes outside its build. The [recorded projection](../../../burn/src/_network/dense/project.rs) has a narrower two-dimensional helper for internal activations. The [host read](../../../burn/src/_network.rs) consumes the bytes into a vector before returning. The [fit timings](../../../../docs/performance/burn/updates/joint.md) measure the project helper with published dependencies. They do not measure either upstream patch.
