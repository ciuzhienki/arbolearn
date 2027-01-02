# Reproduce CubeCL Submission Stalls without a GPU

Run the staging scripts in this directory from an export of their base commit, made with `scripts/test/patches --export <new-directory>`. They expect the source layout of that commit.

[submission.rs](submission.rs) submits counted tasks to the real CubeCL device service. The service has no GPU dependency. Each measurement ends with a blocking read of the total. The two paths use ordinary submission and a call to `exclusive` on the same service. `work=25` adds 25 spin hints to each task. Two warmup rounds precede 15 measured rounds, with the order reversed on alternate rounds.

This isolates one cause of the [Burn slowdown](../../../../docs/performance/burn.md). In [cubecl-common 0.11.4](https://docs.rs/crate/cubecl-common/0.11.4/source/src/device/handle/channel.rs), a producer that fills the 32-slot queue can retry an atomic increment up to 524,288 times before yielding. When the producer and consumer share one logical CPU, the consumer cannot swap buffers during that spin. A full queue also creates traffic on the same cache line when both can run.

[device-queue.patch](device-queue.patch) is an experiment against that release. It checks capacity before the atomic reservation, waits immediately on one reported CPU and bounds the wait on other hosts. A producer about to sleep registers, then rechecks capacity while holding the wait mutex. A consumer resets the reservation counter before checking waiters and takes the same mutex before notifying them. This ordering covers a swap between the first full check and the wait. Several producers can wake for a single swap, so each still has to reserve a slot. The project uses the unmodified dependency.

A [smaller change for the same release](device-single-cpu-0.11.patch) keeps the existing reservation and notification logic. On a single logical CPU the producer and consumer skip the spin phase. In the [A16 profile](../../../../docs/performance/burn/profiling/a16-wait/README.md), this removed the 70 host API gaps over half a millisecond across two fits. It is a separate trial from the preview changes below.

## Run in an Isolated Directory

Use Linux with two allowed logical CPUs. Replace `1` and `1,2` below with CPUs in the process affinity mask. Run from the repository root with a Rust toolchain compatible with the pinned version. The local copy avoids changing Cargo registry files or workspace manifests.

```sh
set -eu
probe=$(mktemp -d)
mkdir "$probe/src"
cp crates/bench/compare/cubecl/submission.rs "$probe/src/main.rs"
cat > "$probe/Cargo.toml" <<'TOML'
[workspace]
exclude = ["local"]
[package]
name = "dispatch-probe"
version = "0.0.0"
edition = "2024"
[dependencies]
cubecl-common = "=0.11.4"
TOML
export CARGO_TARGET_DIR="$probe/target"
cargo build --release --manifest-path "$probe/Cargo.toml"
cp "$CARGO_TARGET_DIR/release/dispatch-probe" "$probe/stock"
src=$(find "${CARGO_HOME:-$HOME/.cargo}/registry/src" -type d -name cubecl-common-0.11.4 -print -quit)
test -n "$src"
cp -R "$src" "$probe/local"
patch -d "$probe/local" -p3 < crates/bench/compare/cubecl/device-queue.patch
printf '\n[patch.crates-io]\ncubecl-common = { path = "local" }\n' >> "$probe/Cargo.toml"
cargo build --release --manifest-path "$probe/Cargo.toml"
cp "$CARGO_TARGET_DIR/release/dispatch-probe" "$probe/candidate"
for cpus in 1 1,2
do
    for name in stock candidate
    do
        echo "$cpus $name"
        timeout 150s taskset -c "$cpus" "$probe/$name"
    done
    timeout 120s taskset -c "$cpus" "$probe/candidate" --stress
    timeout 30s taskset -c "$cpus" "$probe/candidate" --drain
done
```

Use `cargo test --release --manifest-path "$probe/local/Cargo.toml" --lib` to run the crate tests. The workspace exclusion keeps the published crate independent when testing its manifest. `--stress` checks delivery with 1, 2, 3, 8, 17, and 32 producers. `--drain` holds the consumer, fills the queue, starts 1, 2, 7, or 33 more producers, then releases the consumer. It joins producers and releases client handles before checking shutdown and the final count. Both commands should complete before the timeout.

To isolate just the two spin waits, start with a fresh probe and replace the patch command above with the following command. The source tree must be a pristine copy of the released crate. Keep the variants in separate target directories.

```sh
patch -d "$probe/local" -F0 -p1 < crates/bench/compare/cubecl/device-single-cpu-0.11.patch
export CARGO_TARGET_DIR="$probe/yield-target"
```

On a second AArch64 run of 1,024 tasks with no added work the two waits alone reduced ordinary submission from 94,921 to 114 µs on one CPU. With two CPUs the medians were 114 and 116 µs respectively. The exclusive control ranged from 41 to 43 µs. The private copy passed 118 unit tests, all six stress tests and all four drain tests on both CPU placements. The crate tests ran once. One run per placement cannot resolve small performance changes on two CPUs.

## Observations on Linux AArch64

For 1,024 tasks without added work, one logical CPU gave 95,919 µs for the released queue, 395 µs for the candidate and 42 µs for stock `exclusive`. With two CPUs the same run measured 166, 157 and 43 µs. Across eight more alternating pairs on two CPUs the median candidate to stock ratio ranged from 0.957 to 1.018, depending on length and work. Short queues and busy tasks can be slightly slower. The patched crate passed 118 unit tests and the multi-producer checks. These checks exercise contention and drain behavior. They cannot prove that every interleaving is safe.

## Isolate Both Spin Waits on CubeCL 0.12.0-pre.4

[PR 2162](https://github.com/tracel-ai/cubecl/pull/2162) changed how a client reserves a slot. The [preview channel](https://github.com/tracel-ai/cubecl/blob/v0.12.0-pre.4/crates/cubecl-common/src/device/handle/channel.rs) still spins at both ends. [This smaller patch](device-single-cpu.patch) skips the spin phases when the service reports one available CPU. It enters the existing yield phase and leaves reservations, atomics, wait limits, and shutdown intact. The first hunk affects a full queue. The second affects an idle consumer.

Start with the isolated project above in a **new** temporary directory. Substitute `=0.12.0-pre.4` for `=0.11.4` and look for `cubecl-common-0.12.0-pre.4` in the registry. After copying the crate into `"$probe/local"` use the following commands. Pick CPU numbers from the allowed mask.

```sh
sed -i 's/^cubecl-common = .*/cubecl-common = { path = "local" }/' "$probe/Cargo.toml"
for name in stock both
do
    if [ "$name" = both ]
    then
        patch -d "$probe/local" -p3 < crates/bench/compare/cubecl/device-single-cpu.patch
    fi
    cargo build --release --manifest-path "$probe/Cargo.toml"
    cp "$CARGO_TARGET_DIR/release/dispatch-probe" "$probe/$name"
done
for cpus in 1 0,1
do
    for name in stock both both stock
    do
        timeout 45s taskset -c "$cpus" "$probe/$name" --short
    done
    timeout 180s taskset -c "$cpus" "$probe/both" --stress
    timeout 30s taskset -c "$cpus" "$probe/both" --drain
done
cargo test --release --manifest-path "$probe/local/Cargo.toml" --lib -- --test-threads=1
```

For the ablation, build the same file with just one hunk applied. The [queue table](../../measurements/samples.md) (`../../../docs/performance/burn/profiling/queue.csv`) includes all four variants. Each process alternated normal and exclusive submission, discarded two warmups, and recorded 15 samples per mode. Four processes per variant rotated the order of the builds. Twelve more pairs alternated the stock build and the complete patch. All 303 library tests passed on the patched AArch64 build. The two contention checks passed on one and two CPUs.

A process can report a single CPU under a quota even when two threads could run concurrently for a burst. Check other schedulers, quotas, partial queues and real device kernels before recommending a change upstream. See [issue 2066](https://github.com/tracel-ai/cubecl/issues/2066) and [issue 1910](https://github.com/tracel-ai/cubecl/issues/1910).

## Try Alternative Burn Internals

The [CUDA snapshot and row tests](prefix.md) reproduce a delayed read of modified storage on the original Burn implementation. They separate that failure from a proposed optimization for complete rows.

The following independent probes target [Burn 0.22.1](https://docs.rs/crate/burn/0.22.1). Each changes one choice inside an existing implementation. The [experiment table](../../../../docs/performance/burn.md) includes both wins and slowdowns.

* [Matrix multiplication strategy](matmul-strategy.patch) sends the non-autotuned path to the existing CubeK `Naive` implementation. This probe only covers ordinary dense float32 tensors. Keep it away from quantized, tiled, or mixed precision inputs. It makes no claim about the right strategy for another product. [Burn's dispatch](https://docs.rs/crate/burn-cubecl/0.22.1/source/src/kernel/matmul/base.rs) normally passes the default strategy and also has a separate automatic tuner.
* [Matrix multiplication candidates](matmul-candidates.patch) changes the CubeCL unit group from a priority cutoff to an ordered comparison. Relative priority still determines measurement order. This lets the tuner measure lower-priority candidates when an earlier one works. It also increases first-use cost. No matrix dimensions or GPU names enter the patch.
* [Training with the backend ReLU](activation/README.md) compares the published activation with a single kernel in each direction. Both builds use the same runtime and graph settings. The tests include paired timings and traces from two network sizes.
* [ReLU](relu.patch) uses the existing CubeCL unary and binary launchers to compare and select in one kernel in each direction. Test signed zeros, NaN inputs and inactive NaN gradients with `ARBOLEARN_TEST_CUDA=1 cargo test --manifest-path "$project/Cargo.toml" --release --no-default-features --features "$features" --lib activation_and_gradient_masks`. A transposed case exercises the launcher's layout handling. Mixed data types retain the original two operations.
* [Linear dispatch](linear-dispatch.patch) lets the dispatched backend select its own linear operation. Burn automatic differentiation already has a single linear node. The [dispatcher](https://github.com/tracel-ai/burn/blob/v0.22.1/crates/burn-dispatch/src/ops/module.rs) inherited the generic composition of products, views, and sums in this release. The patch changes the forward entry point and reuses the backend's existing derivatives. Run the separate [rank and gradient test](linear.rs) against the probe.
* [Reduction gradients](autodiff/autodiff-reductions.patch) scales the incoming derivative and broadcasts it to the input shape. The ordinary sum and mean rules allocate a full tensor of ones first. Check standalone leaf gradients and accumulation through a second parent with [the derivative probe](reductions.rs).
* [Graph registration](autodiff/autodiff-graph.patch) postpones allocating a sorted map until more than one graph contributes. It adds a test covering repeated parents, merges, and missing entries. Use `probe_kind=graph` for this check.
* [Automatic differentiation collections](autodiff/autodiff-collections.patch) uses the existing `no_std` map and set implementations for the internal graph tables under `std` too. The [crate](https://docs.rs/crate/burn-autodiff/0.22.1/source/src/lib.rs) already depends on `hashbrown`. The measured keys were internally generated graph identifiers. Review all call sites and run determinism checks before changing the upstream default.
* The [gradient synchronization probe](autodiff/autodiff-hooks.patch) skips counting gradient contributions and installing a registration hook when the tape has no distributed parameters. Distributed graphs need an extra pass over the tape to count parent edges. Backend checks and collective submission stay in place. Set `probe_kind=hooks` to test ordinary graphs, repeated operands, shared parents and rejection of a distributed parameter on another backend. These tests use simulated steps. Measure real multi-device synchronization separately.
* The [optimizer path probe](optimizer-path.patch) reuses a path buffer during module traversal and the string stored with each parameter's optimizer state. Set `probe_kind=optimizer-path` to run the CPU comparison and check that swapping two layers updates the paths in the saved record. The published `burn-optim` crate omits its local `burn-nn` test dependency. The script restores it in a separate test copy. Resolving that copy for the first time may require fetching the `burn-dataset` index entry.

Build in a private sibling directory so the relative paths to other crates still work. Run the following from the repository root to build the control and the patched probe with the same features. The original manifest, lockfile, and registry stay unchanged. Use `probe_kind=matmul` to force one strategy, or `probe_kind=candidates` to test ordering in the tuner. Use `probe_kind=relu` for the activation experiment. The next section covers the cuBLAS provider. The CUDA comparison appends the binary digest to the `CUBECL_ENVIRONMENT` prefix for each Rust build. This separates tune decisions even if both versions of the dependency report the same version. Set a fresh prefix to measure first use. The JSON records both names.

```sh
set -eu
probe_kind=collections
case "$probe_kind" in
    dispatch)
        package=burn-dispatch
        diff=linear-dispatch
        features=cpu
        ;;
    collections|graph|reductions)
        package=burn-autodiff
        diff=autodiff/autodiff-$probe_kind
        features=cpu-fast,search,mlp-plan
        ;;
    hooks)
        package=burn-autodiff
        diff=autodiff/autodiff-hooks
        features=cpu-fast,mlp-plan
        ;;
    optimizer-path)
        package=burn-optim
        diff=$probe_kind
        features=cpu-fast,mlp-plan
        ;;
    matmul|relu)
        package=burn-cubecl
        diff=matmul-strategy
        features=profile-graph,resident,cube-adam,cube-root,mlp-plan
        case "$probe_kind" in
            relu) diff=relu ;;
        esac
        if test "$probe_kind" != matmul
        then
            features=$features,cube-loss
        fi
        ;;
    candidates)
        package=burn-cubecl
        diff=matmul-candidates
        features=profile-graph,resident,cube-adam,cube-root,mlp-plan,autotune
        ;;
    *) exit 2 ;;
esac
target=$(mktemp -d)
export CARGO_TARGET_DIR="$target"
build() {
    cargo build --manifest-path "$1" --release --no-default-features \
        --features "$features" --example q_control --example products "$2"
    cp "$target/release/examples/products" "$target/products-$3"
    cp "$target/release/examples/q_control" "$target/$3"
}
build crates/burn/Cargo.toml --locked stock
src=$(find "${CARGO_HOME:-$HOME/.cargo}/registry/src" -type d -name "$package-0.22.1" -print -quit)
test -n "$src"
project=$(mktemp -d "$PWD/.burn-probe.XXXXXXXX")
cp -R crates/burn/src crates/burn/examples crates/burn/bench crates/burn/tests burn/Cargo.* "$project/"
cp -R "$src" "$project/local"
patch -d "$project/local" -p1 < "crates/bench/compare/cubecl/$diff.patch"
printf '\n[patch.crates-io]\n%s = {path = "local"}\n' "$package" >> "$project/Cargo.toml"
build "$project/Cargo.toml" --offline candidate
if test "$probe_kind" = reductions
then
    cp crates/bench/compare/cubecl/reductions.rs "$project/tests/reductions.rs"
    cargo test --manifest-path "$project/Cargo.toml" --locked --release \
        --no-default-features --features "$features" --test reductions
fi
if test "$probe_kind" = dispatch
then
    cp crates/bench/compare/cubecl/linear.rs "$project/tests/dispatch.rs"
    cargo test --manifest-path "$project/Cargo.toml" --locked --release \
        --no-default-features --features "$features" --test dispatch
fi
if test "$probe_kind" = hooks || test "$probe_kind" = optimizer-path
then
    cargo test --manifest-path "$project/Cargo.toml" --locked --release \
        --no-default-features --features "$features" --lib
fi
if test "$probe_kind" = hooks
then
    cp -R "$project/local" "$target/hook-tests"
    cargo test --manifest-path "$target/hook-tests/Cargo.toml" --release --lib \
        runtime::server::tests
elif test "$probe_kind" = optimizer-path
then
    cp -R "$project/local" "$target/optim-tests"
    cat >> "$target/optim-tests/Cargo.toml" <<'TOML'

[dev-dependencies.burn-nn]
version = "=0.22.1"
default-features = false
features = ["std"]
TOML
    BURN_DEVICE=flex cargo test --manifest-path "$target/optim-tests/Cargo.toml" \
        --no-default-features --features std,burn-core/flex --release --lib \
        optim::module::module_optimizer::tests
fi
if test "$package" = burn-cubecl
then
    set -- --cuda --workers 2 --engine graph --inference graph --diagnostics --warmup-ms 1000
else
    set -- --workers 1
fi
python3 crates/bench/compare/training/control.py "$target/candidate" \
    --reference "$target/stock" --steps 12 --batch 17 --hidden 31 \
    --task lake cliff inventory --check-trace --json "$target/result.json" "$@"
```

Each invocation leaves the temporary project and build directory available for inspection. Keep these out of version control. Repeat on independent processes using `--gate` when making a timing claim.

## Check Buffer Reuse Across CUDA Streams

The [standalone probe](stream/README.md) separates a write on another stream from a read that still needs its input. It tests both changes in an isolated copy of CubeCL 0.11.4.

## Use the Public CUDA Service with Unmodified Dependencies

[Check stream ordering](ordering.md) before comparing vendor calls. This test also covers the shared output binding for [cuDNN filters](../../../../docs/performance/burn/updates/continuous/residual/README.md).

`cube-linear` fuses a dense bias and ReLU. `cube-blas` includes it and routes eligible 2-D F32 products to [cuBLAS](../../../burn/src/_cube/blas.rs). The optional `cube-lt` feature adds [bias and ReLU epilogues](../../../../docs/performance/burn/updates/epilogues.md) for eligible projections. Compare adjacent builds to isolate each change. The CUDA service owns its handle and rebinds the current stream before every product. Run a warmup before capture. The adapter requires a full row span with unit inner stride, in ordinary or transposed order. It passes the physical pitch through to cuBLAS and requests [pedantic F32 compute](https://docs.nvidia.com/cuda/cublas/index.html#cublasgemmex). Ineligible layouts use Burn.

```sh
set -eu
target=$(mktemp -d)
export CARGO_TARGET_DIR="$target"
features=profile-graph,resident,cube-adam,cube-root,cube-loss,mlp-plan
for name in stock cube-linear cube-blas cube-lt
do
    flags=$features
    if test "$name" != stock
    then
        flags=$flags,$name
    fi
    cargo build --manifest-path crates/burn/Cargo.toml --release --locked \
        --no-default-features --features "$flags" --example q_control --example products
    cp "$target/release/examples/q_control" "$target/$name"
    cp "$target/release/examples/products" "$target/products-$name"
done
ARBOLEARN_TEST_CUDA=1 cargo test --manifest-path crates/burn/Cargo.toml --release --locked \
    --no-default-features --features "$features,cube-blas" --lib -- --test-threads=1
ARBOLEARN_TEST_CUDA=1 cargo test --manifest-path crates/burn/Cargo.toml --release --locked \
    --no-default-features --features "$features,cube-lt" --lib \
    _cube::blas::tests::require_both_lt_epilogues -- --ignored --exact --test-threads=1
python3 crates/bench/compare/training/control.py "$target/cube-blas" \
    --reference "$target/cube-linear" --cuda --workers 2 --engine graph \
    --inference graph --steps 35 --gate --diagnostics --json "$target/ab.json"
```

Run the ignored test only where the CUDA library and device support both epilogues without workspace. It checks that the vendor path actually runs. For a portable test run, omit that command. The regular suite also accepts fallback.

Pass `--gemm-symbol gemm,gemv` to `products.py` and `control_profile.py` with this provider. Check the hit count in each recorded trace. A successful build alone does not show which products used cuBLAS.

### Check CUDA Library Mappings on Linux

On [HW5](../../measurements/hardware.md), searching the toolkit first loaded two copies of `cuBLASLt` in JAX. Searching the wheel first did the same in Rust. This probe points both names at the same file for each library. Set `toolkitlib` to the `lib64` directory in the toolkit, `wheellib` to the Python package's `nvidia/cu<major>/lib`, and `major` to the numeric CUDA major version. Use trusted absolute paths and the `cube-lt` executable above.

```sh
python3 - "${toolkitlib:?}" "${wheellib:?}" "${major:?}" "${target:?}/cube-lt" <<'PY'
import filecmp, json, os, subprocess, sys, tempfile
from pathlib import Path
toolkit, wheel, major, binary = sys.argv[1:]
names = ("libcublas.so", "libcublasLt.so", "libcudart.so")
pairs = [(Path(toolkit) / name, Path(wheel) / f"{name}.{major}") for name in names]
if not major.isdecimal() or not Path(wheel).is_absolute() or not all(
        a.is_file() and b.is_file() and filecmp.cmp(a, b, shallow=False) for a, b in pairs):
    raise SystemExit("Cannot compare missing or different CUDA libraries")
with tempfile.TemporaryDirectory() as alias:
    if any(c in alias + wheel for c in ":;$"):
        raise SystemExit("Unsafe loader path")
    for a, b in pairs:
        (Path(alias) / a.name).symlink_to(b)
    path = ":".join(filter(None, (alias, wheel, os.getenv("LD_LIBRARY_PATH"))))
    report = Path(alias) / "probe.json"
    args = "--cuda --workers 2 --task lake --steps 12 --engine graph --blocks 1 --repeat 2".split()
    subprocess.run([sys.executable, "crates/bench/compare/training/control.py", binary, *args,
                    "--diagnostics", "--json", report], env=dict(os.environ, LD_LIBRARY_PATH=path), check=True)
    (trial,) = json.loads(report.read_text())["results"].values()
    for side in ("rust", "jax"):
        libs = trial["cuda_libs"][side] or {}
        if not {"cublas", "cublasLt"} <= libs.keys() or any(len(v) != 1 for v in libs.values()):
            raise SystemExit(f"Cannot compare {side} mappings {libs}")
    print(trial["cuda_libs"])
PY
```

All three pairs must match byte for byte before the probe creates any links. Only the benchmark subprocess and its workers inherit the temporary search order. After reading host memory, the driver counts distinct files in each worker's `/proc/<pid>/maps` by device and `inode`. Missing evidence or duplicate copies invalidate this [memory comparison](../../../../docs/performance/burn/updates/epilogues.md#explain-the-host-memory-increase). Rust can run without mapping `cudart`.

## Check CUDA Graph Isolation with Burn Fusion

On HW5 with published Burn 0.22.1 and CubeCL 0.11.4, logical stream 128 reached the CUDA service while stream 0 was recording. The [standalone probe](fusion.rs) uses Burn and CubeCL directly. After three warmups, the owner opens a capture and waits for a second thread to submit a read of the capture owner and phase. Only the owner submits GPU work. It closes and drops the graph without replay, then checks the read.

### Reproduce HW5 Build

We built the probe as an example in a scratch copy of the Burn workspace on Linux, using CUDA device 0, a local lockfile, and cached crates. Run from a disposable checkout. Omit `--locked` if `crates/burn/Cargo.lock` is absent and `--offline` on a cold Cargo cache. Check the resolved Burn and CubeCL versions before comparing results. The one-job limit controls build memory.

```sh
set -eu
test ! -e crates/burn/examples/fusion.rs && test ! -L crates/burn/examples/fusion.rs || exit 1
cp crates/bench/compare/cubecl/fusion.rs crates/burn/examples/fusion.rs
export CARGO_TARGET_DIR="$(mktemp -d)" CARGO_INCREMENTAL=0
cargo build -j 1 --release --no-default-features --locked --offline \
    --manifest-path crates/burn/Cargo.toml --features profile-graph,cube-adam,cube-loss,fusion \
    --example fusion
timeout --kill-after=5s 72s "$CARGO_TARGET_DIR/release/examples/fusion"
```

The build succeeded. The probe exited with status 101 on the final assertion.

```text
burn_fusion::backend::Fusion<burn_cubecl::backend::CubeBackend> owner=StreamId(0) neighbour=StreamId(128) slots=128
assertion `left == right` failed: foreign access on StreamId(128)
  left: Some((Some(StreamId { value: 0 }), true))
 right: Some((None, false))
```

### Build Outside the Repository

For a smaller dependency list, use this alternative manifest with the same source. HW5 result above used the workspace build.

```sh
set -eu
probe=$(mktemp -d)
mkdir "$probe/src"
cp crates/bench/compare/cubecl/fusion.rs "$probe/src/main.rs"
cat > "$probe/Cargo.toml" <<'TOML'
[workspace]
[package]
name = "fusion-probe"
version = "0.0.0"
edition = "2024"
[dependencies]
burn = { version = "=0.22.1", default-features = false, features = ["std", "cuda", "fusion", "extension"] }
cubecl = { version = "=0.11.4", default-features = false, features = ["std", "cuda"] }
cubecl-common = { version = "=0.11.4", default-features = false }
cubecl-environment = { version = "=0.11.4", default-features = false }
cubecl-server = { version = "=0.11.4", default-features = false }
llvm-sys = "=231.0.0"
TOML
cargo build --manifest-path "$probe/Cargo.toml" --target-dir "$probe/target" --release -j 2
timeout --kill-after=5s 60s "$probe/target/release/fusion-probe"
```

Check that the printed backend includes `Fusion` and the two stream IDs differ. Only a read showing the printed owner and an active recording reproduces the issue. A timeout or setup failure is inconclusive. This observation establishes service interleaving. It leaves open whether a foreign kernel would enter the graph.

CubeCL [maps IDs to slots](https://docs.rs/crate/cubecl-server/0.11.4/source/src/stream/base.rs) modulo `max_streams`. The probe picks IDs one pool width apart. [Fusion](https://docs.rs/crate/burn-fusion/0.22.1/source/src/backend.rs) forwards graph operations individually from its own service thread. Keeping the CUDA runner busy with a single blocking Fusion call would make it wait on Fusion while Fusion waits on CUDA. A fix must keep the CUDA runner available to Fusion while isolating the capture from other producers.

## Profile the Matrix Products Alone

After the `matmul` build above, use the same environment and CPU allowance for both runs. For the public CUDA builds, substitute `cube-blas` for `candidate` in the loop and add the symbol filter. Each command needs a new output prefix. The [Rust worker](../../../burn/bench/products.rs) checks integer-valued float32 products against a host reference before profiling. The [reader](products.py) counts all the device kernels up to each output copy, including any transposition and packing. A host read separates consecutive products. The kernel sum describes device work. Use the complete replay benchmark for application latency.

```sh
for name in stock candidate
do
    python3 crates/bench/compare/cubecl/products.py "$target/products-$name" \
        --layout nn tn nt tt --require-f32 --sample-clocks --output "$target/$name-trace" > "$target/$name.json"
done
```

For `candidates`, pass `--autotune` to the reader and select a fresh environment per executable. Use `CUBECL_AUTOTUNE_LEVEL=balanced` first. Repeat with `CUBECL_AUTOTUNE_LEVEL=full` and `CUBECL_AUTOTUNE_SHORT_CIRCUIT=false` to isolate stopping rules. The reader checks the requested Fusion and tuning flags. By default the executable runs every product three times, warms up the full set for at least 250 ms and then records 32 cycles, alternating forward and reverse order. The reader rejects transfers other than the expected download, overlapping kernels and changes in kernel sequence across cycles. `wall_ns` includes profiler overhead.

`--shape M K N` selects a product of an `M × K` matrix and a `K × N` matrix and can be repeated. A `t` means the corresponding operand is a transposed view of storage. The default set includes narrow projections in both directions, irregular dimensions, and square products. Repeat in the opposite order to check for cache and clock effects. Record the CPU mask, device, and compiler settings. A faster small product alone does not justify replacing the backend default.

For HW5 cuBLAS trial use `--gemm-symbol gemm,gemv`. These case-insensitive name fragments cover SGEMM, GEMM for small outputs and matrix-vector products. A kernel matching multiple fragments counts once. Some matrix-vector products appear as `kernel` in the short-name column. The tools consult the full `demangledName` field for these entries when Nsight exports it. The product runner requires one matching main kernel per measurement in every layout. The control profiler accepts the same flag with a warm node capture on the eager CUDA backend. It counts forward and gradient products separately from repacking and split reductions. For example, a Double DQN step with live successors uses nine products. A terminal-only step uses five. Choose a distinguishing symbol by inspecting the recorded kernel names on the installation being tested. A missing or ambiguous match invalidates this attribution.

Integer products alone cannot distinguish full-precision inputs from rounding to TF32. After stopping the profiler, the example repeats each layout with one nonzero product `(1 + 2^-11) × (1 + 2^-12)`. The exact result fits in 24 significant bits. The reader records the error in units of the last place as `probe_ulp`. Add `--require-f32` to reject any nonzero error. This detects common input truncation. It cannot certify the accumulation order or guarantee the precision of every other shape. Keep the application's loss, weight, and policy checks enabled.

To inspect the tuner, start in an empty working directory for each configuration with a `cubecl.toml` like this one. Run the absolute path of the Python reader there, passing absolute paths for the program and the output. A fresh environment prefix avoids decisions already cached for that binary.

```toml
[autotune.decisions]
file = "decisions.jsonl"
append = true
```

Each JSON line records a key, candidate outcomes, and the winning index. Count `Err.Skip` separately from measured candidates and from failed launches. Inspect `key.definition` for rounded sizes and storage layouts. The time in a tuner record is the backend's own measurement during setup. Use the Nsight windows and ordinary application timing for the cost after selection. The [measurements and limitations](../../../../docs/performance/burn.md#matrix-multiplication-and-tuning) refer to the pinned crates.

## Compare Burn Releases in Isolation

The [preview build and queue experiment](preview/README.md) compare stable and preview releases, isolate the single-CPU queue change and trace CUDA launches separately from host samples.
