# Parallel and Single-Child Backups on HW4

The [development protocol](isolation.md) separates the effect of a direct read from the performance of an entire cooperative kernel. On a visited interior decision with just one child, a first maximum under Argmax, or a unique maximum under Greedy or Elite with one slot, the policy puts all its mass on one child. The existing expectation returns the first supported value exactly when all supported values agree, preserving the sign of zero. Fetching that child's payoff for every player therefore gives the same result. Keep chance weights, prior tilts, unsupported Elite requests and root policy output on the full path. Keep prediction mixing and return arithmetic unchanged.

The cooperative kernel alone took longer in 28 of 48 cells. Its slowest ratio was 1.392 on a single sparse root with 16 visits, where the kernel never used a cooperative window. This measures the changed kernel including layout and code generation. The combined kernel was faster than the baseline in all 48 cell medians, with 33 below 0.8. The weakest result was 0.9994 for chance values at 61 roots. Of 5,704,432 candidate words checked, none differed within a program. The two builds also matched output digests and retained bytes. These tests do not exercise all error paths or guarantee a speedup.

At 240 mixed roots, where the grid packs multiple roots per warp, label time ratios were 1.048 for the wave program and 0.476 with direct reads. At 60 mixed roots, visit values took 0.625 and 0.766 respectively. In five cells the combined median exceeded the wave median. Test direct reads alone against the unchanged scalar pass next. Neither variant changes the default. These are warm development measurements on a single configuration with other CPU work in progress. They exclude tree generation and do not measure playing strength, training speed, or cold latency.

## Replay

Fetch the [test data](../../../../measurements/samples.md) before recreating the historical tree. The raw timings belong to the release. Run these commands from the checkout with access to its history.

```sh
w=crates/bench/compare/compute/parallel/wavefront
python3 -EsB scripts/data fetch --group wavefront-isolation
python3 -BS scripts/measurements.py run --group wavefront-isolation -- python3 -BS bench/compare/compute/parallel/wavefront/isolate.py bench/compare/compute/parallel/wavefront/records
```

## Rebuild

The [stage script](stage.py) checks every source byte for both drivers. It duplicates the original scalar reader as an internal control and applies the [wave](wave.patch) and [point](point.patch) patches in order. The two generated trees differ in four files. Build on a CUDA host with the [device dependencies](../../../../../device/Cargo.toml) cached. Use a new output directory for each reconstruction. A shared Cargo target directory avoids rebuilding dependencies.

```sh
w=crates/bench/compare/compute/parallel/wavefront
out=archives/lab/pair-build
python3 -BS scripts/measurements.py sources --study compute-spread --output archives/lab/spread-ref
python3 -BS "$w/stage.py" archives/lab/spread-ref "$out"
export CARGO_TARGET_DIR="$PWD/target/wavefront" CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16
for arm in wave point; do
  cargo build --offline --locked --release --features cuda --bin demo --manifest-path "$out/$arm/crates/device/Cargo.toml"
  cp "$CARGO_TARGET_DIR/release/demo" "$out/$arm/demo"
done
python3 -BS "$w/isolate.py" archives/lab/paired-read --run "$out/wave/demo" "$out/point/demo"
```

The timing script originally built its header with `str.split`. Its SHA-256 was `8ab91d8b6af2da8f82892968056455c641b89bc0722447d71dbacacf85beb498`. The current file uses the same seven fields as a list literal. The requests and reported comparisons are unchanged.

## Check the Shortcut on CPU

After staging, run `python3 -BS "$w/support.py" "$out/point"` with Rust installed. The [support test](support.rs) exercises the actual shortcut in a disposable source copy against the branch that always materializes the weights. All 153,664 combinations matched, including 38,968 direct reads. The grid covers empty and partial support, both actors, chance, compact and full layouts, signed zeros, subnormals, extreme finite payoffs, ties, and insufficient Elite support. This comparison shares the initial action scan. It cannot establish CUDA synchronization safety or isolate the cost of direct reads in a production scalar kernel.
