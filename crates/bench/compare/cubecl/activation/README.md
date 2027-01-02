# ReLU in the Burn Backend

**A single comparison and selection kernel in each direction removed seven or eleven device kernels per update** in the two profiled residual networks. The [Burn patch](relu.patch) uses the existing unary and binary launchers. The tree, network, gradients, and optimizer stay in the application. The experiment leaves the published dependency unchanged.

## What Changed

Both workers start from [the same residual model](../../../../../docs/performance/burn/updates/continuous/residual/README.md). The [dispatch patch](dispatch.patch) routes the residual ReLU and the dense activation gradient through Burn in both workers. It leaves the dense bias fusion, policy and value heads, optimizer, graph capture, and training records unchanged.

* `stock99` uses the published `burn-cubecl 0.22.1`.
* `opt98` changes only that dependency. It compares the input with zero and selects the result without writing an intermediate boolean mask. Backward selects zero on inactive lanes even when the incoming gradient is infinite. The original backward path checked the physical axes before converting tiled tensors to rows. Five of seven [layout tests](tests/README.md) failed on the A16, including a broadcast case. The [follow-up patch](rows.patch) restores the logical rows before choosing between a direct kernel and the mask fallback. All seven tests passed with both patches.
* Both use the same two [stream ordering fixes](../stream/README.md) on `cubecl-runtime 0.11.4`. The separate `heads91` run checks the training result. Its runtime and activation dispatch differ, so it cannot serve as the control for this timing comparison.

The [A16 comparison](a16/README.md) measures both activation patches together. It also holds the later server and CUDA ordering changes fixed across the pair.

This tests one reusable backend operation. It gives no estimate for a network without ReLU or for a different GPU. The backend change is a candidate for upstream review. A released implementation would still need coverage of more data types and layouts.

## Training Results

Each [pair](../../../measurements/index.md#cubecl-activation) consists of two fresh processes on the same [HW5](../../../measurements/hardware.md), in balanced random order. The elapsed time covers a complete fit with the training record resident, a fresh optimizer state, and one final loss read. Setup, graph capture, the first fit, warmup, and the independent one-step fit are outside this interval. The [paired runner](pair_native.py) reuses timing and quality checks from the [Rust and JAX comparison](../../python/othello_fit/compare_student.py).

The table gives the median of six within-pair ratios, candidate divided by control. The clock column counts pairs that passed the existing coverage and drift checks. The last column counts optimal decisions on the held-out positions for either worker.

| Updates | Group | Median Ratio | P95 Ratio | Clock | Optimal |
|---:|---:|---:|---:|---:|---:|
| 2 | 1 | 0.963 | 0.937 | 4/6 | 11/32 |
| 12 | 3 | 0.955 | 0.919 | 4/6 | 34/64 |
| 18 | 3 | 0.927 | 0.891 | 5/6 | 41/64 |
| 32 | 8 | 0.934 | 0.934 | 4/6 | 34/64 |

All 24 pairs loaded matching CUDA libraries. The first loss, first update, full loss sequence, and final weights matched bit for bit in float32. The fits also reproduced the loss sequences and final weights of `heads91`. This covers the fixed records, including repeated fits from the same initialization.

**The timing evidence is exploratory.** Six pairs give a minimum one-sided sign probability of 1/64. The first Holm threshold across eight comparisons is 0.00625. The 2-update median ratios ranged from 0.524 to 1.740. Even two pairs measured at 1590 MHz gave 1.656 and 0.584. For each worker order, take the median of the three P95 ratios. At 18 and 32 updates that median exceeded one when the control ran first and fell below one when the candidate ran first. All pairs remain in the table.

These are the pooled median and P95 in milliseconds, followed by updates per second at the pooled median. Each cell shows control then candidate. The last two columns give the median peak process RSS and the median GPU memory sample while the worker was still resident, in MiB.

| Updates | Median | P95 | Updates per Second | Host | GPU |
|---:|---:|---:|---:|---:|---:|
| 2 | 0.646 / 0.623 | 1.695 / 1.550 | 3095 / 3212 | 542.6 / 542.6 | 140 / 140 |
| 12 | 5.185 / 4.924 | 6.565 / 5.592 | 2314 / 2437 | 556.9 / 556.2 | 150 / 150 |
| 18 | 8.242 / 7.645 | 9.614 / 8.858 | 2184 / 2355 | 540.1 / 540.2 | 152 / 148 |
| 32 | 24.673 / 23.158 | 26.350 / 24.902 | 1297 / 1382 | 559.3 / 558.9 | 172 / 170 |

## Where the Kernels Went

Each [Nsight trace](../../../measurements/samples.md) (`profiles.csv`) covers three more fits with graph node tracing. Counts span the whole capture. The last column gives summed device kernel time in milliseconds per fit.

| Updates | Device Kernels | Inside Graphs | Refresh | Kernel Time |
|---:|---:|---:|---:|---:|
| 12 | 2580 / 2328 | 2532 / 2280 | 48 / 48 | 4.755 / 4.508 |
| 32 | 11424 / 10368 | 11340 / 10284 | 84 / 84 | 23.233 / 21.622 |

In the shorter trace, 216 comparison kernels, 216 mask fills, and 36 copy kernels disappear. Unary and binary operations each add 108 kernels. The corresponding counts in the longer trace are 960, 960, 96, 480, and 480. The symbol names cover several operations. These counts explain the net change without attributing individual calls to layers.

The driver still launched 12 graphs, waited six times on events, and synchronized the context once in each trace. The 12 device reads transferred 144 or 384 bytes in total. There were no uploads, new device allocations, or new pinned allocations during replay. The driver recorded the same peak device bytes for both builds at each size. This peak covers the traced allocations and has a different scope from the process samples above.

## Reproduce the Comparison

Use a fresh checkout of the [verified source](../../../../../docs/performance/burn/updates/continuous/residual/source-replay.md). Follow the [record and GPU build instructions](../../../../../docs/performance/burn/updates/continuous/residual/reproduce.md#build-the-gpu-worker) for `heads91`, including the shared cuDNN files, before running these commands from the project root. Keep `out` outside the checkout. Use Bash with Cargo, GNU Patch, and the published crates in the Cargo registry cache. The copies below use the original relative paths for local dependencies.

```bash
set -euo pipefail
study="$PWD/crates/bench/compare/cubecl/activation"
stream="$PWD/crates/bench/compare/cubecl/stream"
sources="${CARGO_HOME:-$HOME/.cargo}/registry/src"
mkdir "$out/deps"
for package in cubecl-runtime-0.11.4 burn-cubecl-0.22.1; do
  source_dir=$(find "$sources" -type d -name "$package" -print -quit)
  test -n "$source_dir"
  cp -R "$source_dir" "$out/deps/$package"
done
runtime="$out/deps/cubecl-runtime-0.11.4"
backend="$out/deps/burn-cubecl-0.22.1"
patch -s -F0 -d "$runtime" -p1 < "$stream/writer.patch"
patch -s -F0 -d "$runtime" -p1 < "$stream/reader.patch"
patch -s -F0 -d "$backend" -p1 < "$study/relu.patch"
for version in stock99 opt98; do
  mkdir "$version"
  cp -R burn/{Cargo.lock,Cargo.toml,bench,examples,src} "$version/"
  patch -s -F0 -d "$version" -p1 < "$study/dispatch.patch"
  printf '\n[patch.crates-io]\ncubecl-runtime = {path="%s"}\n' "$runtime" >> "$version/Cargo.toml"
  if [[ $version == opt98 ]]; then
    printf 'burn-cubecl = {path="%s"}\n' "$backend" >> "$version/Cargo.toml"
  fi
  opts=(--manifest-path "$version/Cargo.toml" --offline --no-default-features --features "$features")
  cargo tree "${opts[@]}" --depth 0
  cargo build "${opts[@]}" --release --locked --example othello --target-dir "$out/gpu"
  cp "$out/gpu/release/examples/othello" "$out/$version"
done
```

The experiment checked that both lockfiles retained every package name and version. The only checksum changes were the local overrides above. The paired [runner](pair_native.py) saves the worker hashes and record digest. Copy only the `profile_residual_student` function definition from the [tracing instructions](../../../../../docs/performance/burn/updates/continuous/residual/reproduce.md#collect-the-cuda-traces). Use a fresh `ns` directory.

```bash
compare_activation() {
  local n=$1 group=$2 repeats=$3 seed=$4
  python3 -B "$study/pair_native.py" "$out/stock99" "$out/opt98" "$out/stu$n.json" \
    --group "$group" --blocks 6 --seed "$seed" --repeats "$repeats" --warmup-ms 2200 \
    > "$out/n98p$n.json"
}
compare_activation 12 3 151 103003
compare_activation 32 8 51 103008
compare_activation 18 3 101 103013
compare_activation 2 1 401 103018
ns="$out/ns-activation"
mkdir "$ns"
for label in stock99 opt98; do
  bin="$out/$label"
  profile_residual_student rust 12 3
  profile_residual_student rust 32 8
done
python3 -BS "$study/analyze_native.py" "$out"/n98p*.json \
  --profiles stock99 "$ns" --profiles opt98 "$ns" > "$out/activation.json"
```

The [analysis](analyze_native.py) recomputes the paired results, reports clock failures and order effects, and checks trace summaries against SQLite when both are present.
