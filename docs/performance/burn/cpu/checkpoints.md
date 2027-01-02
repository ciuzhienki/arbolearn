# Activation Checkpoints in Recurrent Burn Training

On AArch64 the [consume patch](../../../../crates/bench/compare/burn/autodiff-consume.patch) cut the median time of a 63-step recurrent update by about 5%. All 16 seeds favored it on both median and P95. The x86-64 results were inconclusive. Small checkpoint lists sometimes took longer to process. The patch remains experimental.

## What Changes

Before running backward, `burn-autodiff 0.22.1` counts how many times each activation is needed. For each required node its builder searches an explicit list, falls back to a backup list, and removes the first matching action from a vector. The patch walks those lists in priority order and takes each count from the existing map once. It preserves the first matching value, skips duplicates, and rejects missing dependencies.

With A explicit actions, U required nodes, and no backups, the original selection performs `U × (2A − U + 1) / 2` comparisons and element moves combined. Removing slot k from a list of length n takes k + 1 comparisons and shifts n − k − 1 elements. The patch attempts at most A removals from the count map. These operations have different costs. The bound covers selection alone.

A separate AArch64 builder check used eight process pairs with 24 warm samples each. At eight distinct saved values the paired median time ratio was 1.099. With eight consecutive requests for each of eight values it was 1.158. Both cases slowed down in every pair. At 2,048 distinct values the ratio was 0.167. Training also pays for network arithmetic, gradient propagation, and Adam.

## Recurrent Updates

The [probe](../../../../crates/bench/compare/burn/recurrent.rs) uses the regular [latent trainer](../../../../crates/burn/src/latent.rs) with 1,625 parameters and a gated encoder. Each MountainCar trajectory accelerates in the direction of travel. Rewards are scaled by 0.01 and discounted at 0.99 for return labels. Each update packs the same replay windows, runs the forward and backward passes, reads the loss, and applies Adam.

| Case | Trajectories | History | Window | Real Steps | Actions | Required Nodes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Short | 1 | 1 | 3 | 3 | 39 | 30 |
| Medium | 7 | 4 | 17 | 119 | 194 | 143 |
| Long | 7 | 4 | 63 | 441 | 654 | 465 |
| Mixed | 7 | 0--9 | 1--63 | 135 | 679 | 490 |

A separate build counted checkpoint actions and required nodes on one update. Both hosts gave the same counts, with no backup or recomputation actions. Mixed windows pad to 441 positions. Rates below count only real training steps per second.

The [paired data](../../../../crates/bench/measurements/index.md#burn-cpu-autodiff) give one row per host, seed, and case. Each process trained a fresh model per case for three warmup updates and 23 measured updates. Use the median and the 22nd ordered duration for P95. Divide each candidate duration statistic by the corresponding stock statistic within a seed, then take the median over seeds. Brackets show simultaneous 95% intervals. Rates divide all measured real steps by total measured time, so their ranking can differ.

| Host | Case | Median Ratio | P95 Ratio | Stock Rate | Consume Rate |
| --- | --- | ---: | ---: | ---: | ---: |
| AArch64 | Short | 0.966 [0.920, 0.988] | 0.960 [0.933, 1.012] | 7,116 | 7,388 |
| AArch64 | Medium | 0.957 [0.910, 0.973] | 0.953 [0.919, 0.989] | 50,933 | 53,406 |
| AArch64 | Long | 0.952 [0.906, 0.963] | 0.949 [0.922, 0.962] | 55,318 | 58,511 |
| AArch64 | Mixed | 0.950 [0.900, 0.964] | 0.947 [0.895, 0.961] | 16,272 | 17,250 |
| x86-64 | Short | 0.968 [0.615, 1.608] | 1.019 [0.623, 1.636] | 7,496 | 7,594 |
| x86-64 | Medium | 1.020 [0.711, 1.576] | 1.004 [0.953, 1.032] | 49,788 | 48,482 |
| x86-64 | Long | 0.990 [0.849, 1.138] | 0.958 [0.930, 1.031] | 59,505 | 59,159 |
| x86-64 | Mixed | 0.986 [0.776, 1.451] | 0.960 [0.926, 1.352] | 18,052 | 17,519 |

## Separate Counting from Selection

The four builds were stock (S), consume (C), entry (E), and both (B). E replaced remove-and-reinsert counting with an in-place increment using `entry(id).or_default()`. It visits the parents of an unsaved node only when its count reaches one. Each build occupied each position four times and immediately preceded each other build four times.

For each seed and latency metric compute C/S, E/S, B/S, the selection effect `sqrt((C/S) × (B/E))`, the counting effect `sqrt((E/S) × (B/C))`, and their interaction `B × S / (C × E)`. The family covers 96 comparisons across two hosts, four cases, two latency metrics, and six ratios. Assuming independent seed groups, take the second and fifteenth ordered ratios out of 16 for each simultaneous interval. The two-sided sign bound is `2 × (1 + 16) / 65536` per interval, below `0.05 / 96`.

Thirteen intervals excluded one, all on AArch64. Seven were C/S. The other six covered the selection effect on medium, long, and mixed windows. No adjusted comparison established a benefit from the counting change or the combined build. On short x86-64 windows the combined build processed 6,595 real steps per second, down 12% from stock. Stock process medians alone ranged from 301 to 561 microseconds on that case.

## Reproduce

Use a temporary project copy with cached Cargo dependencies. Set `ad` to the absolute path of a writable copy of the unmodified `burn-autodiff 0.22.1` crate. Both hosts used Rust 1.100.1 with default features plus `cpu-fast`. The following builds the two versions compared in the table.

```sh
set -eu
export CARGO_TARGET_DIR="$PWD/crates/burn/target"
cp crates/bench/compare/burn/recurrent.rs crates/burn/examples/recurrent.rs
build_probe() {
    cargo --config "patch.crates-io.burn-autodiff.path='$ad'" build --offline \
        --release --manifest-path crates/burn/Cargo.toml --features cpu-fast --example recurrent
    cp "$CARGO_TARGET_DIR/release/examples/recurrent" "rec-$1"
}
build_probe stock
patch -d "$ad" -p1 < crates/bench/compare/burn/autodiff-consume.patch
cargo test --offline --manifest-path "$ad/Cargo.toml" --lib checkpoint::builder::consume_tests
build_probe consume
export RAYON_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset -c 2 ./rec-consume --seed 76300 --repeat 23 --warmup 3 > consume.json
```

Repeat with seeds 76300 through 76315, one process at a time. The CSV `order` column records the execution order. For a two-build check drop E and B from each seed's order and retain the relative order of S and C. One invocation emits all four cases. The median, P95, and total columns use nanoseconds from `sample_ns`. Each sample covers a single update.

For every host and seed all four builds matched on every case after removing `warmup_ns` and `sample_ns`. The comparison includes all losses, initial and final weights, and 340 output values from real and imagined states on a separate episode. Each CSV digest is the first 24 hex digits of SHA-256 over Python's `json.dumps(case, sort_keys=True).encode()` after removing timings. Digests differed between hosts. This checks short-run consistency within a build environment.

| Build | Binary SHA-256 Prefix on x86-64 | Binary SHA-256 Prefix on AArch64 |
| --- | --- | --- |
| S | `672fe5cd6149` | `febb4dbce35e` |
| C | `59bcb6d76251` | `9be29476d5ba` |
| E | `645baf100680` | `a08ab9092f2f` |
| B | `c59459bd5b4e` | `9b99ddec85c7` |
