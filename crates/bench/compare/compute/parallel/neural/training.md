# A frozen value model for Stations

The search keeps the [Stations](../waves/world.md) transitions, integer
action weights, rewards and discount. Only the state value forecast changes.
The single training run uses the CPU and the Rust standard library. The
[training program](train.rs) and [inference code](model.rs) compile
independently of the search worker.

## Data boundary

Train on all 128 map seeds from `0x4e4e0000` through `0x4e4e007f` inclusive.
Reserve seed 0 and `u32::MAX` for synthetic checks. Exclude all of these
seeds from development, validation and independent evaluation. No evaluation
output, map statistic from a different map, or fitted normalization enters
the features. Freeze these instructions and the source files in
[training.sha256](training.sha256) before training. Keep the only final
checkpoint regardless of training error. Stop on failed checks or nonfinite
results.

For each training map compute exact values in integer ticks by backward
dynamic programming. The absorbing state has value zero. At each live state
maximize immediate gain plus successor value over all 32 stations.
The target is this maximum divided by 32. Visit maps and turns in ascending
order. At each turn sample 64 distinct position pairs out of 1,024, giving
65,536 examples. With a fresh stream for each map and turn, begin with the
1,024 state IDs in increasing order. For `i = 0..63` swap entry `i` with
`i + draw(1024 − i)` and take the new entry at `i`.

All random streams use SplitMix64 with the increment before mixing.
`draw(n)` rejects words below `2^64 mod n` then takes the residue modulo `n`.

| Stream | Initial unsigned 64-bit state |
| --- | --- |
| State selection | `0x7e34500000000000` OR `(map_seed << 8)` OR zero-based turn |
| Parameter initialization | `0x9e16b34fc59a87d2` |
| Training order | `0x8a64e97b13d052c1` |

## Inputs and arithmetic

`features(seed)` constructs a row-major matrix of 8,193 by 96 binary32
entries using the public fare schedule alone and the state ID. There are
eight turns, then one absorbing row of zeros. In a live row let `h` be
the current station and `j = 8 dy + dx` a relative position. Add the
offset to `h` with wraparound in each coordinate to get the destination.
The first two blocks use the same order.

| Columns, zero-based | Input |
| --- | --- |
| 0–31 | Immediate gain of each move in ticks divided by 16 |
| 32–63 | Next turn's fare at each destination, centered at 7.5 and divided by 8 |
| 64–71 | Eight largest immediate gains including ties, descending, divided by 8 |
| 72–79 | Existence of turns at offsets zero through seven |
| 80–87 | At each offset, sum of all fares minus 240, divided by 128 |
| 88–95 | At each offset, number of fares at least 12 minus eight, divided by eight |

Missing turns contribute zero. The [offline tests](train_test.rs) recover
the two pilot schedules using stay actions, check their fingerprints, and
reconstruct every input column from public data. A separate recursive
calculation checks the training labels. Evaluation reads a seed and the
frozen parameters. An exact scorer can evaluate the searcher's decisions
afterward. Its output cannot enter prediction or checkpoint selection.

The file `stations.f32` contains 12,545 little-endian binary32 parameters
(50,180 bytes) in order `W1[96,128]`, `b1[128]`, `W2[128]`, `b2`.
The hidden index varies fastest. Start each hidden unit at its bias and
apply binary32 fused multiply-add in increasing input order, then ReLU.
The output is `b2 + Σ ReLU(h[j]) W2[j]`. Multiply and accumulate in binary64
in increasing hidden index on the CPU, then convert to binary32.
`Model::value` widens that prediction to binary64 for search and returns
exactly zero for the absorbing state without invoking the model.

## Optimization

Initialize biases to zero. Draw the hidden weights in file order, then
the output weights. For each weight use the top 24 random bits divided
by `2^23` minus one. Divide by eight for the hidden layer and 16 for
the output. Shuffle an initially ascending vector of example indices
in place before every epoch using a single persistent stream. Swap
`i` with `draw(i + 1)` for `i` descending from 65,535 to one.

Optimize mean half squared error. Use a zero derivative at the ReLU kink.
Sum gradients in binary32 within each batch of 128, then divide by 128.
Use Adam with persistent binary32 moments, coefficients 0.9 and 0.999,
binary64 decay powers with reciprocal bias corrections cast to binary32,
and epsilon `1e−8` outside the square root. Use a learning rate of 0.002
for epochs 1–6 and 0.0005 for epochs 7–8. There are 4,096 updates. No
validation, early stopping, checkpoint selection or additional fitting
takes place.

## Cost ledger

`training.tsv` gives per-stage elapsed nanoseconds on a single logical
CPU. `maps` counts schedules. `labels` solves 1,048,576 live states and
charges 33,554,432 transitions. `features` includes sampling, example
storage and 2,097,152 local move computations. The training examples
occupy 25,427,968 bytes of binary32 payload. `setup` initializes parameters,
gradients, optimizer and training order. Epoch times include shuffling,
forward and backward passes, and updates. Each example visit uses 12,288
first-layer multiply-adds in each direction. The eight epochs total
12,884,901,888 such operations, excluding the head and optimizer.

`immediate`, `initial` and `final` measure mean squared error on all
training examples for the immediate forecast, untrained network and final
checkpoint. Epoch errors use each batch's predictions before its update.
Training error alone cannot establish better decisions. `save` includes
writing, syncing and checking the model by reading it back. `total` spans
map generation through that check, including the diagnostics. It reports
distinct examples, the sum of label and feature edges and all updates.
Compilation, tests, process startup and writing the timing log are excluded.

For each evaluation map, building all features separately uses 262,144
local move computations and 3,146,112 bytes. Account for this construction,
weight loading and any host-to-device transfer independently of search.
A full prediction cache also requires evaluating 8,192 live rows and storing
the values. Charge that preparation even when it is shared across roots.

## Reproduction

The registered build uses Rust 1.101.0
(`4fe83d837d4fb63f0c49e9bf5c74ea07cb8ced25`), LLVM 23.1.8 on
`x86_64-unknown-linux-gnu` with AVX2 and FMA. From the repository root,
use an unused directory for each run. The binary refuses an existing
records directory. The times depend on host load.

```sh
d=crates/bench/compare/compute/parallel/neural
work=$(mktemp -d)
(cd "$d" && sha256sum -c training.sha256)
rustc --edition=2024 --target=x86_64-unknown-linux-gnu -Copt-level=3 \
  -Ccodegen-units=1 -Ctarget-feature=+avx2,+fma -Coverflow-checks=yes \
  --test "$d/train.rs" -o "$work/train-test"
TMPDIR="$work" taskset -c 7 nice -n 15 "$work/train-test" --test-threads=1
rustc --edition=2024 --target=x86_64-unknown-linux-gnu -Copt-level=3 \
  -Ccodegen-units=1 -Ctarget-feature=+avx2,+fma -Coverflow-checks=yes \
  "$d/train.rs" -o "$work/train"
taskset -c 7 nice -n 15 "$work/train" "$work/records"
```
