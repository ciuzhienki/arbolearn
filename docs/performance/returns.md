# Tree Backup and Retrace on CPU and CUDA

For one trajectory on the host, start with [`off_policy_returns`](../../src/rl/returns/_off_policy.rs). To reuse frozen predictions for many trajectories or sweep gamma and lambda, prepare [`TraceBatch`](../design/device.md#return-targets-for-a-batch). For a new teacher, [evaluate the recorded actions](../design/planning.md#evaluate-recorded-actions) first. The numerical benchmark below starts **after** inference. It measures targets in double precision. It does not measure training or differentiation.

For **state** targets see the [V-trace comparison](vtrace.md). It uses the probability of the current action and can also start from frozen search rows.

## Cancellation within One Step

The [branch tests](../../crates/device/tests/returns.rs) isolate the change in arithmetic near an accurate prediction. A second [state test](../../crates/device/tests/vtrace/cancellation.rs) checks the same rule with shared value columns. The test for closeness selects the order of operations. No approximation replaces a small nonzero difference with zero.

This has a measurable cost. On one AArch64 worker the median for a prepared 256 by 256 Retrace batch rose from about 289 to 404 microseconds after preserving the small difference. A later run with two JAX orders took 407 and 406 microseconds in Rust, against 787 and 2362 microseconds with serial and associative JAX scans. These are separate runs, with host output in all cases. Use the [paired checks](regression.md) for a fresh comparison on a given machine.

### Why the Rounded Product Matters

The [core](../../src/utility/_continuation.rs) and the [device scan](../../crates/device/src/returns/pair.rs) carry a high word and a correction. Multiplying the pair by `w` uses three operations. First round `p = high × w`. Recover the product error with `fma(high, w, -p)`. Then use that error as the addend in `fma(low, w, error)`. The following compensated sum must use the same rounded `p`. Recomputing the product inside the sum can count its error twice.

On [HW5](../../crates/bench/measurements/hardware.md) with CubeCL 0.11.4, changing only the high product from `high * w` to `fma(high, w, -0.0)` fixed the [opposite predictions case](../../crates/device/tests/returns/scale.rs). The negative zero preserves the sign of a zero product. In the generated PTX, `mul.rn.f64` replaced `mul.f64`. A subtraction in the sum now reads the product register directly. Previously a second `fma.rn.f64` repeated the product.

Take `Q = 2^915`, `v = 3 × 2^1022 − 2^971` and `w = 11 × 2^-56`. Then `vw / Q = 33 × 2^51 − 11` and the rounded product in those units is `33 × 2^51 − 16`. The error in **negative** `vw` is `−5Q`. Counting it again explains the observed `17Q` in place of `22Q`. A second test uses values near one. With `e = 2^-52`, adding `−e` to `(1 + e)e` produced `3e²` in the ordinary scan before the fix and `e²` afterward.

The [resident state tests](../../crates/device/tests/root_traces.rs) also cover one-step interpolation. Scalar, SIMD and CUDA paths start at the closer endpoint and fuse the final multiplication and addition. When the difference overflows, the checked paths keep both weighted products and the rounding correction to `1 − w`. These operations still have finite precision. A correction smaller than the smallest subnormal can vanish. Two words do not guarantee correct rounding of arbitrary trajectories.

To inspect a kernel, set `CUBECL_CUDA_DUMP_PTX` to a fresh directory and run just one test per process. Different scan variants can write the same file name. Check both signs and compare the generated instructions as well as the returned values.

```sh
CUBECL_CUDA_DUMP_PTX="$(mktemp -d)" cargo test --locked --release \
    --manifest-path crates/device/Cargo.toml --features cuda --test returns -- \
    --exact scale::opposite_predictions_keep_the_low_word_of_the_complementary_weight
```

## What Matches

Compare the [scalar Rust recurrence](../../src/rl/returns/_off_policy.rs), the [packed implementation](../../crates/device/src/returns.rs), and [RLax](https://github.com/google-deepmind/rlax/blob/main/rlax/_src/multistep.py) 0.1.9 under JAX 0.12.1. Use gamma 0.97, lambda 0.85, a final bootstrap of 0.75, and a zero task discount every 101 rows. The deterministic inputs cover both zero target probabilities and clipped likelihood ratios. They test the numerical identity even for predictions that might disagree with one another. Interpreting a backup as an expectation over siblings requires [consistent estimates](../design/equivalence.md#correct-a-sampled-branch).

- For each step, use its own reward, task discount, and value of the next observation. Use the Q and probability of the *following* action. The last step needs no action. For Retrace use the clipped ratio from [Munos et al.](https://proceedings.neurips.cc/paper/6538-safe-and-efficient-off-policy-reinforcement-learning.pdf).
- Compare all 1,347,648 scalar outputs across eight shapes and two rules on each device. All passed an absolute tolerance of `1e-12`. The largest absolute difference between the scalar Rust reference and any of the three JAX implementations was `2.66e-15`. The [device tests](../../crates/device/tests/returns.rs) separately exercise truncation, episode resets, single steps, and discounts that round to zero.
- The [Python driver](../../crates/device/bench/off_policy.py) runs the [Rust example](../../crates/device/examples/off_policy.rs) before timing the JAX calls. The exchange of fixtures is outside the measurements. Each timing is the median in milliseconds of 11 warm calls. Timers end with the full result on the host. The first call is separate, including compilation where needed. These runs used one pinned CPU and a separate [HW6](../../crates/bench/measurements/hardware.md) container. They measure individual runs on shared hardware.

## Prepared Inputs

The [classification experiment](returns/classification.md) separates construction and first use from later scans. It includes a same-binary control, fresh process pairs, and an x86 regression that a test of reused batches alone would miss.

The single-stream Rust function checks inputs while traversing each trajectory. The packed CPU scan checks inputs during preparation, processes the lanes of a step together and checks every result. CUDA reads the same time-major planes. It can assign independent segments of a long lane to separate threads. The packed and CUDA columns exclude preparation. Rust Direct includes validation of the numerical columns. All three JAX columns start with resident inputs and use `jax.device_get` for the result.

- **RLax** runs `vmap` on batch-major inputs and computes the coefficients inside the compiled function.
- **Time major** runs the same RLax function over contiguous lanes. The coefficient before lambda is ready on entry. For Tree Backup this is just the target probability. For Retrace this moves the clipped division out of the timed call.
- **Parallel** uses the same time-major inputs to compose [affine edges](../design/equivalence.md) in a reverse [associative scan](https://docs.jax.dev/en/latest/_autosummary/jax.lax.associative_scan.html). Each parallel round can double the length of a suffix. This changes floating-point grouping and creates intermediate arrays.

### One CPU

| Lanes × Steps | Rule | Rust Streams | Rust Packed | Rust Direct | RLax | Time Major | Parallel |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 × 32 | Tree | 0.00040 | 0.00048 | 0.00055 | 0.079 | 0.094 | 0.109 |
| 1 × 2,048 | Tree | 0.023 | 0.028 | 0.029 | 0.112 | 0.136 | 0.296 |
| 128 × 128 | Tree | 0.173 | 0.053 | 0.070 | 0.411 | 0.277 | 0.358 |
| 64 × 2,048 | Tree | 1.219 | 0.457 | 0.586 | 3.263 | 1.100 | 4.224 |
| 256 × 512 | Tree | 1.179 | 0.377 | 0.536 | 2.329 | 0.984 | 2.463 |
| 1,024 × 128 | Tree | 1.239 | 0.337 | 0.501 | 3.230 | 1.460 | 1.946 |
| 1,024 × 128 | Retrace | 1.558 | 0.330 | 0.449 | 2.266 | 1.073 | 1.680 |
| 4,096 × 32 | Tree | 1.442 | 0.363 | 0.492 | 2.452 | 0.909 | 1.666 |
| 16,384 × 8 | Tree | 2.037 | 0.277 | 0.450 | 2.749 | 0.969 | 0.957 |

The five large shapes each contain 131,072 transitions. With 16,384 short streams the scalar Rust loop calls the checked return function 16,384 times and produces a separate vector per stream. The time-major JAX control beats this loop. Ordinary batch-major RLax took 2.75 ms against 2.04 ms in the loop in this run. In an earlier run RLax won 2.30 to 3.42 ms. The [direct Rust path](../../crates/device/src/returns/columns.rs) validates contiguous input slices and scans all lanes into one result vector in 0.45 ms. Preparation plus a packed scan took 0.64 ms. With only one stream the scalar function won both cases.

### HW6

| Lanes × Steps | Rule | Rust CUDA | RLax | Time Major | Parallel |
|---|---|---:|---:|---:|---:|
| 1 × 32 | Tree | 0.041 | 1.159 | 1.178 | 0.654 |
| 1 × 2,048 | Tree | 0.073 | 33.722 | 33.462 | 0.633 |
| 128 × 128 | Tree | 0.124 | 2.411 | 2.849 | 0.702 |
| 64 × 2,048 | Tree | 0.422 | 27.741 | 34.160 | 1.096 |
| 256 × 512 | Tree | 0.412 | 7.760 | 9.267 | 1.083 |
| 1,024 × 128 | Tree | 0.436 | 2.832 | 3.216 | 1.049 |
| 1,024 × 128 | Retrace | 0.412 | 2.788 | 3.108 | 0.897 |
| 4,096 × 32 | Tree | 0.381 | 1.391 | 1.695 | 0.964 |
| 16,384 × 8 | Tree | 0.394 | 1.475 | 1.539 | 0.929 |

The original CUDA schedule assigned one thread per lane. At 64 × 2,048 it filled a single block and took 1.174 ms, behind the parallel JAX scan at 1.076 ms in that run. The [new schedule](../../crates/device/src/returns/kernels.rs) splits a lane wherever the continuation of the recorded action has zero weight. The same comparison above now takes 0.422 and 1.096 ms. The ordinary RLax implementation spends most of its time on the 2,048 dependent steps. Changing only the storage order leaves those dependencies intact.

### Split at Real Boundaries

A discount of zero or a probability of zero makes `r + d (V - c Q) + d c G` independent of the next return `G`. This can happen at the end of an episode, a time limit with a separate bootstrap, or a recorded action with no weight under the target. The last step in the window also closes its trace. A worker finds the last cut within a tile of 16 time steps. It works backwards until it reaches a cut before the tile. The preceding worker owns that cut. An empty tile writes nothing. A tile boundary alone never resets a return.

The [timing test](../../crates/device/src/cuda/returns/tests.rs) varies the distance between cuts while keeping the number of steps fixed within a row. It rotates the original schedule and six tile widths on the same device. Compare the medians in milliseconds of 14 warm calls including the transfer back to the host. Each of the 60 combinations of shape and cut interval checks exact equality against the original CUDA scan and agreement with the CPU within `1e-12`.

| Lanes × Steps | Cut Interval | One Thread per Lane | Tiles of 16 |
|---|---:|---:|---:|
| 1 × 2,048 | 33 | 0.485 | 0.065 |
| 4 × 32,768 | 33 | 10.702 | 0.410 |
| 64 × 2,048 | 33 | 1.033 | 0.393 |
| 64 × 2,048 | 101 | 1.027 | 0.425 |
| 64 × 2,048 | 512 | 1.023 | 0.635 |
| 64 × 2,048 | No internal cut | 1.032 | 1.421 |
| 128 × 1,024 | 33 | 0.687 | 0.389 |
| 256 × 512 | 512 | 0.528 | 0.639 |

The 33-step case cycles through all 33 weights from zero through one. The other cases use weight one between cuts. Without an internal cut only the last worker produces output. It pays extra for detecting boundaries. At upload the [dispatcher](../../crates/device/src/cuda/returns.rs) checks for a cut in every full quarter of each lane. Only batches with at least 512 steps and at most 256 lanes use this schedule. Gamma or lambda zero makes every row independent. The thresholds are empirical and the results depend on the device.

```sh
cargo test --release --manifest-path crates/device/Cargo.toml --features cuda --lib -- compare_split_schedules --ignored --nocapture
```

### Verify Continuous Trajectories

With no internal cut, every earlier return may depend on the final reward. In many discounted problems only a short part of this dependency survives rounding. The [CUDA implementation](../../crates/device/src/returns/kernels.rs) can try a parallel scan and check the result.

1. Split each lane into tiles. From each tile head, look ahead up to the prediction horizon or the end of the lane. Scan that interval backwards from zero to predict the head. The horizon can cover several tiles.
2. Scan again from the predicted first return of the next tile. The last tile starts at zero. Compare each tile's new first return with its prediction, except for the first tile whose prediction nobody used.
3. Require identical bits at **every** boundary, including the sign of zero and the low word of a compensated return. The last tile has the correct continuation. If its prediction agrees, the preceding tile also started with the correct continuation. This argument extends back to the start. Each tile performs the original arithmetic in the original order.
4. After verification, one CUDA worker scans each lane backwards. It replays marked tiles and tiles whose right continuation changed. Compare the corrected head with the old prediction before replacing it. If every word agrees, skip to the next marker. A tile can have a correct head and [wrong interior rows](../../crates/device/src/cuda/returns/tests/tiles.rs), so always replay it when its input changes.

The host reads the output once and reports the first non-finite result in time order. A later call at the same discounts, width, and precision still computes the outputs and checks the boundaries. It can skip prediction and repair after a successful download. An [adversarial test](../../crates/device/src/cuda/returns/tests.rs) pays one only at step 2,048. The first return is positive and below `1e-150`. Guessing zero fails the check and repair recovers the tiny value.

The [dispatcher](../../crates/device/src/cuda/returns.rs) tries this when a split at real boundaries is unavailable, the batch has at most 128 lanes and each has at least 1,024 steps. Start with a width of 64 and double it until `(gamma * lambda)^width < 1e-19` for ordinary returns or below `1e-37` with compensation. If no width up to a quarter of the lane qualifies, keep the ordinary scan. The threshold estimates whether a trial will pay off. It never decides whether an answer is accurate enough.

On [HW4](../../crates/bench/measurements/hardware.md), [local repair](../../crates/bench/compare/compute/parallel/propagation/README.md) took 46% of the previous whole-lane time in ordinary mode and 62% with compensation. These are geometric means for rebuilding the plan on resident batches with sparse signals or long gaps. The 95% intervals were 38% to 56% and 55% to 71%. Cached calls changed little. The prepared CPU scan was faster than the new resident call on 47 of 48 ordinary and 34 of 48 compensated cases. Keep the data on its existing backend when comparing these schedules.

The following earlier HW6 measurements alternate the ordinary and automatic schedules. They predate local repair. Each entry uses the median of 14 warm calls in milliseconds, including the return to the host. The test compares **every** output with the original CUDA method for six shapes and three discount pairs. All 18 combinations agreed. These timings come from a separate run from the measurements with cuts above.

| Lanes × Steps | Gamma | Lambda | Tile Width | One Thread per Lane | Automatic |
|---|---:|---:|---:|---:|---:|
| 1 × 2,048 | 0.97 | 0.85 | 256 | 0.510 | 0.191 |
| 4 × 32,768 | 0.97 | 0.85 | 256 | 10.843 | 0.718 |
| 4 × 32,768 | 0.95 | 0.95 | 512 | 10.858 | 0.867 |
| 4 × 32,768 | 1 | 1 | None | 10.803 | 10.879 |
| 15 × 8,193 | 0.97 | 0.85 | 256 | 2.981 | 0.685 |
| 32 × 4,096 | 0.97 | 0.85 | 256 | 1.856 | 0.557 |
| 64 × 2,048 | 0.97 | 0.85 | 256 | 1.137 | 0.700 |

```sh
cargo test --release --manifest-path crates/device/Cargo.toml --features cuda --lib -- compare_unbroken_lanes --ignored --nocapture
```

With `--continuous` the independent RLax comparison uses the same six shapes. Task discounts and target probabilities are one. Gamma and lambda are 0.97 and 0.85. The largest absolute difference from the scalar Rust reference was `2.66e-15` for the three JAX methods across both Tree Backup and Retrace. The following Tree Backup medians in milliseconds start with prepared inputs and include the return to the host.

| Lanes × Steps | Rust CUDA | Rust from Python | RLax | Parallel JAX |
|---|---:|---:|---:|---:|
| 1 × 2,048 | 0.157 | 0.310 | 31.359 | 0.721 |
| 4 × 32,768 | 0.762 | 1.000 | 462.719 | 1.145 |
| 15 × 8,193 | 0.601 | 0.769 | 118.620 | 0.900 |
| 32 × 4,096 | 0.585 | 0.783 | 59.522 | 0.923 |
| 64 × 2,048 | 0.590 | 0.811 | 30.424 | 0.943 |
| 128 × 1,024 | 0.751 | 1.007 | 15.698 | 0.903 |

This measurement used a 2,048-step threshold. At 128 × 1,024 the parallel JAX call was faster than the Rust extension. The ordinary Rust CUDA loop alone took 0.751 ms. The difference in calling and returning the result through Python matters at this scale. On the longest lanes the parallel JAX control removed almost all of the delay in RLax. The verified CUDA scan still finished sooner here. A long undiscounted trajectory without cuts cannot use this shortcut.

For Q and policy estimates that still live in a search batch, [gather the selected slots directly](../design/device.md#build-traces-from-the-same-search). The [end-to-end comparison](targets.md#from-root-scores-to-off-policy-returns) includes the policy calculation and the lookup of recorded actions.

### Load Several Steps Together

The [tile loop](../../crates/device/src/returns/kernels/tile.rs) can fetch eight sets of inputs before applying their backups in reverse time order. It keeps the serial order of each multiplication, addition, and overflow check. A partial group and the compensated path use the ordinary loop. In [a signed-zero test](../../crates/device/src/cuda/returns/tests/tiles.rs) a tiny negative terminal reward rounds to negative zero. The prediction starts from positive zero. An ordinary equality test would have accepted a different bit pattern.

On HW5, rotate four group sizes through 37 timed calls after warmup. Use gamma 0.97, lambda 0.85, 256 steps per tile, and resident inputs. A fresh prediction includes both passes and the repair launch. A repeat reuses the checked heads. Each call returns the complete array to the host. The table gives median and p95 in milliseconds.

| Lanes × Steps | Prediction | One Step | Eight Steps |
| --- | --- | ---: | ---: |
| 4 × 32,768 | Fresh | 1.048 / 1.077 | 0.785 / 0.868 |
| 4 × 32,768 | Repeat | 0.562 / 0.629 | 0.463 / 0.751 |
| 15 × 8,193 | Fresh | 0.972 / 1.079 | 0.647 / 0.696 |
| 15 × 8,193 | Repeat | 0.812 / 1.342 | 0.642 / 0.743 |
| 128 × 1,024 | Fresh | 1.182 / 1.234 | 0.882 / 0.921 |
| 128 × 1,024 | Repeat | 0.829 / 0.886 | 0.678 / 0.739 |

Eight steps lowered both medians at all six widths. The p95 rose on the repeated four-lane scan. For the same checks on another GPU run the following command.

```sh
cargo test --locked --release --manifest-path crates/device/Cargo.toml --features cuda --lib -- compare_trace_loads --ignored --nocapture
```

## Starting from Python

Use the release wheel and `arrays=True`. Rotate the order of calls in each round. The table uses Tree Backup. **Reuse** keeps the same Rust input batch or the ordinary RLax inputs on the device. **Fresh** starts with contiguous NumPy arrays on the host, in each library's preferred order. These calls include preparing the Rust batch, checking the inputs, and any device transfer. **Direct** calls `arbolearn_native.off_policy_returns` once on the CPU with fresh arrays. Each result is a host array. For CUDA both cases include returning the results to the host.

| Device | Lanes × Steps | Rust Reuse | RLax Reuse | Rust Fresh | RLax Fresh | Rust Direct |
|---|---|---:|---:|---:|---:|---:|
| CPU | 128 × 128 | 0.062 | 0.411 | 0.161 | 0.376 | 0.147 |
| CPU | 64 × 2,048 | 0.568 | 3.263 | 1.123 | 2.325 | 0.844 |
| CPU | 1,024 × 128 | 0.419 | 3.230 | 1.036 | 1.716 | 0.813 |
| CPU | 16,384 × 8 | 0.401 | 2.749 | 1.056 | 1.593 | 0.825 |
| HW6 | 128 × 128 | 0.223 | 2.411 | 0.654 | 2.757 | N/A |
| HW6 | 64 × 2,048 | 0.638 | 27.741 | 6.123 | 28.203 | N/A |
| HW6 | 1,024 × 128 | 0.603 | 2.832 | 4.465 | 3.599 | N/A |
| HW6 | 16,384 × 8 | 0.789 | 1.475 | 4.898 | 2.252 | N/A |

New data on each call can reverse the result. For 1,024 × 128 on HW6, a separate Rust measurement starting from time-major transitions took 4.904 ms including preparation, upload, and the transfer back to the host. The resident scan took 0.436 ms. The difference persists without Python. Each full input contains five planes of 131,072 doubles, or 5 MiB, before the 1 MiB of results. The ordinary JAX call can use the original numerical inputs directly. A caller with data already resident in JAX should also include the cost of moving those data to Rust.

A second HW6 run repeated this reversal. The 1,024 × 128 case took 0.621 ms in the extension and 2.613 ms in RLax on prepared data. With fresh inputs those times were 4.032 and 3.198 ms. Fresh calls took 3.637 and 1.741 ms at 16,384 × 8. In these cases a pipeline that keeps the data on the device can change the choice of backend.

Three separate controls measured copies and validation before the final runs above. Each changed the handling of storage while keeping the numerical rule fixed. Compare times within each run.

1. Rotate three uploads in one HW6 process. For 1,024 × 128 the earlier CubeCL `create_from_slice` path, copying into one owned buffer, and passing ownership of the prepared buffer took 13.47, 6.52, and 4.55 ms respectively, including a Tree Backup pass. The last path is `into_cuda`. Use `cuda` when retaining the host batch.
2. Rotate the original and revised Python extensions in the same process. Borrowing aligned immutable input bytes and copying results directly to Python reduced a fresh 1,024 × 128 call from 2.97 to 2.22 ms on the pinned CPU and from 5.75 to 4.78 ms on HW6. The [binding](../../crates/device/python/src/returns.rs) still copies unaligned input and the Python wrapper freezes mutable arrays. Results remain valid across calls.
3. Rotate three CPU implementations on dense finite columns. At 1,024 × 128 the original row checks and packing took 1.76 ms. Checking whole columns reduced the time to 0.73 ms. Using the columns directly took 0.47 ms. All three times include the return calculation. The library falls back to row checks to distinguish invalid entries from placeholders on closed branches. It also checks the output and retries with explicit discount cuts if an intermediate overflows.

### Reuse the Upload Storage

With fresh CUDA inputs, `RootStaging::traces` writes the frozen columns into reusable transfer storage. Use a single pool for multiple uploads on the same device. For example, given `columns: TraceColumns<'_, f64>` and a CUDA build of `arbolearn-device`, the following code returns a host vector.

```rust
use arbolearn_device::cuda::RootStaging;

let pool = RootStaging::with_capacity(0, 64 << 20, 24);
let input = pool.traces(columns, |x| *x)?;
let mut gpu = input.upload()?;
let values = gpu.run(0.97, 0.85)?;
```

[Python](../../crates/device/python/src/returns.rs) shares this pool across large score and trace uploads. Reuse starts at 16,384 time and lane pairs for `TraceBatch` action targets, 4,096 for state values, and 32,768 for advantages. The limits apply to **idle** buffers. The runtime retains ownership of active transfers. `release_root_staging()` retires the Python pool and reports its idle bytes. Existing GPU batches remain valid.

On HW5, constructing many new batches could delay reuse. For 16,384 lanes of eight steps, the first ten timed Tree Backup uploads took 8.76 ms at the median, then about 2 ms in later groups. Submitting the transfers promptly brought the first ten down to 1.16 ms in a repeat. The following times include preparation, the scan and the transfer to host memory, in milliseconds. Each column contains two medians from the same process. Each pass rotates 41 timed calls per implementation after two warmups. All outputs matched within absolute error `1e-12`. The independent reference uses RLax 0.1.9 and JAX 0.12.2 with double precision.

| Lanes × Steps | Return | Earlier Bytes Interface | Reusable Upload | RLax Fresh |
|---|---|---:|---:|---:|
| 16,384 × 8 | Tree Backup | 6.49 / 5.01 | 1.82 / 3.28 | 2.71 / 3.98 |
| 16,384 × 8 | Retrace | 4.03 / 5.69 | 1.99 / 3.54 | 3.06 / 4.23 |
| 4,096 × 32 | Tree Backup | 3.73 / 5.22 | 2.26 / 3.24 | 3.83 / 4.84 |
| 4,096 × 32 | Retrace | 5.77 / 5.71 | 3.27 / 3.59 | 4.84 / 5.00 |

Host speed varied between passes. Compare the three implementations within a pass. Use `off_policy.py EXECUTABLE --native --shape 16384 8 --shape 4096 32 --repeat 41 --spread` to check the current upload and RLax with a CUDA wheel. The earlier interface copied the input into Python byte strings. Its figures provide a historical control.

### Preserve Network Precision during Transfer

Use `pool.upload_traces(columns, |x| *x)?` to prepare a complete CUDA batch directly. For a large action batch the uploader probes at most 32 entries in each distinct input column. For values that fit, it [checks every value](../../crates/device/src/returns/columns/transport.rs) for an exact round trip through `f32` as it fills one transfer buffer. When all inputs also round-trip through the upper 16 bits of `f32` it can send just those bits. The device restores the low 16 zeros before conversion to `f64`. Signed zeros keep their sign. Subnormal `f32` values, lossy conversions and invalid entries force a replay of the original `f64` validation. The [device](../../crates/device/src/cuda/targets/traces/columns/transport.rs) expands the inputs before forming any probability ratios. The stored batch, all backups and both scan orders still use `f64`.

One HW5 comparison rotated 64 warm calls per method across seven shapes, with Tree Backup and Retrace on each. A single compact transfer had the lowest median on 12 of 14 batches and the lowest P95 on 13. Sending one or two compact columns per submission won none. For 64 lanes and 2,048 steps of Tree Backup, the medians were 4.58 ms for streaming `f64`, 3.87 ms for one compact upload, 5.27 ms for individual compact columns and 4.87 ms for pairs. Test the retained paths with `compare_exact_transfers`. Measurements include preparation, the device scan, and the download.

A [second check](../../crates/device/src/returns/columns/transport/constant.rs) can replace entire columns by two `f64` scalars when the task discount and the effective action weight are constant and positive. Tree Backup needs a constant target probability. Retrace accepts a constant pair or ratios that all clip to one. Each row must satisfy the probability checks even when the clipped weight is known. Any mismatch restores the ordinary layout. The last step uses no next action. The uploader keeps this boundary even when the interior weight is one.

### Release the Host during Submission

A polling host thread and a device worker competed for two virtual CPUs on the HW5 host. [Hand the flush to the worker](../../crates/device/src/cuda/fence.rs) and wait on a bounded channel until the upload has been submitted. The GPU can still be copying. Packing more batches ahead in the same experiment increased host latency.

Across 12 full-precision transfers with 128 lanes and 512, 1,024 or 2,048 steps, both median and P95 fell in every comparison with the polling path. The median time ratio was 0.836 for action traces and 0.850 for state traces. Those ratios compare two Rust implementations. The table below separately compares the complete extension with JAX.

### Compare Both Latency Measures

Run `--require-no-slower` with and without `--continuous`. One comparison fixes the rule, shape, boundary condition, and input path. Each of 28 cases per path has a median and a nearest-rank P95. Both must be at most the corresponding JAX time. The table gives the number passing both checks and the median and minimum ratios of JAX to Rust time across cases. Larger ratios favor Rust.

| Device | Input | Both | Median Ratio | Lowest Median Ratio | P95 Ratio | Lowest P95 Ratio |
|---|---|---:|---:|---:|---:|---:|
| One [HW1](../../crates/bench/measurements/hardware.md) core | Prepared | 28/28 | 7.15 | 4.68 | 7.22 | 4.38 |
| One HW1 core | Fresh | 28/28 | 3.69 | 1.28 | 3.64 | 1.31 |
| HW5 | Prepared | 28/28 | 2.53 | 1.39 | 2.17 | 1.51 |
| HW5 | Fresh | 28/28 | 1.42 | 1.12 | 1.56 | 1.18 |

The N1 used 64 warm repetitions on one pinned CPU. HW5 used 96 with the compact upload, scalar check, and channel handoff. Both ran JAX 0.12.2 in double precision. The CPU's tightest fresh comparison was 16,384 × 8 Tree Backup at 1.990 ms against 2.556 ms. On HW5 it was 128 × 1,024 uninterrupted Retrace at 2.965 ms against 3.328 ms.

Before the channel handoff and vector rounding checks, 12 of 28 fresh HW5 pairs passed. After those changes an 84-repeat comparison passed 27 of 28. Its one miss, 15 × 8,193 uninterrupted Tree Backup, took 3.023 ms against 2.988 ms. The 96-repeat comparison with constant weights took 1.617 ms against 1.938 ms on the same input. These separate runs include host output. Host load varies between runs, so the totals alone cannot isolate an individual change. Prepared timings omit validation, packing, and input transfer.

## Reproduce

Use a Python 3.12 environment with RLax 0.1.9, JAX 0.12.1 for the target device and NumPy. Build the [optional extension](../design/device.md#call-rust-from-python) for the same device to include `--native`. Omit that flag for pure Rust and JAX comparisons. Pin the entire Python command to one allowed CPU for a single-core measurement.

```sh
cargo build --release --locked --manifest-path crates/device/Cargo.toml --example off_policy
JAX_PLATFORMS=cpu python3 crates/device/bench/off_policy.py crates/device/target/release/examples/off_policy --native

cargo build --release --locked --manifest-path crates/device/Cargo.toml --features cuda --example off_policy
JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false python3 crates/device/bench/off_policy.py crates/device/target/release/examples/off_policy --native
```

Use `--paired-scan --spread` in place of `--native` to compare with a JAX associative scan without importing RLax. The driver alternates the order, checks every output against the scalar Rust and NumPy recurrences, and transfers the results to the host on every call. The prepared path keeps inputs and trace coefficients on the device where available. Discounts stay fixed, so a frozen Rust batch can reuse verified tile boundaries. The fresh path starts with contiguous time-major columns on the host and forms Retrace ratios inside the timer. The JAX implementation assumes valid inputs. `--require-no-slower` enables this comparison and checks both median and p95 on every shape, return method, and input path.

Append `--continuous` to either Python command to keep every task discount and target probability at one. Each recorded action then has a clipped ratio of one for Retrace. Gamma and lambda still apply.

For full searches see the [finite planner](planners.md), [learned dynamics](latent.md), and [residual network](residual.md) comparisons.
