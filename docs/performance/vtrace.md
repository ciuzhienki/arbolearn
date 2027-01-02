# State Targets Compared with RLax

The [V-trace calculation](../design/equivalence.md#correct-the-current-decision) replaces part of a state estimate with a sampled return. The [native API](../design/device.md#compute-state-targets) can read either per-step values and probabilities or a set of roots. This study compares both inputs with [RLax](https://github.com/google-deepmind/rlax/blob/main/rlax/_src/vtrace.py) 0.1.9 on JAX 0.12.1. All values use double precision. Both importance thresholds are one.

For small differences between large baselines, see the [cross-backend rounding tests](returns.md#why-the-rounded-product-matters). The [resident checks](../../crates/device/tests/root_traces.rs) first verify the root probabilities and the baseline, then compare each V-trace edge with the scalar result.

## Check Variable-Duration Decisions

Start with the Rust tests. They use the same inputs for the scalar reference and the batch. Add `--features cuda` on a CUDA host to include the device paths.

```sh
cargo test --locked --manifest-path crates/device/Cargo.toml --test trace --test root_traces
```

The [search test](../../crates/device/tests/trace.rs) gives the same root one visit alone and in a batch capped at two visits per root. It checks both signs of the largest finite value with the smallest positive discount in each tree precision. The one-visit row keeps the full bootstrap. A longer search uses the [frozen prediction](../design/device.md#configure-each-search) even if the remaining discount rounds to zero. A terminal child always pays its full value once per visit.

The [trajectory test](../../crates/device/tests/root_traces/segments.rs) runs [options](../design/options.md#back-up-one-decision) lasting one to three primitive steps in three lanes. One policy based on visit counts gives the root baselines and action probabilities. Retrace reads the **next** action and its Q value. V-trace reads the **current** action, including the action that ends an episode. The test compares each lane with Rust's scalar recurrences at gamma 0 and 0.5 for three values of lambda (0, 0.5, and 1). With matching policies it also checks TD(λ) and generalized advantage estimation.

At gamma 0.5 and task discount 0.5 each primitive step multiplies the next return by one quarter. With matching policies and lambda 1 the first state targets follow directly from the primitive rewards.

| First Decision | Continuation | State Target |
|---|---|---|
| Three steps earning 1, 2, and 3 | Next decision earns 4 | `1 + 2/4 + 3/16 + 4/64 = 1.75` |
| Two steps earning 2 and 3 | Time limit with final value 8 before reset | `2 + 3/4 + 8/16 = 3.25` |
| One step earning 4 | Natural termination at the time limit | `4` |

At the end of the recording, a live two-step decision uses the final observation even without a following action. Rewards 1 and 2 and a final value of 6 give `1 + 2/4 + 6/16 = 1.875`.

## Predictions Supplied per Step

[`vtrace.py`](../../crates/device/bench/vtrace.py) uses standard normal rewards and baselines, gamma 0.97, lambda 0.85, and NumPy seed 21423. Target and behavior probabilities are independent draws between 0.01 and one. Each step has a 2.5% chance of a terminal discount and an independent 2.5% chance of a cut. A cut supplies a fresh final value. The last step always ends the window. A second run removes the internal cuts and terminals. The script repeats both cases on-policy with unit ratios. It compares every returned target with `values + rlax.vtrace(...)`.

The table gives median milliseconds over eleven calls after warmup in a rotating order. The CPU container had four CPUs available, and a separate container had [HW6](../../crates/bench/measurements/hardware.md). Shared machines can give different times on a repeat.

- **Host** starts with NumPy inputs. Rust reads aligned CPU columns directly or prepares a new GPU batch. JAX receives host arrays and runs one compiled function.
- **Ready** starts with an existing Rust `TraceBatch` or JAX device arrays. Rust has already applied the clipped weights to the edges. JAX still computes those weights. Both timings include returning results to the host.
- **Resident** keeps inputs and output on the JAX device, waiting for completion. The other columns end with a readable result on the host.

| Backend | Steps × Lanes | Rust Host | JAX Host | Rust Ready | JAX Ready | JAX Resident |
|---|---:|---:|---:|---:|---:|---:|
| CPU | 32 × 8 | 0.0308 | 0.1406 | 0.0200 | 0.1031 | 0.1126 |
| CPU | 128 × 64 | 0.0730 | 0.2701 | 0.0377 | 0.1835 | 0.1675 |
| CPU | 256 × 128 | 0.2757 | 0.7353 | 0.1691 | 0.5362 | 0.5230 |
| CPU | 2,048 × 128 | 1.3655 | 3.9124 | 1.3801 | 2.1713 | 2.1391 |
| CPU | 8,192 × 8 | 0.7734 | 1.1822 | 0.3798 | 0.6787 | 0.7127 |
| HW6 | 32 × 8 | 0.2940 | 1.7046 | 0.1668 | 1.1897 | 0.8997 |
| HW6 | 128 × 64 | 0.4860 | 3.2248 | 0.2250 | 2.6906 | 2.3426 |
| HW6 | 256 × 128 | 2.1380 | 5.7962 | 0.3526 | 4.7408 | 4.4148 |
| HW6 | 2,048 × 128 | 9.3530 | 34.2927 | 0.7693 | 33.4016 | 32.3217 |
| HW6 | 8,192 × 8 | 2.1946 | 127.2636 | 0.4600 | 126.3170 | 125.2762 |

These off-policy runs have internal boundaries. The largest absolute error in all 80 comparisons, including on-policy and uninterrupted lanes, was below `3e-15`. The [GPU scan](returns.md#verify-continuous-trajectories) can work on long lanes in pieces, checking that joins match. With 2,048 steps and 128 lanes and no internal boundaries, HW6 took 10.226 ms for a fresh Rust call and 35.763 ms for JAX. The sequential scan in this reference is sensitive to the number of steps. See the [parallel alternative](#compare-like-inputs) for a different tradeoff.

With internal boundaries and the same shape on CPU, constructing and immediately running a Rust batch took 3.227 ms. Reading the original columns once took 1.366 ms. Include packing and storage in the comparison if predictions change each time. Keep a frozen batch to scan the same predictions repeatedly.

In an earlier run with uninterrupted lanes and separate baselines, prepared JAX beat Rust at 2,048 × 128 by 1.696 to 1.780 ms. With the [shared CPU scan](../../crates/device/src/returns/columns.rs) the new run took 2.280 and 1.057 ms respectively. Hardware and timing noise can affect both sides across runs. In a paired CPU check using identical four-column inputs at 256 × 128, specializing the shared interpolation reduced the scan from 0.243 to 0.076 ms and from 0.247 to 0.091 ms in two passes.

### Check Equal Output Costs

Use `--paired-scan` to compare both a serial JAX scan and a parallel prefix scan without RLax. Each returns a dense time-major array to the host. Check it against the NumPy recurrence at every call with an absolute tolerance of `2e-12`. The first call of each method warms it up. Rotate the order after every round.

- `native_host` and the two `_host` references take fresh predictions and recorded probabilities. For an on-policy run they need no probabilities.
- `native_ready` reads a prepared Rust batch. Compare it with JAX on resident observations and again on resident edges that already include the clipped ratios and discount. Both scan orders receive that same edge representation.
- With `--continuous`, the `_path` calls read one extra baseline row and omit intermediate cuts. They still return one result for every reward.

The [state snapshot](../../crates/device/src/cuda/targets/traces/columns.rs) shares its transfer pool with action traces. Supplying `Some(gamma)` to `RootStaging::state_traces` constructs advantages. Scan these edges with gamma one. With `None` choose gamma at scan time for state targets. The final row forgets the old continuation even when the pool returns a buffer from an earlier batch.

For a host producer, [`RootStaging::upload_state_traces`](../../crates/device/src/cuda/targets/traces/columns.rs) can overlap validation and transfer. The Python binding freezes a complete snapshot before detaching from the interpreter. On [HW5](../../crates/bench/measurements/hardware.md) with 2,048 steps and 128 lanes, streaming borrowed Python inputs lost on all four combinations of cuts and importance sampling. Across five buffer placements, median preparation for a continuous on-policy trajectory took 3.78 ms with streaming and 2.43 ms with a single submission. The prepared scan took 1.30 and 1.31 ms respectively. Each placement used 24 warm pairs with matching data.

For a strict check use `--require-no-slower`. It requires both median and nearest-rank p95 to pass for every requested pair. Each of the two objectives covers 60 comparisons with cuts and 80 with continuous paths over the five default shapes. To run on a GPU use `JAX_PLATFORMS=cuda` with `--cuda 0` and omit the CPU affinity.

```sh
export JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for objective in '' --advantages; do
  for path in '' --continuous; do
    taskset -c 0 python3 crates/device/bench/vtrace.py --repeat 53 --require-no-slower $objective $path
  done
done
```

### Include Host Preparation on HW5

On HW5 with JAX 0.12.2 use the four commands above with `JAX_PLATFORMS=cuda`, `--cuda 0`, and `--repeat 243`. The default shapes are 32 × 8, 128 × 64, 256 × 128, 2,048 × 128, and 8,192 × 8. Check both policy settings. Compare each native call to both JAX scan orders, with the same starting data and a dense result on the host. For each group the table reports the **largest Rust / JAX ratio** for the median and the largest ratio for p95. Values below one favor Rust.

| Output | Internal Cuts | Passing Both | Median Ratio | P95 Ratio |
|---|---|---:|---:|---:|
| State | Yes | 60 / 60 | 0.672 | 0.808 |
| State | No | 80 / 80 | 0.840 | 0.772 |
| Advantage | Yes | 60 / 60 | 0.654 | 0.836 |
| Advantage | No | 80 / 80 | 0.786 | 0.765 |

The largest absolute error against the independent recurrence was 3.55 × 10⁻¹⁵. The CUDA search comparison also matched the Rust oracle on 5,760 searches. These checks cover this set of shapes and inputs.

An earlier run lost two p95 comparisons, both on the 2,048 × 128 off-policy host input with cuts. State targets took 8.78 ms versus 7.00 ms for the JAX prefix scan. Advantages took 7.43 versus 6.86 ms. Host preparation writes the encoded columns before uploading them. The [AVX-512 output path](../../crates/device/src/returns/avx512.rs) can stream whole aligned lines and fences the writes before the next read. Unaligned lanes keep ordinary stores. On the repeat, state targets took 6.24 versus 7.73 ms at p95 and advantages took 5.92 versus 7.08 ms. The reference times changed too, so these whole-call comparisons do not isolate the effect of a single instruction.

### Check a Single Arm Core

On [HW1](../../crates/bench/measurements/hardware.md), pinning both libraries to one CPU and using `--workers 1 --repeat 112` with JAX 0.12.2 gave the following results. Each pair compares Rust with either a serial or a parallel prefix recurrence, starting with equivalent input and ending on the host. Smaller ratios favor Rust. Each column reports the largest ratio over its group, so the two maxima can describe different pairs.

| Target | Internal Boundaries | Pairs Passing Both | Median Ratio | P95 Ratio |
|---|---|---:|---:|---:|
| V-trace | Yes | 60 / 60 | 0.908 | 0.893 |
| V-trace | No | 80 / 80 | 0.817 | 0.851 |
| GAE | Yes | 60 / 60 | 0.775 | 0.778 |
| GAE | No | 80 / 80 | 0.926 | 0.925 |

The largest reported absolute difference was 2.66 × 10⁻¹⁵. The narrowest margin was the off-policy advantage path with 2,048 steps and 128 lanes. Rust took 2.4045 ms at the median and 2.4990 ms at P95. The serial reference took 2.5976 and 2.7011 ms.

The [Arm kernel](../../crates/device/src/returns/vtrace/neon.rs) can check the entire discount column before specializing an on-policy state scan. It keeps four pairs of lanes independent and checks for invalid results even if a later cut discards them. In a separate alternating comparison of two Rust builds, all results matched bit for bit. Over 60 calls at 2,048 × 128, the median with a shared baseline path fell from 1.083 to 0.563 ms. Separate baselines without cuts took 1.534 and 0.862 ms. With 2.5% cuts and independent 2.5% terminations the change was 1.759 to 1.542 ms. The gain depended on the inputs. Uniformly varying discounts took 1.448 and 1.537 ms, and at 64 lanes with resets the medians were 0.619 and 0.684 ms.

### Check One AMD Core

On [HW9](../../crates/bench/measurements/hardware.md) pin one CPU before starting JAX 0.12.2. Run the same four commands above with `--workers 1 --repeat 192` and specify all seven shapes. Use `--shape` for each of `32 8`, `128 64`, `256 128`, `2048 128`, `8192 8`, `1024 64` and `4096 32`. The [AVX2 implementation](../../crates/device/src/returns/vtrace/avx2.rs) checks four lanes at a time and keeps their reverse scans independent. The on-policy path skips the ratio and its checks.

All 392 comparisons passed both timing checks. The largest absolute error against the recurrence was 3.55 × 10⁻¹⁵. The table shows the median and minimum JAX time divided by Rust time over cases, pooling the two JAX scan orders.

| Starting Input | Pairs | Median Ratio | P95 Ratio |
| --- | ---: | ---: | ---: |
| Fresh columns | 112 | 3.85 / 1.16 | 3.82 / 1.20 |
| Prepared Rust edges and resident JAX columns | 112 | 5.11 / 1.08 | 6.01 / 1.15 |
| Prepared edges on both sides | 112 | 3.46 / 1.07 | 3.93 / 1.08 |
| Continuous path | 56 | 3.23 / 1.18 | 3.58 / 1.42 |

The closest case on both measures was the on-policy state scan over prepared edges with cuts, 256 steps, and 128 lanes. Rust took 0.2261 ms at the median and 0.3071 ms at P95. The serial JAX scan took 0.2412 and 0.3328 ms. An earlier run on the same host lost one tail comparison at 1,024 steps and 64 lanes, 0.8703 against 0.8659 ms. Treat small differences as sensitive to load.

### Long Trajectories with One to Three Lanes

In a reverse scan each new result needs a later one. The [AVX2 implementation](../../crates/device/src/returns/vtrace/narrow.rs) separates the parts that do not depend on that result. At 1,024 entries and above it calculates four intercepts and continuation factors together, using 768 entries of scratch space for the factors. It then folds them backwards in the original order. The last bootstrap stays in the scalar sweep. This needs AVX2 and FMA. Wider batches use [groups of four adjacent lanes](../../crates/device/src/returns/vtrace/avx2.rs) and can overlap the last group for an odd width.

On one pinned thread of HW9, repeat the four [equal-output commands](#check-equal-output-costs) with 173 samples and the following additional arguments.

```sh
--shape 32768 1 --shape 4097 3 --shape 16384 2 --shape 2049 127 --shape 4096 64
```

The 280 pairs passed both the median and p95 requirements. The largest absolute error was 3.55 × 10⁻¹⁵. The table shows fresh off-policy inputs with cuts, in ms as median / p95.

| Objective | Steps × Lanes | Rust | Serial JAX | Parallel JAX |
|---|---:|---:|---:|---:|
| State | 32,768 × 1 | 0.268 / 0.382 | 0.661 / 1.070 | 1.473 / 2.438 |
| State | 16,384 × 2 | 0.227 / 0.375 | 0.647 / 1.067 | 1.275 / 1.894 |
| Advantage | 32,768 × 1 | 0.238 / 0.349 | 0.584 / 0.828 | 1.159 / 1.680 |
| Advantage | 16,384 × 2 | 0.210 / 0.330 | 0.494 / 0.746 | 1.129 / 1.646 |

Repeat with the same host, affinity and 173 samples, replacing the five shapes above with the 16 below. These include the one-lane threshold, widths just above and below a vector boundary and partial tiles at both ends of the time axis.

```sh
--shape 7 1 --shape 512 31 --shape 32 8 --shape 128 64 \
--shape 256 128 --shape 2048 128 --shape 8192 8 --shape 1024 1 \
--shape 511 2 --shape 8192 4 --shape 257 17 --shape 1025 256 \
--shape 1023 3 --shape 1024 3 --shape 6561 5 --shape 5 513
```

All 896 comparisons passed both latency checks. The maximum absolute error remained 3.55 × 10⁻¹⁵. The closest medians were 0.2423 ms in Rust and 0.2510 ms in serial JAX on prepared continuous off-policy transitions at 256 × 128. The p95 times for that pair were 0.3245 and 0.4003 ms. The smallest p95 ratio across all inputs was 1.234.

### Stream a Frozen Batch in Backup Order

The [host layout](../../crates/device/src/returns/order.rs) of a state snapshot can store the last time slice first. The reverse scan then reads successive addresses within each plane. Lane order stays fixed. Copies for the device, results, and errors still use the original time indices. The change applies on x86-64 from 65,536 entries and 16 lanes. A single CPU call on borrowed columns skips the conversion.

On one HW9 core at 2,048 steps and 128 lanes, the prepared state scan lost to serial JAX on precomputed edges with internal cuts. A separate experiment sweeping other data through the cache between calls reduced the median from 1.65 to 0.90 ms by reversing the time slices of four inputs. Changing the distance between planes or issuing prefetch instructions gave no comparable gain.

Use 72 warm calls for the earlier version and 108 for the new one on that core with JAX 0.12.2. The entries give median and 95th percentile in milliseconds with cuts. Each row uses fresh outputs. The two builds ran separately with their own JAX measurements.

| Corrections | Previous Rust | Previous JAX | Rust | JAX |
|---|---:|---:|---:|---:|
| Off-policy | 1.47 / 2.36 | 1.29 / 2.46 | 1.03 / 1.41 | 1.67 / 2.59 |
| On-policy | 1.63 / 2.55 | 1.33 / 2.92 | 1.01 / 1.38 | 1.63 / 2.39 |

For advantages on borrowed inputs, an [AVX2 and FMA loop](../../crates/device/src/returns/vtrace/centered/avx2.rs) computes four corrected temporal differences and their continuations together. Across 20 shapes and policies the median improved in every case and 19 had lower 95th percentiles. The outputs of the two builds agreed bit for bit. The optimization also worked for freezing the inputs, but only four of those 20 medians improved. The frozen path retains its previous implementation.

## One Baseline per State

When each successor is the next current state, pass a [single baseline path](../design/device.md#compute-state-targets). The final state supplies the bootstrap. A trajectory with `T` rewards then needs `T + 1` predictions in place of `2T`. The [Rust view](../../crates/device/src/returns/vtrace/path.rs) borrows two overlapping slices. At a time limit with a reset, keep separate arrays for the two predictions. A cut stops the correction and still uses the prediction before the reset.

[`vtrace.py`](../../crates/device/bench/vtrace.py) reports `native_path` and `jax_path` with `--continuous`. Both calls consume the same short array and return to host memory. Slicing the input is part of the timed operation. In one HW5 run with 2,048 steps in 128 lanes, the following times are median / 95th percentile in milliseconds over 21 calls after one warmup. The script rotates the order and checks each result against the reference with separate columns.

| Return | Policy | Rust | RLax |
|---|---|---:|---:|
| State | Off | 13.35 / 17.22 | 54.00 / 59.70 |
| State | On | 10.87 / 13.57 | 51.31 / 54.28 |
| Advantage | Off | 8.60 / 18.82 | 51.56 / 61.09 |
| Advantage | On | 6.40 / 7.40 | 50.73 / 59.10 |

With RLax 0.1.9 and JAX 0.12.2 in double precision, the HW5 run covered five shapes, both policy modes, both outputs, and both settings for internal boundaries. All 40 medians and 95th percentiles were lower in Rust with fresh columns and again with ready data. The 20 comparisons using short paths also favored Rust on both measures. The maximum observed absolute difference was below `3e-15`. This measures completed results on the host. Programs that continue on the GPU can use the separate `jax_resident` timing.

## Generalized Advantages

Run `vtrace.py --advantages` for [GAE](https://arxiv.org/abs/1506.02438) and clipped V-trace advantages. For GAE the [RLax reference](https://github.com/google-deepmind/rlax/blob/main/rlax/_src/multistep.py) expects one more baseline than reward. At each internal time limit we add the discounted final prediction to the reward and clear the discount before the call. Continuous paths use the final prediction as the extra baseline. The other comparison uses `rlax.vtrace` without adding the current value. All ordinary inputs agreed to within `3e-15` in absolute value.

The same 11-call protocol gives these medians in milliseconds for GAE. The ready Rust input is an [`AdvantageBatch`](../design/device.md#compute-advantages) with gamma already folded into every edge. Ready JAX inputs are the original arrays. The single CPU call reads the original columns without building a frozen batch.

| Backend | Steps × Lanes | Internal Cuts | Rust Host | JAX Host | Rust Ready | JAX Ready |
|---|---|---|---:|---:|---:|---:|
| CPU | 128 × 64 | Yes | 0.0541 | 0.2022 | 0.0322 | 0.1590 |
| CPU | 256 × 128 | Yes | 0.1630 | 0.4703 | 0.0584 | 0.3761 |
| CPU | 2,048 × 128 | Yes | 0.8721 | 2.1346 | 0.6307 | 1.3100 |
| CPU | 2,048 × 128 | No | 1.1163 | 2.7568 | 0.7266 | 1.7359 |
| HW6 | 128 × 64 | Yes | 0.4867 | 3.2837 | 0.2151 | 2.9320 |
| HW6 | 256 × 128 | Yes | 0.8257 | 5.5820 | 0.2412 | 5.0063 |
| HW6 | 2,048 × 128 | Yes | 4.6592 | 36.1144 | 0.7552 | 34.6713 |
| HW6 | 2,048 × 128 | No | 4.3141 | 33.8740 | 0.7620 | 33.0420 |

The fresh CPU call won the large uninterrupted case in this run. In an earlier run JAX took 0.621 ms versus 0.736 ms on Rust. On HW6 the host preparation and upload still cost much more than the scan itself. With predictions already on the CPU, check the cost of moving the inputs first.

### Isolate the Edge Storage

An ordinary path stores rewards and discounts. A general trace adds next values, Q, and weights. When the two predictions match on every continuing edge, a frozen batch can store them once. Even a difference of one unit in the last place can be the entire residual. The [tests](../../crates/device/tests/target_policy/compact.rs) cover that case as well as terminal values and time limits.

The [benchmark](../../crates/device/bench/vtrace.py) compares three encodings of the same recurrence. In the five-column version `Q = 1`, `V = 0.85`, the action weight is one and lambda is 0.85. Thus `V − lambda * Q` is zero. In the four-column version both predictions are zero. All rows use the same rewards and discounts and each final bootstrap is zero. The [two-column version](../../crates/device/src/returns/edges.rs) already represents those edges. The script checks `input_bytes`, rotates the order and checks each ordinary and compensated result. These medians cover ordinary scans of prepared inputs, in milliseconds.

| Steps × Lanes | Internal Cuts | CPU Five | CPU Four | CPU Two | HW6 Five | HW6 Four | HW6 Two |
|---|---|---:|---:|---:|---:|---:|---:|
| 32 × 8 | Yes | 0.0028 | 0.0026 | 0.0018 | 0.0503 | 0.0512 | 0.0502 |
| 256 × 128 | Yes | 0.0990 | 0.0412 | 0.0277 | 0.2641 | 0.2585 | 0.1557 |
| 2,048 × 128 | Yes | 0.8255 | 0.3419 | 0.2025 | 0.7648 | 0.7124 | 0.7501 |
| 2,048 × 128 | No | 0.7856 | 0.3551 | 0.2087 | 0.8483 | 0.8324 | 0.6411 |
| 8,192 × 8 | No | 0.2466 | 0.2139 | 0.0727 | 0.5586 | 0.5326 | 0.3171 |

At 2,048 × 128 these inputs occupy 10, 8, and 4 MiB respectively. The smallest format still has to return the same output. With cuts on HW6 the four-column pass was slightly faster than the two-column pass in this run. At this size on CPU, including a rounding correction with cuts took 1.475 ms for five columns and 1.743 ms for four. Fewer bytes alone cannot predict latency.

The [state batch builder](../../crates/device/src/returns/vtrace/freeze.rs) shares the clipped interpolation and validation with the direct scan. It falls back to checked scalar edges for overflowing differences and malformed inputs. In a separate paired comparison against the original scalar builder, packing shared predictions at 256 × 128 fell from 0.585 to 0.188 ms on CPU and from 1.051 to 0.530 ms including upload on HW6. Each median covers 51 alternating calls after four warmups. Independent predictions also improved, from 0.558 to 0.163 ms and from 1.055 to 0.529 ms respectively.

The preparation pass is separate. A paired CPU run compared the scalar builder with the [AVX2 and FMA builder](../../crates/device/src/returns/vtrace.rs) at 2,048 × 128. With cuts, the median time to freeze two arrays fell from 5.643 to 0.820 ms on policy and from 9.006 to 1.503 ms off policy. Without cuts the pairs were 5.281 and 0.816 ms, then 8.747 and 1.263 ms. The comparison checked the prepared arrays before scanning.

## Predictions Supplied by Search

[`root_traces.py`](../../crates/device/bench/root_traces.py) starts with fixed scores and masks on the chosen backend. Both sides recompute the target policy, read the current recorded actions and probabilities, and include the next state value before scanning. The [same harness](targets.md#from-root-scores-to-off-policy-returns) also checks Tree Backup and Retrace. A cut in V-trace still has a current action. It uses the supplied final value in place of the following decision.

| Steps × Lanes | Roots × Actions | Rust CPU | JAX CPU | Rust HW6 | JAX HW6 |
|---|---:|---:|---:|---:|---:|
| 32 × 8 | 32 × 8 | 0.044 | 0.143 | 0.390 | 1.817 |
| 128 × 64 | 512 × 24 | 0.350 | 0.450 | 0.663 | 3.483 |
| 64 × 64 | 4,096 × 64 | 0.905 | 1.405 | 0.539 | 2.356 |
| 128 × 32 | 1,024 × 512 | 1.037 | 2.102 | 0.551 | 3.517 |
| 256 × 128 | 8,192 × 64 | 3.106 | 2.712 | 1.605 | 6.178 |
| 256 × 128 | 32,768 × 64 | 3.116 | 8.406 | 2.333 | 6.119 |

Times are milliseconds with host step inputs and readable host output. Only the last row has one root per decision in time order. The others use repeated indices. The CPU uses up to four workers. JAX can fuse the lookups with the rest of the computation. For the repeated 8,192-root case it wins on CPU. Input order and reuse matter more than the count of steps alone.

The Rust CPU path [groups requested slots](../../crates/device/src/targets/projection.rs) by root and discards probabilities after reading them. It still validates every root and reports the first invalid live transition in time order. For small or frequently reused tables it retains the full policy. In a separate paired run with 32,768 decisions, 64 actions and four workers, preparing ordered trajectories fell from 6.78 to 3.27 ms. Repeated reads of 8,192 roots fell from 2.74 to 2.06 ms. These measurements exclude the scan. The [tests](../../crates/device/tests/projection.rs) check all five root weightings against full policies.

A profile with four CPU workers and 8,192 roots spent about 0.25 ms grouping 32,768 requests, 0.65 ms on policies and 1.08 ms assembling the inputs. An additional copy to Python bytes cost about 0.22 ms. The [parallel preparation](../../crates/device/src/returns.rs) now lets each worker write its part of the five columns directly. In 21 paired calls this reduced preparation from 2.359 to 2.154 ms. With 262,144 requests it fell from 14.645 to 12.992 ms for V-trace and from 10.672 to 8.821 ms for the action targets. The single-worker path showed no consistent gain and keeps its original allocation. The tests include a partial final chunk, failures in separate chunks, and a retry.

### Advantages from the Same Roots

The `advantages` rows of `root_traces.py` use `RootBatch.advantages` and `rlax.vtrace`. Gamma is 0.97 and lambda is 0.85. Both start with resident scores and masks and read the steps from the host. The column **Via host** exports all root probabilities and values to NumPy, gathers the recorded slots, and uses `AdvantageBatch`. These medians of 11 calls include the final host output. The largest absolute error over the two runs was `2.67e-15` or less.

| Steps × Lanes | Roots × Actions | Rust CPU | Via Host CPU | JAX CPU | Rust HW6 | Via Host HW6 | JAX HW6 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 32 × 8 | 32 × 8 | 0.058 | 0.109 | 0.208 | 0.379 | 0.505 | 1.891 |
| 128 × 64 | 512 × 24 | 0.493 | 0.454 | 0.379 | 0.748 | 1.038 | 3.554 |
| 64 × 64 | 4,096 × 64 | 0.780 | 1.103 | 1.053 | 0.576 | 1.092 | 2.539 |
| 128 × 32 | 1,024 × 512 | 0.873 | 1.414 | 1.696 | 0.592 | 1.254 | 3.500 |
| 256 × 128 | 8,192 × 64 | 2.954 | 4.327 | 2.746 | 1.685 | 3.642 | 6.128 |
| 256 × 128 | 32,768 × 64 | 3.271 | 7.445 | 7.097 | 2.591 | 5.436 | 5.863 |

Only the last row reads one root per decision in sequence. On HW6 the [lookup](../../crates/device/src/cuda/targets/traces.rs) computes both centered reward and effective discount on the device. The next lambda scan reads only the two saved planes. In the final row a scan with the batch already prepared took 0.240 ms. This timing excludes evaluation of the roots.

## Check Widely Different Scales

The timing runs above use ordinary rewards and baselines. A separate check in `vtrace.py` uses two steps, discounts 1 and 0, gamma 0.5, and baselines 0 and `1e16`. With unit weights and final reward 1 the exact targets are `[0.5, 1]`. Rust produced those targets. Adding the RLax correction back to the baseline on CPU produced `[0, 0]`. Subtracting `1e16` from 1 already loses the reward in double precision.

For a final reward of −1 and a final importance weight `1 − 2⁻⁵³`, the second target is `2⁻⁵³ × 1e16 − (1 − 2⁻⁵³)`, about 0.110223. The former Rust interpolation and the reconstructed RLax target both gave 2. Starting at the nearer endpoint keeps the Rust error below `3e-16`. The [regressions](../../crates/device/tests/vtrace.rs) also check the analogous case for lambda, a subnormal importance weight, and an overflow after a cut. The overflow must leave the error index in its own episode. On CUDA all schedules use the [same fused operations](../../crates/device/src/returns/kernels.rs).

For the reverse example put the same `1e16` baseline before and after each of three unit rewards. At gamma 1 and lambda 0.5 the exact advantages are `[1.75, 1.5, 1]`. In the CPU and HW6 runs, the centered Rust path retained these numbers and the RLax GAE call returned three zeros. Rust uses a compensated difference and fused multiplication in [`Backup::shaped`](../../src/utility.rs). The [single-stream tests](../../src/rl/returns/_vtrace/_tests.rs) also cover an intermediate baseline of `2^55`, clipped action ratios, and opposite cancellation in different player coordinates. Neither representation guarantees exact arithmetic across arbitrary scales.

Frozen batches validate every input needed by any gamma. A single stream with zero gamma can skip the final observation entirely. Supply finite bootstraps at all live cuts when preparing reusable inputs. Both paths now multiply the clipped ratio by the task discount before applying gamma. Very small products can still round to zero.

The [resident advantage tests](returns/resident-advantages.md) cover a subnormal discount and a finite advantage at the overflow boundary. The HW5 comparison separates the cost of the first lookup from repeated scans and compares two ways to recover from overflow.

## Keep a Rounding Correction

With zero baselines and unit discounts and weights, the rewards `[-2**54, 2**54, 1]` should sum to one. The second return rounds to `2**54`. Using that rounded value at the first step gives zero in the default scan and in RLax. The [compensated scan](../design/device.md#keep-small-rewards-on-long-paths) stores the missing one alongside the rounded return. Both CPU and CUDA recovered one. Use `compensated=True` when the extra work is worth that distinction.

The correction starts at the frozen inputs. A reward already rounded while clipping an importance weight or centering an advantage is final. The [edge tests](../../crates/device/tests/edges.rs) cover a rounded product just below overflow, a subnormal neighbor, and a discount and weight whose product rounds to zero. The five-array pass can scale the continuation by the weight and then by the discount. A two-array path applies the stored edge discount times lambda. These formats need not be interchangeable at the ends of the exponent range.

### CPU

The [paired test](../../crates/device/src/returns/compensated/tests.rs) compares the core scalar continuation with the [vector scan](../../crates/device/src/returns/compensated/wide.rs) on one x86-64 CPU thread. Both use corrections. The scan handles four lanes at once with AVX2 and FMA when available. Each row can use interpolation throughout, apply the action correction throughout, or select between the two in each lane. Non-finite outputs trigger a retry with the checked scalar implementation. That pass can recover a representable sum near overflow or report the first affected flat index.

The table gives median milliseconds for 21 alternating pairs after two warmups, including the finite check. Both calls reuse their output buffers. The inputs use seed 21423, gamma 0.97, lambda 0.85 and staggered cuts every 23 steps. Every output matched bit for bit.

| Steps × Lanes | Inputs | Scalar | Vector |
|---|---|---:|---:|
| 2,048 × 128 | Two arrays | 1.916 | 0.457 |
| 2,048 × 128 | V equals Q | 9.038 | 1.607 |
| 2,048 × 128 | V differs from Q | 10.350 | 1.467 |
| 2,048 × 128 | Mixed | 9.593 | 2.930 |
| 8,192 × 8 | Two arrays | 0.495 | 0.278 |
| 8,192 × 8 | Mixed | 2.367 | 1.241 |

### CUDA

The [HW6 run](../../crates/device/src/cuda/returns/tests.rs) compares schedules on the same uploaded inputs, with gamma 0.97 and lambda 0.85. Each lane uses repeating rewards. A cut every 23 steps closes the continuation through a discount or a branch weight. Without cuts the parallel scan predicts tile boundaries, checks **both** numbers at each boundary, and can retry serially. The [current implementation](returns.md#verify-continuous-trajectories) also skips verified tiles within an affected lane on the GPU. Rebuild discards the prediction before the call. Repeat can reuse it. Every timed result matched its serial GPU reference. The CPU comparison used absolute error below `1e-12`. No retry occurred in this run.

| Steps × Lanes | Arrays | Cuts | Serial | Rebuild | Repeat |
|---|---:|---|---:|---:|---:|
| 8,192 × 8 | 5 | Yes | 13.284 | 0.734 | 0.723 |
| 8,192 × 8 | 2 | Yes | 5.265 | 0.645 | 0.652 |
| 8,192 × 8 | 5 | No | 13.286 | 2.759 | 1.678 |
| 8,192 × 8 | 2 | No | 5.235 | 1.262 | 0.916 |
| 2,048 × 128 | 5 | Yes | 5.796 | 2.036 | 2.041 |
| 2,048 × 128 | 5 | No | 5.792 | 3.827 | 2.788 |

These are medians in milliseconds including the transfer to the host, with three warmups and 21 rounds in rotating order. The GPU harness uses the Rust test profile and compiled CUDA kernels. The two tables use different inputs and compare implementations within each backend.

## Multiple Players

Use the [two-player benchmark](returns/players.md) to measure search labels and recorded decisions separately. The same acting player chooses the distribution for both payoff coordinates. The benchmark checks state targets and centered advantages against sequential JAX, including time limits and actions with zero target probability.

### Compare Like Inputs

Distinguish fresh host steps, a recording already on the backend and a scan after lookup. The [CPU and HW6 tables](returns/players.md#compare-like-inputs) include host output in all three cases. With 256 steps and 128 lanes on HW6, the Rust state call had a lower median and a higher 95th percentile than parallel JAX for fresh steps. Reusing a recording reduced both statistics.

### Share the Acting Player's Ratio

Clip the acting player's ratio once and apply it to both temporal differences. The [x86-64 comparison](returns/players.md#share-the-acting-players-ratio) includes batches with 31 and 129 lanes, where a scalar tail follows the vectorized loop.

### What Changed

The [CPU pass and CUDA lookup](returns/players.md#what-changed) save different costs. The CPU pass writes the result directly. CUDA shares the action, probability and discount across players, reducing a full two-player input from 80 to 60 bytes per decision.

### Transfer Only the Ends of Segments

The [compact recording](returns/players.md#transfer-only-the-ends-of-segments) uses 40 bytes per two-player decision plus 16 bytes at each segment end for explicit bootstrap values. Keep these observations even if the current policy gives an action zero probability. A different policy may need them.

### Retest Changing Segment Boundaries

Rebuild the recording when cuts move. The [HW5 comparisons](returns/players.md#retest-changing-segment-boundaries) report both the longer run in which parallel JAX won the median at 1,024 steps by 128 lanes and the separate repeat that reversed the result.

## Keep the Root Policy Fixed

When only the recording changes, evaluate the root rule once. A [CPU snapshot](../../crates/device/src/returns/decisions/joint/prepared.rs) stores probabilities and baselines and shares the original scores and mask. Its [CUDA counterpart](../../crates/device/src/cuda/targets/traces/prepared.rs) reuses the score buffer on the device. The Python API exposes both as `PreparedRoots`. For new rules keep the original `RootBatch`. For one recording, direct `RootBatch.traces` or `RootBatch.vtrace` can avoid materializing every probability.

```python
from arbolearn_native import RootBatch

roots = RootBatch([[2.0, 6.0]], counts=[[1, 1]])
policy = roots.prepare(use_visits=True)
r, d = [[1.0], [4.0]], [[1.0], [0.0]]
ids = [[0], [0]]
assert policy.action_returns(r, d, [[1]], successors=ids) == [[4.0], [4.0]]
assert policy.action_returns(r, d, [[0]], successors=ids) == [[6.0], [4.0]]

actions = policy.record_actions(r, d, [[1]], successors=ids)
assert actions.returns(policy) == [[4.0], [4.0]]

recording = policy.record(r, d, [[1], [0]], [[1.0], [1.0]], roots=ids)
assert recording.returns(policy) == [[4.5], [4.0]]
assert recording.returns(roots.prepare()) == [[7.0], [6.0]]
```

A policy from `forest.improved_decisions()` or `forest.decisions()` can evaluate state returns directly. For an action return, [attach the critic](targets.md#change-the-critic-after-search) that supplies the Q values for the recorded moves. The same call updates a prepared policy without selecting its actions again.

For action returns the index is the successor and the next action column is one step shorter. For state returns each index refers to the current decision. A state recording can be reused on matching shapes, action order, and backend. Use `traces`, `vtrace` or `advantages` when scanning several discounts or retaining compensated summation. The single CPU pass for action returns uses the same [affine correction](../../crates/device/src/returns/steps/direct.rs) as the prepared path. If an intermediate result overflows, it retries the checked chronological path before reporting an error.

### Compare Equivalent Work

The [root benchmark](../../crates/device/bench/root_traces.py) stores the fixed policy and value for **both** Rust and JAX. It checks every output against a [NumPy recurrence](../../crates/device/bench/_traces/oracle.py) and, for paired runs, against RLax 0.1.9 on JAX 0.12.1. A randomized order interleaves warmed calls. These are medians in milliseconds for 256 steps, 128 lanes, 8,192 roots of width 64, shuffled indices, gamma 0.97, and lambda 0.85. Host inputs include the trajectory and actions. Recorded inputs already have a representation on the backend. All calls wait for the result.

| CPU, Four Workers, 45 Samples | Rust One Pass | JAX Fixed, Host | Rust Recorded | JAX Fixed, Ready |
| --- | ---: | ---: | ---: | ---: |
| Tree Backup | 0.798 | 1.241 | N/A | 0.998 |
| Retrace | 0.778 | 1.231 | N/A | 0.896 |
| V-trace | 0.975 | 0.954 | 0.495 | 0.715 |
| Advantages | 1.075 | 1.040 | 0.608 | 0.790 |

Here `--fixed-only` omits full policy refreshes between measurements. JAX led narrowly for fresh V-trace and advantage inputs. With the same shape a separate CPU probe spent 0.27 to 0.30 ms just packaging the state history as immutable columns. That includes behavior probabilities, cuts, and final predictions. Reusing a recording avoids the copies. In the same paired run, using one Rust worker gave 0.828 and 0.880 ms for the two fresh state calls. Thread count alone does not predict the faster option. With full root updates interleaved, the four-worker state medians rose to 1.475 and 1.346 ms, compared with 1.322 and 1.019 ms for JAX. The workload mix affects both the cache and scheduling. These timings do not isolate one hardware cause.

On HW6 with full updates interleaved, 35 samples and the same dimensions, Rust versus JAX with fixed policies and host inputs took 1.413 versus 5.929 ms for Tree Backup, 1.378 versus 5.179 ms for Retrace, 0.998 versus 5.310 ms for V-trace and 0.904 versus 5.831 ms for advantages. A JAX pipeline with arrays already on its device should use the `jax_fixed_ready` measurement instead.

A separate 45-round HW6 run with `--fixed-only` gave 1.766 versus 5.702 ms for Tree Backup, 1.500 versus 5.793 ms for Retrace, 0.883 versus 5.544 ms for V-trace, and 0.878 versus 5.643 ms for advantages. Maximum absolute error was below `4e-15` for each method. The comparisons include fresh host steps. Reusing the same uploaded steps reduced the last two Rust medians to 0.365 and 0.276 ms.

```sh
python3 crates/device/bench/root_traces.py --shape 256 128 8192 64 --repeat 45 --spread --fixed-only
python3 crates/device/bench/root_traces.py --shape 256 128 8192 64 --repeat 45 --spread
python3 crates/device/bench/root_traces.py --shape 256 128 8192 64 --repeat 35 --cuda 0
```

Add `--native-only` for a Rust and NumPy check with no JAX installation. The `--spread` flag includes the nearest-rank 95th percentile.

### Replay Stored Actions and States

Use `record_actions` for [Tree Backup and Retrace](../../crates/device/src/returns/decisions/joint/prepared.rs) and `record` for V-trace and its advantages. The recording contains the actions and transition data. Each lookup reads the probabilities and values from the chosen snapshot, including any replacement critic. It checks the mask again. Time-major action records have one fewer action than rewards in each lane. The final reward has no subsequent action.

We repeated the comparison with [the CPU worker pool](../../crates/device/src/workers.rs) and the native HW5 kernels. Both used JAX 0.12.2 and RLax 0.1.9. Each pair below gives Rust then JAX in milliseconds. The table uses the same 256 × 128 panel with 8,192 shuffled roots. The first pair recomputes the policy, the second keeps the policy fixed and receives fresh steps, and the third has the steps ready on the same backend. Every call returns a host array.

| Hardware | Recurrence | Update Policy | Fixed Policy | Recorded |
| --- | --- | ---: | ---: | ---: |
| AArch64 | Tree Backup | 2.129 / 2.580 | 0.649 / 0.978 | 0.604 / 0.877 |
| AArch64 | Retrace | 2.187 / 2.597 | 0.707 / 0.993 | 0.670 / 0.896 |
| AArch64 | V-trace | 2.109 / 2.287 | 0.613 / 0.799 | 0.534 / 0.633 |
| AArch64 | Advantages | 2.085 / 2.285 | 0.597 / 0.779 | 0.513 / 0.632 |
| HW5 | Tree Backup | 2.012 / 5.236 | 1.657 / 5.284 | 0.651 / 4.302 |
| HW5 | Retrace | 3.008 / 7.703 | 2.287 / 7.515 | 0.848 / 6.122 |
| HW5 | V-trace | 3.130 / 9.507 | 1.933 / 9.387 | 0.963 / 6.852 |
| HW5 | Advantages | 2.579 / 6.927 | 1.309 / 7.150 | 0.413 / 5.420 |

Each CPU entry is the median of three process medians. Across six shapes, four methods, three input paths and three seeds, Rust was no slower on 216 of 216 warm medians and 215 of 216 95th percentiles. The exception was recorded V-trace with 32,768 ordered roots at seed 541363. Its 95th percentiles were 0.802 and 0.770 ms. One single HW5 process gave 72 of 72 on both measures. The largest absolute output errors were below `7e-15` on CPU and `4e-15` on HW5.

```sh
for k in 0 1 2; do
  python3 crates/device/bench/root_traces.py --workers 4 --repeat 239 --spread \
    --seed "$((541361 + k))" --order-seed "$((856 + k))"
done
python3 crates/device/bench/root_traces.py --cuda 0 --workers 4 --repeat 41 --spread
```

To separate memory traffic from scheduling noise, add `--by-previous` to group a call's latency by the call just before it. An ordered recording can read the prediction vector directly. For shuffled indices a [single strip of up to 64 lanes](../../crates/device/src/returns/decisions/direct/strip.rs) reuses the previous step's gathered predictions and replaces them only at cuts. This optimization needs an AArch64 target with NEON.

### Separate Warm Calls from Changes in Workload

On AArch64 [the vector loop](../../crates/device/src/returns/vtrace/neon.rs) now uses the same mask to stop the trace and read a final observation at a cut. For ordered decisions the next value is already contiguous. This avoids copying it into a temporary strip.

To check the impact of the preceding call, we timed both code versions with `--previous-module`, independent data and order seeds, and two execution patterns. The first mixes in full policy updates and fresh recordings. The second groups 29 requests at a time for each fixed policy method. The number of timed calls per method stays the same. For each pattern the table averages six medians and six 95th percentiles in milliseconds across V-trace and advantages on three seeds. These are recorded trajectories with 32,768 distinct ordered roots, Rust using up to four workers and JAX 0.12.2 using RLax 0.1.9.

| Schedule | Old Median | Rust Median | JAX Median | Old P95 | Rust P95 | JAX P95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mixed | 0.509 | 0.480 | 0.666 | 0.609 | 0.597 | 0.755 |
| Fixed, blocks of 29 | 0.312 | 0.275 | 0.414 | 0.466 | 0.404 | 0.543 |

```sh
for k in 0 1 2; do
  for options in "" "--fixed-only --block-size 29"; do
    python3 crates/device/bench/root_traces.py --workers 4 --repeat 267 --spread --by-previous \
      --seed "$((584031+k))" --order-seed "$((1010+k))" $options \
      --method vtrace --method advantages --shape 256 128 0 64
  done
done
```

In the mixed trial all six recorded medians and 95th percentiles beat JAX. Only three recorded 95th percentiles beat the previous version. The paired test also adds calls to that earlier version, changing the mix. Keep the full randomized workload in latency checks.

### Check the Whole Workload Again

We reran the three 239-repeat CPU jobs above after merging the two cut checks. JAX 0.12.2 and RLax 0.1.9 used the same input and order seeds. The table gives the largest ratio of Rust time to JAX time across 72 pairs in each column of the earlier test. A ratio of one means a tie.

| Policy and Steps | Worst Median Ratio | Worst 95th Percentile Ratio |
| --- | ---: | ---: |
| Both fresh | 0.951 | 0.995 |
| Policy fixed, steps fresh | 0.851 | 0.991 |
| Both recorded | 0.886 | 0.963 |

We rounded ratios upward to three decimal places. All 216 medians and 95th percentiles met the comparison on this machine. The largest absolute difference in any output was `6.22e-15`. The smallest margins are less than one percent. Compare them again when the host or worker count changes.

We also drew six more ordered batches and timed the two recurrences that use the optimized path. For the 36 pairs the largest median ratio was below 0.808 and the largest 95th percentile ratio below 0.929. This keeps the earlier failure at seed 541363 in the test and checks additional seeds on the same shape.

```sh
for k in 0 1 2 3 4 5; do
  python3 crates/device/bench/root_traces.py --workers 4 --repeat 303 --spread \
    --by-previous --shape 256 128 0 64 --method vtrace --method advantages \
    --seed "$((597047 + k))" --order-seed "$((1193 + k))"
done
```

### Replay a Policy with a KL Cost

For one or two players, [the direct CPU path](../../crates/device/src/returns/decisions/direct.rs) constructs the same charged V-trace edge as the reusable scan. It applies each edge immediately while walking backward. The two players stay together when one pays the other. The direct path retries in time order on a failed check. Use a prepared scan to reuse the same edges at several discounts.

On AArch64 with four workers, a [paired check](../../crates/device/tests/forest/prior/charged.rs) alternated 151 calls on 256 steps and 128 lanes. For one player the median fell from 1.004 to 0.779 ms for returns and from 0.989 to 0.934 ms for advantages. For two players the medians fell from 1.087 to 0.818 ms and from 1.068 to 0.913 ms. The four 95th percentiles also fell. Both paths are Rust. The test includes inactive actions and both free and charged rows.

```sh
cargo test --release --locked --manifest-path crates/device/Cargo.toml --features pool \
  --test forest -- time_regularized_returns --ignored --nocapture --test-threads=1
```

## Reproduce

Install the [native extension](../design/device.md#call-rust-from-python), NumPy, RLax, and JAX for the target device. From the repository root run the following commands. The CUDA checks need a wheel built with the `cuda` feature.

```sh
export PYTHONPATH=research/jax:examples/accelerator:crates/bench/compare/python
JAX_PLATFORMS=cpu taskset -c 0-3 python crates/device/bench/decision_traces.py --parallel --spread --repeat 31
JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false python crates/device/bench/decision_traces.py --parallel --spread --repeat 31 --cuda 0
JAX_PLATFORMS=cpu taskset -c 0-3 python crates/device/bench/vtrace.py
JAX_PLATFORMS=cpu taskset -c 0-3 python crates/device/bench/root_traces.py
JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false python crates/device/bench/vtrace.py --cuda 0
JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false python crates/device/bench/root_traces.py --cuda 0
```

For the two Rust schedule checks run the following commands.

```sh
cargo test --locked --release --manifest-path crates/device/Cargo.toml --lib -- compare_compensated_cpu --ignored --nocapture
cargo test --locked --manifest-path crates/device/Cargo.toml --features cuda --lib -- compare_compensated_schedules --ignored --nocapture
```

For GAE and edge storage comparisons use `vtrace.py --advantages` or `root_traces.py --method advantages`. Add `--continuous` to `vtrace.py` to check uninterrupted trajectories. Use `--spread` for 95th percentiles and `--shape 2048 128` to time a specific rectangle. The scripts print first-call or warm timings separately from the reported medians.
