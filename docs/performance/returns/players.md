# Two-Player Returns on CPU and CUDA

This supplement to the [V-trace comparison](../vtrace.md#multiple-players) separates the cost of transferring a recording, reading the policy, and scanning returns. Follow the [setup instructions](../vtrace.md#reproduce) before running the commands.

[`decision_traces.py`](../../../crates/device/bench/decision_traces.py) uses the two-player model from the [search comparison](../recurrent.md#mixed-players-at-depth-one) with 16 slots, eight visits, and temperature 0.75. Both backends start with the same actor policy and both payoff columns already on the target device. This isolates the return calculation. Sampling mixes high-probability actions with other legal slots, including zero-mass moves. The replay has terminations, time limits, and a final cut. The discount is 0.97 and lambda is 0.85.

The JAX reference gathers both baselines, clips the acting player's ratio at one, and applies that same coefficient to both temporal differences. It adds the current baselines back for state targets. The `--parallel` option also tests a [parallel scan](https://docs.jax.dev/en/latest/_autosummary/jax.lax.associative_scan.html). It composes the same affine branches as [`Backup::then`](../../../src/utility.rs) in a different order. For two branches the reward is `r1 + d1 * r2` and the discount is `d1 * d2`. The order can change rounding. Every timed result, and a separate compensated Rust pass, must agree with the sequential JAX result to absolute tolerance `2e-12` on these inputs.

## Compare Like Inputs

- **Host** starts with the trajectory in NumPy. JAX includes transfer, lookup, and scan. Rust reports both preparing a reusable batch followed by one scan and [calling `returns`](../../design/planning.md#replay-multiple-players) once.
- **Recorded** starts with both the labels and observations resident. The Rust recording keeps immutable input columns on the CPU or [two buffers](../../../crates/device/src/cuda/targets/traces/recording.rs) on CUDA. Each call still looks up the new probabilities and predictions.
- **Ready** starts after the lookup. Both sides read out a fresh result on the host. JAX has already applied gamma to the residuals. The prepared Rust state targets still support changing gamma. For advantages Rust also fixes gamma before scanning.

These are medians in milliseconds over 31 rounds after two warmups. The order rotates each round. The CPU run used four pinned CPUs and the GPU run used [HW6](../../../crates/bench/measurements/hardware.md). JAX 0.12.1 used double precision. Both runs used 64 search roots for 8 × 1 and 2,048 × 8, and 4,096 for the other shapes. The largest absolute difference from sequential JAX was `1.78e-15`. **Prefix** is JAX with parallel composition. **Prepare and run** includes building a reusable Rust batch for each call. **Once** calls the Rust policy directly.

| Backend | Steps × Lanes | Output | JAX Host | Prefix Host | Prepare and Run | Once |
|---|---:|---|---:|---:|---:|---:|
| CPU | 8 × 1 | State | 0.0930 | 0.0979 | 0.0319 | 0.0180 |
| CPU | 128 × 64 | State | 0.4613 | 0.7057 | 0.5227 | 0.3380 |
| CPU | 256 × 128 | State | 1.1788 | 2.1813 | 1.6030 | 0.8907 |
| CPU | 256 × 128 | Advantage | 1.2099 | 2.0268 | 1.4587 | 0.9172 |
| CPU | 2,048 × 8 | State | 0.8415 | 1.4014 | 0.8852 | 0.5645 |
| HW6 | 8 × 1 | State | 1.2556 | 1.0646 | 0.3571 | 0.1837 |
| HW6 | 128 × 64 | State | 3.7959 | 1.5630 | 0.8005 | 0.5978 |
| HW6 | 256 × 128 | State | 6.1210 | 1.8525 | 2.5359 | 1.3762 |
| HW6 | 256 × 128 | Advantage | 6.1540 | 1.8973 | 1.4510 | 1.2756 |
| HW6 | 2,048 × 8 | State | 35.8410 | 1.9331 | 1.1882 | 0.9300 |

With resident inputs the first three times include lookup. The last three start after lookup. All six end with host output.

| Backend | Steps × Lanes | Output | JAX Device | Prefix Device | Recorded | JAX Ready | Prefix Ready | Rust Ready |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| CPU | 8 × 1 | State | 0.0789 | 0.0641 | 0.0093 | 0.0608 | 0.0528 | 0.0067 |
| CPU | 128 × 64 | State | 0.3859 | 0.6907 | 0.2447 | 0.1888 | 0.3348 | 0.0382 |
| CPU | 256 × 128 | State | 0.7765 | 1.7952 | 0.5485 | 0.3389 | 1.0445 | 0.1862 |
| CPU | 256 × 128 | Advantage | 0.7815 | 1.7588 | 0.5831 | 0.3217 | 1.0386 | 0.0765 |
| CPU | 2,048 × 8 | State | 0.5632 | 1.2647 | 0.4071 | 0.2792 | 0.7613 | 0.1483 |
| HW6 | 8 × 1 | State | 0.8405 | 0.5878 | 0.2079 | 0.7880 | 0.5534 | 0.1672 |
| HW6 | 128 × 64 | State | 3.1206 | 0.7772 | 0.3113 | 3.0850 | 0.7444 | 0.2605 |
| HW6 | 256 × 128 | State | 5.2769 | 0.9174 | 0.4606 | 5.1269 | 0.8498 | 0.4121 |
| HW6 | 256 × 128 | Advantage | 5.2511 | 0.8933 | 0.3596 | 5.1861 | 0.8032 | 0.2802 |
| HW6 | 2,048 × 8 | State | 35.3280 | 0.9208 | 0.3975 | 35.1768 | 0.7839 | 0.3366 |

At 256 × 128 on HW6, Rust's one-shot state median beat the parallel JAX call, but the 95th percentile was worse at 3.399 versus 2.221 ms. With recorded inputs these percentiles were 0.556 and 1.081 ms respectively. On CPU the single Rust call beat JAX while preparing a reusable Rust batch for one scan cost more than sequential JAX.

An earlier 15-round run at the same HW6 shape reversed the host result. Parallel JAX took 1.992 ms, Rust took 2.589 ms for one call and 1.622 ms to prepare and run. Four further processes in one container varied the allocator thresholds and whether the checker reused a scratch array. The one-shot Rust medians over 41 calls ranged from 1.027 to 1.408 ms, and the recorded medians from 0.437 to 0.487 ms. These trials did not isolate a single allocator cause. The current benchmark reuses validation storage. It leaves the system allocator settings unchanged. Compare the costs with the same input location and latency requirement before moving a workload.

## Share the Acting Player's Ratio

On x86-64 with AVX2 and FMA, the [two-player loop](../../../crates/device/src/returns/decisions/direct/strip/x86/pair.rs) reads four action probabilities and applies them to eight adjacent payoffs. The current baselines become the next iteration's child predictions. For a 31-lane batch the loop processes 28 lanes together and the scalar path handles three. Wider strips reuse a scratch allocation within each worker.

On the pinned machine [HW9](../../../crates/bench/measurements/hardware.md) thread with JAX 0.12.2, compare both JAX implementations on all eight shapes below. Rotate readers over 198 measured rounds after two warmups. Include the earlier native wheel with vector strips only at multiples of four up to 128. The table lists the median and nearest-rank p95 in milliseconds for fresh host inputs with fixed cuts.

| Steps × Lanes | Output | Earlier Once | Rust Once | JAX Serial |
|---|---|---:|---:|---:|
| 511 × 31 | State | 0.702 / 1.321 | 0.411 / 0.655 | 0.990 / 1.762 |
| 511 × 31 | Advantage | 0.529 / 0.968 | 0.303 / 0.573 | 0.750 / 1.262 |
| 64 × 512 | State | 1.048 / 1.587 | 0.506 / 0.945 | 1.349 / 1.872 |
| 64 × 512 | Advantage | 1.232 / 2.316 | 0.618 / 1.095 | 1.158 / 1.927 |
| 257 × 129 | State | 1.423 / 2.443 | 0.862 / 1.695 | 1.822 / 2.434 |
| 257 × 129 | Advantage | 1.427 / 2.853 | 0.891 / 1.920 | 1.683 / 2.565 |

Both timing statistics passed for 96 fixed comparisons (eight shapes, two outputs, three input scopes and two JAX implementations) and 32 more with fresh cuts. The largest absolute error was `2.66e-15`. The narrowest recorded advantage margin at 511 × 31 was 0.464 versus 0.472 ms. Repeating on another host can change the result. Building reusable edges and discarding them after a single scan still takes longer than calling `returns` directly. The strict host comparison uses the one-shot API. The extra `Rust-host` preparation measurement and any previous wheel remain visible separately.

```sh
for cuts in '' '--vary-cuts'; do
    JAX_PLATFORMS=cpu taskset -c "$core" python crates/device/bench/decision_traces.py \
        --workers 1 --parallel --require-no-slower --repeat 198 $cuts \
        --shape 256 128 4096 --shape 2048 8 64 --shape 511 31 127 \
        --shape 4096 1 64 --shape 64 512 1024 --shape 513 16 4096 \
        --shape 257 129 4096 --shape 128 7 128
done
```

Choose one available CPU for `core`. To interleave another build add `--previous-module NAME` with the renamed module on `PYTHONPATH`.

## What Changed

A CPU profile at 256 steps and 128 lanes put 0.08 ms into copying the input arrays and 2.39 ms into the single-worker lookup and edge construction. Four workers reduced that construction to 0.61 ms. Building, reading, and freeing the intermediate planes still cost time. The [single pass](../../../crates/device/src/returns/decisions/direct.rs) visits each time step in reverse and writes the result without constructing those planes. Independent workers own separate lanes. In a paired four-worker comparison at this size, splitting the lanes reduced state time from 1.03 to 0.64 ms. At 128 steps and 64 lanes it took 0.27 ms versus 0.26 ms on one worker, so small batches stay serial. A separate paired comparison of the two-player advantage pass took 0.22 ms with hardware fused multiply-add versus 0.31 ms without at 128 by 64.

On CUDA the original lookup repeated action indices, behavior probabilities, and discounts in each player's columns. The [new lookup](../../../crates/device/src/cuda/targets/traces.rs) shares these fields. With two players and all optional inputs present, the transfer fell from 80 to 60 bytes per decision. In a paired test of preparing and scanning at 256 by 128 on HW6, state targets fell from 2.73 to 1.38 ms and advantages from 2.61 to 1.25 ms. At eight steps in one lane the extra index buffer raised the state time from 0.22 to 0.26 ms. One-shot calls can read the lookup status with the targets. A reusable batch checks status before accepting any scan.

## Transfer Only the Ends of Segments

The [recording](../../../crates/device/src/cuda/targets/traces/recording/upload.rs) combines a checked pair of root and action indices in one slot. A second integer distinguishes continuation, a segment end, and a missing bootstrap. Each explicit cut or last step owns one numeric bootstrap per player when supplied. The recording keeps all these ends, even if the current policy assigns zero weight to an action. A later policy can change that weight. An indexed bootstrap stores its reference directly.

For two players with explicit root and bootstrap arrays, each decision uses 40 bytes plus 16 at a segment end. At 1,024 steps by 128 lanes the recording held 5,308,208 bytes of a 7,471,104 byte input. `recording.device_bytes` counts the device payload. It excludes capacity reserved by the allocator and the output. Varying the cuts also changes the upload size. The [staging pool](../../../crates/device/src/cuda/targets/staging.rs) rounds capacities up in small increments and transfers only the used part.

On [HW5](../../../crates/bench/measurements/hardware.md) with CUDA 13, JAX 0.12.2 and 41 timed rounds, the one-call Rust median beat a sequential JAX scan in all 16 host cases. Against the faster JAX parallel prefix implementation, Rust led by over 5% in 14. The remaining two were within 5%. The largest absolute error was `2.66e-15`. Every call returned host arrays. The times below are medians and 95th percentiles in milliseconds.

| Steps × Lanes | Cuts | Target | Rust | JAX Parallel |
|---|---|---|---|---|
| 256 × 128 | Changing | State | 1.338 / 1.514 | 1.452 / 2.144 |
| 256 × 128 | Changing | Advantage | 0.941 / 1.105 | 1.361 / 1.623 |
| 1,024 × 128 | Fixed | State | 3.145 / 3.631 | 3.250 / 3.745 |
| 1,024 × 128 | Fixed | Advantage | 4.883 / 5.769 | 5.128 / 6.256 |
| 2,048 × 8 | Fixed | State | 1.338 / 5.620 | 3.035 / 4.063 |

Only the last case had a 95th percentile over 5% worse than parallel JAX. With ready inputs its corresponding Rust and JAX percentiles were 0.957 and 1.227 ms. A second run with 123 timed rounds measured the same host state case at 1.417 / 2.893 for Rust and 2.838 / 4.027 for parallel JAX. Across two shapes (2,048 × 8 and 1,024 × 128), two outputs, and fixed or changing boundaries, the largest JAX advantage was 1.5% at the 95th percentile. For changing boundaries at 1,024 × 128, the advantage medians were 3.485 and 3.476 ms respectively. The first tail result did not repeat. Both runs matter when choosing a latency budget.

```sh
python crates/device/bench/decision_traces.py --cuda 0 --repeat 41 --spread --workers 2 --parallel \
  --shape 256 128 4096 --shape 512 128 4096 --shape 1024 128 4096 \
  --shape 2048 8 64 --shape 128 64 4096
python crates/device/bench/decision_traces.py --cuda 0 --repeat 41 --spread --workers 2 --parallel \
  --shape 256 128 4096 --shape 512 128 4096 --shape 1024 128 4096 --vary-cuts
```

## Retest Changing Segment Boundaries

On HW5 with JAX 0.12.2, run `crates/device/bench/decision_traces.py --cuda 0 --workers 1 --parallel --require-no-slower --repeat 213` with the default shapes. Run it again with `--vary-cuts`. The shapes are 8 × 1, 128 × 64, 256 × 128 and 2,048 × 8. Each row below includes both V-trace and advantages. Ratios divide Rust time by reference time and take the maximum over the eight cases, independently for the two statistics.

| Boundaries | Rust Input | Sequential JAX Median / P95 | Parallel JAX Median / P95 |
|---|---|---:|---:|
| Fixed | One call from host | 0.210 / 0.218 | 0.592 / 0.589 |
| Fixed | Recording on device | 0.330 / 0.341 | 0.777 / 0.583 |
| Fixed | Prepared | 0.272 / 0.272 | 0.765 / 0.627 |
| Changed each round | One call from host | 0.224 / 0.240 | 0.603 / 0.581 |

All 64 pairs passed both timing checks. The largest absolute difference in the outputs was `2.22e-15`. The changing case includes the host work to create each new input. Reusing the old recording would also reuse its cut positions.

The longer run added 1,024 × 128 and 512 × 128 and kept 2,048 × 8. With 101 repeats per case all 36 fixed-boundary pairs passed. With changing boundaries, 11 of 12 passed. On the longest V-trace the one-call median was 3.4306 ms and the parallel JAX median was 3.3110 ms. P95 was 3.6344 and 3.9838 ms respectively. Maximum absolute error stayed at `2.22e-15`.

Repeating 1,024 × 128 alone with 303 changing cuts gave these milliseconds. Keep the earlier median loss when reporting the combined run.

| Output | Rust One Call Median / P95 | Parallel JAX Median / P95 | Sequential JAX Median / P95 |
|---|---:|---:|---:|
| V-trace | 3.5845 / 4.6767 | 3.7087 / 5.4888 | 17.8539 / 32.2544 |
| Advantages | 4.0642 / 4.6222 | 4.6917 / 6.0645 | 27.9508 / 32.6504 |
