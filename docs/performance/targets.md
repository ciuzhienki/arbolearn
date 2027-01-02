# Root Targets on Rust, CUDA, and JAX

Use [the same root rule](../design/device.md#use-the-same-root-rule) for a table of Q estimates, a one-step model, or visited search edges. The benchmarks distinguish receiving a new matrix, reading several targets from the same evidence, and running search with a new target. All timings below include Python dispatch and wait for completion.

## Keep the Evidence from Search

[`snapshot.py`](../../crates/device/bench/snapshot.py) measures the complete search and readout, returning a Boltzmann policy and value to NumPy. The direct call uses `table.search(..., targets_for=0)` and then `targets(temperature=0.25, arrays=True)`. The other call returns the full search report to NumPy, masks unvisited slots, and creates a new `RootBatch` from those Q values on the original backend. Both compute the same new targets. The latter path omits unnecessary count uploads because this rule uses only Q and eligibility.

Each model has 17 states with random priors, normal rewards, uniform random successors, and discount 0.95. Use NumPy seed 30191, the default allocation, and a depth cap of four. One warm pair precedes eleven measured pairs with alternating order. Check every probability and value at absolute and relative tolerance `2e-12`. Times are medians in milliseconds. The ratio uses the two times within each pair.

| Roots × Slots | Visits | CPU 1 direct / via NumPy | CPU 4 direct / via NumPy | [HW6](../../crates/bench/measurements/hardware.md) Direct / via NumPy | HW6 Paired Ratio |
|---|---:|---:|---:|---:|---:|
| 32 × 8 | 16 | 0.201 / 0.224 | 0.258 / 0.302 | 0.558 / 0.711 | 1.278 |
| 512 × 24 | 32 | 11.789 / 11.807 | 3.656 / 3.721 | 3.000 / 3.327 | 1.106 |
| 4,096 × 64 | 16 | 40.162 / 43.803 | 28.104 / 30.654 | 21.734 / 33.439 | 1.527 |
| 1,024 × 512 | 8 | 57.502 / 62.227 | 34.760 / 39.633 | 48.989 / 73.335 | 1.481 |

On HW6 the direct path won all 44 pairs. It gathers the score and count matrices on the device. Only one status word per row goes to the host before the target calculation. On CPU the direct path retains the original Rust vectors for a scalar search. At 512 × 24 with one worker the paired ratio was 1.010 and the direct call won seven of eleven pairs. Using four workers on 32 small trees cost more than one.

## Reuse the Search Evidence

A root can supply several policies. Use `RootScores::into_decisions_many` on CPU or [`CudaRootBatch::prepare_many`](../../crates/device/src/cuda/targets/traces/prepared.rs) on CUDA. The resulting snapshots own separate probability and value planes. They share the score storage. The CUDA driver validates the full rule list, submits the group, and waits once for all its outputs. The optional Python binding accepts `batch.prepare_many([{}, {"use_visits": True}, {"argmax": True}])` for greedy ties, counts, and the first maximum in that order.

When observations arrive in a custom numeric format, [`VisitRow::read_by`](../../crates/device/src/targets/counts.rs) accepts decoders for scores, visit counts, and legal flags. Passing `None` for the output computes only the value. Decoders must be stable on repeated reads. Masked padding may contain non-finite entries. A live slot still needs finite scores in both columns when the visit count is zero.

A visit read keeps integer counts through recovery from cancellation or overflow. For example, counts `[1, 3, 6]` and returns `[3, -1, 0]` have mean zero. Forming the products with rounded probabilities can leave a nonzero residual. A supplied probability vector carries only those rounded weights. The [retained tree checks](../../crates/device/tests/forest/joint.rs) include a case where the difference decides which of two adjacent floats to return.

```sh
python crates/device/bench/policies.py --cuda 0 --repeat 51 --order-seed 111773
```

## Compare a Single Target Rule

Install a [release wheel](../design/device.md#call-rust-from-python) and NumPy. The search experiment needs no JAX. [`targets.py`](../../crates/device/bench/targets.py) also needs JAX. Use a CUDA wheel for the GPU commands.

```sh
python crates/device/bench/snapshot.py
python crates/device/bench/snapshot.py --workers 4
python crates/device/bench/snapshot.py --cuda 0
JAX_PLATFORMS=cpu taskset -c 0-3 python crates/device/bench/targets.py
JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false python crates/device/bench/targets.py --cuda 0
```

These runs used Rust 1.100.1, Python 3.12, a request of four CPUs, and HW6 for GPU measurements. JAX 0.12.1 used JIT compilation and 64-bit mode. The benchmark generates normal scores rounded to tenths with NumPy seed 20261221. It masks 20% of slots independently except for the first four of each row, which stay eligible. Counts are uniform integers from 1 through 999. Epsilon is 0.1, temperature is 0.25, and the elite count is four. Both implementations share tied maxima and split fractional mass at the elite cutoff.

The test checks every entry against the same JAX result with an absolute tolerance of `2e-12`, including results from the value-only call. It rotates timed calls over eleven repeats. The reported medians exclude warmup and result checks. The script prints the first full JAX call separately. It includes compilation and may reuse earlier work.

- **Fresh** starts with host arrays on every call. Rust checks inputs, packs and owns a snapshot, then reads arrays. JAX receives the host arguments to its compiled function and returns host results. Its compiler can discard unused arguments.
- **Ready** starts with retained inputs. Rust returns readable host storage. The two JAX columns use `device_get` and `block_until_ready` respectively. The latter can leave results on the accelerator.
- **Value only** skips returning the matrix. The CPU reuses one scratch row per worker. CUDA skips the matrix write and transfer. The benchmark compiles a separate JAX function for this case.

### CPU

See [the matched CPU runs](target-runs.md) for one- and four-core results on eight shapes, including the tail latency of fixed-critic calls.

Times in milliseconds for the full distribution and expectation. The CPU benchmarks used Linux affinity to logical CPUs zero through three for both libraries. CPU 4 is a worker limit. Small batches stay on the calling thread. Ready JAX here includes host access.

| Roots × Slots | Rule | Fresh Rust 1 | Fresh Rust 4 | Fresh JAX | Ready Rust 1 | Ready Rust 4 | Ready JAX |
|---|---|---:|---:|---:|---:|---:|---:|
| 32 × 8 | Boltzmann | 0.034 | 0.020 | 0.138 | 0.012 | 0.011 | 0.109 |
| 512 × 24 | Boltzmann | 0.108 | 0.099 | 0.291 | 0.081 | 0.078 | 0.249 |
| 4,096 × 64 | Boltzmann | 1.957 | 0.723 | 1.434 | 1.424 | 0.537 | 1.134 |
| 1,024 × 512 | Visits | 4.088 | 1.413 | 2.124 | 3.105 | 0.982 | 1.888 |
| 1,024 × 512 | Greedy | 4.677 | 1.482 | 3.047 | 3.321 | 1.075 | 2.767 |
| 1,024 × 512 | Epsilon | 4.152 | 1.279 | 3.661 | 3.341 | 1.195 | 3.355 |
| 1,024 × 512 | Boltzmann | 3.676 | 1.441 | 2.655 | 2.840 | 1.060 | 1.913 |
| 1,024 × 512 | Boltzmann value only | n/a | n/a | 2.123 | 2.026 | 0.773 | 1.579 |
| 1,024 × 512 | Elite | 5.782 | 2.229 | 23.241 | 5.417 | 1.999 | 23.334 |

On wide rows the result depends strongly on the reduction. The Rust elite rule selects a cutoff and counts ties. The JAX reference computes a sorted top four before counting ties. Rust with four workers also leads on wide Boltzmann rows in this run. With one worker JAX still wins that comparison. The visit rule includes reading a separate count array. Time the rules you need on your own machine.

#### What Changed the CPU Result

In the original scalar implementation, JAX gained most on wide Boltzmann rows. Pinning separate processes to the same logical CPU gave 6.68 ms for Rust and 3.74 ms for JAX with ready inputs and host outputs. With four CPUs the corresponding times were 3.18 and 1.95 ms.

A second control limited [the CPU instruction set used by XLA](https://github.com/openxla/xla/blob/main/xla/debug_options_flags.cc) on one logical CPU. Reversing the order of the three limits gave two runs per limit. With `SSE4_2` the ready JAX call took 3.27 and 2.99 ms, with `AVX2` it took 2.75 and 2.24 ms, and with the default it took 3.35 and 3.14 ms. Rust took 6.66 to 6.77 ms. The gap survives both scheduling and instruction set controls. These timings alone do not identify the compiler transformation responsible.

In a separate scalar Rust loop on 1,024 × 512 entries, replacing random 20% masks with all eligible actions reduced 6.42 ms to 4.80 ms despite more calls to `exp`. Skipping the final expectation in another variant saved less than half a millisecond. Grouping the inputs eight at a time to avoid a branch before exponentiation did not help consistently. The [device implementation](../../crates/device/src/targets/softmax.rs) now checks for AVX2 and batches arithmetic across eight entries with a range-reduced exponential. It uses this calculation for rows of width at least eight with scaled differences in [−700, 0]. Extreme inputs and unsupported machines keep the shared scalar path. The exponential test allows two units in the last place on a grid of 70,001 inputs and around each change of exponent. The overall comparison still checks the entire output against JAX.

Before adding a pool, a separate 21-repeat comparison at 1,024 × 512 reduced single-worker ready time from 5.920 to 1.842 ms and four-worker time from 2.312 to 1.191 ms. JAX took 1.565 ms. Asking the OS for the available thread count and starting new threads could add tenths of a millisecond. In a separate 31-repeat comparison, [reusing workers](../design/device.md#use-the-same-root-rule) reduced the four-worker median from 1.689 to 0.868 ms. The comparisons used separate instances. Compare times within each run.

Example of the single-CPU control on a Linux machine where CPU zero is available, with a fresh process for each limit.

```sh
for isa in SSE4_2 AVX2; do
  JAX_PLATFORMS=cpu XLA_FLAGS="--xla_cpu_max_isa=$isa" taskset -c 0 \
    python crates/device/bench/targets.py --repeat 23 --shape 1024 512 --rule boltzmann --rule greedy
done
```

#### Compare Values without a Policy

For one critic, the expectation under greedy ties, the first maximum, or an elite set of size one is the maximum itself. With a second critic, only the first-maximum rule can use the selected slot directly. Greedy ties still need an average. The [score reduction](../../src/root/_scores.rs) validates the unmasked slots and keeps the sign of the first selected zero when lanes tie.

Here are one-worker medians in milliseconds on an Arm CPU over 21 rotations. A ready call uses a retained `RootBatch`. A fresh call also snapshots and checks the input arrays. Run both commands with the previous wheel available under the indicated module name.

```sh
for pair in "" --double; do
  python crates/device/bench/targets.py --native-only --values-only --spread \
    --repeat 21 --previous-module peak_old --shape 4096 64 --shape 1024 512 \
    --rule greedy --rule argmax --rule epsilon $pair
done
```

| Roots × Slots | Rule | Critics | Fresh Before | Fresh After | Ready Before | Ready After | Ready P95 After |
|---|---|---:|---:|---:|---:|---:|---:|
| 4,096 × 64 | Greedy | 1 | 1.423 | 0.755 | 1.040 | 0.401 | 0.445 |
| 4,096 × 64 | First maximum | 2 | 2.329 | 1.455 | 1.624 | 0.764 | 0.804 |
| 1,024 × 512 | Greedy | 1 | 2.479 | 1.338 | 1.786 | 0.633 | 0.661 |
| 1,024 × 512 | Greedy | 2 | 4.283 | 3.431 | 3.028 | 2.275 | 2.325 |
| 1,024 × 512 | First maximum | 2 | 4.423 | 2.729 | 3.161 | 1.496 | 1.544 |
| 1,024 × 512 | Epsilon | 1 | 2.302 | 2.295 | 1.644 | 1.602 | 1.671 |

The two single-critic epsilon controls stayed within 5% of the previous build. The other ten pairs improved by more than 5% for both fresh and ready calls. The [boundary test](../../src/root/_dense.rs) checks the reduced values against complete policy rows, including masks, infinities in padding, and ties across lanes.

#### Stream Rows while Copying the Next Block

[`RootStream`](../../crates/device/src/targets/stream.rs) accepts an ordered reader for whole blocks of root rows. With multiple workers the source thread can fill the next block while workers reduce the earlier ones. Each worker sees owned vectors. A failed row keeps its global index. A Rust program can supply a streaming source directly. The [binding](../../crates/device/python/src/targets/stream.rs) uses this path for large paired inputs and keeps the Python buffer views on the caller thread.

For visits or uniform exploration, the first critic contributes only a check that its eligible scores are finite. Preserve any invalid selector in the payoff slot and apply the mask once at reduction. Zero visit counts still require finite scores on eligible actions. Disabled slots are omitted before the sum so changing padding to infinity cannot change the summation order.

On a four-core Arm host limited to 3.5 CPUs, with JAX 0.12.2 and NumPy 2.3.5, run the following with the release extension.

```sh
for pair in "" --double; do
  JAX_PLATFORMS=cpu python crates/device/bench/targets.py --spread --repeat 31 \
    --shape 32 8 --shape 512 24 --shape 4096 64 --shape 1024 512 \
    --shape 4096 512 $pair
done
```

The 120 cases cover two input modes, five shapes, six rules, and both output types. Rust with four workers took under 95% of the JAX median in every case for both fresh and ready inputs. At the 95th percentile it won 120 fresh and 117 ready cases, with three ready cases within the threshold. The one-worker Rust run against unrestricted JAX lost 52 fresh and 48 ready comparisons. These counts apply to the listed shapes. A separate 35-repeat sweep of paired visits found a loss on a fresh 2,048 × 512 value read, 1.745 ms against 1.335 ms.

Selected paired value medians and fresh 95th percentiles in milliseconds at 1,024 × 512 follow. Both sides return host arrays.

| Rule | Rust Fresh | JAX Fresh | Rust Ready | JAX Ready | Rust P95 | JAX P95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Visits | 0.928 | 1.145 | 0.414 | 0.767 | 1.086 | 1.430 |
| Greedy | 1.279 | 2.049 | 0.815 | 1.262 | 1.413 | 2.191 |
| First maximum | 0.913 | 1.330 | 0.339 | 0.600 | 0.965 | 1.404 |
| Epsilon | 1.172 | 2.169 | 0.753 | 1.458 | 1.320 | 2.392 |
| Boltzmann | 2.272 | 2.824 | 1.446 | 2.072 | 2.364 | 3.126 |
| Elite | 2.122 | 21.820 | 1.421 | 21.087 | 3.670 | 23.533 |

#### Reuse a Checked Pair of Score Tables

On CPU a [reusable batch](../../crates/device/python/src/targets.rs) validates both score tables and the mask before returning to Python. For visit weights and full uniform exploration the policy is already fixed by the counts or mask. Read only the payoff table on subsequent passes. At 4,096 by 256 this saves a scan of 8 MiB of selector scores. Retain both columns for later rules. A one-shot read must still check selector entries for infinities and NaNs, including those on legal moves with zero visits.

Run with four cores available to both processes on the same Arm host. Use `--previous-module` to point to a copy of the package and extension from before the change.

```sh
for seed in 416527 289079 452713; do
  JAX_PLATFORMS=cpu python3 crates/device/bench/targets.py --double --spread \
    --shape 8192 8 --shape 8192 16 --shape 2048 31 --shape 4096 64 \
    --shape 2048 128 --shape 4096 256 --shape 1024 512 \
    --rule visits --values-only --repeat 127 --order-seed "$seed" \
    --previous-module previous_native
done
```

With JAX 0.12.2 the four-worker Rust median and p95 were both lower in all 21 comparisons with resident inputs. The same held for all 21 fresh reads in this run. At 4,096 by 256, take the middle of the three reported medians and of the three p95 values, in milliseconds.

| Resident Pair | Median | P95 |
| --- | ---: | ---: |
| Rust before | 0.7667 | 0.8774 |
| Rust after | 0.5708 | 0.6516 |
| JAX with host result | 1.2884 | 1.4616 |

Only the resident path changed. Fresh four-worker reads took 1.6654 to 1.7000 ms at the median. In earlier runs the JAX host median fell below this range. The new result does not establish a speedup for a fresh pair.

#### Compare the Winner Set and the Value Alone

A greedy target splits mass across all maxima. [Short rows](../../src/root/_winner.rs) can keep this set in a bit mask and read the winners in their original order. The selector and the critic must still be finite on **every** eligible slot. With a single score table, the expectation of the maxima is the maximum itself. The [host binding](../../crates/device/python/src/targets/stream.rs) can reduce the two input columns in place on one thread or stream owned blocks to workers.

With a separate critic on one Arm core, forming the 4,096 × 64 greedy policy and value took 0.860 ms against 1.458 ms with a dense second pass. JAX took 2.089 ms. At 4,096 × 256 with four workers and fresh single-table inputs, extracting just the greedy value took 1.053 and 1.034 ms over two orders. Before streaming that call took 1.366 and 1.349 ms. JAX took 1.922 and 1.875 ms.

Repeat the complete matrix on the same host with JAX 0.12.2. Use the default shapes of 32 × 8, 512 × 24, 4,096 × 64, 1,024 × 512, and 4,096 × 256. For one core choose a CPU in the allowed set.

```sh
for pair in "" --double; do
  JAX_PLATFORMS=cpu python crates/device/bench/targets.py --spread --repeat 97 --order-seed 964919 $pair
  JAX_PLATFORMS=cpu taskset -c "$core" python crates/device/bench/targets.py --spread --repeat 97 --order-seed 113387 $pair
done
```

Each cell counts pairs with both the median and p95 no higher than the corresponding JAX times. Each statistic uses the same 97 measurements per case. The last three columns use the [fixed critic protocol](#read-one-column-or-retain-a-critic).

| Workers | Fresh | Ready | Select and Evaluate | Replace Critic | Read Values |
| --- | ---: | ---: | ---: | ---: | ---: |
| One, pinned | 120/120 | 120/120 | 30/30 | 30/30 | 30/30 |
| Four | 119/120 | 120/120 | 30/30 | 30/30 | 30/30 |

All medians favored Rust. The four-worker exception was a fresh paired Boltzmann policy and value at 1,024 × 512. Rust took 2.231 ms at the median and 2.801 ms at p95. JAX took 2.465 and 2.763 ms. Repeating this shape alone for 197 calls at each of seeds 17549, 52453, and 70571 gave p95s of 2.44--2.54 ms in Rust and 4.43--4.87 ms in JAX. The JAX median changed considerably between runs. Keep the original tail miss when interpreting the comparison.

### HW6

Times in milliseconds. The first four timing columns end with host arrays. The last column leaves the JAX result on the GPU.

| Roots × Slots | Rule | Fresh CUDA | Fresh JAX | Ready CUDA | Ready JAX to Host | Ready JAX on GPU |
|---|---|---:|---:|---:|---:|---:|
| 32 × 8 | Boltzmann | 0.205 | 0.774 | 0.199 | 0.650 | 0.305 |
| 512 × 24 | Boltzmann | 0.391 | 0.892 | 0.203 | 0.691 | 0.321 |
| 4,096 × 64 | Boltzmann | 5.506 | 4.470 | 0.546 | 1.383 | 0.370 |
| 1,024 × 512 | Visits | 13.497 | 5.992 | 0.624 | 1.812 | 0.409 |
| 1,024 × 512 | Greedy | 9.148 | 5.742 | 0.590 | 1.797 | 0.406 |
| 1,024 × 512 | Epsilon | 7.273 | 3.420 | 0.585 | 1.902 | 0.500 |
| 1,024 × 512 | Boltzmann | 8.189 | 6.400 | 0.809 | 2.377 | 0.553 |
| 1,024 × 512 | Boltzmann value only | n/a | 1.714 | 0.402 | 0.783 | 0.484 |
| 1,024 × 512 | Elite | 7.455 | 3.677 | 0.641 | 2.459 | 0.553 |

Moving the inputs dominates a fresh large CUDA call. For example, a 1,024 × 512 score array has 4 MiB of data, a visit matrix adds 2 MiB, and the mask adds 0.5 MiB before packing. The [Rust CUDA path](../../crates/device/src/cuda/targets.rs) validates all eligible scores and packs padding before upload. It omits a count matrix when counts are implicit. The benchmark supplies correct inputs to JAX without a separate validation pass.

A separate upload comparison rotated the old binding, the new binding, and JAX for 21 measured calls. Taking typed input buffers instead of intermediate byte strings and masking the owned score array in place reduced the 1,024 × 512 median from 8.976 to 7.138 ms for Boltzmann and from 14.773 to 10.331 ms for visits. JAX still took only 3.335 and 3.311 ms respectively. Retaining the search result avoids this transfer on each new rule.

A second comparison held the transfers fixed and used a branchless selection for masked scores. Across 21 rotations at 1,024 × 512, visits fell from 7.937 to 4.409 ms and Boltzmann from 5.136 to 3.686 ms. For ready inputs the [CUDA kernel](../../crates/device/src/cuda/targets/kernel.rs) can retain each exponential in the policy output until the row sum is available. In a separate run this reduced the full Boltzmann read from 0.779 to 0.695 ms.

The [upload pass](../../crates/device/src/targets/support.rs) now checks each live score while replacing the masked scores. Two runs at 4,096 × 512 reduced fresh visit timings from 21.359 to 17.456 ms and from 22.255 to 18.283 ms. JAX took 14.494 and 14.562 ms. At 1,024 × 512 the same change cost time in both runs, from 6.239 to 7.121 ms and from 7.696 to 7.846 ms. Removing one pass over host memory helps the wide batch, but validation, copies, and synchronization remain on the path.

The complete sweep still found a case that favors JAX. At 1,024 × 512, fresh visits took 12.853 ms for Rust and 6.791 ms for JAX. Reusing the inputs reduced this to 0.649 and 2.067 ms. With Boltzmann the fresh figures were 6.518 and 6.606 ms, then 0.741 and 2.494 ms after reuse. These runs have different host loads. The paired results isolate one change at a time.

The [binding](../../crates/device/python/src/targets.rs) now reads typed score and mask buffers directly into [the validated upload](../../crates/device/src/cuda/targets/upload.rs). This removes a temporary host mask and a separate score copy. Here are medians in milliseconds for 27 rotations of the previous and current paths with JAX on the same HW6 host. Inputs start in host memory each time.

| Roots × Slots | Rule | Previous | Current | JAX |
|---|---|---:|---:|---:|
| 2,048 × 32 | Visits | 0.743 | 0.770 | 1.183 |
| 2,048 × 32 | Boltzmann | 0.615 | 0.592 | 1.011 |
| 4,096 × 64 | Visits | 4.326 | 3.086 | 4.183 |
| 4,096 × 64 | Boltzmann | 1.599 | 1.567 | 1.518 |
| 1,024 × 512 | Visits | 7.164 | 5.540 | 5.748 |
| 1,024 × 512 | Boltzmann | 3.380 | 2.910 | 2.683 |
| 4,096 × 512 | Visits | 20.610 | 16.358 | 14.442 |
| 4,096 × 512 | Boltzmann | 14.344 | 13.509 | 11.169 |
| 8,192 × 512 | Visits | 39.054 | 33.751 | 25.491 |
| 8,192 × 512 | Boltzmann | 33.718 | 28.012 | 20.412 |

At 1,024 × 512 the winner depends on the rule. At 4,096 and 8,192 roots of that width JAX still wins for both fresh uploads. The speed of a ready kernel alone does not explain these results.

Output ownership matters too. In a profiling run the device read took roughly 0.62 ms, followed by two host copies of about 2.85 and 3.11 ms each. The original full Boltzmann call took about 7.05 ms with retained inputs. The [current binding](../../crates/device/python/src/readback.rs) exposes the completed transfer through a [read-only Python buffer](https://docs.python.org/3/c-api/buffer.html). It retains the owner for as long as an array references it. Subsequent calls and dropping the search cannot mutate earlier results.

Use the direct native path if the search already runs in Rust. Reuse `RootBatch` for additional rules and `values` for a critic alone. When scores start as fresh large host arrays or the next operation also runs in JAX on device, the last table gives reasons to keep JAX available. The [end-to-end planner comparison](planners.md) and [trajectory study](returns.md) measure different boundaries.

### Fresh Inputs on HW5

A separate [HW5](../../crates/bench/measurements/hardware.md) run used Python 3.13, CUDA 13, and JAX 0.12.2. Run the following commands with both libraries on the same GPU. To include a second release wheel, import it under a separate name and add `--previous-module NAME`.

```sh
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false
python crates/device/bench/targets.py --cuda 0 --gpu-only --repeat 13 \
  --shape 4096 64 --shape 1024 512 --shape 4096 512 --shape 8192 512
python crates/device/bench/targets.py --cuda 0 --gpu-only --double --repeat 13 \
  --shape 1024 512 --shape 4096 512 --shape 8192 512
```

Each row pools 84 comparisons. Seven input shapes across single and paired tables, six rules, and two output types all end with host arrays. The benchmark rotates the calls, checks outputs to `2e-12`, and counts a win when a warm median falls below 95% of its partner. The first three rows share a run. The next two use 17 repeats on the same machine.

| Input Path | CUDA Faster | Within Threshold | JAX Faster | JAX Wins for Values Alone |
|---|---:|---:|---:|---:|
| Fresh, serial transfer | 62 | 9 | 13 | 13 |
| Fresh, overlapping transfer | 70 | 6 | 8 | 8 |
| Resident | 83 | 0 | 1 | 1 |
| Fresh, overlapping transfer again | 65 | 7 | 12 | 11 |
| Resident again | 83 | 0 | 1 | 1 |

The [binding](../../crates/device/python/src/targets/staging.rs) snapshots and validates the arrays. At 8 MiB of input scores it starts [uploading whole rows](../../crates/device/src/cuda/targets/upload/blocks.rs) in blocks of about 2 MiB per score table. Each block except the last goes to the transfer queue before the CPU packs the next one. A single row can exceed this target. Failing a later block still reports the original row and returns no partial table.

On the 48 cases large enough to split, the new upload beat the old one 32 times and trailed it 10 times. A separate transfer test at 8,192 × 512 on paired tables took 20.70 ms with one block and 12.29 ms with 16. Time waiting after the last block fell from 5.52 to 0.51 ms. Short tables still use one transfer. When JAX won with fresh inputs, most wins involved returning only a value. Retaining the inputs removed most of that gap. Compare both boundaries on the deployment machine.

The Python process caches up to 24 idle transfer buffers totaling at most 64 MiB for one CUDA device. This limit excludes active transfers, device allocations, and returned arrays. `release_root_staging()` drops the idle cache and reports its size in bytes. A Rust caller can set its own limits with `RootStaging::with_capacity`.

## Select and Evaluate with Different Scores

For Double Q estimation, keep the policy fixed when looking up values in the second table. In the first row below, both selection scores are 1. Choosing the first maximum gives −4. Sharing the tie equally gives 4. The final row always selects slot one, whose value is 6. No simulator or additional visits are needed.

```rust
use arbolearn::root::Rule;
use arbolearn_device::RootReadout;
let roots = RootReadout::new(2, &[1., 1., 0., 2.], Rule::Argmax)
    .with_critic(&[-4., 12., 8., 6.]);
assert_eq!(roots.values()?, [-4., 6.]);
```

```python
from arbolearn_native import RootBatch

roots = RootBatch([[1., 1.], [0., 2.]], critic=[[-4., 12.], [8., 6.]])
assert roots.values(argmax=True) == [-4., 6.]
assert roots.values() == [4., 6.]
prepared = roots.prepare(argmax=True)
```

The optional visit counts and mask apply to both tables. Each eligible entry in both tables must be finite, even when the policy assigns zero probability to the action. Tree Backup and Retrace use the critic for the action actually taken. V-trace and GAE use expectations under the selected policy. `prepare` stores one policy per row and retains the critic for later queries. See the [parallel and sparse checks](../../crates/device/tests/target_policy/critic.rs).

Use `RootScores::readout(rule, workers).with_critic(&q)` on existing Rust search results. For CUDA use `CudaRootBatch::from_owned_pair` or pass `cuda=0` to `RootBatch`. For a single call use `root_targets(scores, critic=q, argmax=True)`.

```sh
python crates/device/bench/targets.py --double --native-only --shape 1024 69
python crates/device/bench/targets.py --double --cuda 0 --shape 1024 69
```

The first command compares all six rules with NumPy. The second uses JAX and also runs the native CUDA implementation. At 1,024 roots and 69 slots on HW6, full `argmax` targets from resident inputs took 0.29 ms for CUDA and 0.92 ms for JAX including transfer to the host. Starting with both tables on the host took 2.21 and 1.47 ms respectively. Four CPU workers took 0.76 ms from host inputs in the same run. These are medians of three warm calls. Reuse the uploaded inputs when comparing rules.

## Change the Critic after Search

Start from a saved distribution to compare critics under the same policy. Repeating a selection rule can change which actions receive weight. In particular, the improved probabilities from search can include unvisited moves. A policy over visited slots alone can give a different answer.

- On CPU, `Columns::improved_decisions` borrows the original policy and value matrices. Use `into_improved_decisions` to move them out of the report. `Forest::improved_decisions` takes an independent snapshot.
- On CUDA, `CudaSearch::run_decisions` and `CudaRollout::run_decisions` return an independent snapshot after a fresh search. `CudaForest::improved_decisions` reads an existing search. The [device code](../../crates/device/src/cuda/targets/search/improved.rs) checks all player coordinates and copies one status word per root to the host.
- In Python, use `forest.improved_decisions()` on either backend. Forced decisions and decisions with zero budget work. Chance and terminal roots have no decision distribution.

Attach one scalar critic with the same rows and action slots. A vector policy keeps its actor's choices and gets a **single** value per row in the new critic's coordinates. This also works with the policies from `RootBatch.prepare`.

```python
from arbolearn_native import RootBatch

policy = RootBatch([[0., 0., 0.]], counts=[[1, 3, 0]]).prepare(use_visits=True)
critic = RootBatch([[8., -4., 10.]])
assert policy.critic_values(critic) == [-1.]
paired = policy.with_critic(critic)
assert paired.targets() == ([[0.25, 0.75, 0.]], [-1.])
r, d = [[1.], [4.]], [[1.], [0.]]
ids = [[0], [0]]
assert paired.action_returns(r, d, [[1]], successors=ids) == [[6.], [4.]]
assert paired.action_returns(r, d, [[1]], successors=ids, behavior=[[0.5]]) == [[8.], [4.]]
assert paired.action_returns(r, d, [[2]], successors=ids) == [[0.], [4.]]
```

Here `V = 0.25 × 8 + 0.75 × (−4) = −1`. Tree Backup for slot 1 gives `1 − 1 + 0.75 × (4 + 4) = 6`. Retrace clips the ratio `0.75 / 0.5` to one and returns 8. The same policy assigns zero probability to slot 2. Its correction vanishes, but an observed move still needs a legal estimate.

Use [`DecisionBatch::with_critic(scores, mask, workers)`](../../crates/device/src/returns/decisions/joint/critic.rs) in Rust. For shared inputs use `with_shared_critic`. On CUDA use `decisions.with_critic(&critic)` on the same device. The new mask must include every positive policy slot. It may include other legal actions to support later recordings. A paired `RootBatch` supplies its critic and mask. Its selector and visit counts have no effect. A [recording](vtrace.md#keep-the-root-policy-fixed) can query several such snapshots.

### Read One Column or Retain a Critic

For a single pass call `decisions.critic_values(&scores, mask, workers)` on the CPU. It borrows the scores and returns one value per decision. On the GPU, `decisions.critic_values(&critic)?.read()?` reads the expectations and the validation words together. A shape or device mismatch fails at submission. A masked action with positive mass fails when the caller reads the result. The original decision and the critic may both be dropped before the read. The [tests](../../crates/device/tests/forest/critic.rs) also cover multiple players, cancellation, and extreme payoffs.

To retain Q on the CPU, call [`into_shared`](../../crates/device/src/returns/decisions/joint/shared.rs) on the original owned batch. It keeps the policy and value allocations. Each `revalue(scores, mask, workers)` shares the policy, borrows neither input beyond the call, and retains its own reference to the new critic. Its old critic can be released independently. A later Tree Backup still checks the recorded action against the new mask. The Python binding shares the CPU policy automatically. Exported arrays keep only the requested columns alive.

The [benchmark](../../crates/device/bench/targets.py) checks the entire result after each call. The measurements have three different boundaries.

| Pair | Inputs Ready on the Backend | Output |
|---|---|---|
| `select_evaluate` | Both score tables, visits, and mask | A new policy and its values |
| `evaluate` and `jax_checked` | Fixed policy, new critic, and mask | Reusable policy and value with coverage checked on the host |
| `critic_values` | Fixed policy, new critic, and mask | A validated host value per row |

On AArch64 we timed the previous and current release builds together with JAX 0.12.2. Both runs used 93 measured calls per method with four Rust workers. Use a different package name for the earlier wheel, or omit `--previous-module` to compare just the current build and JAX. Changing the order seed preserves the inputs.

```sh
for order in 187443 187444; do
  python3 crates/device/bench/targets.py --double --prepare-only --spread --repeat 93 \
    --order-seed "$order" --previous-module mcts_before_share \
    --shape 512 24 --shape 4096 64 --shape 1024 512 --shape 4096 256
done
```

Here are means of 12 medians and 12 nearest-rank 95th percentiles in milliseconds for 4,096 × 256 alone. The six rules used two orders each.

| Output | Earlier Median / P95 | Shared Median / P95 | JAX Median / P95 |
|---|---:|---:|---:|
| New policy and values | 2.088 / 2.589 | 2.081 / 2.413 | 6.846 / 8.514 |
| Fixed policy with new critic | 1.799 / 2.083 | 1.218 / 1.498 | 2.205 / 2.559 |
| Values only | 1.246 / 1.528 | 1.228 / 1.503 | 2.172 / 2.503 |

The earlier CPU version copied 8 MiB of probabilities on every replacement. Sharing removed the copy. Across all four shapes each of the 48 replacement medians fell and 42 of their 95th percentiles fell or tied. Compared with JAX, the shared version met both timing measures on 48 pairs per output. Single-worker Rust does lose to parallel JAX on large arrays. The [timing code](../../crates/device/bench/_targets/timing.py) reports the two worker settings separately and excludes comparisons between devices.

### Measure the Cost of Replacing a Critic

```sh
python crates/device/bench/targets.py --double --native-only --shape 4096 64 --repeat 15
```

The `mode=prepare` rows compare making a fresh policy and baseline with changing the critic alone. Both start with resident inputs. The test reads every resulting policy and value after timing and compares them to a separate implementation with absolute tolerance `2e-12`. It rotates the order after each round.

Medians in milliseconds on an AArch64 CPU, using one worker and 15 warm calls. The first version filtered the supported slots twice and divided each probability by the row mass. The current path checks coverage and finite legal scores together, reduces finite rows without filtering, and skips division at unit mass. It still [ignores padding with zero probability](../../src/root/_projection.rs) and normalizes nearly unit mass.

| Rule | Select and Evaluate | Change Critic Before | Change Critic Now |
|---|---:|---:|---:|
| Visits | 1.93 | 2.80 | 0.96 |
| Greedy | 1.77 | 1.75 | 0.90 |
| First maximum | 1.76 | 1.70 | 0.89 |
| Epsilon greedy | 1.65 | 2.86 | 0.97 |
| Boltzmann | 4.13 | 2.83 | 0.99 |
| Elite | 3.03 | 2.14 | 0.91 |

### Account for Synchronization

On HW5 with CUDA 13 and JAX 0.11.1 the result depends on whether a caller needs an immediate error. Run 35 measured calls after warming up. The figures are medians in milliseconds. The mask has 20% padding outside the first four columns.

```sh
JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false \
  python crates/device/bench/targets.py --double --prepare-only --cuda 0 \
    --shape 1024 69 --shape 4096 64 --shape 1024 512 --repeat 35
```

| Roots × Slots | Fixed Policy | CUDA Select and Evaluate | CUDA Reuse | JAX Both | JAX Reuse | JAX Checked |
|---|---|---:|---:|---:|---:|---:|
| 1,024 × 69 | Visits | 0.381 | 0.199 | 0.408 | 0.297 | 0.670 |
| 1,024 × 69 | Epsilon greedy | 0.327 | 0.197 | 0.378 | 0.311 | 0.676 |
| 4,096 × 64 | Visits | 0.848 | 0.684 | 0.539 | 0.354 | 0.814 |
| 4,096 × 64 | Epsilon greedy | 0.681 | 0.416 | 0.329 | 0.311 | 0.711 |
| 4,096 × 64 | Boltzmann | 0.982 | 0.425 | 0.359 | 0.330 | 0.741 |
| 1,024 × 512 | Visits | 0.688 | 0.476 | 0.526 | 0.412 | 0.797 |
| 1,024 × 512 | Epsilon greedy | 0.759 | 0.708 | 0.678 | 0.432 | 0.943 |

Only the first timing column computes a new policy. All others use a fixed policy. [CUDA](../../crates/device/src/cuda/targets/joint.rs) shares that buffer, evaluates the critic, and checks one status word per row on the host. Its [reduction](../../crates/device/src/cuda/targets/kernel.rs) also handles subnormal and extreme finite values.

[JAX Both](../../crates/device/bench/_targets/critics.py) returns the policy and expectation from a compiled call, with invalid means marked as NaN. JAX Reuse keeps the original policy outside the call and produces the mean and status arrays. Both wait for the GPU. JAX Checked runs the same compiled function as JAX Reuse and also transfers and checks the status words. Full output validation follows the timer in each case.

At 4,096 × 64 with an epsilon greedy policy the additional status check costs about 0.40 ms. This exceeds the 0.10 ms advantage over CUDA when the status stays on the device. Keep a JAX pipeline on the GPU when later steps can use its results directly. Use the checked measurements for an interface that must reject invalid inputs before returning. These small intervals also vary with host scheduling.

### Check Wide Critics

A [fixed policy](../../crates/device/src/cuda/targets/kernel.rs) used to read the critic again and divide each weight when the mass differed from one by a rounding error. The CUDA kernel now accumulates the dot product, mass, coverage, and range in one pass. It divides the dot product once for ordinary rows. It recomputes the terms after scaling near the limits of double precision. It also keeps the previous order when cancellation approaches the rounding error of the sum and the mass needs normalization.

```sh
python crates/device/bench/targets.py --double --prepare-only --gpu-only --cuda 0 \
  --shape 1024 512 --shape 4096 512 --shape 8192 512 --repeat 31
```

On HW5 with JAX 0.12.2 the 8,192-row epsilon greedy and Boltzmann medians were 1.264 and 1.251 ms. A previous 23-repeat run on that machine with the second pass took 1.934 and 1.788 ms. In the 31-repeat run the JAX checked calls took 1.461 and 1.815 ms. CUDA beat that checked comparison by more than 5% on all 18 pairs. Against the JAX call leaving invalid results flagged on device, CUDA led on 12, two were close, and JAX led on four at 1,024 rows. The check changes which interface is faster.

## From Root Scores to Off-Policy Returns

[`root_traces.py`](../../crates/device/bench/root_traces.py) starts with Q and masks already on the chosen backend. Compute a Boltzmann policy at temperature 0.25, look up successor values, action probabilities, and action values, and back up the recorded rewards. The reference uses [RLax](https://rlax.readthedocs.io/en/latest/api.html) 0.1.9 with `general_off_policy_returns_from_q_and_v` inside a single JIT function. Both sides use gamma 0.97, lambda 0.85, and double precision.

```sh
JAX_PLATFORMS=cpu taskset -c 0-3 python crates/device/bench/root_traces.py
JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false python crates/device/bench/root_traces.py --cuda 0
```

NumPy seed 243009 generates normal scores and rewards, repeated successor indices, 20% masked slots except slot zero, 5% terminal discounts, and 3% trace cuts. Both Tree Backup and Retrace agreed at every step across all shapes, with maximum absolute error `5.33e-15`. Medians in milliseconds below are for Retrace with behavior probabilities drawn uniformly from 0.01 to one. One warm call preceded eleven runs per case in rotating order for this table. The current script shuffles each round with seed 24 to vary which call runs just before a measurement.

- **Direct** calls [`RootBatch.traces`](../design/device.md) with host step arrays and returns readable results. CPU uses up to four workers. CUDA assembles the trace on the device.
- **Via host** brings the policy and expectation to NumPy, indexes the same successors and recorded slots there, and builds a trace on the original backend. It already has a copy of Q on the host.
- **JAX** receives the same host step arrays and returns host results. **Resident** starts and ends with all JAX arrays on the backend, waiting for completion.

| Time × Lanes | Roots × Slots | CPU Direct | CPU via Host | CPU JAX | CPU Resident | HW6 Direct | HW6 via Host | HW6 JAX | HW6 Resident |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 × 8 | 32 × 8 | 0.046 | 0.075 | 0.150 | 0.099 | 0.373 | 0.419 | 1.720 | 0.937 |
| 128 × 64 | 512 × 24 | 0.397 | 0.531 | 0.500 | 0.391 | 0.728 | 1.033 | 3.358 | 2.515 |
| 64 × 64 | 4,096 × 64 | 0.853 | 1.025 | 1.073 | 0.940 | 0.591 | 1.221 | 2.312 | 1.467 |
| 128 × 32 | 1,024 × 512 | 1.156 | 1.251 | 1.491 | 1.279 | 0.654 | 1.418 | 3.375 | 2.474 |
| 256 × 128 | 8,192 × 64 | 2.710 | 3.606 | 2.652 | 2.469 | 1.419 | 3.972 | 5.406 | 4.429 |

For 128 × 32 steps on HW6, reusing the prepared trace and repeating only the scan took 0.160 ms. The direct path also has to construct the targets and gather steps. A complete [scan comparison](returns.md) varies trace length and the distribution of real cuts.

In this earlier version the largest CPU case favored JAX. In a separate profile of 32,768 steps, assembling the indexed rows cost 1.431 ms, more than the 1.196 ms for the policy calculation. Combining validation and assembly across disjoint groups of rows reduced a 27-repeat CPU median from 3.913 to 2.975 ms against 2.414 ms for JAX. The lookup pattern, number of workers, and proportion of cuts all matter. A single root calculation alone cannot predict performance on this workload.

The [follow-up comparison](vtrace.md#check-the-whole-workload-again) separates fresh inputs, fixed policies, and recorded trajectories. After changes to the cut checks, the four-worker Arm run met the JAX median and 95th percentile on all 216 pairs, including the fresh-input comparison. The smallest margin was under one percent.
