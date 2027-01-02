# Matched Root Readouts

The [target benchmark](../../crates/device/bench/targets.py) compares six rules on the same f64 scores, legal mask, visit counts, and optional second critic. Each measurement waits for the requested outputs. The full arrays must agree to an absolute tolerance of `2e-12`. A [scalar reference](../../crates/device/bench/_targets/oracle.py) also sorts the legal actions on the first, middle and last rows, checks every probability when available, and recomputes the value with `math.fsum`. All checks are outside the timer. The dedicated [cancellation tests](../../crates/device/src/cuda/targets/tests/cancellation.rs) cover rows where an ordinary dot product can lose the whole answer.

For a smaller suite with isolated memory measurements, two scan orders and a statistical check across all requested metrics, see the [regression checks](regression.md).

## Check Every Requested Case

Use `--require-no-slower cpu` for the single worker, `--require-no-slower cpu_4` for four workers, or `--cuda 0 --require-no-slower cuda` for the GPU. Choose the allocation before measuring. The [timing check](../../crates/device/bench/_targets/timing.py) includes the p95 automatically. A missing backend, missing p95, or higher Rust median or p95 on any requested pair gives a failing exit status after the summary. It compares unrounded values, so times displayed to four places can look equal on a failure. The descriptive 5% band in the summary has no effect on that check.

At each shape, six rules with one input give 24 comparisons. Two inputs give 42, including three additional comparisons per rule with a separate critic. A full run over both inputs and eight shapes needs 528 pairs per allocation. Use `--values-only` or `--prepare-only` to investigate a subset. The checks count only the requested subset. A comparison with an older extension is separate from the JAX check.

## Match the CPU Allocation

On an AArch64 host with four logical CPUs and a 3.5 CPU quota, pin the entire process before loading JAX 0.12.2. Use the release extension. Select the one-worker Rust result on CPU 0 and the four-worker result on CPUs 0 through 3. Each process still runs both Rust variants. JAX selects its own threading inside the same affinity mask.

```sh
export JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for cores in 0 0-3; do
  if [ "$cores" = 0 ]; then
    samples=57
    seed=67113051
  else
    samples=103
    seed=91873267
  fi
  for scope in --double ''; do
    seed=$((seed + 107))
    taskset -c "$cores" python3 crates/device/bench/targets.py $scope \
      --shape 16384 8 --shape 8192 16 --shape 4096 24 --shape 2048 31 \
      --shape 4096 64 --shape 1024 127 --shape 4096 256 --shape 1024 512 \
      --spread --repeat "$samples" --order-seed "$seed"
  done
done
```

Each entry gives the median of JAX time divided by Rust time across the listed cases, followed by the smallest ratio. The p95 columns divide the two nearest-rank warm p95s for each case.

| Call | Cases | One CPU Median | One CPU P95 | Four CPUs Median | Four CPUs P95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| New inputs to host results | 192 | 1.56 / 1.03 | 1.55 / 1.06 | 1.61 / 1.06 | 1.64 / 1.08 |
| Prepared inputs to host results | 192 | 1.74 / 1.15 | 1.68 / 1.14 | 2.13 / 1.44 | 2.03 / 1.44 |
| Select and evaluate | 48 | 1.61 / 1.10 | 1.61 / 1.08 | 1.97 / 1.38 | 2.00 / 1.48 |
| New critic to host values | 48 | 1.54 / 1.26 | 1.53 / 1.29 | 2.47 / 1.78 | 2.32 / 1.74 |
| New critic to checked snapshot | 48 | 1.55 / 1.26 | 1.55 / 1.27 | 2.44 / 1.81 | 2.23 / 1.80 |

The two 192-case groups include full policies and values alone, with one input or a pair. The 48-case groups always use two distinct estimates. In `jax_checked` the status copy starts as soon as the computation is submitted, then the benchmark waits for the means retained on the device. See [the exact interfaces](targets.md#change-the-critic-after-search).

One CPU had the smallest margin. On 1,024 × 512 fresh single-table epsilon-greedy values, Rust measured 2.098 ms median and 2.153 ms p95 against 2.163 and 2.278 ms. With the four-CPU mask, comparing a *single* Rust worker with JAX using that full allocation gave just 116/192 fresh cases meeting both statistics. Worker count matters. These samples give no bound on the next run or on complete tree search.

### Repeat with Borrowed Input Columns

After changing the maximum reduction, use the same commands with `--require-no-slower cpu` on one CPU and `--require-no-slower cpu_4` on four CPUs. Start the seeds at 9805273 and 8246593 respectively, adding 107 before each call as above. Run these jobs separately. Each CPU allocation covered 528 pairs across its two calls, and both statistics passed on every pair.

| Call | Cases | One CPU Median | One CPU P95 | Four CPUs Median | Four CPUs P95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| New inputs to host results | 192 | 1.59 / 1.00 | 1.55 / 1.03 | 1.64 / 1.06 | 1.65 / 1.11 |
| Prepared inputs to host results | 192 | 1.75 / 1.11 | 1.69 / 1.13 | 2.16 / 1.41 | 2.08 / 1.33 |
| Select and evaluate | 48 | 1.60 / 1.05 | 1.60 / 1.05 | 1.96 / 1.38 | 1.91 / 1.39 |
| New critic to host values | 48 | 1.51 / 1.24 | 1.53 / 1.27 | 2.47 / 1.84 | 2.29 / 1.74 |
| New critic to checked snapshot | 48 | 1.49 / 1.22 | 1.51 / 1.23 | 2.45 / 1.80 | 2.24 / 1.81 |

With one CPU the tightest median was again the fresh 1,024 × 512 epsilon-greedy case. Rust took 2.0893 ms and JAX took 2.0996 ms. With four CPUs the tightest was the fresh 8,192 × 16 paired visit value at 0.3249 versus 0.3455 ms. Small margins can change sign on another run.

A separate comparison on the same inputs used `--previous-module` and 89 repetitions. Reading the two columns directly for first-maximum values reduced the four-worker median at 4,096 × 64 from 0.6676 to 0.4935 ms. At 4,096 × 256 it raised the median from 1.2915 to 1.7130 ms. With several workers, [the adapter](../../crates/device/python/src/targets/stream.rs) therefore keeps the pipeline of owned tiles for larger batches. Eligibility is checked even for a losing score. Tied greedy decisions still require all winning payoffs.

## Repeat on an AMD Processor

On [HW9](../../crates/bench/measurements/hardware.md) with one CPU in the affinity mask, add `--shape 257 63 --shape 17 1024` to the eight shapes above. Keep `--spread`, use `--repeat 132 --order-seed 6183951` and check `--require-no-slower cpu` in both modes with JAX 0.12.2. Irregular row counts and very wide short batches bring the total to 660 comparisons. All passed both checks. Each cell reports the median ratio and its minimum across cases.

| Call | Cases | Median Ratio | P95 Ratio |
| --- | ---: | ---: | ---: |
| New inputs to host results | 240 | 2.35 / 1.15 | 2.33 / 1.06 |
| Prepared inputs to host results | 240 | 2.51 / 1.04 | 2.61 / 1.25 |
| Select and evaluate | 60 | 2.08 / 1.13 | 2.02 / 1.29 |
| New critic to host values | 60 | 1.74 / 1.05 | 2.06 / 1.21 |
| New critic to checked snapshot | 60 | 1.84 / 1.11 | 2.17 / 1.27 |

The narrowest median margin came from 4,096 rows of 64 scores with a prepared first-maximum lookup. Rust took 0.3461 ms and JAX took 0.3606 ms. For the tightest P95, the same rule on fresh inputs with 16,384 rows of eight scores, the times were 0.6208 ms and 0.6593 ms.

The [wide action scan](../../src/root/_winner/avx.rs) compares AVX2 lanes to find the maximum. Only candidate lanes need the exact index comparison. The [epsilon-greedy reduction](../../crates/device/src/targets/short.rs) interleaves independent rows while preserving the order within each weighted sum. The [host adapter](../../crates/device/python/src/targets/stream.rs) tiles large score tables, including both critics, to keep the calculations close to their input copies.

### Request Four Workers with One CPU Available

Use the same ten shapes and bind the entire process to one CPU before importing either library. Set `RAYON_NUM_THREADS=1` and pass `--require-no-slower cpu_4 --repeat 172 --order-seed 7803439 --spread`. Run with and without `--double`. This checks how the four-worker API handles a smaller CPU allocation. Each entry below gives the median and smallest JAX / Rust ratio across cases.

| Call | Cases | Median Ratio | P95 Ratio |
| --- | ---: | ---: | ---: |
| New inputs to host results | 240 | 2.38 / 1.21 | 2.42 / 1.18 |
| Prepared inputs to host results | 240 | 2.64 / 1.28 | 2.66 / 1.36 |
| Select and evaluate | 60 | 2.08 / 1.17 | 1.93 / 1.16 |
| New critic to host values | 60 | 2.21 / 1.18 | 2.37 / 1.34 |
| New critic to checked snapshot | 60 | 2.21 / 1.19 | 2.37 / 1.28 |

Two comparisons previously missed the P95 bound at 1,024 rows and 512 actions. When exactly one policy entry is one and the rest are zero, [the projection](../../src/root/_projection.rs) checks the critic and reads the selected value directly. A second positive entry still needs a weighted sum, even if adding the two rounds to one. In 150 paired Rust timings, the median and P95 for the checked greedy projection fell from 1.8475 and 2.6472 ms to 1.2697 and 2.0821 ms.

## Repeat on HW5

With JAX 0.12.2, compare four shapes using single and double tables, all six rules, and 239 repeats per call. The double run includes the three policy and critic comparisons for each rule. Use the same seed in both processes.

```sh
for mode in '' '--double'; do
    python crates/device/bench/targets.py --cuda 0 --gpu-only $mode --spread \
        --shape 4096 24 --shape 2048 31 --shape 1024 127 --shape 4096 256 \
        --repeat 239 --order-seed 376161 --require-no-slower cuda
done
```

All 264 medians and 263 p95 comparisons passed. The larger double Boltzmann policy on resident scores missed p95 twice. Times are in milliseconds. The repeat adds `--double --prepare-only --rule boltzmann --shape 4096 256` and uses just that shape.

| Repeats | Order Seed | CUDA Median / P95 | JAX Median / P95 |
|---:|---:|---:|---:|
| 239 | 376161 | 1.5562 / 2.2711 | 1.6846 / 1.8930 |
| 509 | 402557 | 1.5263 / 1.9177 | 1.6467 / 1.8046 |

An instrumented run of 593 calls measured 1.5569 / 1.9879 ms on CUDA and 1.7025 / 1.8368 on JAX. The median **calling thread CPU** times were 1.4211 and 0.4525 ms respectively. The first result in each case was synchronized and all returned policies were read and checked outside the timed call. A tight loop discarding the result reduced CUDA to 0.7111 ms and JAX to 0.8541 ms in one burst. This changes the work between calls. Use the interleaved results with checked outputs for the comparison.

### Repeat the Mixed Policy Calls on a Second HW5

The same gate with order seed 447781 passed 263 of 264 medians and all 264 p95 comparisons. Under `--double --prepare-only --rule boltzmann` the earlier 4,096 × 256 p95 failure did not reproduce. A different median missed by 1.9 microseconds. The first two rows below ran in isolation. The last two belong to the combined sweep. All times are milliseconds.

| Shape | Repeats | Order Seed | CUDA Median / P95 | JAX Median / P95 |
|---|---:|---:|---:|---:|
| 4,096 × 256 | 593 | 409627 | 1.5002 / 1.5914 | 1.5931 / 1.7034 |
| 4,096 × 256 | 499 | 418810 | 1.5023 / 1.5861 | 1.5930 / 1.7239 |
| 4,096 × 256 | 239 | 447781 | 1.5161 / 1.5849 | 1.6141 / 1.7380 |
| 4,096 × 24 | 239 | 447781 | 0.3771 / 0.4139 | 0.3752 / 0.4619 |

Measure the [reduction layouts](../../crates/device/src/cuda/targets/traces/prepared/profile/soft.rs) separately from the Python round trip. At 4,096 × 256 the register-resident pass with an exact reciprocal took 539.5 / 554.3 µs. A prototype that loaded every critic lane on complete warps took 535.7 / 557.6. A block per row took 527.8 / 556.7. Neither improved both statistics, and the extra full-warp branch was removed. At 4,096 × 24 the short pass took 123.2 / 135.7 against 129.2 / 143.7 for the register-resident pass. These microbenchmarks use synthetic deterministic scores, a tight loop, and no download between repetitions. They do not establish the cause of the end-to-end misses.

Repeat the 4,096 × 24 comparison above with two further rotation seeds on another [HW5](../../crates/bench/measurements/hardware.md). At 593 repeats with seed 783727 the CUDA median / P95 was 0.3767 / 0.4176 ms and JAX took 0.3798 / 0.4683 ms. At 499 repeats with seed 795632 the corresponding times were 0.3734 / 0.4273 and 0.3780 / 0.5402 ms. The median ordering reverses across runs and the differences stay below 2%. Keep the same implementation across widths. See the [paired block check](regression.md) for a way to retain such differences without treating a single sample as a systematic regression.
