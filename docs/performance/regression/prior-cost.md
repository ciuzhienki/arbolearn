# When a Root Probability Rounds to Zero

The [first comparison](priors.md#paired-measurements) found that preserving small probabilities slowed two reads of a search tree. Replacing a numerator with zero when its quotient must round to zero cut median latency by 70.4% on x86-64 at width 31 and 17.7% on ARM64 at width 1,021. Both the median and P95 improved in all 12 rounds for these two cases. Some short dense rows took longer.

## The Last Division

For the extreme `read_low` input, the search visits 5 of 31 actions or 31 of 1,021. The [sparse update](../../../src/alloc/_gumbel/_policy.rs) already evaluates a single exponential for all unvisited actions. Every visited action has the best score and uses a constant factor. The other 26 or 990 numerators are positive after rescaling. Dividing each by the total gives zero in `f64`.

The [normalization step](../../../src/root/_prior.rs) keeps the original summation order. Given a finite positive total `z`, the halfway point between zero and the smallest positive quotient corresponds to a numerator of `z × 2^-1075`. Rounding to nearest with ties to even gives zero for every nonnegative weight at or below this threshold. On rescaled rows with `z ≥ 2^53`, computing `(z × 2^-1022) × 2^-53` keeps both products normal and exact. The mask preserves the sign of zero and leaves larger numerators unchanged. A score gap alone cannot establish this condition because a small prior on the best action can rescue another action.

## Isolating the Cost

The [division experiment](../../../crates/bench/measurements/samples.md) (`prior-division.csv`) holds the denominator and output bits fixed. It times the same buffer copy followed by four alternatives. The first sets known zeros in the input before timing. The second divides the original numerators. The third masks them before division. The fourth selects between zero and the quotient. These are median nanoseconds per `read_low` row at a score gap of 750.

| Platform | Width | Zeros Set in Advance | Direct Division | Mask before Division | Select the Result |
| --- | ---: | ---: | ---: | ---: | ---: |
| ARM64 | 31 | 42.84 | 65.31 | 47.23 | 60.21 |
| ARM64 | 1,021 | 1,218.13 | 2,045.01 | 1,227.51 | 2,043.45 |
| `x86_64` | 31 | 18.54 | 493.33 | 23.78 | 501.96 |
| `x86_64` | 1,021 | 619.73 | 621.17 | 639.79 | 649.50 |

The [exponent sweep](../../../crates/bench/measurements/samples.md) (`prior-exponents.csv`) varies only the size of the tail numerator at each width. The first weight and denominator are both `2^512`. Each remaining mathematical quotient is `1.25 × 2^-e`. On x86-64 at widths 31, 32, 127, and 1,021, changing `e` from 1,087 to 1,088 reduced the extra time per tail entry from roughly 19 to 23 nanoseconds down to less than 0.04 nanoseconds. Both quotients round to zero. ARM64 showed no comparable change in this sweep. The timings identify sensitivity to the operands. They cannot identify a particular processor event.

## Results across Root Updates

In the [paired measurements](../../../crates/bench/measurements/index.md#regression-priors), `control` is the earlier `lifted` implementation. The `masked` version adds the exact test above. The `cached` version also reuses the most recent exponential for a repeated score below the peak on rescaled rows. All 3,888 measurements matched the corresponding `lifted` fingerprint. The table uses the [same ratios and timing method](priors.md#paired-measurements) as the first comparison. Each group gives equal weight to 36 normal and sharp cases or 18 extreme cases.

| Platform | Input | Build | Median | P95 | Rate |
| --- | --- | --- | ---: | ---: | ---: |
| ARM64 | Normal and sharp | `masked` | 1.003 | 1.004 | 0.997 |
| ARM64 | Normal and sharp | `cached` | 1.011 | 1.012 | 0.989 |
| ARM64 | Extreme tail | `masked` | 1.007 | 1.005 | 0.993 |
| ARM64 | Extreme tail | `cached` | 0.781 | 0.780 | 1.280 |
| `x86_64` | Normal and sharp | `masked` | 0.992 | 1.002 | 1.011 |
| `x86_64` | Normal and sharp | `cached` | 1.039 | 1.035 | 0.964 |
| `x86_64` | Extreme tail | `masked` | 0.917 | 0.956 | 1.093 |
| `x86_64` | Extreme tail | `cached` | 0.751 | 0.773 | 1.333 |

On ARM64, masking raised the median for two-action dense tail rows from 35.21 to 40.52 nanoseconds. The paired median and P95 ratios were 1.150 and 1.135, with losses in every round. On x86-64 the sharp sampled case at width 31 had ratios of 1.114 and 1.123. Both builds showed two clusters of times in this case. Caching improved the group with many repeated scores but slowed normal and sharp inputs on both machines. The selected change keeps only the mask.

## Measurement Order

We used the [Rust example](../../../crates/bench/examples/prior_extremes.rs) with the same isolated builds and CPU assignments as the [first run](priors.md#workloads-and-timing). With `C` for control, `M` for masked, and `K` for cached, the run order was `CMK KMC MKC CKM KCM MCK` twice per host. P95 describes block means, so it cannot estimate single-request latency.

After the paired runs, we compiled the two isolated tests with `rustc --edition 2024 -C opt-level=3` and ran each once on CPU 2, division first. The division test rotated method order over 21 timed blocks after warmup. Each block repeated the copy and division `max(8, floor(131072 / width))` times. The sweep used 13 timed blocks with `max(8, floor(32768 / width))` repetitions and compared each median with the same row containing zero tails.
