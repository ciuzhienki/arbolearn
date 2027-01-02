# Matched Ranks and Complete Operations

The [two panels](plan.md) used the same inputs on HW4 (x86-64) and HW1 (AArch64). Every candidate was compared directly with the old library on each host, including the ordered slot vectors, winners, prior state, and RNG state at both boundaries. The cross-host check compared counts and signatures. There were no mismatches. The [independent decimal calculation](ranks.py) recovered all primary decisions. The one-sided simultaneous error bound is 0.03318 by a union bound over four median limits. It covers new seeds in these sessions, without accounting for timing drift or machine variation.

## Confirmation

The primary statistic takes the geometric mean of the five full-operation ratios per seed and then their median. Validation at 12 seeds gave 0.53070 and 0.51446. For the two 40-seed panels A and B, HW4 gave 0.53255 and 0.53392, with upper limits 0.53480 and 0.53619. HW1 gave 0.50838 and 0.51236, with upper limits 0.51138 and 0.51484. All cleared 0.90. Across 800 primary seed, workload, and CPU combinations, every individual paired ratio was below 0.73. The largest cell p95 was 0.718 on HW4 and 0.717 on HW1.

The [matrix generator](matrix.py) reports all medians and tails, including the first block and separate construction of the input prior. For Short, Menu, Large, Peak, and Wide respectively, median ratios across the two panels spanned 0.667--0.677, 0.470--0.471, 0.492--0.494, 0.672--0.673, and 0.409--0.411 on HW4. The HW1 ranges were 0.573--0.587, 0.423--0.425, 0.443--0.443, 0.703--0.703, and 0.453--0.455. On Large in B, steady complete calls went from 3.384 to 1.665 ms on HW4 and from 2.538 to 1.123 ms on HW1. First blocks gave 3.384 to 1.666 and 2.540 to 1.126 ms. Prior construction took about 37 and 25 µs respectively and can be shared. The first block follows an untimed equality check. It cannot measure process startup.

Planning and finishing were timed on a separate pass. On Large, B, the median ratios were 0.613 and 0.368 on HW4, 0.453 and 0.425 on HW1. On Peak the standalone finish slowed by up to 8.3% in the cell medians even though the complete operation was faster. The reply work here consists of direct memory reads into a new vector. Extra model, service, scheduling, or transfer costs would dilute the gains.

### Limits and Risk

Of 1,120 control combinations three had ratios above 1.10, all on HW4. One was Buffer in A, at 1.143, adding 4.23 ms. Two were sharp four-draw requests in B, with the largest ratio 1.189 and the largest paired difference 6.69 µs. All control medians on both machines were below 1.02. Four ordinary draws from Menu and Large saved only 0.016--0.044 µs at the median, with a maximum loss of 0.235 µs. At the switching thresholds the largest of 434 development cell medians on HW4 was 1.147 for 33 draws on 17 sparse slots, costing about 0.23 µs. No replicated development warning met the [action rule](boundary.md).

### Mechanism

In the four-seed pilot, terminal indexing alone gave primary ratios 0.751 and 0.663 in HW4, HW1 order. Indexing only the reply phase gave 0.788 and 0.863. Combining them gave 0.546 and 0.502. Replacing the terminal guide with ordinary u128 binary search while keeping the marker and reply guide gave 0.843 and 0.757. These were exploratory runs. Some local compilation overlapped the pilot. The checked candidate and thresholds were [fixed](freeze.md) before validation.

The lookup study ran 336 blocks per host of 16,384 ranks each. For Large the repeated lookup took 51.17 and 63.18 `ns` with the mutable prior, 131.70 and 62.57 `ns` with binary u128 search, 29.48 and 17.22 `ns` with a u64 array when representable, and 19.49 and 10.86 `ns` with one guide. Including repeated setup spread over the ranks gave 21.53 and 12.79 `ns` for the guide. Its median payload and metadata took 96,204 bytes versus 65,600 for the prior. On the forced early-prefix example the flat lookup cost 128.35 and 66.68 `ns`. Guides per bit length cut this to 14.93 and 5.92 `ns`, using 133,192 bytes. Conditioning on a hit changes which table is competitive.

[SciPy's discrete guide](external.py) agreed on all 786,432 representable queries. Its vectorized call for Large took 34.40 `ns` per lookup on HW4 plus 385 µs setup, including wrapper costs in the respective timers. With counts (2^60,1), two midpoint ranks on opposite sides of the boundary round to the same input 1.0. That interface cannot preserve the same integer decisions in general.
