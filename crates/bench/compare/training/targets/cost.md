# Setup, Warm Fits, and Resource Use

Use [the registered analysis](README.md#timing-decision) for the primary estimates. Below are secondary descriptions of the same two confirmation panels on each device. A warm fit starts from the same initial state and applies every update in the fixed replay.

## Latency

The first two columns of results show the separate control and candidate medians in ms over 36 paired inputs of each Double DQN size. Medians of the paired ratios differ from ratios of these medians. The last column is the median of the setup-plus-first differences in ms over 72 pairs. The [reader](latency.py) retains the pairs with large regressions.

| Panel | 64 Steps, 64 Rows, Width 64 | 128 Steps, 63 Rows, Width 95 | Additional Time to First Fit |
|---|---|---|---|
| HW4 A | 3.068 → 2.896 | 7.712 → 6.993 | 49.8 |
| HW4 B | 3.069 → 2.910 | 7.751 → 7.060 | 57.1 |
| HW5 A | 3.518 → 3.284 | 8.280 → 7.574 | 32.1 |
| HW5 B | 3.517 → 3.317 | 8.279 → 7.562 | 34.5 |

The paired setup ratios were 1.027, 1.023, 1.014, and 1.019 in that order. First-fit ratios were 0.878, 0.882, 0.878, and 0.881. For each pair with a positive saving per warm fit, estimate the first break-even call by adding one to the ceiling of extra setup-plus-first time divided by warm savings, with a minimum of one. Median break-even counts were 102, 114, 45, and 63 calls from 65, 61, 71, and 72 eligible pairs, respectively. In 3, 5, 1, and 0 pairs, the first call also took longer with no positive warm saving. These counts are sensitive to clock noise. A practical caller would also need useful work for repeated replays.

The live allocator ratios on the four panels were 1.024, 1.024, 1.024, and 1.024, with all individual ratios below 1.047. Median reserved capacity was 30 MiB for both builds. Median host peaks on HW4 were about 488 versus 487 MiB and on HW5 about 403 to 404 MiB versus 402 to 403 MiB. No paired memory measure exceeded 1.15. Allocator live bytes do not cover all driver and library allocations.

### Tails and Checks

- In HW4 A and B the warm median was over 10% slower in 5 and 9 of 72 pairs, the p95 in 15 and 14, and time to first fit over 15% slower in 1 and 3. The worst warm ratio was 1.799 on Lake 64. Sampling found 960 MHz in 71/766 and 76/777 readings and 1,860 MHz in 640 and 646. An operating point sampled every 500 ms cannot identify the clock of an individual fit. No runs were removed. The only Double DQN task and size median above 1.05 in validation or confirmation was 1.062 on HW4 validation Cliff 128. Its two confirmation medians were 0.866 and 0.844.
- In HW5 A and B the corresponding warm counts were 1 and 0, p95 counts 2 and 2, and time to first fit counts 0 and 0. The worst warm ratio was 1.392 on Lake 128. At 1,590 MHz there were 607/616 and 592/610 sensor readings. The control-first and candidate-first warm medians were 0.842 and 0.849 on A and 0.850 and 0.853 on B. On HW4 they were 0.863 and 0.859 on A and 0.847 and 0.894 on B.
- The separate 35-step DQN medians were 0.930 and 0.930 on HW4 and 0.931 and 0.928 on HW5. The corresponding warm counts over 1.10 were 6, 3, 2, and 3 of 36. All four upper order statistics exceeded 1.05. Do not rely on a general gain here.
- The first HW4 concatenation run lacked sampled clocks and the supposedly unchanged synchronization control slowed sharply. Subsequent inspection found other GPU activity. Its numerical record is retained with timing inference withheld. Development for equal shapes gave 0.980 on HW4 with a 1.242 short DQN ratio, versus 0.841 and 0.868 on HW5. HW5 concatenation gave 0.854 on primary cases with the numerical changes. The [interleaved experiment](interleave.md) and the decision to instrument clocks preceded the HW4 holdouts.

### Cost to Obtain Evidence

HW4 used the existing release dependency cache. A missing trait import cost 128 s before a corrected concatenation build of 195 s. The second design took 177 s to build. The development measurements lasted 88 and 83 s. Validation and confirmations took 131, 393, and 399 s within their logged sessions. The alternating diagnostic took 95 s. Graph counts used 901 s of builds and 69 s of measurements. CUDA fixture compilation and tests took 325 and 6 s. The two projection probes cost 143 and 145 s to build and 38 and 78 s to run. Other CPU work could run concurrently.

HW5 used a single allocation, one visible T4, and two CPUs per worker. Total wall cost was 3,236 s including about 969 s queued and 675, 392, and 97 s for the three builds. Inside the process, development took 67 and 66 s, validation took 107 s, and the confirmations took 313 and 311 s. Driver 580.178.04 and the private CUDA 12 aliases were used. The [earlier comparison](../turing/libraries.md) recorded loaded libraries per launch. This transfer did not have that per-start check. No new cross-framework comparison follows. These elapsed costs are not additive CPU and GPU charges.
