# Operating Costs of the Shared Learner

## Timing plan

After the [quality comparison](protocol.md), freeze a separate timing-only schedule. Use the same source fingerprint and the validation-selected settings with 24 fresh timing seeds per task and machine. The SHA-256 commitment to the 32-byte key is `70228b6bef9dbc320ab04a5640101b57b4467d123396c56723b19d59acc1e6bf`. Apply the same seed derivation with kind `time`. Use the Airfoil partition of a. This is a timing replication on the same families, including a reused physical panel.

Use one pinned logical CPU on HW1, and one on HW4 outside other heavy builds. Start with one separate warm-up world per task. In each measured world randomly permute the twelve fixed methods using a seed-dependent order. Repeat that order in reverse with the same menus and plans. Compare the mean of the forward and reversed cumulative times within a world. A training pass sees 512 unique menus. Generate all menus in advance to separate acquisition and update work from the harness. Time the draws, lookups, detached labels or regression, gradient updates, projection, credit bookkeeping, and six coefficient publications. For the measured data include distinct-reading bookkeeping. Keep evaluation, input generation, process startup and compilation separate. Retain wall time and peak process memory including the references.

Check paired repetitions against each other before reading times. Report medians over 24 worlds, descriptive fifth and 95th sample percentiles, cold process costs separately where available, and the median break-even nanoseconds per paid response against dense training. When a complete optimizer can skip computing a reference charge, the exact quota simulation is conservative. No speed conclusion depends on a null significance test. Preserve a failed run, remedy any implementation problem before collecting again, and flag clock anomalies. Budget one single-core hour per machine.

### Cost scenarios

Compute two charge models. Count one teacher score per paid slot, or cache by persistent reading ID for Airfoil. The zero-cost case models hot precomputed scores. Also evaluate one and 100 microseconds per score. These are sensitivity parameters. Real batch execution, network transfer and teacher state invalidation can change them. Report quality at the last available checkpoint within the same fixed elapsed allowance of 10 or 100 milliseconds, using Prior if no checkpoint fits. No early stopping from looking at held-out results.

As a separate retrospective measure of cost to quality, use a world-specific reference KL equal to the final full regression loss plus 5% of any improvement of full regression over Prior and an absolute allowance of 1e−8. Record coverage and the first checkpoint reaching this level. This intentionally favors regression. Do not compare means conditional on success without reporting how often a learner fails to reach the reference.

### Results

Median milliseconds per 512 updates including six readouts of the coefficients, excluding teacher evaluation. Each cell gives HW1 / HW4. Quota and full regression are separate controls in the [export](timing.py). The final column is the median additional cost per teacher score in nanoseconds needed for Pairs to break even with full-gradient updates at 512 contexts, with no persistent cache.

| Task | Paid | Budget | Pairs | Inverse | Logfit | Full | Break-even |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| flat | 14,008 | 9.15 / 13.09 | 7.08 / 9.49 | 4.45 / 5.82 | 2.89 / 3.43 | 2.73 / 3.42 | 37 / 52 |
| choice | 11,841 | 6.61 / 9.86 | 4.78 / 6.74 | 2.76 / 3.93 | 1.84 / 2.72 | 1.18 / 1.70 | 67 / 93 |
| small | 2,542 | 1.57 / 2.37 | 1.23 / 1.75 | 0.81 / 1.13 | 0.48 / 0.70 | 0.18 / 0.21 | 186 / 274 |
| skew | 15,382 | 9.91 / 14.65 | 9.05 / 12.60 | 4.86 / 6.83 | 3.68 / 5.31 | 1.26 / 1.73 | 155 / 217 |
| shift | 11,940 | 6.61 / 9.89 | 4.82 / 6.78 | 2.81 / 3.97 | 1.89 / 2.78 | 1.22 / 1.72 | 67 / 94 |
| storage | 9,444 | 4.91 / 7.24 | 3.41 / 4.81 | 1.92 / 2.66 | 1.46 / 2.10 | 0.43 / 0.56 | 258 / 368 |
| airfoil | 8,950 | 4.98 / 8.94 | 3.61 / 6.21 | 2.17 / 4.01 | 1.75 / 3.11 | 0.95 / 1.49 | 357 / 645 |

With free precomputed replies the dense gradient was cheapest among these trained alternatives. With one microsecond per response and 10 ms available, the mean storage KL was about 0.0013 for Pairs, 0.0014 for Budget and 0.0008 for Logfit on both machines. On shift, stopping before the change can give worse loss than Prior. For the retrospective storage quality target all 24 worlds reached it with Pairs and Logfit, 18 with Budget. The goal uses the full regression reference, so it can be easy to reach on a poor static fit.

Airfoil required only 256 distinct readings at the median after caching across contexts. The nominal savings against scoring 16,384 slots overstate the benefit in that setting. With caching, 100 microseconds per score and 100 ms available, Pairs and full regression each reached about 0.070 mean KL. This sensitivity model includes no network transmission or cache setup.

The whole timing worker took 19.62 s and 27.88 s on the two hosts, with peak RSS 17,800 and 18,468 KiB respectively. That includes warm-ups, the precomputed teacher, evaluations and all comparisons. The separate builds took 108.26 s for Arm and part of an 85.19 s combined development run on x86-64. Other archive checks ran on separate local cores. The wall measurements describe these runs and carry no hardware ranking. Quota still simulates a plan to match the paid schedule, an expense that an independent dense trainer could avoid.
