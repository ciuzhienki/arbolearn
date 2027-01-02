# Caching the Classification of Frozen Returns

The first `cached_edges` prototype cut the median time for repeated V-trace and TD(λ) scans on Arm by 48% to 69% across the eight cases below. Building a batch for one scan gave smaller gains on Arm and cost up to 31.5% more on x86-64. The measurements support testing reuse separately from the first call. A [second prototype](#checking-several-values-at-once) improved first calls for these two methods on both platforms, with regressions on other inputs. The [current implementation](#checking-discounts-in-blocks-on-arm) limits how far it reads after a mismatch. Tests on [x86-64](#checking-discounts-in-blocks-on-x86-64) also show consistent gains on reuse and a small loss on first calls with five input planes. [Explicit row slices](#slicing-the-columns-once-per-row) later cut the time for repeated five-plane scans with multiple lanes by 17% to 29% on x86-64 and 5% to 16% on Arm. Some Retrace inputs had a higher P95.

## What Changed

**A** is the baseline extension. **B** classifies a frozen batch on the first ordinary scan and remembers the result. It checks for constant discounts and weights, zero predictions, and shared predictions that allow a shorter calculation. It skips the final bootstrap row and bypasses classification for one lane. Each scan still checks whether the current λ permits the shorter calculation. The comparison includes changes to both classification and arithmetic, so it cannot isolate the cost of the cache alone.

The [benchmark](../../../crates/device/bench/scan_pairs.py) uses the same Python wrapper for both Rust extensions. `.ordinary` reuses a batch after warmup. `.first` builds, scans, and discards a batch on every call in a warm process. `.stream` reads the inputs directly. Timing includes allocating the result and exposing its NumPy view. Input generation, communication, and checks happen outside the timer.

The [inputs](../../../crates/device/bench/_traces/oracle.py) use seed 21423, γ = 0.97, and λ = 0.85, except that `td0.stream` uses λ = 0. Continuous paths have unit task discounts and no internal cuts. Mixed paths independently draw terminals and cuts with probability 2.5% each. A cut retains the bootstrap. A terminal sets the discount to zero.

## Six Fresh Process Pairs on Arm

For each input condition, six fresh pairs ran both shapes and all eight selected cases. Three started A first and three started B first. Each worker ran on logical CPU 0. After four warmup calls per worker, blocks of four alternated in AB and BA order. Cases within a pair share the same workers.

A and B are medians of six worker medians in milliseconds. For each pair, divide B's median by A's median, then take the median of those six ratios. For P95, replace each worker median with its [nearest-rank P95](../../../crates/device/bench/_timing.py) before division. Compute A/B by reversing each division before taking the median. With six pairs this can differ from the reciprocal of the reported B/A. Ratios below one in the B/A columns favor the prototype.

| Case | Inputs | Steps × Lanes | A | B | B/A | P95 B/A | A/B | P95 A/B |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `vtrace.ordinary` | Continuous | 256 × 128 | 0.4073 | 0.1303 | 0.320 | 0.367 | 3.130 | 2.727 |
| `vtrace.ordinary` | Continuous | 257 × 127 | 0.4149 | 0.1377 | 0.332 | 0.379 | 3.009 | 2.636 |
| `vtrace.ordinary` | Mixed | 256 × 128 | 0.2964 | 0.1495 | 0.504 | 0.552 | 1.986 | 1.814 |
| `vtrace.ordinary` | Mixed | 257 × 127 | 0.3176 | 0.1645 | 0.517 | 0.571 | 1.935 | 1.753 |
| `td_lambda.ordinary` | Continuous | 256 × 128 | 0.3904 | 0.1196 | 0.308 | 0.356 | 3.248 | 2.814 |
| `td_lambda.ordinary` | Continuous | 257 × 127 | 0.3946 | 0.1217 | 0.310 | 0.359 | 3.230 | 2.788 |
| `td_lambda.ordinary` | Mixed | 256 × 128 | 0.2945 | 0.1464 | 0.499 | 0.546 | 2.004 | 1.833 |
| `td_lambda.ordinary` | Mixed | 257 × 127 | 0.3174 | 0.1650 | 0.520 | 0.574 | 1.923 | 1.742 |
| `vtrace.first` | Continuous | 256 × 128 | 0.8216 | 0.6248 | 0.774 | 0.795 | 1.292 | 1.258 |
| `vtrace.first` | Continuous | 257 × 127 | 0.7535 | 0.5535 | 0.736 | 0.755 | 1.359 | 1.324 |
| `vtrace.first` | Mixed | 256 × 128 | 0.6401 | 0.5898 | 0.923 | 0.922 | 1.086 | 1.087 |
| `vtrace.first` | Mixed | 257 × 127 | 0.6328 | 0.5486 | 0.868 | 0.872 | 1.151 | 1.147 |
| `td_lambda.first` | Continuous | 256 × 128 | 0.7046 | 0.5249 | 0.764 | 0.779 | 1.309 | 1.284 |
| `td_lambda.first` | Continuous | 257 × 127 | 0.6320 | 0.4595 | 0.732 | 0.736 | 1.365 | 1.359 |
| `td_lambda.first` | Mixed | 256 × 128 | 0.5233 | 0.4384 | 0.852 | 0.850 | 1.174 | 1.177 |
| `td_lambda.first` | Mixed | 257 × 127 | 0.5260 | 0.4487 | 0.848 | 0.855 | 1.179 | 1.169 |

B had a lower median and P95 in all 48 paired comparisons of reused V-trace and TD(λ) batches. Order still mattered. For continuous V-trace at 256 × 128, median B/A was 0.307 when A started first and 0.445 when B started first. Both orders favored reuse.

For first calls, 46 of 48 medians improved. Both losses came from pair 6 at 256 × 128 with mixed inputs. V-trace took 2.6% longer and TD(λ) took 1.6% longer. The other four cases provide little evidence of a general benefit. Across shapes and inputs, median B/A ranged from 0.940 to 1.007 for GAE, 0.992 to 1.000 for Retrace, and 0.978 to 1.016 for TD(0). With five input planes, `edges5.first` lost five of six pairs on mixed 256 × 128 and four of six on mixed 257 × 127.

## Survey and Single Lanes

The initial survey used one process pair per platform and input condition. For V-trace and TD(λ) with multiple lanes, all 14 reused cases per platform improved. Median B/A ranged from 0.286 to 0.583 on Arm and from 0.398 to 0.692 on x86-64. For first calls, all 14 improved on Arm and only four improved on x86-64. All eight x86-64 first calls with 128 or 512 lanes regressed.

On x86-64, continuous TD(λ) at 256 × 128 shows why the two timings matter. The first call rose from 0.5703 to 0.7498 ms (+31.5%, P95 ratio 1.154). Reuse fell from 0.1211 to 0.0696 ms (B/A 0.574, P95 ratio 0.675). At 512 × 512 the first call rose by 24.3% and P95 rose from 6.81 to 10.13 ms (+48.8%). The x86-64 survey lacks a fresh-pair replication.

With one lane and 4,096 steps, the four reused cases had median ratios of 0.956 to 0.982 on Arm and 0.993 to 1.005 on x86-64. First calls ranged from 0.983 to 0.994 on Arm and 1.054 to 1.135 on x86-64. The prototype skips the specialized scan here, so those differences cannot measure a benefit from it.

## Same-Library and Reverse Controls

Each Arm control at 256 × 128 used one new pair. Entries give the median ratio followed by the P95 ratio. AA and BB divide the second worker's time by the first worker's time for identical binaries. AB and BA both report B/A. For BA this requires dividing the first column by the second. For example, the raw continuous V-trace median ratio was 3.293 for BA, which becomes 0.304 in the table.

| Case | Inputs | AA | BB | AB | BA |
|---|---|---:|---:|---:|---:|
| `vtrace.ordinary` | Continuous | 0.968 / 0.970 | 1.075 / 1.069 | 0.303 / 0.347 | 0.304 / 0.348 |
| `vtrace.ordinary` | Mixed | 1.005 / 1.004 | 1.101 / 1.075 | 0.486 / 0.536 | 0.498 / 0.553 |
| `td_lambda.ordinary` | Continuous | 0.946 / 0.945 | 1.112 / 1.121 | 0.281 / 0.328 | 0.283 / 0.331 |
| `td_lambda.ordinary` | Mixed | 0.985 / 0.987 | 1.129 / 1.102 | 0.504 / 0.554 | 0.560 / 0.606 |
| `td0.stream` | Continuous | 1.774 / 1.677 | 0.985 / 0.997 | 1.429 / 1.360 | 1.035 / 1.047 |
| `td0.stream` | Mixed | 0.998 / 0.996 | 0.959 / 0.972 | 0.877 / 0.896 | 1.158 / 1.134 |
| `edges2.first` | Continuous | 1.021 / 1.001 | 0.971 / 0.957 | 1.186 / 1.152 | 1.155 / 1.141 |
| `edges2.first` | Mixed | 0.939 / 0.964 | 1.061 / 1.045 | 0.590 / 0.646 | 0.876 / 0.887 |
| `edges5.first` | Continuous | 1.004 / 1.008 | 0.821 / 0.818 | 1.018 / 1.019 | 0.955 / 0.959 |
| `edges5.first` | Mixed | 0.835 / 0.831 | 1.014 / 1.024 | 1.000 / 0.996 | 0.752 / 0.769 |

Even identical binaries gave median ratios from 0.835 to 1.774 for AA and 0.821 to 1.129 for BB. Continuous TD(0) reached 1.774 despite 3,400 timed calls per worker. Its original Arm survey ratio of 1.412 fell to 1.016 across fresh pairs. Mixed `edges5.first` likewise went from 1.394 to 1.016. These controls show how much a single pair can vary. They provide no fixed error bound or explanation for the variation. The repeated V-trace and TD(λ) gains survive both argument orders. The continuous two-plane first-call loss also appears in both orders and lacks a six-pair check.

## Reproduce the First Comparison

The [paired measurements](../../../crates/bench/measurements/index.md#returns-classification) contain 563 rows from 24 process pairs. Group by `platform`, `condition`, `phase`, `libs`, `steps`, `lanes`, and `case`. Within a group, `pair` identifies a worker pair and `order` gives its startup order. The two letters in `libs` identify the before and after columns. The driver restores those columns after reversing startup in the fresh runs. Only the BA control has B in the before column.

Each row records `n_each` timed calls per worker. The two workers reported identical maximum absolute errors against the NumPy reference in every row, so `max_abs` stores their common value including warmup. The largest was `3.55e-15` against a tolerance of `2e-12`. Matching maxima alone cannot establish bitwise agreement.

Run this at the repository root to summarize both CSV files. Each line gives the group, the two times, the median and P95 ratios in both directions, and the number of slower medians for the second library.

```python
import csv
from collections import defaultdict
from statistics import median

groups = defaultdict(list)
fields = ("platform", "condition", "phase", "libs", "steps", "lanes", "case")
for name in ("classification.csv", "classification-pairs.csv"):
    with open("docs/performance/returns/" + name, newline="") as source:
        for row in csv.DictReader(source):
            key = (row.get("candidate", "cached_edges"), *(row[field] for field in fields))
            groups[key].append(row)

for key, rows in groups.items():
    fresh = 8 if key[0] == "slices" else 6
    assert len(rows) == {"fresh": fresh, "repeat": 8}.get(rows[0]["phase"], 1)
    a, b, x, y = [
        [float(row[field]) for row in rows]
        for field in ("before_ms", "after_ms", "before_p95_ms", "after_p95_ms")
    ]
    if rows[0]["libs"] == "BA":
        a, b, x, y = b, a, y, x
    ratios = [median(i / j for i, j in zip(u, v)) for u, v in ((b, a), (y, x), (a, b), (x, y))]
    print(key, median(a), median(b), *ratios, sum(i > j for i, j in zip(b, a)))
```

To repeat the timings with the original extensions, use [`scan_pairs.py`](../../../crates/device/bench/scan_pairs.py) with `--cpu 0`, `--before` and `--after` in `libs` order, and `--continuous` for continuous inputs. For each run, pass the distinct shapes in CSV order with repeated `--shape STEPS LANES` and select the exact case names with `--match`. Set `--seconds-per-case` to the shared budget below. Only the fresh runs use `--fresh-pairs 6`.

| Platform | Phase | Log | Budget in Seconds | Rows |
|---|---|---|---:|---:|
| Arm | Survey | `oAB0803` | 1.8 | 162 |
| x86-64 | Survey | `coX0810` | 1.65 | 153 |
| Arm | Control | `oCTRL0811` | 2.1 | 56 |
| Arm | Fresh | `oFresh0818` | 0.8 | 192 |

The Arm runs used Python 3.14.4 and NumPy 2.3.5. The x86-64 runs used Python 3.13.18 and NumPy 2.4.6. The logs identify the historical extensions by SHA-256. The CSV supports independent analysis without those binaries.

```text
Arm    A  336bcb5d481f99eb4e14d5cffd186ff60320a9d42cd119699aa29afc98cc9467
Arm    B  2f0d34e830acb972a53163ce85f5af9d18b6dcfe0056aab3f2e6461d59fab5bf
x86-64 A  8520f72040846710f5fcec9723d4916d09079c28d6d3e495a7524c884dce47b6
x86-64 B  811a8e0fad37513d68f306d809fb635206917351e1338eeefb92727eba2048ae
```

## Checking Several Values at Once

The second prototype, `vector_edges`, combines checks for equal weights, unit weights, zero predictions, and safe product magnitudes. These independent tests let the compiler process several values at once. A fallback still inspects discounts and weights for mixed inputs. Checking whether an entire discount column is constant can cost time when the first mismatch comes early.

The [process pairs](../../../crates/bench/measurements/index.md#returns-classification) compare this prototype with its baseline on each platform. Both used six fresh worker pairs per input condition with the same order reversal as the [first experiment](#six-fresh-process-pairs-on-arm). The 960 rows cover four shapes and ten cases in 24 process pairs. The two prototypes ran separately. The x86-64 baseline binary also changed between runs, so the ratios only compare binaries within a run.

### First Calls and Reuse

Each cell gives median B/A followed by P95 B/A. Both are medians of six paired ratios. First includes preparation. Reuse runs the ordinary scan again.

| Platform | Inputs | Steps × Lanes | V-Trace First | V-Trace Reuse | TD(λ) First | TD(λ) Reuse |
|---|---|---:|---:|---:|---:|---:|
| Arm | Continuous | 256 × 128 | 0.692 / 0.708 | 0.319 / 0.366 | 0.617 / 0.640 | 0.290 / 0.339 |
| Arm | Continuous | 257 × 127 | 0.686 / 0.700 | 0.334 / 0.381 | 0.621 / 0.633 | 0.305 / 0.354 |
| Arm | Continuous | 512 × 512 | 0.657 / 0.664 | 0.314 / 0.335 | 0.645 / 0.652 | 0.311 / 0.333 |
| Arm | Continuous | 257 × 7 | 0.843 / 0.888 | 0.487 / 0.641 | 0.793 / 0.867 | 0.460 / 0.625 |
| Arm | Mixed | 256 × 128 | 0.801 / 0.786 | 0.452 / 0.508 | 0.763 / 0.765 | 0.495 / 0.541 |
| Arm | Mixed | 257 × 127 | 0.856 / 0.855 | 0.523 / 0.572 | 0.807 / 0.809 | 0.522 / 0.572 |
| Arm | Mixed | 512 × 512 | 0.845 / 0.843 | 0.550 / 0.564 | 0.839 / 0.843 | 0.622 / 0.645 |
| Arm | Mixed | 257 × 7 | 0.860 / 0.903 | 0.561 / 0.696 | 0.814 / 0.884 | 0.562 / 0.696 |
| x86-64 | Continuous | 256 × 128 | 0.919 / 0.858 | 0.533 / 0.682 | 0.951 / 0.970 | 0.554 / 0.678 |
| x86-64 | Continuous | 257 × 127 | 0.868 / 0.848 | 0.491 / 0.662 | 0.938 / 0.916 | 0.524 / 0.683 |
| x86-64 | Continuous | 512 × 512 | 0.888 / 0.914 | 0.570 / 0.623 | 0.955 / 0.948 | 0.579 / 0.689 |
| x86-64 | Continuous | 257 × 7 | 0.862 / 0.879 | 0.563 / 0.621 | 0.853 / 0.838 | 0.573 / 0.616 |
| x86-64 | Mixed | 256 × 128 | 0.890 / 0.824 | 0.491 / 0.630 | 0.876 / 0.788 | 0.495 / 0.610 |
| x86-64 | Mixed | 257 × 127 | 0.898 / 0.850 | 0.504 / 0.667 | 0.902 / 0.848 | 0.488 / 0.685 |
| x86-64 | Mixed | 512 × 512 | 0.924 / 1.091 | 0.527 / 0.569 | 0.893 / 0.934 | 0.523 / 0.516 |
| x86-64 | Mixed | 257 × 7 | 0.893 / 0.911 | 0.647 / 0.705 | 0.893 / 0.917 | 0.653 / 0.689 |

On Arm, B reduced both the median and P95 in all 96 first-call comparisons and all 96 reuse comparisons. On x86-64, B reduced the median in 94 of 96 first calls and all 96 reuse comparisons. The two losses were continuous TD(λ) in pair 5 at 256 × 128 and pair 3 at 257 × 127, both within 0.4%. These counts share workers across shapes and cases.

The previous x86-64 first-call regression of 31.5% for continuous TD(λ) at 256 × 128 did not recur. The new worker medians were 0.8215 and 0.7920 ms, with paired ratios of 0.951 for B/A and 1.052 for A/B. Tail latency was less consistent. On x86-64, P95 improved in 86 of 96 first calls and 95 of 96 reuse comparisons. Mixed V-trace at 512 × 512 had a first-call median ratio of 0.924 but a P95 ratio of 1.091. In pair 4, continuous TD(λ) at 512 × 512 reached a first-call P95 ratio of 1.345.

### Where the Second Prototype Slowed Down

For each remaining case and platform, the table selects the shape and input condition with the highest median B/A. A and B are in milliseconds. Losses count pairs with a slower median for B. Selecting the worst combination highlights failures and overstates typical costs.

| Platform | Case | Inputs | Steps × Lanes | A | B | B/A | P95 B/A | Losses |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Arm | `gae.first` | Mixed | 512 × 512 | 1.6504 | 1.7311 | 1.058 | 1.052 | 6/6 |
| Arm | `gae.ordinary` | Mixed | 256 × 128 | 0.0451 | 0.0508 | 1.171 | 1.138 | 5/6 |
| Arm | `edges2.first` | Mixed | 512 × 512 | 0.9501 | 1.0692 | 1.136 | 1.161 | 6/6 |
| Arm | `edges5.first` | Mixed | 257 × 127 | 0.4053 | 0.4208 | 1.051 | 1.034 | 4/6 |
| Arm | `retrace.ordinary` | Mixed | 257 × 127 | 0.3166 | 0.3188 | 1.006 | 1.001 | 5/6 |
| Arm | `td0.stream` | Mixed | 256 × 128 | 0.2576 | 0.2687 | 1.054 | 1.049 | 4/6 |
| x86-64 | `gae.first` | Mixed | 257 × 7 | 0.0336 | 0.0346 | 1.027 | 1.030 | 6/6 |
| x86-64 | `gae.ordinary` | Continuous | 256 × 128 | 0.0239 | 0.0250 | 1.042 | 1.042 | 3/6 |
| x86-64 | `edges2.first` | Mixed | 512 × 512 | 1.6598 | 1.7449 | 1.084 | 1.070 | 5/6 |
| x86-64 | `edges5.first` | Continuous | 257 × 127 | 0.5798 | 0.5888 | 1.025 | 0.998 | 5/6 |
| x86-64 | `retrace.ordinary` | Mixed | 512 × 512 | 1.7687 | 1.8133 | 1.011 | 1.034 | 5/6 |
| x86-64 | `td0.stream` | Continuous | 257 × 127 | 0.1831 | 0.1886 | 1.024 | 1.012 | 6/6 |

On mixed 512 × 512 inputs, the first Arm call for both GAE and two-plane returns regressed in every pair. The two-plane loss also appeared in five of six x86-64 pairs at that shape and all six at 257 × 127. These cases motivate checking whether the scan can stop testing for a constant discount earlier. The Arm GAE loss on reuse at 256 × 128 needs a separate explanation because classification has already finished.

Individual pairs varied more than the table suggests. Arm `edges5.first` reached 1.458 in continuous pair 1 at 512 × 512, but its six-pair median was 0.960. On x86-64, the same case reached a P95 ratio of 1.428 in mixed pair 6 at 256 × 128. The earlier [same-library controls](#same-library-and-reverse-controls) show that changes of this size can occur even for identical binaries on Arm. These four runs include no AA rows.

### Reproduce the Second Comparison

Use the [same driver](../../../crates/device/bench/scan_pairs.py) with `--fresh-pairs 6 --seconds-per-case 0.47 --cpu 0`. Repeat `--shape` in the table order and select the ten case names from the CSV. Run both with and without `--continuous`. The Arm run and the run on [HW3](../../../crates/bench/measurements/hardware.md) used the same Python and NumPy versions as their respective first runs. The largest absolute error against the reference was `3.55e-15`.

The [script above](#reproduce-the-first-comparison) labels these groups `vector_edges`. Their before columns denote A and after columns denote B, including when `order` is BA. The SHA-256 identifiers come from `oVA0829` and `coXV0828`.

```text
Arm    A  336bcb5d481f99eb4e14d5cffd186ff60320a9d42cd119699aa29afc98cc9467
Arm    B  d49ab91e2c7abf7d52f54d92c501644f310a72a4925507390d427eeba1cc931d
x86-64 A  2af1adf1c57212330244d4c40d9375ef35e2a21aa9742cfc6e5afc518c82ec47
x86-64 B  7d93cb327451d6b723cf456955e8ebe8950cf2a7638e766a6dc5bf0e3deca08c
```

## Checking Discounts in Blocks on Arm

The [current scan](../../../crates/device/src/returns/uniform.rs) requires a positive first discount for a constant column. It compares up to 64 more discounts at a time and stops after a block with a mismatch. The x86-64 results above cover the earlier prototypes.

Six fresh pairs per condition repeated the second comparison against A. Across V-trace and TD(λ), all 96 first-call and 96 reuse comparisons improved both median and P95. Median B/A ranged from 0.598 to 0.863 for first calls and from 0.288 to 0.618 for reuse. On mixed 512 × 512 inputs, the first-call ratio for two-plane returns was 1.012, down from 1.136 in the separate vector run. GAE still took 5.4% longer.

The largest regression prompted a separate check of three first calls at 512 × 512. Each cell gives the median ratio followed by the P95 ratio. The last three columns use eight new pairs each. AA and BB compare two workers running the same binary.

| Case | Inputs | Initial AB | Repeat AA | Repeat AB | Repeat BB |
|---|---|---:|---:|---:|---:|
| `gae.first` | Continuous | 0.999 / 0.995 | 1.019 / 1.010 | 1.016 / 1.010 | 1.010 / 1.013 |
| `edges2.first` | Continuous | 0.972 / 0.972 | 0.973 / 0.957 | 1.002 / 1.004 | 1.008 / 1.018 |
| `edges5.first` | Continuous | 1.235 / 1.205 | 1.015 / 1.023 | 1.014 / 1.011 | 0.999 / 0.992 |
| `gae.first` | Mixed | 1.054 / 1.043 | 0.972 / 0.970 | 1.016 / 1.014 | 0.975 / 0.984 |
| `edges2.first` | Mixed | 1.012 / 1.017 | 0.991 / 0.992 | 1.004 / 1.002 | 0.995 / 0.985 |
| `edges5.first` | Mixed | 0.998 / 1.014 | 1.012 / 1.027 | 0.993 / 1.008 | 0.987 / 0.980 |

Continuous five-plane returns slowed by 23.5% initially and 1.4% on repeat. Individual repeat ratios ranged from 0.679 to 1.527 for AA and 0.672 to 1.414 for BB. Five-plane inputs bypass the changed discount check. These data do not establish a repeatable penalty of the initial size.

In the [CSV](../../../crates/bench/measurements/index.md#returns-classification), `candidate=blocks` with `platform=aarch64` has 480 `fresh` rows and 144 `repeat` rows. The fresh run used the same options as `vector_edges`. For repeats, select the three cases above with `--shape 512 512 --fresh-pairs 8 --seconds-per-case 0.5`. Follow `libs` for the binaries. The `order` field records whether the before or after worker started first, even for identical libraries. The logs `oFix0849` and `oRep0851` identify the same Arm baseline as before and B with SHA-256 `d33c2cbf2d10d27a1c8ad4f2c6108e37f2ce7d036945f115d7d7429782200725`.

A separate [signed zero experiment](signed-zero.md) measured the cost of preserving the bootstrap sign at trace cuts.

## Checking Discounts in Blocks on x86-64

This test compares the full change in classification on x86-64. We built B first. For A, we restored the earlier versions of `crates/device/src/returns.rs` and `crates/device/src/returns/uniform.rs` in the same checkout. Both used the same arithmetic for general action returns.

On x86-64, six fresh pairs per condition ran the same ten cases at each of the four shapes. Each pair used the same seed and timed each worker 48 to 11,712 times per case. The workers shared logical CPU 2 on [HW7](../../../crates/bench/measurements/hardware.md). They used Python 3.13.13 and NumPy 2.5.5. The machine restarted between conditions. We discarded the interrupted mixed run and repeated it in full. Compare A and B within each condition. Changes between the two conditions also include the effects of the restart.

For each shape, take the median of its six B/A ratios. The ranges below span the four shapes. Losses count individual pairs in which B took longer, so a range entirely below one can still have losses. Each pair measured multiple shapes and cases. The counts describe the sample and do not represent independent trials.

| Inputs | Case | Median B/A | P95 B/A | Median Losses | P95 Losses |
|---|---|---:|---:|---:|---:|
| Continuous | `vtrace.first` | 0.876 to 0.946 | 0.912 to 0.962 | 2/24 | 2/24 |
| Continuous | `vtrace.ordinary` | 0.530 to 0.586 | 0.550 to 0.657 | 0/24 | 0/24 |
| Continuous | `td_lambda.first` | 0.903 to 0.995 | 0.912 to 1.015 | 2/24 | 8/24 |
| Continuous | `td_lambda.ordinary` | 0.531 to 0.643 | 0.595 to 0.684 | 0/24 | 0/24 |
| Continuous | `edges5.first` | 1.022 to 1.034 | 1.015 to 1.037 | 20/24 | 21/24 |
| Mixed | `vtrace.first` | 0.906 to 0.964 | 0.905 to 0.989 | 0/24 | 2/24 |
| Mixed | `vtrace.ordinary` | 0.526 to 0.621 | 0.604 to 0.706 | 0/24 | 0/24 |
| Mixed | `td_lambda.first` | 0.903 to 0.951 | 0.896 to 0.993 | 0/24 | 3/24 |
| Mixed | `td_lambda.ordinary` | 0.535 to 0.622 | 0.604 to 0.690 | 0/24 | 0/24 |
| Mixed | `edges5.first` | 1.027 to 1.037 | 1.011 to 1.053 | 22/24 | 21/24 |

Reusing the batch improved both statistics in every pair for V-trace and TD(λ). First calls show a smaller gain and occasional losses. At 256 × 128 with continuous input, the first TD(λ) call had a median ratio of 0.995 but a P95 ratio of 1.015. In mixed pair 5 at 512 × 512, just 48 calls per worker put P95 at the third slowest sample. Its ratio reached 1.341.

For the two-plane first call at 512 × 512 with mixed inputs, B/A was 1.001 / 0.997 for median and P95. B was slower in all six pairs on Retrace reuse at 257 × 7 in each condition. The median ratios were 1.013 for continuous inputs and 1.017 for mixed inputs.

For GAE with continuous input at 512 × 512, the first call had a median ratio of 1.009. The three pairs starting A first gave 1.268. The three starting B first gave 0.766. The worker that ran first had the lower median in all six pairs. The ratio near one masks this dependence on order.

With five input planes, the median B/A exceeded one at every shape in both launch orders. Taking the median across shapes within each pair also gave a loss in all six pairs per condition. Both versions skip the [constant discount check](../../../crates/device/src/returns/uniform.rs) here and use the [general scan](../../../crates/device/src/returns/columns.rs). The first call includes filling the planes, choosing a scan, and evaluating the returns. The timings alone cannot isolate the source of the difference.

### Which Losses Recurred

We repeated six cases in fresh process pairs after the restart. Each condition and library combination used eight pairs, four per launch order. AA and BB used the same extension in both processes. Each ratio column reports after divided by before for median time and P95. AB therefore gives B/A even when B launches first.

**Five input planes.** First calls took longer with B in 22 of 24 comparisons on continuous inputs and 23 of 24 on mixed inputs. The loss persisted on reuse, when neither worker had to build the batch or classify it. The table gives medians of eight ratios for `edges5.ordinary`. The last column gives the median of the eight paired differences in microseconds, subtracting A from B.

| Inputs | Steps × Lanes | AA | AB | BB | Difference |
|---|---:|---:|---:|---:|---:|
| Continuous | 256 × 128 | 1.001 / 1.002 | 1.046 / 1.042 | 0.999 / 1.001 | 9.27 |
| Continuous | 257 × 7 | 1.001 / 0.995 | 1.035 / 1.022 | 1.000 / 0.996 | 0.48 |
| Continuous | 512 × 512 | 1.001 / 1.003 | 1.076 / 1.088 | 1.004 / 1.005 | 101.00 |
| Mixed | 256 × 128 | 1.002 / 0.995 | 1.046 / 1.044 | 0.998 / 1.002 | 9.49 |
| Mixed | 257 × 7 | 1.001 / 0.997 | 1.037 / 1.015 | 1.000 / 1.000 | 0.50 |
| Mixed | 512 × 512 | 0.996 / 0.988 | 1.056 / 1.091 | 1.011 / 0.999 | 74.08 |

B had a higher P95 on reuse in all 24 comparisons per condition. Median time rose in all 24 on continuous inputs and 22 of 24 on mixed inputs. The median penalty ranged from 0.27 to 0.39 nanoseconds per value. A fixed cost per call alone cannot explain that scaling. The [compensated scan](../../../crates/device/src/returns/compensated.rs), which bypasses classification, had less consistent results. Its median AB ratio ranged from 0.995 to 1.077 on continuous inputs and 0.997 to 1.002 on mixed inputs.

**GAE.** For first calls at 512 × 512, the large split by launch order disappeared on continuous inputs and appeared on mixed inputs. Each cell gives medians over the four pairs in that order. With identical libraries, `AB` in the order column means the before worker ran first.

| Inputs | Order | AA | AB | BB |
|---|---|---:|---:|---:|
| Continuous | AB | 0.997 / 0.985 | 0.992 / 0.986 | 1.001 / 0.977 |
| Continuous | BA | 1.003 / 1.000 | 1.005 / 0.994 | 1.005 / 1.028 |
| Mixed | AB | 1.297 / 1.136 | 1.301 / 1.148 | 1.304 / 1.210 |
| Mixed | BA | 0.758 / 0.856 | 0.764 / 0.883 | 0.774 / 0.895 |

The first worker had the lower median in all 24 mixed pairs, including all 16 pairs running identical code. This explains why a large change in a single pair provides little evidence about GAE. The source of the order effect remains open.

**Other cases.** On Retrace reuse at 257 × 7, all eight AB pairs per condition still favored A. Median B/A was 1.011 on continuous inputs and 1.014 on mixed inputs. For the first TD(λ) call on continuous inputs at 256 × 128, the repeat ratios of 1.001 and 0.994 reversed the initial directions. The evidence there supports little difference.

### What the Binaries Show

The frozen five-plane path calls `TraceColumns::wide` for `f64`. Both binaries contained 8,246 instructions in that function. To compare the output of `objdump -d -C`, use offsets from the start of the function for local branches and names for direct calls. For references relative to the instruction pointer, number the distinct target addresses in order of first use. All offsets and normalized instructions matched. This comparison leaves the code layout, the contents at those addresses, and the calling code free to differ.

Both binaries also exposed work that a more general change could remove. In the [scan over rows](../../../crates/device/src/returns/columns.rs), the compiler emitted an integer division and a call to `try_map` for each row. The loop over lanes then checked the bounds of all five input slices at each value. Both versions paid these costs, so their presence alone cannot explain the difference between A and B.

### Reproduce the Comparison on x86-64

In the [CSV](../../../crates/bench/measurements/index.md#returns-classification), filter on `candidate=blocks` and `platform=x86_64`. The 480 `fresh` rows use the [second comparison](#reproduce-the-second-comparison) with `--cpu 2`. The 864 `repeat` rows use the command below. Both extensions had the same maximum absolute error in each row. The largest error was `3.55e-15`. These binaries predate the [correction for overflowing differences](../../../crates/device/src/returns/pair.rs). The logs `lx1048`, `lxMixed1054`, and `ltCxx1107` identify the same extensions by SHA-256.

```text
A  b3c41e91279b2def3932742dfeba5ffd718c6f01266b6a72c0ba5647e3aeb181
B  89d384088aaa9107521677bcd32fac4641c6bd2f1cd33fe5427d1faec32f5a87
```

Run the following command with the paths of the two extensions in `before` and `after`. Change the paths and the `--continuous` flag to repeat the recorded sequence of continuous AA, mixed BB, continuous AB, mixed AB, continuous BB, and mixed AA.

```sh
python3 crates/device/bench/scan_pairs.py --before "$before" --after "$after" \
  --cpu 2 --fresh-pairs 8 --seconds-per-case 0.5 --continuous \
  --shape 256 128 --shape 257 7 --shape 512 512 \
  --match '^(edges5\.(first|ordinary|compensated)|td_lambda\.first|retrace\.ordinary|gae\.first)$'
```

## Slicing the Columns Once per Row

The [general scan](../../../crates/device/src/returns/columns.rs) runs backward in time. Each row reads the return at the next time step in every lane. The same row index selects a range in each of five input columns. The new version reverses the rows before numbering them, then slices the columns explicitly. Both extensions in this comparison include the same fix for extreme values during cancellation. Use only the new A as the timing baseline for this change.

### Change in the Inner Loop

We inspected `TraceColumns::wide` for a frozen batch of `f64` values in the two x86-64 release binaries. For distinct predictions, the original loop called `try_map` and divided once per row. It checked each input slice again at every lane. The new row loop contains neither the call nor the division. It checks the five input ranges once per row. The compiler also emitted a loop over four lanes at a time with packed double operations, retaining a scalar path for the remainder and short rows. A single lane uses a separate [fixed-width scan](../../../crates/device/src/returns/columns/narrow.rs).

### Timings on `x86-64`

Each cell gives median B/A followed by P95 B/A, taking the median of eight fresh process pairs per input condition. A used the original loop. B used explicit slices. The two five-plane cases use the same inputs. Retrace can share the value and action prediction on live edges in this benchmark.

| Inputs | Steps × Lanes | Five Planes First | Five Planes Reuse | Retrace Reuse |
|---|---:|---:|---:|---:|
| Mixed | 256 × 128 | 0.839 / 0.866 | 0.795 / 0.738 | 0.975 / 0.988 |
| Mixed | 257 × 7 | 0.909 / 0.940 | 0.822 / 0.873 | 0.935 / 1.032 |
| Mixed | 512 × 512 | 0.854 / 0.912 | 0.748 / 0.769 | 1.014 / 1.023 |
| Mixed | 513 × 1 | 1.004 / 1.004 | 0.997 / 0.999 | 1.002 / 1.002 |
| Mixed | 257 × 127 | 0.851 / 0.858 | 0.731 / 0.744 | 0.962 / 0.969 |
| Continuous | 256 × 128 | 0.842 / 0.862 | 0.714 / 0.748 | 0.983 / 0.993 |
| Continuous | 257 × 7 | 0.915 / 0.945 | 0.827 / 0.889 | 0.945 / 1.087 |
| Continuous | 512 × 512 | 0.847 / 0.883 | 0.740 / 0.738 | 1.012 / 0.993 |
| Continuous | 513 × 1 | 0.999 / 1.002 | 0.998 / 0.998 | 1.002 / 1.008 |
| Continuous | 257 × 127 | 0.838 / 0.856 | 0.739 / 0.753 | 0.961 / 0.965 |

On multiple lanes, five-plane reuse improved both statistics in all 32 comparisons per condition. First calls improved P95 in all 32 per condition. The only slower median came from continuous pair 1 at 512 × 512, with B/A of 1.030. On a single trajectory, both statistics for five-plane first calls and reuse stayed within 0.5% of one after taking the median over pairs.

Retrace had a different result. At 257 × 7, 15 of 16 medians improved, but **all 16 P95 values rose**. The compiler changed the loop for shared predictions too. With seven lanes, the old loop could use four lanes at a time. The new loop uses its scalar path at that width. The timings do not isolate this change from the other effects of slicing.

Launch order still mattered. At 256 × 128 on mixed Retrace inputs, median B/A was 0.911 when A went first and 1.044 when B went first. Both orders favored B at 257 × 127 in both conditions.

### Timings on Arm

The same five shapes and seven cases ran on Arm, with eight fresh process pairs per condition. Each cell gives median B/A followed by P95 B/A, as on x86-64.

| Inputs | Steps × Lanes | Five Planes First | Five Planes Reuse | Retrace Reuse |
|---|---:|---:|---:|---:|
| Continuous | 256 × 128 | 1.012 / 1.016 | 0.887 / 0.902 | 1.074 / 1.065 |
| Continuous | 257 × 7 | 0.914 / 0.959 | 0.838 / 0.881 | 0.932 / 0.947 |
| Continuous | 512 × 512 | 1.034 / 1.038 | 0.946 / 0.870 | 1.038 / 0.973 |
| Continuous | 513 × 1 | 0.988 / 0.995 | 0.985 / 0.983 | 0.995 / 0.996 |
| Continuous | 257 × 127 | 0.956 / 0.953 | 0.897 / 0.905 | 0.989 / 0.989 |
| Mixed | 256 × 128 | 0.982 / 0.997 | 0.914 / 0.927 | 0.941 / 0.942 |
| Mixed | 257 × 7 | 0.922 / 0.952 | 0.837 / 0.895 | 0.934 / 0.961 |
| Mixed | 512 × 512 | 1.069 / 1.064 | 0.945 / 0.868 | 1.045 / 1.034 |
| Mixed | 513 × 1 | 1.012 / 1.017 | 0.997 / 1.043 | 0.997 / 1.009 |
| Mixed | 257 × 127 | 0.966 / 0.974 | 0.902 / 0.909 | 0.993 / 0.993 |

On multiple lanes, five-plane reuse improved both statistics in all 32 continuous comparisons and 31 of 32 mixed comparisons. First calls improved median time in only 20 of 32 per condition. At 512 × 512, B took longer on the first call in 13 of 16 pairs by median time. The individual ratios ran from 0.727 to 1.450. A single lane showed little consistent change. Reuse on a single mixed trajectory had a median ratio of 0.997 and a P95 ratio of 1.043.

Retrace at 257 × 7 improved both statistics in all 16 pairs on Arm. The higher P95 at this width appeared only on x86-64. At 512 × 512, the median rose in 15 of 16 pairs on Arm. The P95 rose in one of eight continuous pairs and seven of eight mixed pairs. At this larger shape, median B/A exceeded one on both platforms in both conditions. This makes large batches with shared predictions a useful test for the next change to the general scan.

### Controls for Slicing

These cases use other paths for the timed scan. The table shows the range over the ten combinations of shape and input condition on each platform. Each entry starts with eight pairs per combination.

| Platform | Case | Median B/A | P95 B/A |
|---|---|---:|---:|
| x86-64 | `edges2.ordinary` | 0.970 to 1.016 | 0.993 to 1.011 |
| x86-64 | `edges5.compensated` | 0.958 to 1.008 | 0.991 to 1.033 |
| x86-64 | `gae.first` | 0.982 to 1.011 | 0.973 to 1.009 |
| x86-64 | `td_lambda.first` | 1.002 to 1.016 | 0.997 to 1.029 |
| Arm | `edges2.ordinary` | 0.802 to 1.009 | 0.884 to 1.030 |
| Arm | `edges5.compensated` | 0.991 to 1.002 | 0.989 to 1.006 |
| Arm | `gae.first` | 0.973 to 1.054 | 0.979 to 1.042 |
| Arm | `td_lambda.first` | 0.965 to 1.016 | 0.966 to 1.025 |

On x86-64, median B/A for the first TD(λ) call exceeded one in all ten combinations. On Arm, repeated two-plane scans on continuous 256 × 128 inputs took 19.8% less time despite bypassing the changed loop. Neither comparison includes a same-binary control for these builds. These results leave room for effects of code layout and host variability.

### Reproduce the Comparison of Row Slices

The [CSV](../../../crates/bench/measurements/index.md#returns-classification) has 560 rows on each platform with `candidate=slices`. The maximum absolute errors matched within each pair and across platforms for each case and shape. The largest was `3.55e-15`.

For `platform=x86_64`, run the [driver](../../../crates/device/bench/scan_pairs.py) on logical CPU 2 with Python 3.13.13 and NumPy 2.5.5. Run mixed inputs first, then repeat with `--continuous`. For `platform=aarch64`, use Python 3.14.4, NumPy 2.3.5, and `--seconds-per-case 0.47`. Start with `--continuous`, then repeat without it.

```sh
python3 crates/device/bench/scan_pairs.py --before "$before" --after "$after" \
  --cpu 2 --fresh-pairs 8 --seconds-per-case 0.42 \
  --shape 256 128 --shape 257 7 --shape 512 512 --shape 513 1 --shape 257 127 \
  --match '^(edges5\.(first|ordinary|compensated)|edges2\.ordinary|td_lambda\.first|retrace\.ordinary|gae\.first)$'
```

The logs `ltCols1122` and `ltR1124` identify the x86-64 release binaries by SHA-256. The Arm runs used the binaries from `oCole1131` and settings from `oColR1131`.

```text
x86-64 A  fb8e7c94c2dcb8833010f101fd159f99fcbf60ab220cbe0d43e61cdbfbf3c739
x86-64 B  5d6e67ea370412c274279f39d80d64a5544af79a1dc6ad3584da5258abb4fbbf
Arm    A  5e465681194ea6ab7e94fbc10aeb04e624af25c08402b3caa9e6b52b54c4c445
Arm    B  dbfe66108a3b0021bcddb10be15317d916bebb1eab76275fe8d02f5dddc4fdea
```
