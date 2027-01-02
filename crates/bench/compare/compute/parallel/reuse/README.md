# When Four Policies Can Share Action Scores

**Cache the model first.** Four policies can all use one [packed graph](../factor/README.md). A second saving is possible when a backward pass can certify equal continuation values. In this [one-thread comparison](protocol.md), the simple suffix rule passed both controls in six of 15 settings. The extra runtime equality test passed in none. Retain the existing single-policy path for clients that need only one result.

## Paired Latency

The table shows the median of 24 paired ratios of serial time to static time. Both methods reuse one model and graph. Values above one favor static. Bold cells passed the screen against both serial and a joint traversal that shares no scores. The latter controls for the change of loop order.

| Dispatch Case | Graph and Buffers Ready | Distances Ready | Only Street Costs Ready |
| --- | ---: | ---: | ---: |
| Local | 0.988 | 0.993 | 0.999 |
| Fleet | **1.109** | 1.073 | 1.037 |
| Last period | **1.368** | **1.241** | 1.079 |
| Forced depot return | **1.368** | **1.234** | 1.087 |
| Mixed returns | **1.106** | 1.071 | 1.024 |

All 5,976 timed requests matched separate calls bit for bit. This checks the shared implementation against the original solver. Both use the same arithmetic. The [60 comparisons](../../../../measurements/samples.md) (`ratios.tsv`) report the paired median and the fourth and 21st order statistics. The last column repeats the joint decision for each pair of controls. The observed median had to reach 1.05 and the lower endpoint had to exceed one against each. The intervals are descriptive because grid revisions overlap and clock noise can persist. The screen does not establish a population gain of 5%.

With one fleet graph ready, [median times](../../../../measurements/samples.md) (`latency.tsv`) were 0.501, 0.485, 0.582, and 2.992 ms for prior, maximum, forward KL, and reverse KL alone. Four calls took 4.559 ms and static took 4.182 ms. The ratio of those medians differs from the paired median. With distances ready, packing four times from the same rows took 10.473 ms including solves. Packing once and making four separate calls took 6.454 ms. Repeated packing is avoidable in the baseline.

The 90th percentile for warm mixed requests rose from 2.473 ms for serial to 2.737 ms for static despite the median improvement. For fleet starting from distances, the ratio against the joint control had a lower endpoint of 0.981. No street case passed both controls. Preparing routes from street costs alone took a median of about 3 ms for 64 hubs.

## Reach and Cost

In fleet, static shared 32,768 out of 98,304 outcomes, avoiding one quarter of the outcome evaluations across four traversals. The forward and reverse policy calculations still ran. Even with all scores shared in the last period, the observed warm ratio was 1.368. A fourfold reduction in outcome work applies only to that part of the calculation.

The [work table](../../../../measurements/samples.md) (`costs.tsv`) separates graph storage, phase timings, shared outcomes, and successor probes. The extra test found no further reusable scores in local or fleet. In mixed it checked 17,088 successor tuples and shared 12,800 more outcomes on every revision. Its warm ratio against static was 1.064 with endpoints 0.988 and 1.117. A static mask per state could also identify the forced returns. This experiment gives no reason to require runtime checks for that pattern.

For fleet, rows occupied 3,350,568 logical bytes. The graph used 3,448,888 bytes and four outputs used another 811,008 bytes. Both serial and joint calls retained those outputs. During packing, input rows and the graph can coexist. The [median peak resident readings](../../../../measurements/samples.md) (`memory.tsv`) for fleet with distances ready were 9,464 KiB for both serial and static, and 10,184 KiB for repeated packing. These whole-process readings include staging and allocator behavior.

The fixed dispatch model exposes all transitions. A policy that changes subsequent sampling can require a different graph. No adaptive search, training, accelerator, or policy quality claim follows from these timings.

## Reproduction

One Linux x86-64 machine ran the first complete batch with [HW4](../../../../measurements/hardware.md), logical CPU 4, niceness 15, Rust 1.101.0, and Python 3.15.3. The timing process took 11.713 s and the separate peak measurements took 1.644 s. The earlier four-case pilot used revision 24 before the mixed case and the arithmetic update. Its results are excluded.

Use `scripts/test/compute reuse` with the matching `compute-reuse` archive. The [reader](review.py) verifies the registered inputs, schedule, counts, and four summaries. For a fresh Linux run from the repository root, use Python 3.11 or later and Rust 1.101.0. The commands for `test_review.py` and `build.py --test` check synthetic inputs offline. A fresh measurement writes separate summaries because timings vary.

```bash
set -euo pipefail
g=crates/bench/compare/compute/parallel/reuse
mkdir -p archives/lab
w=$(mktemp -d "$PWD/archives/lab/reuse-repeat.XXXXXXXX")
slot=$(python3 -BS -c 'import os; print(min(os.sched_getaffinity(0)))')
python3 -BS "$g/test_review.py"
python3 -BS "$g/build.py" "$w/build" --test
nice -n 15 taskset -c "$slot" python3 -BS "$g/run.py" --work "$w/build" --records "$w/records"
(
  cd "$g"
  python3 -BS - "$w" <<'PY'
import sys
from pathlib import Path
import review

work = Path(sys.argv[1])
for name, data in review.review(work / "records").items():
    (work / name).write_bytes(data)
PY
)
```
