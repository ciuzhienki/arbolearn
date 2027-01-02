# A Second CPU Core Changed the Faster GPU Schedule

**Use the CPU allowance when planning an independent test.** On this card, keeping a wait after each inference wave won with one logical CPU available to the worker. Allowing a second core made the queue faster at both budgets. The benefit of that second core was large. The margin over a 10% saving against per-wave replay was small for batches.

## What Changed

The [first test](../resident/README.md) pinned all four schedules to one logical CPU. Here the [same executable](../../../../measurements/samples.md) (`claim.json`) ran in eight adjacent pairs, with the same commands in each pair. The [protocol](protocol.md) balanced launch order and the choice of single CPU. The two logical CPUs were on separate physical cores. Only the affinity allowance changed within the pair. All four schedules shared the same model, positions, and visit counts.

The [mean times](../../../../measurements/samples.md) (`timing.tsv`) below are milliseconds per request. **Wait** and **queue** both replay the same captured inference graph. Wait submits it with synchronization at each wave. Queue shares the search stream and uses two explicit waits per request. The last column divides queue time by wait time with both on two cores.

| Roots | Visits | Wait on One | Queue on One | Wait on Two | Queue on Two | Queue / Wait |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 32 | 6.691 | 13.668 | 6.521 | 5.614 | 0.861 |
| 1 | 128 | 26.449 | 47.907 | 25.742 | 21.988 | 0.854 |
| 32 | 32 | 9.379 | 14.967 | 9.200 | 8.270 | 0.899 |
| 32 | 128 | 37.384 | 50.042 | 37.039 | 33.135 | 0.895 |

The [mechanism test](../../../../measurements/samples.md) (`mechanism.tsv`) passed in all four cells. The second core reduced queue time by 33.8% to 58.9%. The corresponding reduction for wait was 0.9% to 2.7%. After subtracting root prediction and preparation, the queue's extra time per visit changed from 99 to 218 microseconds slower to 28 to 30 microseconds faster. All eight [pairs](../../../../measurements/samples.md) (`pairs.tsv`) in each cell showed the required narrowing. The [placement and order splits](../../../../measurements/samples.md) (`strata.tsv`) agreed in direction. Neither the root nor preparation time accounts for the change. Host prediction and eager execution changed little.

This result is consistent with competition for a CPU. The launch mask allows migration and can affect runtime choices. It does not identify a particular busy wait, worker thread, or driver call. See the [queue implementation](../../../../../burn/src/_residual/cuda/cache/resident/queue.rs) and [analysis rules](analysis.md).

## Limits and Cost

The [speed checks](../../../../measurements/samples.md) (`gates.tsv`) passed in 25 of 32 cells, with 12 pairs of budgets passing together. At 32 roots on two cores the queue to wait **median process ratios** were 0.899312 and 0.898308. In each cell four of eight processes were above 0.90. All 64 matched batch requests were faster. Omitting one process pair at a time moved the median above 0.90 in four of eight omissions at each budget. This last check is descriptive. It warns against promising a portable 10% reduction.

At 32 roots, queue on two cores returned about 3,870 and 966 decisions per second. The 95th percentile request times were 8.48 and 34.12 ms. Each comes from 32 observations of four distinct batches. Against the host schedule the total ratios were 0.499 and 0.510. Host used ordinary blocking predictions. A fair test of tree placement alone needs a host tree with graph replay too.

The eight [mixed processes](../../../../measurements/samples.md) (`runs.tsv`) on one CPU used 50.60 CPU seconds in 52.22 elapsed seconds. With two cores they used 59.22 CPU seconds in 50.11 elapsed seconds. These totals include setup, [warm-up](../../../../measurements/samples.md) (`startup.tsv`), all schedules, and output. Board utilization averaged 25.83% and 26.25% over 491 and 472 samples. Both series reached 188 MiB. The audit reached 196 MiB. These figures cannot assign power, memory, or CPU seconds to the queue alone.

Across 1,536 timed requests and 256 warm requests all six report columns matched the corresponding audit. The [audit](../../../../measurements/samples.md) (`agreement.tsv`) included 96 requests with a second traced pass. Actions, visits, and recorded trajectories agreed across modes. So did the overlapping single and batched decisions. The three device modes agreed on real outputs at the same shape. Changing batch size or moving tree arithmetic to the CPU can change real values. Timed calls have no trajectory log.

At one root all eight previously seen positions gave optimal moves. The 128 batched positions gave 101 and 105 optimal moves, with 16 and 13 severe losses. These overlapping development positions test execution consistency. They give no new generalization evidence. A separate implementation reconstructed all 4,442 fields of the eight original tables.

## Reproduce

Use `scripts/test/compute affinity` for offline review. It verifies the complete registered schedule, raw records, and [startup digest](startup.sha256) before comparing summaries. For a new run provide the three verified inputs from the archive, the [original build environment](../resident/README.md#reproduce), and three separate physical cores. Keep the card idle. The third core is for the sampler.

```bash
set -euo pipefail
q=crates/bench/compare/compute/parallel/affinity
r=crates/bench/compare/compute/parallel/resident
mkdir -p archives/lab
w=$(mktemp -d "$PWD/archives/lab/affinity.XXXXXXXX")
export CARGO_TARGET_DIR="$w/target" CUDARC_CUDA_VERSION=12080 CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16
export RAYON_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
read -r a b sensor < <(python3 -BS - <<'PY'
import os
from pathlib import Path
selected = {}
for i in sorted(os.sched_getaffinity(0)):
    root = Path(f"/sys/devices/system/cpu/cpu{i}/topology")
    selected.setdefault((root / "thread_siblings_list").read_text(), i)
a, b, sensor = list(selected.values())[:3]
print(a, b, sensor)
PY
)
python3 -BS "$r/build.py" --work "$w/exe" --check
nice -n 10 python3 -BS "$q/acquire.py" repeat "$w/exe/worker" "$q/records/input" "$w/records" --cpus "$a" "$b" --sampler "$sensor"
python3 -BS "$q/review.py" --records "$w/records" --fresh --out "$w/tables"
python3 -BS "$q/../startup.py" "$q" "$w/tables" --export "$w/first"
```
