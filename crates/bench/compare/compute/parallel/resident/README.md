# GPU Inference Inside a Resident Tree

**Advance graph replay to an independent workload. Keep the per-wave wait with one logical CPU for now.** Replaying just the inference graph saved 44.2% to 57.5% of total warm request time on this card. All six report columns and every observed expansion agreed with eager inference. Moving the replay onto the tree stream and removing most explicit waits increased time in all four cells.

## The Three Comparisons

The [protocol](protocol.md) fixes the same trained residual network, Winograd arithmetic, T16 search, 128 Othello development positions, and logical and executed network work. All four [schedules](schema.md) include the root, tree setup, and final report readback. The worker had one logical CPU. In particular, a second host thread would share the same CPU. Both the choice of stream and the way the host submits work change with the queue.

Each entry in the four middle columns is mean milliseconds per request. The ratios compare sums over the eight processes. A batch contains 32 decisions. Each process saw the same 128 positions once per schedule, budget, and service, giving 128 single calls or four batch calls. The services share positions.

| Roots | Visits | Host | Eager | Capture | Queue | Capture / Eager | Queue / Capture | Queue / Host |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 32 | 13.023 | 15.678 | 6.682 | 13.288 | 0.426 | 1.989 | 1.020 |
| 1 | 128 | 49.899 | 61.984 | 26.320 | 49.115 | 0.425 | 1.866 | 0.984 |
| 32 | 32 | 16.332 | 16.747 | 9.353 | 14.279 | 0.558 | 1.527 | 0.874 |
| 32 | 128 | 66.290 | 67.416 | 37.616 | 50.106 | 0.558 | 1.332 | 0.756 |

The [decision checks](../../../../measurements/samples.md) (`gates.tsv`) require both budgets for a service. Only capture against eager qualified for either service. All four [aggregate ratios](../../../../measurements/samples.md) (`decomposition.tsv`) are below 0.56 for that contrast. Against the host, the queue qualified only at 32 roots and 128 visits. At 32 roots and 32 visits, its median of [process ratios](../../../../measurements/samples.md) (`pairs.tsv`) was 0.9098, above 0.90. There were no whole waves of host padding to subtract. A faster average alone does not pass the screen.

Capture used 51% to 57.3% of host time, a descriptive comparison outside the three original gates. The host used blocking predictions without graph replay. This comparison cannot determine where to place the tree with identical inference submission. Test graph replay on the host tree too.

The [throughput and tail measurements](../../../../measurements/samples.md) (`timing.tsv`) give 150 and 38 decisions per second for capture at one root, or 3,422 and 851 at 32 roots. Capture processed about 109,489 and 108,891 expansions per second in batches. The corresponding request times at the 95th percentile were 9.90 and 39.49 ms. Each is the second largest of 32 observations of just four distinct batches. The queue cut the explicit waits from 33 or 129 to two. These counts exclude any internal driver waits. This contrast cannot isolate the cost of synchronization.

## Decisions and Work

Every schedule [found](../../../../measurements/samples.md) (`quality.tsv`) an optimal action on 101 of 128 positions at 32 visits and 105 at 128 visits. Mean win, draw, or loss scores rose from 0.6172 to 0.6719. Severe errors fell from 16 to 13. The largest loss was two units. All 128 positions had an optimal action in the candidate set under both budgets. No new validation or blind positions entered this execution study.

The [audit](../../../../measurements/samples.md) (`agreement.tsv`) found no changes to actions, visits, or expansion traces within a service. A [change of batch size](../../../../measurements/samples.md) (`shapes.tsv`) also preserved these fields. Real outputs can differ between the CPU and GPU trees and between batch sizes. The largest absolute difference over these comparisons was below 0.000001. The [board replay](transition.py) checks reachability, legal moves, rewards, and perspective. It cannot identify a unique parent at every transposition or observe every network intermediate.

All rows were active. There were zero terminal expansions. Including the root, each schedule processed 4,224 and 16,512 network rows per service and process at the two budgets. The 8,448 timed requests used 1,327,104 rows. The 128 warm requests, 1,056 audit requests with replay and earlier engineering check add 171,072, 331,776 and 42,768 rows respectively.

## First Use and Verification

The first complete resident request took 2.05 to 3.02 seconds per process. Different schedules went first. The [startup summary](../../../../measurements/samples.md) (`startup.tsv`) groups calls by condition. A [digest](startup.sha256) binds the individual observations reconstructed from the archive. Charge this separately from the [inference plans](../../../../measurements/samples.md) (`plans.tsv`). The single-root plan was ready before preparation of the 32-root plan. At the observed warm savings, graph creation alone recovers in one request. Counting both plans and graph creation gives upper estimates of 6, 2, 1 and 1 requests in table order for these preparation costs alone. The column `recovery_bound_requests` excludes first use, process startup, weights, compilation, and model loading.

Across 2,634 [samples](../../../../measurements/samples.md) (`runs.tsv`) in the eight timing processes, [HW4](../../../../measurements/hardware.md) averaged 38.24% utilization and reached 188 MiB of sampled memory use. The audit separately reached 196 MiB. These whole-board samples mix schedules and can miss peaks. The largest reported search workspace was 2,534,976 bytes, including 2,361,216 tree bytes. Each inference plan for 32 roots retained another 4,047,616 bytes. The worker held several plans at once.

The first run stopped after the audit when the reader required one size across different inputs. The [amendment](amendment.md) preserves the failed run and its source digests. For every one of 264 matching inputs the three device schedules agreed on storage. The same completed audit and committed schedule preceded all eight timing processes. A separate calculation from raw timestamps matched all seven timing and cost tables, including the twelve speed decisions. A second implementation reconstructed the other three tables from the archived requests and earlier exact labels. It also checked all six returned columns against the audit for each timed and warm request. Only the audit captured trajectories.

## Reproduce

Run `scripts/test/compute resident` in a matching archive checkout. The CPU review needs Python 3.11 or newer. The [tests](test_service.py) also work without recorded data. For a fresh run use the CUDA build environment of [endplay](../endplay/README.md), Rust 1.101.0, GNU time, and two available physical cores. Keep the GPU idle. The input directory contains the three verified files. A new capture repeats the audit and timings with the corrected reader. It never overwrites the registered summaries.

```bash
set -euo pipefail
r=crates/bench/compare/compute/parallel/resident
mkdir -p archives/lab
w=$(mktemp -d "$PWD/archives/lab/resident.XXXXXXXX")
export CARGO_TARGET_DIR="$w/target" CUDARC_CUDA_VERSION=12080 CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16
export RAYON_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
read -r cpu sampler < <(python3 -BS - <<'PY'
import os
from pathlib import Path
allowed = sorted(os.sched_getaffinity(0))
def group(cpu):
    return Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list").read_text()
print(allowed[0], next(c for c in allowed if group(c) != group(allowed[0])))
PY
)
python3 -BS "$r/build.py" --work "$w/exe" --check
taskset -c "$cpu" python3 -BS "$r/capture.py" replay "$w/exe/worker" "$r/records/initial/input" "$w/replay" --sampler "$sampler"
python3 -BS "$r/review.py" --records "$w/replay" --fresh --out "$w/tables"
```
