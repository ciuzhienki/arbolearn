# Can a complete run of predictions pay for graph capture?

## Question and scope

A caller has already used a frozen Othello model at one and 32 rows. Is it faster to switch to graph replay for a run of consecutive requests, including setup and closing the run? The [earlier estimate](../hostgraph/README.md) used interleaved timings and charged startup calls separately. Here both the switch and its consequences are inside the clock. These are public development cases. They do not test playing strength, other hardware, unseen games, unknown shapes or an automatic decision to switch.

Use the [same 6801 weights and public 256 roots](../endplay/training/README.md) and identical [CPU encoding](../hostgraph/design.py). No new training or search. Use the same [HW4](../../../../measurements/hardware.md) GPU, arithmetic modes, library snapshot and entry libraries as hostgraph. Preserve the [environment and failure controls](../hostgraph/amendment.md). Require two distinct physical CPU cores, one for the worker and one for the board sampler, and exclusive device access. Records contain no model or feature files.

## Sessions

Use one fresh process per case, restart and arithmetic mode, for 64 processes. Pair modes within a case, running FMA first on even restarts and Winograd first on odd ones. Each process therefore pays for the first graph recording on its own model. Each worker constructs one model, then warms ordinary direct prediction at one and 32 rows in that order. Record these three costs separately. Keep its cached plans and shared maximum storage for the whole process, including while other routes run. Direct is the current blocking host API. It already caches up to 128 shape descriptors.

Within one matched case each route handles the entire same sequence before changing routes. Every candidate starts with an empty private cache. Check host compute process counts before collection, after each worker and at the end, outside the session clocks.

| ID | Route | Behavior |
| --- | --- | --- |
| 0 | direct | Call the existing `CudaResidual::predict`. |
| 1 | eager | Reserve an exact [host batch](../hostgraph/hostgraph.rs) per encountered shape. Submit every operation individually. |
| 2 | graph | Serve the first request at each shape eagerly. At its second use, record the warmed batch before serving that request by replay. Retain at most two shapes. |
| 3 | single | Apply the same graph policy with one slot, dropping the previous shape on a miss. Strict alternation always misses, so this route never captures. |

Use [the registered schedule](plan.py) with SHA-256 `34b5860112ae8ac3f951d3f8cce7ca83b78eb1924719d7ad92ccccd9cc3960b5`. Fixed shapes use separate runs of 32 and 128 requests at one row (`one32`, `one128`) and 32 rows (`many32`, `many128`). Restarts zero through five cover each of the six permutations of the first three routes once per case. Rotate the list of four fixed cases and one alternating case left by the restart index modulo five. Restarts six and seven run only the alternating case.

The alternating case uses 128 requests, starting with one row on the first four restarts and 32 rows on the last four. Use order 0, 1, 3, 2 with the restart added modulo four to each route. Within each starting direction every route occupies each slot once, and each directed adjacent pair occurs once. Interpret the single-slot results as a stress case for repeated eviction. They say little about irregular streams with long runs of one shape.

One-row requests use a permutation without replacement. Every eight 32-row requests cover all 256 roots. Root i stays in slot i modulo 32 within those batches, with changing neighbors. The order of the eight choices for each slot and cycle is set by sorting public SHA-256 keys for that restart and case. Both modes receive identical requests. Generate the host inputs once per case outside the route clocks. No padding or extra warm-up requests. These 208 consecutive runs contain 19,712 predictions and 325,248 rows, plus 128 initial direct calls on 2,112 rows. Each row transfers 512 input bytes and returns 264 output bytes.

## Costs and checks

The [worker](worker.rs) starts the session clock before reserving the delivery vector. Charge all private reservations and releases, pruning, cache lookups, input packing, transfers, capture, inference, checks in each predictor, host value conversion and the same copy of each returned vector into the delivery vector. Drop each returned vector before recording that request's completion time. Each session ends after dropping the private batches and waiting on the model stream. Keep the delivery vector for verification outside the session. The common clock reads cost time in every route. Model teardown and result writing appear in process overhead.

Record every cumulative completion time. A prefix ends at delivery and omits future cleanup. Each 32-request closed session therefore has its own clock and sequence, independent of the first 32 calls of a longer run. Record the final wait and cleanup as the difference between the closed time and the last return. Count allocations, captures and actual replays. Expect 31 or 127 replays in fixed graph runs and 126 for alternating graph runs. A single slot reserves 128 times, with 127 replacements.

Check all 65 unmasked logits, including illegal moves and pass, for finiteness and bit equality. No legal-mask rule restricts raw logits. Check the final value for both properties and require its magnitude to be at most one. Require identical bits for every occurrence of a board at the same batch size and arithmetic mode across routes, positions in the sequence and restarts. Retain one vector per such board, shape and process. Check the independent binary64 output on the first two panel boards whenever present, with maximum absolute error strictly below 2 × 10⁻⁵. Require unchanged convolution algorithms and workspace sizes for each shape within a mode. Check that direct storage still holds capacity 32 and the maximum of both workspace sizes. Record logical device buffer bytes, including features, both hidden grids, scores, any zero bias and convolution scratch. Count the direct allocation separately, add both private allocations when two slots coexist and use the larger allocation for one slot. Exclude graph metadata, library allocations and allocator pools. Sample board-wide readings around 100 ms. A sampled board peak does not measure an individual session's memory.

## Decision before collection

Use one registered attempt. A worker failure, nonpositive duration, missing or reordered request, wrong operation counts, inconsistent output, unresolved source change, nonexclusive endpoint or incomplete verification stops the screen. Preserve available records including failures. Sensor gaps stay visible and carry no inference about energy. Later repeats need a new directory, fresh label and matching build receipt. All timing summaries use paired sessions from the same processes. The schedule and input hashes are public. Disclosure of every attempt remains the operator's responsibility.

For each math mode and workload, require graph to beat **both** direct and eager under all four conditions.

1. Its pooled closed time is at most 90% of baseline.
2. The median paired ratio of closed times is at most 0.90.
3. It finishes faster in every matched process.
4. Removing any one process leaves a pooled ratio of at most 0.95.

The fixed cases are primary. A broad follow-up at a given length requires all four fixed cells at that length to pass. Assess alternation separately. A positive result supports a follow-up on that known lifetime, with no presumption of production readiness. The single-slot control and eager versus direct are diagnostic.

Report nearest-rank per-request medians and p95, paired slowdowns, excess delay and a latency warning when p95 rises by more than 5% or more than 10% of requests lose by over 5%. Such a warning precludes a latency recommendation even if the closed-time screen passes. Report ratios of open prefixes at powers of two and the earliest return after which the candidate stays ahead in every process through the last return. The latter is unavailable if any last return fails to lead. Prefixes and repeated observations share input data and machines. They are descriptive.
