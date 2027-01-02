# Resident Worker Protocol

Use the [frozen inputs](../endplay/training/README.md#verify-the-inputs).
Verify both digests before launch. The [worker](worker.rs) checks lengths
and board structure. It reads all 256 development boards in file order.
Only the last 128 (dev-b) can enter a request. They have 14 empty squares
and at least two legal placements. They have appeared in earlier evaluations.

## Invocation

Use `worker winograd final.f32 development.txt` for the primary run.
The first argument selects the process-wide [arithmetic](../../../../../burn/src/_residual/cuda.rs).
Both `cuda` and `winograd` request cuDNN FMA math. The former uses the
ordinary inference plan with adjacent channels. The latter uses channel
planes and Winograd hidden convolutions. Compare schedules within one
process and arithmetic choice. Different transforms can change close decisions.

Send one ASCII line per request in the order `ID MODE BUDGET START N AUDIT`.
Use an identifier without whitespace, 32 or 128 visits, zero-based start,
one or 32 consecutive boards, and `true` or `false`. Require
`128 <= START` and `START + N <= 256`. Any error stops the process.

```text
b1 capture 32 128 32 false
b2 queue 32 128 32 true
```

All schedules predict roots on the GPU through a blocking host call.
Each request creates a fresh f32 batched search. T16 uses sequential
halving with up to 16 candidates, tracking, standardized scores, zero
Gumbel noise, both seeds zero, unit trace decay and discount, and zero
rewards. Single-action search and reconsideration are off. Depth and
root scale are uncapped. States carry exact bitboards. Model predictions
have 65 logits and a mover value. The transition boundary uses f64.
Mask illegal slots before exponentiation. Convert the value to fixed
Black and White coordinates, using the exact result after elimination,
a full board, or two consecutive passes.

| Mode | Expansion Schedule |
| --- | --- |
| `host` | The CPU advances trees and plays moves. Each blocking prediction sends 128 floats per row and returns 66. |
| `eager` | The GPU advances trees, plays moves and runs prepared inference with a wait each wave. |
| `capture` | The GPU replays a captured inference graph with a wait each wave. |
| `queue` | The same graph runs on the tree stream through one [queue scope](../../../../../burn/src/_residual/cuda/cache/resident/queue.rs), including the completion check. |

The three resident paths share the [expansion kernels](../../../../../burn/examples/othello/training/resident/kernel.rs).
Only inference is captured. Comparing `capture` to `queue` measures
the combined changes to submission, stream choice, and synchronization.
Host results can also differ through rounding, reductions, and evaluation of `exp`.
The older [endplay protocol](../endplay/protocol.md) uses different
precision and prediction accounting.

## Replies

Read one JSON line at startup and one per request. These examples show
selected fields with illustrative numbers.

```json
{"type":"READY","math":"winograd","roots":256,"load_ns":100,"setup_ns":1010}
{"type":"R","id":"b2","mode":"queue","start":128,"n":32,"budget":32,"audit":true,"ns":900,"root_ns":10,"prepare_ns":20,"host_tail_ns":0,"host_tail_waves":0,"waves":33,"physical":1056,"logical":1050,"terminal":8,"padding":6}
```

`setup_ns` starts after reading and parsing both files. It includes
`load_ns` for loading the model and initializing CUDA libraries. Each
entry of `plans`, in order `n=1,32`, reports `predict_ns` for a blocking
first zero-input prediction, `prepare_ns` for both resident plans, and
`capture_ns` for graph warm-up and capture. The two plans retain separate
buffers. `eager_bytes` and `inference_bytes` count their respective data
grids and convolution workspace. Capture and queue share one plan.
Weights, driver allocations, graph metadata, and the separate host prediction
cache are outside these byte counts.

For each `R`, elapsed host time `ns` starts with root encoding and includes
`root_ns` through root prediction and decoding. Next, `prepare_ns` covers
request setup and conversion to f32. Resident runs also include root
upload and fresh tree preparation. Asynchronous work may cross that
boundary. First calls can pay for CubeCL compilation and allocation.
Separate warm-up by mode, shape, and budget. Timing ends after all six
columns reach the host, any queue scope closes, and the host completes
any required padding. It includes cleanup inside the search call.
Later resource release, workspace queries, response checks, audit,
and JSON I/O fall outside the interval.
Resident `tree_bytes` is part of [`workspace_bytes`](../../../../../device/src/cuda/batched/storage.rs).
Both are null on the host.

[Columns](../../../../../device/src/results.rs) are flat in row-major order.
`action` has shape `[n]`, `visits` and `improved` have shape `[n,65]`,
`value` (root) and `policy_value` (policy expectation) have shape `[n,2]`,
and `qvalues` has shape `[n,65,2]`. Slot 64 is a pass.

## Work and Audit

`waves` counts successful prediction submissions, including the root.
Every wave evaluates `n` rows, including terminal children and zero-filled
inactive rows. The host adds empty waves if all trees finish early.
Require `waves = budget + 1` and `physical = n * waves` per run.

`host_tail_waves` counts whole predictions added after host search
returns. Their elapsed time `host_tail_ns` is part of `ns`. Both fields
are integers and equal zero for resident modes or a host request with
no added waves. Subtracting `host_tail_ns` leaves the time spent on
partly active waves intact. The experiment holds physical prediction
work fixed. A host scheduler that compacts rows has a different cost.

With `audit=true`, a [trace](trace.rs) repeats the request outside the timer.
This doubles prediction work for that line. All six columns must compare
equal to the first run. Only the repeat has observed expansion events.
Equal columns alone cannot establish identical paths.

During the device replay, one kernel records the raw mover value per row
and another records both states and the actual transition reply after
decoding. Both run outside the graph. Two buffers return to the host
after search. The temporary reply buffer uses 72 f64 entries per row
per expansion wave. The worker checks the actor, unit discount, zero
rewards, both values in fixed player order, and the legal mask against
the replayed board. The mover value must be finite and in `[-1,1]`.
The board determines exact terminal values. Legal priors may have zero
weight. Illegal slots must retain the [initial marker](../../../../../device/src/kernel/model/round.rs)
`-1`. Padding retains zero states, rewards, values, and discount,
an actor of `u32::MAX`, and all 65 markers. Any mismatch stops the worker.
This check covers the mask and leaves the individual legal weights
and policy logits unverified. The temporary buffer stays out of JSON.

`trace[wave][row]` covers the `budget` waves after the root. Each entry is
null for padding or `[visit, action, own, opp, tag, terminal]` for an
expansion. Parse the parent bitboards as exact unsigned 64-bit integers.
`tag = player + 2 * passes`. CPU replay determines the child's terminal
flag. The zero-based visit can skip known leaves. Compare the six
columns and full traces across resident schedules. For the host
comparison, match active events by `(row, visit)` and report missing
events alongside any differences in actions, visits, and scores.

`logical` counts roots plus expansions. `terminal` counts newly expanded
terminal children. `logical - terminal` counts rows using model estimates.
`padding = physical - logical`. Without audit, `trace`, `logical`, `terminal`
and `padding` are null.
