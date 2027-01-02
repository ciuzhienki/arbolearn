# Independent CPU Confirmation on Othello

## Decision

Should the [sparse menu change](../menus/menu.patch) enter the core CPU planner? Test the unchanged patch on a second architecture and a new workload. The main comparison is **64 distinct roots at two visits** (`su`). It isolates a potential gain without shared solves, shared starts, or a ranking index. Also require the repeated case (`sr`) at both budgets. A repeat alone cannot justify a general change.

Keep all [original screening rules](../menus/protocol.md#descriptive-screening-rules) on the 12 cells here. The candidate is eligible only if that screen passes and `su` at two visits qualifies. Any failed decision, report, stream, or registration check stops the trial. A failed control leaves confirmation unresolved. Report every observed direction including small losses. Eligibility means support for this implementation on the tested CPU workloads. The distinct test covers two or three placements in 65 slots with three empty squares and zero noise. A fixed saving of ten units meets a 10% target at cost 100 and misses at cost 400. Do not extrapolate to larger menus, middle games, or distinct roots with restrictions. A recommendation still needs an applicable mix of real requests. We have no deployment telemetry. Audit the shipped examples separately.

The [action check](../../../../../../src/rl/control.rs) rejects duplicates. [Slot validation](../../../../../device/src/planner/decisions.rs) checks membership before the new support count. [Table packing](../../../../../device/src/table/pack.rs) rejects invalid weights. The [prior iterator](../../../../../device/src/table/order.rs) reads every physical slot, including negative sentinels. Legal zeros still count. These invariants make equal counts sufficient for a validated subset.

## New Inputs

Draw eight independent 256-bit keys and publish their SHA-256 commitments before timing. Prefix each raw key with ASCII `portable/v1/`, hash it, and use that digest instead of the old key throughout the [order generator](../menus/cases.py). Both orders share the same requests and pattern. Four panels start with each order. Keep all panels.

[Generate](positions.py) positions from the standard opening. At every ply take the first 64 bits of SHA-256 of ASCII `portable/v1/{seed}/{serial}`, most significant byte first, modulo the number of moves in square order. Increment the serial from zero across attempted games including passes. Stop each game with three empty squares. Reject early endings, duplicates, and roots with fewer than two placements. The first root must have three moves and a complete reachable graph of at most 32 states. Add 63 distinct roots. All graphs include forced passes and terminate after two consecutive passes. The [Rust client](client.rs) rebuilds the full graph with [native rules](../../../src/othello/board.rs) and checks the independent graph size. The offline reader checks every root support fingerprint. All observed roots have placements, so the 64-bit fingerprint masks never encode the pass. The client rejects an observed pass before hashing. Descendants can use slot 64.

Use one physical slot per square and another for a pass (65 total). Weight a move by one plus its capture count, except that the lowest square of a three-move state gets a legal zero. Predict black's disc lead divided by 64, or its sign on termination. White gets the opposite. Use zero rewards, unit discounts, and the original deterministic double-precision planner configuration. Shuffle the supplied moves and assign a stream per lane as in the previous worker. Reuse each board set at both 2 and 32 visits.

| Case | Requests per Batch | Table | Restriction |
| --- | --- | --- | --- |
| `su` | 64 distinct | All roots and descendants | None |
| `sp` | 64 copies of the first root | Same as `su` | None |
| `sr` | Same as `sp` | Only the first graph | None |
| `zr` | Same as `sr` | First graph | Remove the zero in every lane |
| `qr` | Same as `sr` | First graph | Remove the highest square in every lane |
| `mr` | Same as `sr` | First graph | Remove the highest square only in the final lane |

The large graph has more states than requests. Both versions solve 64 roots there. Require `sp` and `sr` to produce identical reports and streams. In `sr` the candidate enables existing compression to one solve and gathers 64 reports. In `mr` a single exclusion prevents that compression. The two strict subsets test scan overhead without redundant exclusions. Report the [original logical counts](../menus/cases.py) for every case. The mix deliberately exercises paths and does not estimate their relative frequency.

## Execution and Accounting

Build the exact original and patched device images with [reversed physical crate identities](prepare.py) relative to the first screen. A is now `arbolearn_device`, B is `device_control`. Link the [same paired clock](../menus/worker.rs) and [adapter](../menus/adapter.rs) against them in both orders. This changes the compiler layout and processor together. It cannot isolate either effect. The eight panels reuse two builds. Stable controls cannot rule out a persistent bias from code layout. Run on AArch64 Linux, one logical CPU at nice level 15. Run the fixed [adversarial checks](../menus/prepare.md#functional-checks) first. Additionally use public seeds 0, 1, 11, and the largest unsigned 64-bit integer to check all 12 new cases against explicit exclusion lists in double precision, both ordinary and compensated single precision, and scalar replay. Keep these checks outside panel costs.

Bind both preflight orders, executable digests, input and output digests, and the preflight record digest before freezing source, binaries, and key commitments. Repeat the preflight verification before launch. Use the frozen source snapshot for review. Create the launch record exclusively before staging any timed jobs. Run two separate processes per panel in sequence. Preserve partial streams and stop on failure. No retry, deletion of observations, or timing-based stopping is allowed. Keep worker output privately and publish its digest. [Reconstruct](study.py) all requests and verify both programs, directions, host, raw records, and results before interpretation.

Time public `reanalyze` on identical inputs, including stream setup, planning, and full decision construction. Keep table and planner construction, comparisons, and result release outside clocks. First use pays for any lazy index on a new table within a running process. Follow the first pair with two reversed 18-call blocks exactly as in the [original protocol](../menus/protocol.md#correctness-and-clocks). Each library pays 19 timed calls per cell per process, including eight warm comparisons, eight controls, and two transitions. That gives 3,648 timed calls per library. Charge one more batch and 64 scalar replays per cell per process. Compare all output fields in memory by bits and both final random states. Use full panel pairs as the descriptive units.

## Reading the Screen

Use the [original exact fractions](../menus/results.py) for every threshold. Each source and order needs a control median in [0.95, 1.05] and six of eight panels within [0.8, 1.25]. Both warm B/A medians must be at most 1.05 and six panels at most 1.15 in both orders. Require the median first-use product at most 1.44. Gain needs a removed vector, stable controls, both safety checks, both warm medians at most 0.90, seven joint wins, and six joint ratios at most 0.95. Flag a slowdown with stable controls, both warm medians above 1.05, and six joint losses.

The paired product cancels a common multiplicative position penalty. A common additive delay can still bias it. For example, costs 10 and 13 with 20 added to the first position give a passing product of 1.43 despite an underlying squared ratio of 1.69. The ratio of totals is 1.15. The paired difference still shows a three-unit penalty. Also report the median of the paired first-time sums B/A and the median paired saving per call in nanoseconds for both first and warm use. Differences cancel a common additive delay. Passing first use cannot certify a penalty below 20%. These diagnostics do not replace the registered gate. Report no significance level.
