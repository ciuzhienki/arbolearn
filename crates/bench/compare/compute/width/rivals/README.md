# When a Sweep Bound Repays Its Cost

**Keep the original general solver.** The [candidate](production.patch) preserved every measured solution and reduced elapsed solver time on the fitted lake and inventory tasks. The timing covers neither extra memory capacity nor construction of the early-convergence workloads. The larger periodic inventory model missed the [required speedup](protocol.md), and early convergence on that model cost materially more. This tests one proposed implementation of synchronous value iteration. It makes no change to search policies or their quality.

## Timing and Work

Each cell shows a median paired time ratio, candidate over the mean of two original timings, with simultaneous bounds in brackets. Values below one favor the candidate. The last column pools both panels and counts every outcome read for scoring or inspection once per encounter, divided by the original score reads. This counts work with no conversion to time.

| Workload | Panel A | Panel B | Relative Reads |
|---|---|---|---:|
| Lake, fitted | 0.377 [0.367, 0.393] | 0.369 [0.354, 0.378] | 36.04% |
| Inventory, fitted | 0.067 [0.064, 0.072] | 0.068 [0.065, 0.073] | 6.25% |
| Dispatch, fitted | 0.954 [0.923, 0.968] | 0.960 [0.944, 0.978] | 114.41% |
| Fitted inventory, early convergence | 1.104 [1.091, 1.120] | 1.103 [1.085, 1.125] | 150.00% |
| Periodic inventory, limit 32 | 0.962 [0.944, 0.996] | 0.971 [0.938, 0.988] | 97.22% |
| Periodic inventory, early convergence | 1.184 [1.147, 1.230] | 1.165 [1.141, 1.220] | 150.00% |
| Complete ties | 0.731 [0.723, 0.740] | 0.720 [0.694, 0.729] | 100.38% |
| Extreme dominated reward | 0.965 [0.957, 0.975] | 0.961 [0.957, 0.969] | 100.40% |
| Fitted inventory, limit two | 1.029 [1.016, 1.051] | 1.040 [1.020, 1.053] | 100.00% |

The lake and ordinary inventory tasks also cleared the 0.90 upper limit against the candidate with score skipping disabled. Their median ratios were 0.402 and 0.403 for the lake and 0.070 and 0.071 for inventory. All successive blocks of eight favored skipping in those four cells. On periodic inventory, the ratios against this control were 0.949 [0.931, 0.966] and 0.956 [0.921, 0.972]. Both sets of intervals lie below one but above the target. The comparison with skipping disabled is consistent with a small saving in this build. Its additional Boolean check and different compiled layout still limit attribution. The solver scored over 94% of the original outcomes before inspection on this larger task. It reached the update cap. A longer run could give a different tradeoff.

- **Early convergence** left no chance to skip. Both methods scored every action twice, and the candidate also inspected the entire model once. Both periodic intervals exceeded the 1.10 downside limit. Of 64 paired groups, 58 slowed down by at least 10%. The worst ratio was 1.426 in panel A, group 17. On fitted inventory 39 of 64 groups slowed down by at least 10%, yet both intervals straddled the limit. The [work table](../../../../measurements/samples.md) (`work.tsv`) charges the 3,575,808 extra action scores used to set these tolerances separately. They construct the benchmark outside the solver clock.
- **Complete ties and the dominated reward** saved no score calls. The full-scan control with the same bound machinery gave similar clocks. Faster runs here cannot be attributed to skipping. The dominated action changed neither values nor actions relative to an ordinary physical inventory model. The single large reward enlarged the global rounding allowance. Limit two bypassed the bound altogether, yet the candidate build ran 3% to 4% slower. This shows the scale of a difference possible without skipping. The duplicate original timings cannot detect such effects across builds. A different workload can have a different effect, so subtracting a fixed correction would be unjustified.
- **Dispatch** used fewer scores but more total reads. The source of its 4% to 5% reduction in solver time is unresolved. The small changes for dispatch and periodic inventory are comparable in size to the difference at limit two. The [previous study](../sweeps/README.md) includes a separate topological baseline for this acyclic case.

[Timing](../../../../measurements/samples.md) (`timing.tsv`) includes all 54 simultaneous comparisons, the worst groups, and the block diagnostics. [Work](../../../../measurements/samples.md) (`work.tsv`) gives median microseconds per solve for each method, pooled counts for one logical solve per group, and the additional array payload per solve. The bound requests 16 bytes per state on this platform, including terminal entries. That costs 36,864 bytes on the 2,304-state model, plus constant metadata. A failed reservation keeps the original path. Model generation and fitting are outside the clock. Validation, allocation, inspection, the final check, and release are inside it.

## Verification and Limitations

All 576 paired records agreed with a separate dense traversal and an independent local replay of the same executables. Every deterministic field matched, including 316,992 state values and choices, zero signs, residual bits, count fields, and sweep totals. Both hosts passed directed cases and 4,032 differential solves. Independent regrouping of the timings reproduced all interval endpoints. The 32 groups per panel are the sampling units. Repeated timings and cases sharing a seed do not supply additional independent groups. Complete ties repeat one model. The simultaneous order-statistic calculation assumes independent, stable groups. The corresponding union bound is 0.0289. All 18 repeated-original intervals included one. Timing disturbances can still be correlated.

A remote command timed out after 30 seconds. Its output was empty, and the worker had exited. The archived interruption report identifies the unchanged inputs relaunched in a separate session on the same guest. No timings were available to select between attempts. The completed run on a Linux guest used one pinned CPU on [HW2](../../../../measurements/hardware.md). The measurement process took 62.418 seconds of wall time and 62.333 seconds of CPU time, plus 0.144 seconds for differential checks. Two brief status probes ran on the guest. No other experiment shared this guest, and its CPU reported no additional stolen ticks. Physical host activity is unknown. A local replay verified the decisions and work only. Production use would require new evidence for a way to reduce setup while preserving the [bound](../sweeps/bound.md).

## Reproduce

Use Linux, Git, Python 3.11 or newer, and Rust with edition 2024. If the checkout has changed, start from the matching `compute-rivals` source export. The [protocol](protocol.md) lists the nine workloads and gates. The [numerical analysis](../sweeps/bound.md) and [earlier screen](../sweeps/README.md) give the assumptions and original evidence. Run this single-CPU check without any archived data.

```sh
d=crates/bench/compare/compute/width/rivals
python3 -BS "$d/test_rivals.py"
mkdir -p archives/lab
w=$(mktemp -d "$PWD/archives/lab/rivals.XXXXXXXX")
python3 -BS "$d/compile.py" --source . --work "$w/worker"
cpu=$(python3 -BS -c 'import os; print(min(os.sched_getaffinity(0)))')
taskset -c "$cpu" python3 -BS "$d/review.py" --fresh "$w/worker" --out "$w/fresh.tsv.xz"
```

The build uses local sources and the existing sweep generators. It prepares four library variants in a private tree. The third variant forces complete scans. The fourth instruments score and inspection calls separately from measurement. The fresh check compares all deterministic fields, including every state value and action. To verify both tables and the archived environment, restore the three records and run `python3 -BS "$d/review.py" --records "$d/records"`. Missing or corrupt files stop the review.
