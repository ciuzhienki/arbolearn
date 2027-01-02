# Does Allocation Transfer to Unseen Discounts?

**Neither controller passed the [transfer criteria](protocol.md).** Keeping at least 16 visits reduced mean regret slightly against a uniform 32 visits at both discounts when the recommendation rule stayed fixed. A stronger fixed readout reversed that result on the shorter horizon. Keep both allocators experimental.

We changed the discount and scaled payments to keep every offer's expected return at `9p`. The search can reveal different evidence even though the menus, predictions, and assignments stay fixed. This is a change of horizon and reward scale on one task. It does not test unseen transition graphs. The source discount was used only to select a fixed readout. We cannot tell whether either controller would pass all the same tests at the source discount. Lower mean regret is better. Each column below uses the same 65,536 menus in 8,192 pools across two blind panels.

| Policy | Regret at 0.65 | Regret at 0.99 | Changed Decisions |
| --- | ---: | ---: | ---: |
| Zero search | 0.145416 | 0.145416 | 0 |
| Fixed 32 | 0.107231 | 0.127261 | 7,196 |
| Fixed 32 with reranking | **0.105476** | 0.128148 | 9,424 |
| Protected allocation | 0.106739 | **0.126880** | 7,058 |
| Exact allocation allowing skips | 0.106454 | 0.127051 | 6,139 |

[Selection at discount 0.90](../../../../measurements/samples.md) (`selected.tsv`) gave search weight 0.75, method `3`. Its validation regret was 0.108974 against 0.110521 for the native readout. Weight 0.50 reached 0.108617 but missed the development shortlist. The chosen control put about 62% weight on the fitted payments at 0.65 and only 5% at 0.99. The [switch counts](../../../../measurements/samples.md) (`switches.tsv`) show how sensitive it was to this change.

## What Failed

- Only fixed 32 with the native readout isolates allocation. Protection reduced regret by 0.000492 and 0.000381, with corrected normal lower bounds of 0.000216 and 0.000087. Just 127 and 15 menus changed in 126 and 15 pools. At 0.99 all 15 changes helped, so a normal approximation may miss rare large losses. Eight and zero pools had a severe relative loss. Adding one hypothetical pool with a loss of nine per menu would reverse either mean. The exact policy lost on the first panel and gained on the second at both discounts. Its combined lower bounds were negative.
- Against fixed reranking, protection lost 0.001264 per menu at 0.65 and gained 0.001268 at 0.99. Both panels agreed on each sign. Of the 0.001268 gain, 0.000887 came from the native fixed readout beating reranking and 0.000381 from allocation. The exact policy also lost at 0.65. Neither controller showed an improvement above 0.005 against either paid control.
- Against zero search, both controllers improved mean regret by more than 0.005 even at the corrected lower bounds. Yet 1,517 and 1,697 pools had at least one severe loss for protection. The exact policy affected 1,302 and 1,605 pools. All four observed rates exceeded 5%. At 0.99 in blind panel A, pool 741, menu 1, both controllers chose offer 15 over offer 9 and lost 2.713. These are zero-based indices. Relative losses can coexist with fewer absolute regrets above 0.5 than zero search. Stable ties without search yielded 0.145377 mean regret.

The risk failure also occurred with fixed budgets. In a descriptive check after the blind tests, native fixed 32 had 1,545 and 1,704 affected pools against zero search. The selected fixed readout had 1,436 and 1,474. These counts exceed the 353-pool cutoff even without allocation. They are outside the 24 registered tests. To reproduce the counts from each verified panel, take the action indices in its `D` rows and the corresponding exact values from [the contract generator](../oracle.py) using the `P` seed. Count a pool once per discount and fixed policy when any of its eight chosen offers yields over 0.5 less than the offer chosen by `zero`.

The [paired table](../../../../measurements/samples.md) (`paired.tsv`) gives the control's regret minus the controller's. The `both` rows use a one-sided tail of 0.05/24 for each mean and risk calculation. Mean bounds are approximate. All distribution-free sensitivity bounds were negative. A printed zero adjusted probability can reflect underflow. The exact binomial upper bound concerns at least one relative loss over 0.5 among eight menus. The table also counts single-menu losses and records the worst case. The two discounts share pools and cannot count as independent confirmations.

## Cost and Scope

Each searched policy spent 256 visits and 264 model rows per eight-menu pool. Zero search spent eight rows. The two development stages used 679,936 rows in total, including all four reranking candidates. The blind panels used 17,432,576 rows. Across all four panels, fitting consumed 106,954,752 Bernoulli draws. Count fitting once per pool across all policies and discounts. Count setup once per pool and discount across policies. The [cost table](../../../../measurements/samples.md) (`costs.tsv`) repeats shared costs for each policy and includes a combined view of both blind panels.

The `total_us` column measures mean batch time in microseconds from choosing the schedule through the last recommendation. It includes initial and recurrent calls, any controller scheduling, and extra readout work. The `schedule_us` and `rerank_us` columns are components of `total_us`. Reranking includes the zero-weight check. Fitting, discount-specific setup, and writing lie outside this timer. The two panels in each stage ran concurrently as separate single-threaded processes on virtual CPUs identified as [HW8](../../../../measurements/hardware.md). Batch means ranged from 503 to 505 microseconds for fixed search and from 572 to 583 for allocation, including 38 to 39 for scheduling. Allocation took about 14% to 16% longer than native fixed 32 at equal model work. The remaining 31 to 41 microseconds beyond scheduling are unexplained. Zero search took about 6.6 microseconds. Shared fitting averaged 13.8 milliseconds, so the batch difference is only part of the cost. Timing remains descriptive. Collection used Rust 1.101.0, release libraries, and `rustc -O` for x86-64 Linux.

Both controllers reused the [previous coefficients](../../../../measurements/samples.md) (`../benefit/coefficients.tsv`) unchanged. Their [earlier development run](../../../../measurements/samples.md) (`../benefit/costs.tsv`) used 786,432 fitting observations and 687,016 model rows for contracts. The four levels used to label these regressions accounted for 59,392 rows. The previous study did not time regression fitting separately.

## Reproduce the Decisions

[Ordinary tests](test_transfer.py) and new trials need no measurement archive. Begin in a [source copy](../../../../measurements/README.md) with the registered source description. Use Python 3.11 or later, the standard library, and a local Cargo cache with the locked dependencies. Run the following from that copy's root.

```sh
set -eu
study=crates/bench/compare/compute/width/generalize
mkdir -p archives/lab
work=$(mktemp -d archives/lab/generalize.XXXXXXXX)
mkdir "$work/records"
python3 -BS "$study/test_transfer.py"
python3 -BS "$study/test_repeat.py"
python3 -BS "$study/build.py" --work "$work" --check
python3 -BS "$study/build.py" --work "$work"
for panel in dev validation blind-a blind-b; do
  if [ "$panel" = blind-a ]; then
    python3 -BS "$study/repeat.py" --records "$work/records" --select > "$work/selected.tsv"
    cmp "$work/selected.tsv" "$study/selected.tsv"
  fi
  python3 -BS "$study/repeat.py" --jobs "$panel" > "$work/$panel.jobs"
  "$work/transfer-run" < "$work/$panel.jobs" > "$work/records/$panel.tsv"
  gzip -n -5 "$work/records/$panel.tsv"
done
python3 -BS "$study/repeat.py" --fresh "$work/records"
```

The [revealed salts](../../../../measurements/samples.md) (`seeds.json`) reproduce the original menus without the recordings. The [reader](panels.py) rebuilds the random streams and all three estimates, checks both scheduling rules, and computes the expected actions analytically. Fresh runs must match [every decision and its work](decisions.sha256) and all quality columns. Timings may differ. To audit the archive, set `records` to the restored directory with all four compressed panels. Run `python3 -BS "$study/repeat.py" --records "$records"` to require the [original bytes](records.sha256) and recompute every table including clocks. Missing panels fail the audit.

The first audit of the completed blind panels stopped before computing scores. Rust logged the stable first maximum whenever a menu had zero visits. The frozen reader expected that extra value for the zero policy and the reranking check, overlooking zero visits inside the exact allocator. This affected 9,866 and 10,036 menu records across discounts in the two panels. [The adapter](repeat.py) requires the extra field on these menus and checks it against the independently reconstructed order. It passes the other fields to the original checks and hashes each complete cell, including the extra value. An independent copy of the original reader changed only the test from `name == "zero"` to `n == 0`. The two paths agreed on the action digest for every blind panel. Of the 19,902 skipped decisions, 802 seeded actions differed from the first maximum and 19,226 stable indices were nonzero. The [source inventory](../../../../measurements/generalize.sha256) covers this correction and its tests separately from the original registration. No pool was collected again.

The [registration](../../../../measurements/samples.md) (`registration.json`) checks the source tree through the [earlier registration](../../../../measurements/samples.md) (`../clock/registration.json`) and checks the new code directly. The first review draft had SHA-256 `f01121ef01ece7f7d3268a3bad25e553b66544ecc505da81fc4c773d24ce4352`. Before opening any panel we clarified attribution and statistical limitations, logged the tie checks, allowed zero component times, added sensitivity columns and direct dependency checks, and remapped local paths in the executable. The seed commitments, controls, sample sizes, and decision thresholds stayed fixed.
