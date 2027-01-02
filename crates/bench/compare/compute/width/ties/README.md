# Which Ties Merit Search?

**Prioritizing lower ties improved the use of a small budget. It missed the [limit on severe losses relative to seeded zero search](protocol.md). It also lost to the selected fixed policy while using 2.02 model rows per menu against 17.** This experiment concerns discrete contract offers with two sets of 16 observed trials each. The signal depends on repeated top counts. It gives no evidence about continuous forecasts or other tasks.

A pool has eight menus of 32 offers. Count the menus with at least two perfect offers. This sets the number of menus to search. Give these slots to ties for first place with the lowest leading counts. For example, search a tie at 31 successes before a tie at 32. Each chosen menu gets two visits to each of its two leading offers. Both forecasts and a third sample revealed by search contribute equally to the choice. Other menus keep the initial prediction with a seeded uniform tie draw.

## Results

The two blind panels contain 4,096 pools and 32,768 menus. Lower regret is better. The table shows mean model rows per menu and mean microseconds per pool excluding shared fitting. The last two columns count pools with at least one gain or loss above 0.5 in magnitude relative to seeded zero search. See the [paired outcomes](../../../../measurements/samples.md) (`paired.tsv`) for each control.

| Policy | Regret | Rows | Microseconds | Gain Pools | Loss Pools |
| --- | ---: | ---: | ---: | ---: | ---: |
| Seeded zero search | 0.142868 | 1.00 | 10.49 | 0 | 0 |
| First menus in the pool | 0.131794 | 2.02 | 19.63 | 374 | 100 |
| Shifted low ties | 0.132823 | 2.02 | 19.90 | 338 | 73 |
| Random permutation | 0.132330 | 2.02 | 19.82 | 390 | 124 |
| Perfect ties | 0.126169 | 2.02 | 19.61 | 517 | 118 |
| Low ties | 0.121131 | 2.02 | 19.61 | 752 | 199 |
| Conditional benchmark | 0.121199 | 2.02 | 19.87 | 754 | 200 |
| All ties | 0.108971 | 2.62 | 23.95 | 1095 | 299 |
| One offer on first menus | 0.134336 | 1.51 | 17.35 | 163 | 163 |
| One offer on low ties | 0.125522 | 1.51 | 17.23 | 707 | 280 |
| One offer everywhere | 0.110909 | 3.00 | 30.12 | 1272 | 597 |
| Fixed two offers | 0.099968 | 5.00 | 40.67 | 1330 | 367 |
| Fixed four offers | 0.092964 | 9.00 | 68.39 | 1469 | 354 |
| Fixed eight offers | 0.092678 | 17.00 | 124.55 | 1478 | 355 |
| Fixed sixteen offers | 0.092678 | 33.00 | 234.24 | 1478 | 355 |

The gain counts are a post hoc check using the same raw decisions. To reproduce them, reconstruct exact contract values with [the menu generator](../oracle.py) and each `P` seed. Take the action indices from the `D` rows. Count a pool when the maximum of the eight differences from `zero` exceeds 0.5. A pool can qualify in both directions. Low ties had 802 large gains across 752 pools and 204 severe losses across 199 pools, with 27 pools in both groups.

The six policies using 2.02 rows per menu each made 8,354 searches and left 97,656 visits unused. Low ties reduced mean regret by 0.005038 against perfect ties. The corrected lower bound was 0.003001. Under the generator, ties just below the maximum have higher expected gains. This comparison mainly checks the implementation and measures the size of the difference. The three controls that ignored the current menu's score when placing a given quota all did worse on average. Against perfect ties, low ties increased severe losses relative to zero even as the mean improved.

### Comparison with Known Probabilities of Future Counts

The conditional benchmark uses the distribution generating the offers. Each offer's actual probability remains hidden. It predicts the benefit of searching each pair from the two initial counts and ranks menus by that benefit. Its expected advantage on the observed pools was 0.000056. The [model-based upper bound](../../../../measurements/samples.md) (`guard.tsv`) was 0.000511 under this generator. Both rules used the same quota, but they assigned it differently in 133 pools and chose different actions in 85.

Low ties met the 0.001 tolerance. The observed mean reduction of 0.000068 had a normal lower bound of −0.000243. The signs differed between panels. Only 85 pool differences were nonzero. Adding one maximally adverse pool would change the mean to −0.002129, already outside the tolerance. This sensitivity check does not recompute the lower bound. The separate finite-sample calculation concerns the conditional expectation for choices restricted to the two searched offers. Allowing other offers changes that calculation. No discrepancies arose between integer order and stored priors.

### Where the Rules Fell Short

The cutoff measures changes relative to a particular random draw. Two offers with equal forecasts can have equal posterior means and still differ substantially in realized quality. The [six one-sided tests](../../../../measurements/samples.md) (`tests.tsv`) use a Bonferroni tail of 0.05/6. Only the first two passed. Risk must clear an upper bound below 5% with no more than 171 affected pools, and the observed rate must stay below 5% on each panel.

- Against seeded zero search the observed pool rates were 4.86% for low ties and 4.88% for the conditional benchmark. The upper bounds reached 5.72% and 5.75%. Both observed rates also exceeded 5% on panel A. Choosing the first maximum without search produced mean regret 0.141523. Even that tie change alone led to 700 affected pools against seeded zero.
- [Validation selected eight offers](../../../../measurements/samples.md) (`selected.tsv`). Low ties lost 0.028453 on average to that policy, exceeding the 0.005 allowance. In panel A, pool 901, menu 7, low ties chose offer 11 over offer 27 and lost 2.269. In total 897 pools contained severe losses. The indices start at zero.
- Fixed sixteen covered an optimum in 36 more menus than fixed eight. The decisions were identical. Reading all three samples for every offer offline also produced the same actions. This equality is specific to the observed menus. Fixed eight also had 355 severe loss pools against seeded zero, above the same cutoff. Fixed four used 47% fewer rows than fixed eight with only 0.000286 more mean regret. This is a descriptive comparison.
- Searching one offer on the low-tie mask used half as many recurrent rows as searching two. It also allowed retaining another offer by posterior mean. This changes both width and readout. The [offline alternative](../../../../measurements/samples.md) (`replay.tsv`) of searching both and retaining the best other offer when its posterior mean was higher changed 450 choices. Regret fell to 0.119874 with 195 affected pools. At this common readout the one-offer policy had regret 0.125522 and 280 affected pools against 0.119874 and 195 for two. All ties beat one offer everywhere on observed regret, cost, and the loss count. These are descriptive comparisons.

The [active-menu counts](../../../../measurements/samples.md) (`active.tsv`) include ties of more than two offers and initial draws outside the first pair. The offline `full_regret` reference uses all menus. The [failure records](../../../../measurements/samples.md) (`paired.tsv`) distinguish losses on a menu from pools with at least one severe loss. Its gain is control regret minus method regret. All mean tests are approximate, and the conservative bounds using only the full possible range are negative.

## Work and Timing

Across all four panels the policies used 3,198,428 model rows, including 2,843,004 on the two blind panels. Shared fitting consumed 56,623,104 Bernoulli draws. The [cost table](../../../../measurements/samples.md) (`costs.tsv`) counts one initial row on every menu, including skipped ones, and two recurrent rows per searched offer. Fixed coverage of k offers schedules k/2 planner pairs with one shared initial prediction. Fixed single-candidate search enables `search_single_action` and measures both visits. Its second observation can change the final recommendation to the best remaining offer. The coverage count refers to the searched set, or only the action taken when skipping. A single-candidate recommendation can be optimal even when the searched action was not.

The `total_us` column covers an eight-menu batch, including scheduling, model calls, and readout. The `schedule_us` and `readout_us` columns are components. `table_us` gives one preparation cost per panel process for the known-generator policy, summed in the combined row and excluded from `total_us`. Fitting, audit logging, and compression are separate. The two blind table builds took 1,457 microseconds in total and the array of integer numerators occupied 17,424 bytes. Count fitting once per pool across policies. It includes an unused second model representation and all 512 payment samples per menu, including menus later skipped. The [replayed readouts](../../../../measurements/samples.md) (`replay.tsv`) use the same observed evidence with no new work or latency estimate. Their severe events use seeded zero search as the reference.

Collection ran on one pinned [HW1](../../../../measurements/hardware.md) core. Rust 1.101.0 built release libraries and compiled the worker with `rustc -O`. The `--arm` option links `ties-arm` with Zig 0.17.1 for AArch64 Linux and glibc 2.31. The two blind panels ran sequentially before compression. Each complete block of sixteen pools balances method position and immediate predecessors within a pool. Adding the mean shared fit of 3,853 microseconds to each policy reduces the apparent saving from switching fixed eight to low ties to about 2.6% of the combined time. The denominator includes fitting the unused model representation. The fixed worker executes pairs serially. The timing difference does not predict performance with fresh online data collection or parallel pairs.

## Reproduce and Verify

Use Python 3.11 or later and the locked Rust dependencies in the local Cargo cache. Begin in a [source copy](../../../../measurements/README.md) containing the registered package descriptions. Ordinary tests and fresh measurements require no archive.

```sh
set -eu
study=crates/bench/compare/compute/width/ties
mkdir -p archives/lab
work=$(mktemp -d archives/lab/ties.XXXXXXXX)
records=$work/records
mkdir "$records"
python3 -BS "$study/test_ties.py"
python3 -BS "$study/build.py" --work "$work" --check
python3 -BS "$study/build.py" --work "$work"
for panel in dev validation blind-a blind-b; do
  if [ "$panel" = blind-a ]; then
    python3 -BS "$study/review.py" --records "$records" --select > "$work/selected.tsv"
    cmp "$study/selected.tsv" "$work/selected.tsv"
  fi
  python3 -BS "$study/review.py" --jobs "$panel" --selection-records "$records" > "$work/$panel.jobs"
  "$work/ties-run" < "$work/$panel.jobs" > "$records/$panel.tsv"
  gzip -n -5 "$records/$panel.tsv"
done
python3 -BS "$study/review.py" --fresh "$records"
```

The [revealed salts](../../../../measurements/samples.md) (`seeds.json`) regenerate all four job lists. The reader recomputes both source panels before emitting each blind list. It checks every sample, conditional gain, quota, action, and call count. Fresh records must match the [decision digest](decisions.sha256) and all columns except times. For an exact historical audit, set `records` to the restored directory containing the four compressed panels and run `python3 -BS "$study/review.py" --records "$records"`. This requires the [original bytes](records.sha256) and matching times. Missing data fails the audit.

We [registered](../../../../measurements/samples.md) (`registration.json`) the protocol, code, and seed commitments before collecting any panel. Initial design review suggested lower ties and the known-generator comparison. Before opening development, implementation review led us to add the single-candidate policies, the option to retain other offers, the exact conditional check, and a stronger check on source selection. The seed commitments stayed unchanged from draft `740300d4ebc7ec62eb181838549acb9a2d2dbdbf145e4dc33a79ec347e7208ca`. We withheld both blind panels locally until both finished. There was no external custodian.
