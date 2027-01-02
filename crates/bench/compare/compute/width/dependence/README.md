# Allocating Search with Shared Forecast Samples

**Count improved mean return over every fixed schedule in all eight scenarios. It failed the safety requirement for replacing the selected fixed policy in every scenario.** In the mixture with known overlap, the point estimates of retained gain ranged from 95.6% to 97.6%. The tests support retention of at least 90% relative to the predictor. Both methods often skipped a menu where fixed search could improve a poor initial choice.

This [registered study](protocol.md) extends the [precision experiment](../precision/README.md) on one contract graph. It measures where to search after identifying duplicate samples. It does not estimate unobserved correlations. Every policy uses the same distinct evidence for its decisions. Comparing the two forecast conditions also changes information content.

## What the Policies See

Each pool has eight independent menus of 32 offers. Two forecasts each have n observations per offer, where n is 2, 3, or 8. In the overlap mixture, sample identifiers mark none, the first half rounded down, or all of the second forecast as copies. The three cases are equally likely within this mixture. Count ranks menus by increasing distinct sample count N. Nominal ranks by n. Gain predicts the improvement from searching four candidates on a single menu with a 5% risk limit. It knows the uniform prior and the observation process. No policy knows true rates, future changes, or outcomes on other policies.

Each search reads 16 additional observations for each offer it visits twice. The [shared limit](../switch/protocol.md#conditional-loss) chooses whether to accept each proposal. It targets at most 5% probability per pool of any loss above 0.5 against a common seeded fallback. Under drift, each true offer probability has an independent 1/32 chance of replacement after planning. Drift changes the evaluation labels alone. Both budgets, forecast conditions, and sets of labels share the same 4,224 blind pools. They do not supply eight independent replications.

## Return and Placement

[Development and validation](../../../../measurements/samples.md) (`selected.tsv`) selected fixed two at both budgets under both forecast conditions. It searches two offers on the first four or eight menus. Count, nominal, and gain search four offers on two or four menus. All use B recurrent rows and eight initial rows. Fixed four spends the same budget and uses the same width on a prefix independent of the forecasts. Zero uses only the eight initial rows.

The table reports extra return per menu for count. The lower bound is for count minus fixed two. The fraction compares count and gain relative to fixed two. Each row uses both independent blind panels. The [tests](../../../../measurements/samples.md) (`tests.tsv`) require the direction within each panel and use a one-sided tail of 0.05/56. The [paired results](../../../../measurements/samples.md) (`paired.tsv`) also give descriptive two-sided 95% normal intervals. Mean bounds are approximate. The [summary](../../../../measurements/samples.md) (`summary.tsv`) includes all return and risk requirements in `quality_pass`.

| Forecasts | B | Execution | Over Fixed Two | Lower Bound | Over Fixed Four | Over Nominal | Fraction |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Independent | 16 | Stable | 0.0453 | 0.0354 | 0.0709 | 0 | 92.5% |
| Independent | 16 | Drift | 0.0442 | 0.0325 | 0.0671 | 0 | 91.4% |
| Independent | 32 | Stable | 0.0476 | 0.0371 | 0.0979 | 0 | 87.9% |
| Independent | 32 | Drift | 0.0467 | 0.0337 | 0.0970 | 0 | 88.2% |
| Overlap | 16 | Stable | 0.0728 | 0.0596 | 0.1057 | 0.0247 | 97.6% |
| Overlap | 16 | Drift | 0.0706 | 0.0558 | 0.1024 | 0.0242 | 97.3% |
| Overlap | 32 | Stable | 0.0771 | 0.0638 | 0.1356 | 0.0191 | 95.6% |
| Overlap | 32 | Drift | 0.0734 | 0.0579 | 0.1334 | 0.0193 | 96.0% |

Count beat nominal under overlap in each test. All four lower bounds exceeded 0.010. With B of 16, count searched 2,030 fully duplicated menus at n of 3 where nominal searched 348. On disjoint menus at n of 2 the [corresponding counts](../../../../measurements/samples.md) (`placement.tsv`) were 687 and 2,507. The `count_nominal_changes` column counts the symmetric difference, including menus entering and leaving the allocation. Count also improved over shifting its allocation by one position, by 0.0784 to 0.1579. Shift is a dependent diagnostic.

Gain improved over fixed two everywhere. The 90% retention requirement passed in every overlap scenario and failed in every independent scenario. At 16 visits independent estimates exceeded 90%, but neither lower bound on the retention contrast cleared zero. For 16 visits under stable independence, the retention contrast in panel B also missed the required direction at −0.000041. At 32 visits both independent estimates fell short. These comparisons are relative to the specified heuristic. No optimal schedule is known.

The [calibration table](../../../../measurements/samples.md) (`calibration.tsv`) uses the fixed four prefix. The estimate includes the single-menu limit. Gross includes every proposal before protection, while net includes competition for risk across menus. Differences reflect both the decision rules and prediction errors. Under overlap at 32 visits, the estimate averaged 0.637 per searched menu against stable gross and net gains of 0.740 and 0.631. Net fell to 0.605 under drift.

[Candidate coverage and final hits](../../../../measurements/samples.md) (`quality.tsv`) can move in opposite directions. Under stable overlap at 32 visits, fixed four covered an optimal offer on 14,808 menus and selected one on 9,713. Count covered 13,832 and selected 9,951. Its mean regret was 0.613, compared with 0.748 for fixed four, 0.690 for fixed two, 0.609 for gain, and 1.064 for zero. Coverage on a skipped menu means the fallback was optimal.

## Severe Losses

One menu losing more than 0.5 suffices to flag its pool, even if other menus gained more. Both the all-pool and changed-pool upper limits must be below 5% for each reference. The denominators for the second rate differ by reference. The following counts use 4,224 pools for each scenario. Each pair gives affected pools over changed pools. The [registered tests](../../../../measurements/samples.md) (`tests.tsv`) report the all-pool and conditional rates and their exact binomial upper limits.

| Forecasts | B | Stable against Zero | Drift against Zero | Stable against Fixed Two | Drift against Fixed Two |
| --- | ---: | ---: | ---: | ---: | ---: |
| Independent | 16 | 46 / 2,775 | 119 / 2,775 | 1,245 / 2,901 | 1,254 / 2,901 |
| Independent | 32 | 80 / 3,628 | 195 / 3,628 | 1,601 / 3,383 | 1,609 / 3,383 |
| Overlap | 16 | 35 / 2,966 | 120 / 2,966 | 1,634 / 3,286 | 1,639 / 3,286 |
| Overlap | 32 | 86 / 3,796 | 230 / 3,796 | 1,838 / 3,584 | 1,869 / 3,584 |

Against zero, stable execution passed both limits. Drift failed their joint requirement everywhere. At 16 visits the two conditional estimates were below 5%, but the upper limits were 5.62% and 5.30%. At 32 visits under overlap, both estimates exceeded 5%, reaching 5.45% of all pools and 6.06% of changed pools. Of the 230 affected pools, 148 [became affected under drift](../../../../measurements/samples.md) (`transfer.tsv`) while four previously affected pools recovered. For the same choices, drift alone reduced return by more than 0.5 on 886 menus across 813 pools. The [drift table](../../../../measurements/samples.md) (`drift.tsv`) compares each action with itself across execution conditions. Absolute regret exceeded 0.5 on 14,116 of 33,792 menus under count with drift in this scenario.

Against fixed two, severe losses affected 29.47% to 44.25% of all pools and 42.92% to 52.15% of changed pools. In the reverse direction, fixed two had a loss above 0.5 against count in 40.86% to 58.03% of all pools. A pool can count in both directions. Each comparison penalizes a missed improvement even when the pool mean rises. The guard protects a different reference.

### Why a Better Mean Can Hide a Loss

The [post hoc breakdown](../../../../measurements/samples.md) (`attribution.tsv`) distinguishes severe menu losses from their incidence across pools. `skipped_menus` and `kept_menus` separate keeping the fallback without and with search. `switched_menus` counts changes when the fixed reference kept the fallback. `both_menus` counts different changes by both policies. The columns ending in `pools` use 4,224 pools as their denominator.

Count and gain cover half as many menus as fixed two because each search takes twice as many visits. The comparison mixes width and placement. Against fixed two, 87.86% to 97.30% of severe menu losses under count occurred on skipped menus. For gain this share was 87.85% to 97.26%, with severe losses in 30.54% to 43.82% of pools. Against fixed four, which isolates placement at the same width, count still lost severely in 19.84% to 33.90% of pools. Of these severe menu losses 85.92% to 97.83% occurred on skipped menus.

For count against fixed two with stable overlap at 32 visits there were 2,211 severe menu losses.

- Count skipped 2,028 and kept the fallback after searching another 65.
- Count changed the action while fixed two kept the fallback on 44. Both changed to different offers on 74.
- Of 1,838 affected pools, 1,067 also had a menu gaining more than 0.5. The mean over the eight menus fell in 1,367 of 4,224 pools and fell by more than 0.5 in 84. This descriptive calculation leaves the registered menu criterion unchanged.

Three examples from panel A illustrate the distinction. Use zero-based indices, overlap, and 32 visits. On pool 1,243, menu 7, count and gain skipped the menu and kept offer 29 worth 1.391. Fixed two chose offer 1 worth 7.805. On pool 1,148, menu 0, drift reduced the skipped offer 28 from 7.964 to 0.114 while fixed two kept its choice worth 8.916. In pool 542, menu 4, count and fixed two both chose offer 2, initially worth 8.909. Drift lowered it to 0.982 against the fallback worth 8.452. The last example shows a harmful change relative to zero even when both searches agree.

## Complete Decision Cost

[Mean times](../../../../measurements/samples.md) (`costs.tsv`) in microseconds per pool include fitting the forecasts from observations, scheduling, initial predictions, all recurrent calls, payment fitting on demand, readout, protection, and release. The table includes preparation of the applicable lookup tables amortized over one panel per process. A common generator creates the observation bits before timing. Each arm fits and measures its own decision. The last column gives a lower bound on 1.02 times fixed two time minus count time, including the table charges before multiplication.

| Forecasts | B | Zero | Fixed Two | Fixed Four | Count | Gain | Lower Bound |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Independent | 16 | 8.55 | 22.34 | 21.91 | 21.90 | 26.17 | 0.77 |
| Independent | 32 | 8.37 | 34.70 | 33.73 | 33.70 | 37.86 | 1.50 |
| Overlap | 16 | 8.49 | 22.18 | 21.80 | 21.80 | 26.16 | 0.71 |
| Overlap | 32 | 8.36 | 34.68 | 33.66 | 33.57 | 37.84 | 1.64 |

All four [timing tests](../../../../measurements/samples.md) (`timing.tsv`) passed the 2% margin, including the sensitivity at lag 16. Descriptively, count saved 0.38 to 1.11 microseconds against fixed two. Fixed four was the nearest fixed schedule in every cell. Strict speed differences against fixed four were inconclusive. The measured saving against fixed two mixes placement with the number of menus searched. Fixed eight averaged 0.11 to 0.26 microseconds faster than count at lower mean return. Nominal and count agreed on every independent choice and differed by less than 0.003 microseconds in either pooled mean. Each panel supplies 66 blocks of 32 pools. The 65-degree Student cutoff is approximate, especially for long lags. Rotating order balances immediate predecessors within cells only. Applying the 2% margin to the full sum contributes 0.026 microseconds of allowance for the risk table. Our protocol uses approximately 4.10 standard errors for power, combining the Student cutoff of 3.258 with a normal quantile of 0.842. Using normal quantiles for both terms gives 3.97.

The risk table cost 1.277 microseconds per blind pool after amortization. Gain added 2.734 microseconds for its table. Scheduling alone averaged 0.14 to 0.15 microseconds for count and 1.57 to 1.69 for gain. Longer processes reduce table overhead. These are local costs for a serial contract model. They do not extrapolate to a neural evaluator.

[Collection totals](../../../../measurements/samples.md) (`collection.tsv`) charge the 384 selection pools 356,352 model rows and the 4,224 blind pools 3,919,872. Each row was a separate call. Every paid policy spent the full recurrent budget. At 32 visits it required 256 payment observations per pool plus all forecast evidence. Zero required the same forecast evidence and no payments. Across both blind panels an independent deployment would read 9,354,112 distinct forecast observations, or 7,058,848 under overlap. The generator also materialized unused payment and forecast bits for the paired controls. Across all panels it made 29,076,864 Bernoulli draws in 71.46 milliseconds. Decision clocks summed to 3.616 seconds excluding one-time table construction, output, and compression.

### Exploratory Timing Replay

An x86-64 replay from a source copy without recordings reproduced all observations, allocations, proposals, and final actions. We used one pinned core on the shared machine [HW4](../../../../measurements/hardware.md) with Python 3.12.12 and the native release build. The [exploratory timing table](../../../../measurements/samples.md) (`replay.tsv`) reuses the two blind panels. Its measurements are outside the registered Arm timing tests. For count and fixed two, maxima of 6.78 to 9.65 milliseconds were far above the corresponding medians of 43.92 to 70.09 microseconds. The table uses ordinary sample medians and the nearest rank for higher percentiles. We retained every observation.

Count averaged less time than fixed two in three cells. None of the four replay margins cleared zero at the lower bound. Under independence with 16 visits, count took 51.69 microseconds compared with 48.28 for fixed two, and the margin changed sign between panels. Processor and load both changed. These clocks do not establish a portable speed advantage or isolate the effect of architecture.

## Checks and Reproduction

One pinned [HW1](../../../../measurements/hardware.md) core ran the four processes under AArch64 Linux with glibc 2.43. Rust 1.101.0 and Zig 0.17.1 produced the optimized binary for 64-bit Arm and glibc 2.31. The first cross build took 37.5 seconds, including 20.7 for the library. A final rebuild after a comment edit took 11.4 seconds and produced the same SHA-256 of `ecdec6fed5ea8229c633cd7c11bbb1bfbf1916186cdd028747a2a75015516175`. Use a 64-bit target for the integer products.

The independent reviewer regenerated every observation from the seeds, checked the paid prefixes, and recomputed all decisions. It confirmed 4,770 rounded risk entries and 7,616 gain entries with exact integer arithmetic. The [registered source inventory](source.sha256) covers the protocol, commitments, worker, imported modules, and the library inputs from both architectures. The [selection fingerprint](selection.sha256) predates the blind runs. The [seeds](../../../../measurements/samples.md) (`seeds.json`) open the four [commitments](../../../../measurements/samples.md) (`commitments.json`). The second test file, the attribution check, and the timing replay came after collection. They leave the registered analysis untouched.

Use Python 3.11 or later. The tests need no recordings. Run the following from a source copy matching the inventory, with locked Cargo dependencies available locally.

```sh
set -eu
study=crates/bench/compare/compute/width/dependence
mkdir -p archives/lab
work=$(mktemp -d archives/lab/dependence.XXXXXXXX)
python3 -BS "$study/test_dependence.py"
python3 -BS "$study/test_limits.py"
python3 -BS "$study/build.py" --work "$work" --check
python3 -BS "$study/build.py" --work "$work"
mkdir "$work/records"
for panel in dev validation blind-a blind-b
do
    python3 -BS "$study/review.py" --jobs "$panel" > "$work/jobs"
    "$work/dependence-run" < "$work/jobs" > "$work/panel"
    gzip -n -5 < "$work/panel" > "$work/records/$panel.tsv.gz"
    if test "$panel" = validation
    then
        python3 -BS "$study/review.py" --records "$work/records" --select | cmp - "$study/selected.tsv"
    fi
done
python3 -BS "$study/review.py" --fresh "$work/records"
python3 -BS "$study/replay.py" --fresh "$work/records"
```

For another architecture use `--arm` with the appropriate Rust target and Zig, then run the resulting `dependence-arm` on the target CPU. Pin one core for timing. Fresh review checks the [deterministic fields](../../../../measurements/samples.md) (`decisions.tsv`) and reports new times. For full review set `records` to the restored directory containing `arm` and `x86`. Each holds its four compressed panels listed in the [primary inventory](records.sha256) and [replay inventory](replay.sha256), respectively. The primary review verifies all timings and registered summaries. The other two commands verify the post hoc attribution and the replay clocks against their own tables.

```sh
python3 -BS "$study/review.py" --records "$records/arm"
python3 -BS "$study/explain.py" --records "$records/arm"
python3 -BS "$study/replay.py" --records "$records/x86"
```

The [joint results](../../../../measurements/samples.md) (`summary.tsv`) leave every replacement decision negative. Every scenario failed the fixed-policy risk requirement. Independent forecasts also failed retention. Drift also failed the joint risk requirement against zero. For the next experiment, test a minimum search allocation on menus likely to lose a valuable fixed-policy correction. Charge that allocation against the same total. The current predictor estimates average improvement over the fallback. The unresolved risk is the tail of losses relative to a competing allocation.
