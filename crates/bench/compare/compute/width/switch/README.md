# When Should Search Change the Initial Choice?

**Limiting the risk of a change retained about 70% of the gain from search in two execution scenarios. The rule still lost to the selected fixed price on mean return.** Under stable execution both methods met the overall risk limit. Under drift the price rule exceeded 5% and the shared rule stayed below 5% only when counting all pools. Keep the rules experimental. The study uses a known distribution over contract offers. It provides no guarantee for another generator.

Each pool contains eight independent menus with 32 offers apiece. The fallback picks the highest forecast, breaking ties uniformly from a menu seed. Search examines eight offers, paying for a third set of observations. For each proposed change we estimate the chance of losing more than 0.5 relative to the fallback. The shared rule maximizes expected gain while keeping the predicted probability of any such loss at most 5% in the pool under the stable model. It can only accept or reject each proposal. The [protocol](protocol.md) gives the exact posterior, controls, test margins, and cost model.

## Results

Two new panels contain 4,096 pools and 32,768 menus in total. We scored the same actions twice. Under hidden drift, each offer independently has a 1/32 chance of a new success rate after selection. Both columns for loss count pools with at least one severe loss relative to the seeded fallback. Regret measures the gap to the best offer under the realized rates. Lower is better.

| Policy | Stable Regret | Stable Loss Pools | Drift Regret | Drift Loss Pools |
| --- | ---: | ---: | ---: | ---: |
| Seeded fallback | 0.144035 | 0 | 0.271533 | 0 |
| Unrestricted search | 0.093544 | 359 | 0.218025 | 542 |
| All positive estimates | 0.092952 | 204 | 0.220514 | 332 |
| Equal shares | 0.138094 | 2 | 0.266053 | 10 |
| Fixed risk of 4% per menu | 0.104410 | 78 | 0.231490 | 177 |
| Fixed price of 2 | 0.094414 | 163 | 0.221497 | 284 |
| Greedy prefix | 0.107834 | 60 | 0.235142 | 146 |
| Shared limit | 0.107196 | 62 | 0.234278 | 149 |
| Random subset without a risk limit | 0.109789 | 98 | 0.237810 | 185 |
| Four offers in replay | 0.094004 | 361 | 0.218623 | 543 |
| Shared limit on four offers in replay | 0.107301 | 62 | 0.234392 | 149 |

The shared rule changed at least one choice in 2,709 pools. In the other 1,387 pools it could never lose relative to fallback. Across all 4,096 pools the observed rates were 1.51% and 3.64%. **Among changed pools the rates were 2.29% under stable execution and 5.50% under drift** (62 and 149 divided by 2,709). This last comparison is descriptive. The limit on each pool's conditional risk depends on the stable model. It need not hold under drift.

### Registered Tests

We applied six one-sided [tests](../../../../measurements/samples.md) (`tests.tsv`) with a Bonferroni tail of 0.05/6. The pooled bound and both panel directions had to pass. Tests 2 and 3 use normal approximations without a finite-sample guarantee. The two scenarios share the observations and decisions. They give paired outcomes under a change in execution, with no independent replication across scenarios.

1. The exact upper bound on severe pool risk relative to fallback was 2.035% under stable execution and 4.399% under drift. Both passed. The mean model prediction of 1.592% understated observed risk under drift, 3.638%.
2. Mean gain over fallback was 0.036839 and 0.037255 per menu. The lower bounds of 0.034474 and 0.031564 exceeded 0.005. The rule retained 72.96% and 69.63% of the corresponding unrestricted gain. For gain in excess of half that unrestricted improvement, the lower bounds were 0.009983 and 0.006081. Both conditions passed.
3. Mean gain against the selected price was negative in each panel. The pooled shortfall was 0.012781 in both scenarios. The rule failed the third test twice.

The [paired results](../../../../measurements/samples.md) (`paired.tsv`) distinguish losses on individual menus from pools containing such losses. For the selected price, observed pool risk against fallback rose from 3.98% to 6.93%. Its post hoc upper bounds were 4.77% and 7.94%. In stable execution the price rule achieved higher mean return while also clearing the overall risk limit. Under drift only sharing cleared the limit in this pair. The fixed risk rule's observed rate under drift was 4.32%, but its upper bound of 5.14% failed to establish the limit. The fixed comparisons are descriptive. The reported upper bounds use the same tail probability as the first test.

### What Did Sharing Buy?

The [mechanism comparison](../../../../measurements/samples.md) (`mechanism.tsv`) uses a greedy prefix sorted by increasing predicted risk under the same constraint. The two policies differed on only 57 pools. Predicted gain from optimizing the subset was 0.000472 per menu under stable execution and 0.000458 under drift. Actual gain was 0.000639 and 0.000864. Approximate paired 95% intervals were [0.000305, 0.000972] and [0.000038, 0.001691]. These intervals lack multiplicity correction. In panel B under drift the interval included zero [−0.000620, 0.001133]. One extra pool losing nine per menu would reverse either mean. Exhaustive enumeration of at most 256 subsets cost little here, but the small gains and slightly larger severe counts provide little reason to extend enumeration to bigger pools.

The four-offer replay applied the same rule to the paid prefix. It used only the original forecasts for the fallback in 30 menus where that offer lay outside the prefix. All fallbacks were inside the eight-offer search. The shared decisions for four and eight offers differed in just 22 pools. Four would use nine rows per menu instead of 17 and had the same severe counts against fallback. It merits a direct test at lower cost. We observed neither a separate four-offer latency nor an equivalence bound.

### Failure Cases

- The shared rule accepted 3,606 of 8,895 proposed changes. On stable execution 62 menus lost more than 0.5 and 1,086 gained more than 0.5 relative to the fallback. Under drift the counts were 152 and 1,119. The worst loss under drift was 8.403 in panel A, pool 1,356, menu 1. The rule switched from offer 18 to 15. All indices start at zero.
- Rejected proposals also carried a cost. Against unrestricted search the shared rule lost 0.013652 and 0.016253 on average. It suffered a loss over 0.5 in 650 and 763 pools. Under stable execution in panel B, pool 920, menu 0, keeping offer 30 over offer 8 lost 2.718.
- Even keeping the fallback everywhere had [absolute regret](../../../../measurements/samples.md) (`quality.tsv`) over 0.5 in 3,185 stable and 4,153 drift menus. Sharing reduced these counts to 2,101 and 3,113. The relative criterion concerns one particular initial tie draw. It does not limit absolute regret.

## Why Keep the Strong Control?

For one switch let g be its expected gain and r its upward-rounded failure probability. The [selected price](../../../../measurements/samples.md) (`selected.tsv`) accepts a positive proposal if g reaches twice r. Applied separately to each menu, this maximizes the sum of g minus twice r. A rule spending less of the sum of r over the pool must then have lower expected gain. This sum differs from the probability of any loss.

The price rule faced a 5% limit on mean predicted pool risk on each source panel. It exceeded 5% within 96 of 256 development pools and 94 of 256 validation pools. Sharing faced the limit within every pool. We kept test 3 to check the cost of imposing this constraint against a strong alternative. In the new panels the price rule's predicted risk exceeded 5% in 1,510 pools. The random subset matched the number of changes without imposing the limit. It exceeded 5% predicted risk in 532 pools. The greedy prefix and equal shares operate under the same limit in every pool with the same proposal. Under independent replacement each expected gain difference scales by 31/32. The important stress test concerns the tail.

### Calibration

One of the 32 fixed settings, the 150 basis point rule, produced 10 affected pools in development and validation, with 3.22 expected. The conditional upper tail from the rounded probabilities was 0.00166. We noticed the discrepancy after inspecting multiple settings. It remains an unusual observation. We used [a separate simulation](calibrate.py) to check implementation, keeping the settings, primary tests, and original observations unchanged.

On [65,536 synthetic pools](../../../../measurements/samples.md) (`calibration.txt`), the rule predicted 408 affected pools and produced 373. No checked count differed by more than four conditional standard deviations. The shared rule predicted 1,065 and produced 1,029. The price rule predicted 2,696 and produced 2,646. The simulation consumed 623,378,432 uniforms for menus, observations, initial ties, and paired drift. It made zero model calls. Gains and losses were measured on fresh draws of latent rates, separate from the 512 paid source pools and the two new panels.

An additional 4,194,304 pool draws produced 1,024 paired samples with replacement. The estimated chance of passing tests 1 and 2 together was 100% for stable execution and 78% for drift. No resample passed test 3. These estimates depend on the simulated generator and finite reference sample. The absence of passes does not imply an exact probability of zero. The simulation and power calculation took about 52 CPU seconds on one logical core of the shared machine [HW4](../../../../measurements/hardware.md) using Python 3.12.12.

## Work and Timing

The earlier development and validation panels supplied 512 pools with 73,728 previously paid model rows for fallback and search combined. We verified their observed prefixes and actions before freezing the two [selected settings](../../../../measurements/samples.md) (`selected.tsv`). No historical blind observations entered selection.

We used one pinned [HW1](../../../../measurements/hardware.md) core on AArch64 Linux with glibc 2.43. Cargo and Rust 1.101.0 built release libraries and a worker with `rustc -O`. The `--arm` build used Zig 0.17.1 to target glibc 2.31. The collected binary had SHA-256 `ed72563c85517e6dd81e44c0029d51daf504cc5ae4824c305833da70fb5e57da`. Both panels completed sequentially before compression. We alternated the order of the two searches and rotated the remaining methods within pools. CPU affinity leaves shared host load uncontrolled. Timings are descriptive.

The [costs](../../../../measurements/samples.md) (`costs.tsv`) count one fallback run and one search per menu. Together these required 65,536 initial and 524,288 recurrent rows. Every guard used the same paid search and rebuilt the fallback action from its initial inputs. Each guarded decision therefore cost 17 model rows per menu, including those keeping the fallback. Count the 50,331,648 fitting observations only once. The shared collection used 12,288 observations per pool, including payment observations for all offers. A standalone fallback needs only the two forecasts, or 8,192 observations per pool. The gain over fallback therefore uses additional observations as well as more model calls. Only the visited offers supply payment counts to the decision code. The audit recovered all 4,018 risk table entries independently using integer integration.

Mean decision time in microseconds per pool was 11.78 for fallback, 120.60 for unrestricted search, 128.06 for price, 128.18 for sharing, and 128.22 for greedy selection. The shared rule added 7.38 microseconds for evidence and 0.21 for choosing a subset. Greedy selection took 0.24 microseconds. The random subset pays for computing the shared count. The `decision_us` column combines measured components. Readout is part of search. The separate `table_us` column totals preparation across processes. The two builds took 2,117 microseconds combined and the final table occupied 8,036 bytes. Amortizing preparation adds 0.52 microseconds per pool to the guarded policies. The integer risk product assumes exactly eight menus. Extending that product to ten would exceed the 128-bit capacity. Shared fitting averaged another 3,851 microseconds per pool and included an unused model representation. Timers exclude audit output and compression.

## Reproduce and Verify

Use a [source copy](../../../../measurements/README.md) with the registered package descriptions, Python 3.11 or later, and locked Rust dependencies in the local Cargo cache. Small tests and fresh collection need no experimental archives.

```sh
set -eu
study=crates/bench/compare/compute/width/switch
mkdir -p archives/lab
work=$(mktemp -d archives/lab/switch.XXXXXXXX)
records=$work/records
mkdir "$records"
python3 -BS "$study/test_switch.py"
python3 -BS "$study/build.py" --work "$work" --check
python3 -BS "$study/calibrate.py" --check
python3 -BS "$study/review.py" --select > "$work/selected.tsv"
cmp "$study/selected.tsv" "$work/selected.tsv"
python3 -BS "$study/build.py" --work "$work"
for panel in blind-a blind-b; do
  python3 -BS "$study/review.py" --jobs "$panel" > "$work/$panel.jobs"
  "$work/switch-run" < "$work/$panel.jobs" > "$records/$panel.tsv"
done
gzip -n -5 "$records/"*.tsv
python3 -BS "$study/review.py" --fresh "$records"
```

The [revealed salts](../../../../measurements/samples.md) (`seeds.json`) regenerate both job lists. Fresh verification requires the same [decision digest](decisions.sha256), posterior table, model costs, and results apart from clocks. For a historical audit, set `records` to the directory with the two original compressed panels and run `python3 -BS "$study/review.py" --records "$records"`. This requires [the archived bytes](records.sha256) and matching times. Add `--source "$ties_records"` to check reconstruction against the original development and validation panels from [the earlier study](../ties/README.md). The optional directory must contain the original `dev.tsv.gz` and `validation.tsv.gz`. Missing requested data fails the audit.

A fresh collection on x86-64 in a source copy without raw records reproduced the AArch64 decisions and all non-clock results. Python 3.12.12 also reproduced the separate calibration and power summary.

The [registration](../../../../measurements/samples.md) (`registration.json`) records digests for the design draft and the implementation review. We added the price, greedy, and four-offer controls in response to design review. Before opening the panels we checked the unusual development and validation counts, included the descriptive comparison under a common limit, and verified exact integer division with eight unequal risks. We preserved both seed commitments and the six tests. We withheld both panels locally until collection completed. There was no external custodian.
