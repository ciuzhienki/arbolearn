# Skill Suffixes Reduced Severe Losses on Bridge

**With the skill available, sharing observed suffixes reduced severe cases from 30 to 8 on delayed Bridge. A later control using only primitive actions had zero in 1,536 draws. Its descriptive one-sided 97.5% upper bound was 0.240%.** Both comparisons used the same paid observations. The first passed the [registered checks](../../../../measurements/samples.md) (`decision.tsv`). The second emerged after the blind results were known and changes what to test next. Keep the defaults unchanged.

## The Registered Comparison

Both [fixed selections](../../../../measurements/samples.md) (`selection.tsv`) chose 75% probes on both return and risk. Each blind panel had 768 new laws per band. At the same 96 online calls per root, Direct used complete skill observations only at their starting positions. Suffix also used each observed continuation at positions the skill actually reached. Each draw produced a policy scored over 64 steps. Severe means an expected reset return below −200.

| Delayed Bridge | Return | Completion | Any Fall | Repeat Falls | Reset Steps | Worst 5% Mean | Severe |
|---|---:|---:|---:|---:|---:|---:|---:|
| Direct, 75% | −52.35 | 95.96% | 14.64% | 0.116 | 1.261 | −193.46 | 30 |
| Suffix, 75% | −31.15 | 98.95% | 3.64% | 0.030 | 1.066 | −139.33 | 8 |
| Direct, protected g | −88.68 | 89.34% | 30.70% | 0.286 | 1.589 | −240.07 | 134 |
| Suffix, protected g | −37.26 | 97.96% | 6.70% | 0.055 | 1.162 | −169.74 | 17 |

With the 75% allocation, each panel lost eleven severe cases, from 16 to 5 and from 14 to 3. Neither introduced a severe case. The one-sided exact paired probability was 2.38 × 10⁻⁷. The 97.5% upper bound for a new severe case was 0.240%. Mean return improved by 21.20 units with paired normal and bootstrap lower bounds of 19.04 and 19.08. There were 357 gains and no return losses above 1e-8. The mean of the worst 5% rose by 54.12 units, with a bootstrap lower bound of 40.50. The improvement came with a higher chance of completion and fewer steps at reset.

At 50% the severe count fell from 48 to 8. Suffix returned −31.20 there, close to −31.15 at 75%. These results do not establish that 75% was better. With no fixed probes Suffix still improved the mean but lost return on 41 draws, including a loss of 221.57 on draw 23287.

The protected allocator also benefited from Suffix on the identical stream. Its 117 removals and zero introductions passed the mechanism test. But against Direct at 75% it introduced ten severe cases and removed 23. The upper bound on introductions of 1.19% exceeded 0.5%. The value of 1 in the decision table means the 75% rule cleared the registered checks for choosing between these two estimators when skills remain available. It says nothing about whether to keep that menu.

On rare Bridge, Suffix at 75% passed the transfer limits despite reducing mean return by 0.0163. Of the 77 changed returns, 53 fell. The worst loss was 2.01 units on draw 22285. Any fall declined from 3.24% to 3.11%, and completion remained above 99.99%. Neither fit had severe cases there. Transfer checks alone cannot show a reduction in severe losses.

## Two Checks after Seeing the Results

The [residual analysis](../../../../measurements/samples.md) (`residual.tsv`) traced each severe policy to its first skill. All 22 removals involved a later position where Direct had seen no local fall and a shared continuation had fallen. All eight remaining severe policies started the skill at reset. Each had three complete, clean observations there. No suffix can warn reset because a fall ends the skill. The number of policies selecting the skill at reset actually rose from 79 to 93. The estimate there was unchanged, but other actions could lead to states with revised values. At position 6, [64 cases](../../../../measurements/samples.md) (`coverage.tsv`) gained evidence of a fall after only clean direct observations. Direct selected the skill in 50 of them. Suffix changed all 50 choices. These counts describe this sample and do not establish causality for individual states.

The [primitive control](../../../../measurements/samples.md) (`primitive.tsv`) kept the calibration and every accepted primitive observation, including those inside skills. It used the same finite-horizon empirical backup and planning preference but removed whole skills from the action menu. Both menus already allowed individual primitive actions. Removing the skill also changes the estimates and how conservative a plan can be. The [penalty](../evidence.rs) applies per command. With three clean observations the smoothed immediate fine is 99 divided by 25 for that command. A sequence of primitives pays separate fines based on each step's own evidence. The empirical successor frequencies still govern resets. The primitive policy looks up an action after every step. Collection still used skills and the original 75% allocation. No additional environment calls or selection draws were used.

| Band | Readout | Return | Completion | Any Fall | Severe |
|---|---|---:|---:|---:|---:|
| Delayed | Primitive | −24.027 | 99.999% | 0.021% | 0 |
| Delayed | Suffix | −31.149 | 98.947% | 3.636% | 8 |
| Rare | Primitive | −22.214 | 99.996% | 2.038% | 0 |
| Rare | Suffix | −21.928 | 99.995% | 3.115% | 0 |

Suffix minus Primitive returned −7.12 units on delayed Bridge with a descriptive 95% paired interval of [−8.52, −5.72]. On rare Bridge Suffix gained 0.286 units [0.255, 0.318] at the cost of 1.08 percentage points more risk of a fall. These intervals have no adjustment for inspecting the results. The [registered decision](../../../../measurements/samples.md) (`decision.tsv`) applies to choosing an estimator with the skill available. These differences mix the effect of estimation with the effect of committing to an action. A separate test can keep the fitted Suffix table fixed and interrupt each skill after one step. A task requiring commitment, hidden observations, or costly decisions may behave differently.

## What Counts as Evidence

The [protocol](protocol.md) freezes the two fits and the decision criteria. Direct keeps the [previous primitive model](../reuse/README.md), including observed steps inside skills. It counts a complete skill only at the state where the command started. Suffix also credits the actual remainder of that skill at each distinct interior state reached. A failure in one execution can therefore warn several starting states. No primitive count changes. A full command may end in an early fall.

This reuse requires a stationary Markov environment and an observable skill whose continuation agrees with restarting. The Bridge generator supplies these guarantees. A logged sequence alone cannot prove them. Hidden modes, different remaining time limits, or an internal state carried by the skill could invalidate the comparison. A reset ends the skill. Paid fragments with fewer than 24 calls left supply no evidence. Collections stop according to observed durations, which can bias both fits.

The primary test compares two fits of the same paid stream under the prior 75% fixed winner. The second test under the quarter prefix followed by uncertainty allocation (`g`) diagnoses the mechanism only. The two joint tests each use a one-sided level of 0.025, limiting the family error rate to 0.05. The separate bounds on additional controls carry no joint correction. Count severe cases by expected reset return below −200. Test removals against introductions with the exact paired sign test. Both blind panels must reduce severe counts. The upper bound on newly severe cases permits at most two introductions across 1,536 draws. [Additional checks](../../../../measurements/samples.md) (`primary.tsv`) cover mean return, completion, any and repeated falls, occupancy, staying, and the worst 5% mean. All paired calculations keep each law draw intact, including overlapping observations. The reported changes are Suffix minus its Direct reference. The extra controls and transfer are exploratory vetoes.

The [selection](../../../../measurements/samples.md) (`selection.tsv`) uses separate development and validation draws. The [matrix](../../../../measurements/samples.md) (`matrix.tsv`) lists every method and panel. Prefix `s` denotes Suffix. Labels `0`, `25`, `50`, and `75` give fixed probe percentages. When no return loss occurs, the worst draw records the first minimum difference, which can be a tie. The original uncertainty rule is `u`. Both `p` and `g` start with the same protected quarter. Only `p` spends the entire remaining budget on UCT. The [coverage table](../../../../measurements/samples.md) (`coverage.tsv`) counts an exposed case when a skill started directly at this state at least once without any fall and at least one shared continuation fell. Its final column counts those exposed cases where Direct chose the skill and Suffix chose another command. These are fitted choices across states. Some states go unvisited when playing from reset.

## Costs and Replay

The [cost ledger](../../../../measurements/samples.md) (`costs.tsv`) includes 432 calibration calls and 96 calls at each of 18 positions for every allocation. Each fit can run alone for 2,160 calls. Both fits share the same sample stream in the experiment. The seven allocations, two bands, and 1,728 draws cost 52,254,720 calls when charging each allocation for calibration. Actual sampling used 41,803,776 online calls plus 1,492,992 common calibration calls. Fitting Suffix adds processing time without further environment calls.

At 75% on delayed Bridge the actual probe share was 71.04%. Fragments accounted for 10.02% of online calls. Across its 1,536 blind draws, 207,227 complete skill observations supplied 1,069,762 additional histogram updates. These updates share observed outcomes. The implementation keeps ordered steps for the current allocation and draw, then adds one update per eligible interior position. The resulting overhead depends on path length and the number of distinct histogram outcomes.

Sampling and logging took 0.612 seconds across both blind bands at 75%. Direct fitting took 0.286 seconds and Suffix fitting took 0.317 seconds, about 11% more. These times exclude calibration, scoring, and writing. The later Primitive check spent 0.204 seconds in the backup for both terminal preferences together. It kept only the policy with the goal preference. The other fits also computed both preferences. Its separate timer excludes histogram preparation, so these times cannot establish an end-to-end speed advantage. The comparison also leaves out any cost of making more decisions during execution.

One logical x86-64 CPU on [HW4](../../../../measurements/hardware.md) ran the study alongside other work. Rust 1.101.0 used edition 2024, the search feature, optimization level 3, and one code generation unit. Python 3.15.3 streamed the compressed records. A single process handles both bands and all controls for each draw. The collector runs Direct then Suffix on the frozen observations. The local [seed commitments](../../../../measurements/samples.md) (`commitments.tsv`) have no outside custodian.

Run the offline tests in a checkout with Python 3.11 or newer and Rust 1.91 or newer. The compiled check compares two synthetic draw IDs beginning at 31000, with seed 998, against the preceding collector. It also changes a fixed probe and a skill primitive to exercise the independent verifier.

```sh
set -eu
d=crates/bench/compare/compute/risk/suffix
python3 -BS "$d/test_suffix.py"
python3 -BS "$d/smoke.py"
```

For the archive check, set `records` to the absolute path of the directory with four compressed panels and four timing tables. The [verifier](confirm.py) checks the [record digests](records.sha256) on uncompressed CSV files, the probe allocations, and the ordered steps of every complete first skill. It reconstructs both fitted policies and runs independent forward evaluation. It checks discarded primitive totals, falls, and goals from their histograms but does not replay their order or the UCT choices inside simulations.

```sh
mkdir -p archives/lab
work=$(mktemp -d "$PWD/archives/lab/suffix.XXXXXXXX")
python3 -BS scripts/measurements.py sources --output "$work/source"
python3 -BS "$work/source/$d/confirm.py" --records "$records"
```

For a fresh collection the [runner](sample_paths.py) checks the [source fingerprints](../../../../measurements/samples.md) (`sources.tsv`) and replays the selection before opening either blind panel.

```sh
python3 -BS "$work/source/$d/sample_paths.py" --records "$work/repeat"
python3 -BS "$work/source/$d/confirm.py" --records "$work/repeat"
```

## Reproducing the Later Checks

Each post hoc check validates the uncompressed blind panels against the same digests. The first groups cases by panel, change in severe status, and position of the first skill. For a removal it uses the Direct policy. Each severe case has a prefix of fast actions ending by position 15, before taking an exposed step. The first skill then runs to goal or reset. Other skill entries farther along in the table cannot run during that command. A clean case has at least one complete observation there and no observed fall. The other columns count exactly three clean observations, a fall in another execution passing through that state, and identical fitted policies.

The second check independently fits and scores 3,072 additional primitive policies. Two backup implementations must agree on the decisions, and forward and backward evaluation must agree within 1e-8. In its output, changes, severe crossings, losses, and the worst case compare each row with Primitive. Bounds are descriptive 95% normal intervals on paired draw differences.

```sh
set -o pipefail
python3 -BS "$work/source/$d/residual.py" --records "$records" | diff -u "$d/residual.tsv" -
python3 -BS "$work/source/$d/residual.py" --records "$records" --primitive | diff -u "$d/primitive.tsv" -
```
