# A Quarter of the Budget Helped on the Noisy Cliff

**Keep the minimum probe share experimental.** Reserving one quarter of the online calls reduced falls relative to the original uncertainty rule on noisy CliffWalking at both budgets. Neither gain held up against a tuned fixed share. On delayed Bridge at 96 calls, the protected rule produced 56 severe cases against seven with the 75% fixed rule.

Every root with a skill starts with repeated complete probes of that skill until it has spent at least a quarter of its online cap. The protected rule (`g`) finishes the crossing probe before switching to the [original uncertainty allocator](../protocol.md) (`u`). The matched rule (`p`) follows the identical prefix with UCT alone. This addresses a specific weakness of [reusing more evidence](../reuse/README.md). Many primitive observations in a simulation still give no complete observation of a long command at that root.

Two independent blind panels contribute 384 paired draws each per band. The [seed commitments](../../../../measurements/samples.md) (`commitments.tsv`) were local. No outside custodian held the seeds. The [fixed selection](../../../../measurements/samples.md) (`selection.tsv`) uses 96 separate development and 96 validation draws. Each cap gets a return winner and a risk winner subject to return and progress limits. Both winners are the 75% rule at 96 calls. At 768 calls they are 50% and 25% on CliffWalking and 0% on Bridge. A cap of 96 leaves exactly 72 calls outside the mandatory simulation, so 75% and the maximum coincide there.

The four reference labels yield 13 distinct primary comparisons. Each requires a reduction in the probability of at least one fall from reset exceeding 0.1 percentage point, plus limits on return, completion, reset occupancy, and never leaving reset. Both blind panels must reduce falls. One-sided normal and bootstrap bounds use a level of 0.05 divided by 13 for each joint claim. The repeat-fall veto uses a point estimate alone. The severe-crossing, worst 5% mean, and transfer checks use unadjusted bounds. These checks can miss rare harms. Fewer than ten changed fall probabilities give insufficient evidence.

## Where the Protection Helped

The table gives the chance of any fall from reset, then the change in return and completion of the protected rule against the selected fixed return winner. The matched control uses the same protected prefix and spends the balance on UCT. All changes in completion are percentage points.

| Band | Calls | Original | Matched | Protected | Fixed | Return Change | Completion Change |
|---|---:|---:|---:|---:|---:|---:|---:|
| Noisy | 96 | 10.84% | 1.29% | 1.21% | 1.35% | −0.54 | −1.22 |
| Noisy | 768 | 4.38% | 0% | 0% | 0% | −0.05 | −0.12 |
| Delayed | 96 | 38.57% | 28.84% | 30.10% | 13.29% | −38.11 | −6.95 |
| Delayed | 768 | 0% | 0% | 0% | 0% | 0 | 0 |
| Intermediate | 96 | 5.96% | 16.15% | 16.33% | 11.38% | −8.88 | −0.51 |
| Intermediate | 768 | 6.04% | 4.93% | 4.91% | 5.11% | +0.07 | −0.02 |

Only two of the 13 primary comparisons passed. Five failed and six had insufficient information. The two passes were against the original uncertainty rule on the noisy cliff. The reduction at 96 calls was 9.63 percentage points, with normal and bootstrap lower bounds of 8.23 and 8.25 points. Fall probability still increased on 32 of 768 draws. On draw 14196 it rose by 52.46 points and return fell by 110.73. At 768 calls the mean reduction was 4.38 points, with lower bounds of 3.47 and 3.50.

At 96 calls the reduction against the 75% fixed control on the noisy cliff was just 0.135 points. The corresponding lower bounds were −0.42 and −0.43. Completion fell by more than the one-point tolerance. All six unresolved primary comparisons were at 768 calls against references with zero measured falls. A positive reduction is impossible against a zero baseline in these draws.

On delayed Bridge at 96 calls, protection reduced falls by 8.47 points and raised return by 23.45 against the original uncertainty rule. All five endpoint bounds passed. The severe-case veto alone blocked this comparison. The prefix reduced severe cases from 138 to 56 by removing 103 and introducing 21. The bound on newly severe cases permits at most two in 768 draws, regardless of how many others improved.

Against the 75% rule on delayed Bridge at 96 calls, the protected rule introduced 50 severe cases and removed one. The worst paired loss was 238.77 return units on draw 15151 at a hidden hazard of 0.44854. The protected rule added 0.178 expected repeat falls, added 0.344 reset steps, and lost 66.15 units of mean return in the worst 5%. Against the matched control, resuming adaptive allocation increased fall probability by 1.26 points. Only 28 of 768 pairs changed fall probability by more than 1e-8.

The other bands rule out a general recommendation. At 96 calls on the intermediate cliff, protection increased falls by 10.37 points against the original rule and lost 18.47 return units. The 0% fixed control actually had the highest mean return on that band. At 768 calls all four intermediate comparisons passed the transfer checks. On rare Bridge, no comparison had enough changed pairs at 96 calls. At 768 calls two transfer checks passed and the matched comparison remained unresolved. Across all 26 distinct checks, eight passed, eight failed, and ten were unresolved.

## What the Discarded Steps Changed

At 96 calls on the noisy cliff, the protected rule spent 19.91% of all online calls on probes and discarded 12.45% as incomplete simulation budgets. The minimum applies only where a skill exists. The 75% fixed control spent 74.11% on probes and discarded 1.99%. On delayed Bridge those probe shares were 36.76% and 71.03%, with 13.77% and 10.02% discarded. The protected and matched prefixes on delayed Bridge used exactly the same 382,721 calls across the blind panels. Resuming uncertainty allocation left 6.38 direct skill observations per root on average, compared with 6.51 for the matched rule and 7.49 for the 75% rule.

For the sensitivity check both sides kept the actual primitive observations from these fragments. The gap in fall probability against the 75% rule moved from −0.135 to −0.175 percentage points on the noisy cliff and from +16.81 to +16.57 on delayed Bridge. On the noisy cliff the completion gap narrowed from −1.22 to −0.73 points, inside the tolerance on point estimates. On the intermediate cliff the increase in falls against the original rule remained 9.42 points. These descriptive estimates have no confidence bounds and do not enter the promotion checks.

## Why a Quarter Can Still Miss Late Falls

This calculation uses the Bridge law after the fact. It describes clean initial probes alone. It cannot predict the final policy because simulations, later probes, primitive observations, and other states also inform that choice.

From Bridge reset the skill takes 16 to 18 calls. With a cap of 96, the 24-call floor therefore buys exactly two complete probes. The 75% fixed rule cycles through three primitives and one skill. Even three longest cycles fit alongside a depth-24 simulation. Four shortest cycles would need 76 calls. The fixed rule buys three complete probes. At 768 calls the prefix must spend at least 192. Each clean execution takes all 18 steps, so eleven clean probes use 198 calls. Shorter executions necessarily include a fall and may bring the count to twelve.

Let `q` denote the hidden fall probability of one exposed step. A clean skill crosses all three exposed positions. For `k` probes, a clean sequence therefore has probability `(1 − q)^(3k)`. Integrating over the delayed band gives `(0.88^(3k + 1) − 0.55^(3k + 1)) / (0.33 × (3k + 1))`. That is 17.03% for two probes, 8.36% for three, and 0.115% for eleven. An agent that risked only one skill from reset after two clean probes and otherwise stayed safe would fall with probability 17.03% minus 8.36%, or 8.67%. Missed risk at reset alone cannot account for the measured 30.10%. The online comparison only sees sampled outcomes.

Risk can also go undetected farther along the route. In the second blind panel on draw 15151, both protected probes from reset fell. The protected and matched policies each advanced six positions and then chose the skill. At position 6 the protected prefix contained two clean 12-step probes and the first command of one simulation also finished cleanly. The 75% fixed control saw two falls in five direct observations there. It used fast steps to position 15 and safe steps thereafter. The protected policy had an 83.23% chance of a fall and an expected return of −262.77. The fixed control had zero fall probability and a return of −24.00. This example motivates checking evidence across overlapping skills in a future experiment.

On CliffWalking, just 11 of the 37 roots have a skill. The other 26, including reset, retain the original local allocation under g. Their fitted actions can still change because they share an empirical model with those 11 roots.

## What the Budget Buys

Each policy pays for eight calibration calls per primitive in each live state, plus a fixed online cap at every root. This is 4,736 or 29,600 calls on CliffWalking and 2,160 or 14,256 on Bridge. Over 960 draws, four bands, two caps, and eight allocations this is 779,550,720 charged calls. Paired reuse of the calibration within a draw reduces physical sampling to 729,907,200 online calls plus 3,102,720 calibration calls. The suffix check reuses those same samples.

The CPU run used a single logical x86-64 processor on [HW4](../../../../measurements/hardware.md) with other work on the host. The tools were Rust 1.101.0 with edition 2024, optimization level 3, one code generation unit, and the search feature, plus Python 3.15.3. The collector finishes all bands, budgets, and controls for one draw before moving to the next. It runs each allocation in the same order on both blind panels. This measures elapsed work under contention. It excludes shared setup, scoring, writing, and compression. The fits include a companion backup without the goal preference. Only the goal preference policy contributes to this comparison.

Seconds below cover both blind panels. Sampling includes the prefix and trace columns.

| Rule | Sampling | Prefix | Trace Encoding | Fit | Suffix Fit |
|---|---:|---:|---:|---:|---:|
| 0 | 9.846 | 0.000 | 0.009 | 1.539 | 1.557 |
| 25 | 8.701 | 0.000 | 0.005 | 1.676 | 1.589 |
| 50 | 7.742 | 0.000 | 0.005 | 1.652 | 1.699 |
| 75 | 6.758 | 0.000 | 0.005 | 1.681 | 1.648 |
| max | 5.945 | 0.000 | 0.005 | 1.710 | 1.647 |
| u | 10.838 | 0.000 | 0.253 | 1.551 | 1.534 |
| p | 9.197 | 0.423 | 0.055 | 1.712 | 1.654 |
| g | 10.203 | 0.414 | 0.327 | 1.678 | 1.687 |

## Reading and Replaying the Results

The [protocol](protocol.md) fixes the metrics and margins. A case uses one law draw, one calibration set, and the same per-root seeds across allocations. The 0, 25, 50, and 75 labels are target probe percentages. `max` retains at least one full simulation. The original uncertainty rule is `u`. The protected prefix is followed by uncertainty allocation in `g` and only UCT in `p`. The `tail` prefix denotes a separate fit that also uses paid suffix primitives. Its fixed comparisons retain the main fit's selection. This sensitivity check changes the evidence available at fitting time alone.

The [matrix](../../../../measurements/samples.md) (`matrix.tsv`) reports all methods, both starting distributions, and the mean of the worst 5% of expected reset returns. Its loss counts and worst case use the fixed return winner as reference. The [paired results](../../../../measurements/samples.md) (`primary.tsv`) list each planned reference, failure increases, and worst losses. Each pair of bounds gives the lower and upper one-sided limits. The primary correction covers joint claims. `NA` in the gate column means insufficient changes in fall probability. It blocks promotion even if the remaining comparisons pass and takes precedence over any other failed checks on the same row.

The [decisions](../../../../measurements/samples.md) (`decision.tsv`) count identical references once. In a single band and budget, `recommend` describes only whether that cell passed. In particular, intermediate CliffWalking at 768 calls passed its transfer checks. Only the `all` row decides whether to recommend the allocation across tasks.

The [cost table](../../../../measurements/samples.md) (`costs.tsv`) reports means per root through `goals`, then fractions of the online cap and total counts for eligible roots and their protected prefixes. Each raw `calls` row stores a ledger per state, in numerical order. After the 17 numeric entries comes a base-36 digit per protected probe encoding duration minus one plus 18 on a fall. For u and g, a vertical bar introduces groups of four base-36 digits for all accepted samples. They encode the command index plus five for a probe, the same duration and fall code for that first command, total paid length, and total falls. Each timing file records nanoseconds by allocation for sampling, the prefix within it, trace encoding within it, the main fit, and the sensitivity fit. Timings can change between runs.

Use Python 3.11 or newer and Rust 1.91 or newer. Run the small tests in a fresh checkout. The optional compiled check uses four synthetic draw IDs starting at 17000 and seed 999. It verifies 512 policies and compares all five common controls with the [previous collector](../reuse/collect.rs).

```sh
set -eu
d=crates/bench/compare/compute/risk/minimum
python3 -BS "$d/test_minimum.py"
python3 -BS "$d/smoke.py"
```

For the archived check, set `records` to the absolute path of the extracted minimum study directory containing the four panel files and their four timing files. Reconstruct the frozen measurement sources from the repository root. The optional details directory receives separate blind panels and state totals. Missing records fail the check.

```sh
mkdir -p archives/lab
work=$(mktemp -d "$PWD/archives/lab/minimum.XXXXXXXX")
python3 -BS scripts/measurements.py sources --output "$work/source"
python3 -BS "$work/source/$d/check.py" --records "$records" --details "$work/details"
```

A fresh collection is separate. The [runner](runner.py) verifies the [source fingerprints](../../../../measurements/samples.md) (`sources.tsv`) and [seed commitments](../../../../measurements/samples.md) (`commitments.tsv`). The default repeat procedure collects development and validation first. It replays both panels and checks the sealed [selection](../../../../measurements/samples.md) (`selection.tsv`) before either blind panel. Each complete review reconstructs the probe allocations for u and g, refits both readouts independently, propagates outcomes forward, and recomputes the controls, costs, and statistics. The [record digests](records.sha256) cover uncompressed CSV bytes.

```sh
python3 -BS "$work/source/$d/runner.py" --records "$work/repeat"
python3 -BS "$work/source/$d/check.py" --records "$work/repeat"
```
