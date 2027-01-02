# Search with Hidden Forecast Dependence

**Keep the tuned fixed width of two for these menus.** The moment rule for placing a four-candidate search improved on fixed placement at that width. The tuned policy searched two candidates on twice as many menus and had higher mean return than the moment rule in all eight scenarios. Missed opportunities on individual menus rule out replacement even when the comparison uses equal widths. This experiment leaves library defaults unchanged.

## Comparison

We hid observation identifiers in the [contract search](../dependence/README.md). A pool contains eight menus of 32 offers each. The policy receives two counts of successes from n trials per offer, with n of 4, 5, or 6. Within a menu, an unknown probability controls the copying of individual trials between counts. The first pair is always independent. Before search the policy cannot see individual trial outcomes, copy probabilities, or true offer values. Only a privileged control receives the number of copies.

The [protocol](protocol.md) uses disagreement across offers to estimate the variance of the average forecast. Moment searches the menus with the smallest estimated effective sample size. Equal size uses only the number of matching counts at each n and a linear interpolation under a uniform offer prior. Nominal ranks by n alone. Raw drops the correction for variation in the underlying offers. Proxy ranks a heuristic opportunity to improve the leading choice. Scaled adjusts the variance in this heuristic. These schedules all search four candidates on B/8 menus. The fixed schedules search the first B/(2W) menus at width W. Each paid candidate receives two visits. Zero uses the seeded fallback among the highest forecast ties. All methods pay for the eight initial rows and the same initial readout. A menu's expected return is nine times the selected offer's true success probability, available only for evaluation.

Only the fixed width used labels for selection. [Development and validation](../../../../measurements/samples.md) (`selected.tsv`) each used 192 pools under low dependence and uniform priors. Both budgets advanced widths two and four and selected two before blind collection. The placement rules use no calibration labels. Offline calibration diagnostics use the blind observations solely for evaluation.

Two independent blind panels of 2,112 pools each share no development seeds. Each pool supplies four paired views and both budgets. Low uses copy probabilities between 1/8 and 3/8. Mixed assigns each menu an independent half chance of adding 1/2 to this probability. Prior changes only the offer distribution, replacing uniform rates with Beta(3,1) rates on a random half in expectation. Both crosses these changes using independent flags. The four views share the underlying random draws and the two budgets share each view. All results concern one task family.

## Return and Placement

The table shows mean expected return per menu for zero and fixed two. The remaining columns show paired differences. The last two include one-sided lower bounds at a tail of 0.05/80. The [registered return and risk tests](../../../../measurements/samples.md) (`tests.tsv`) report the first nine items of the protocol. A return improvement requires a positive pooled lower bound and a positive observed gain in each panel. The tenth item appears in the [timing table](../../../../measurements/samples.md) (`timing.tsv`). The [summary](../../../../measurements/samples.md) (`summary.tsv`) reports the joint requirements using Arm timing only. Additional [paired intervals](../../../../measurements/samples.md) (`paired.tsv`) are descriptive at 95%.

| View | B | Zero | Fixed Two | Moment Minus Fixed Two | Moment Minus Fixed Four | Moment Minus Nominal (Lower) | Equal Size Minus Nominal (Lower) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Low | 16 | 8.1229 | 8.2317 | −0.0154 | 0.0109 | 0.00029 (−0.00621) | 0.00303 (−0.00325) |
| Low | 32 | 8.1229 | 8.3263 | −0.0330 | 0.0132 | −0.00626 (−0.01230) | −0.00250 (−0.00836) |
| Prior | 16 | 8.2116 | 8.3092 | −0.0104 | 0.0088 | 0.00098 (−0.00507) | 0.00012 (−0.00572) |
| Prior | 32 | 8.2116 | 8.3941 | −0.0236 | 0.0118 | −0.00474 (−0.01028) | −0.00256 (−0.00815) |
| Mixed | 16 | 8.0378 | 8.1651 | −0.0082 | 0.0229 | 0.00777 (0.00063) | 0.01134 (0.00395) |
| Mixed | 32 | 8.0378 | 8.2795 | −0.0255 | 0.0278 | 0.00716 (−0.00014) | 0.00859 (0.00132) |
| Both | 16 | 8.1418 | 8.2518 | −0.0048 | 0.0168 | 0.00616 (−0.00042) | 0.00686 (0.00013) |
| Both | 32 | 8.1418 | 8.3520 | −0.0169 | 0.0229 | 0.00639 (−0.00033) | 0.00780 (0.00093) |

Moment cleared the component bounds against zero, fixed four, and fixed eight throughout. It never cleared those against fixed two, equal size, raw, or proxy. A comparison with fixed four cannot isolate dependence estimation. For instance, under low dependence at 32 visits, nominal alone gained 0.0195 over fixed four, compared with 0.0132 for moment. The gain of moment over nominal cleared the bound only under mixed dependence at 16 visits. For both shifts at 16 visits, the descriptive interval against fixed two included zero, from −0.0101 to 0.0004.

Equal size improved over nominal in all four scenarios with mixed dependence. Its four point gains exceeded those of moment. None of the corrected lower bounds for retaining 90% of moment's gain cleared zero. The fraction of 10.58 under low dependence at 16 visits uses a denominator of just 0.000286. Interpret the paired contrast instead of this unstable ratio. The additional timing and risk requirements apply to moment. Equal size also trailed fixed two by 0.0041 to 0.0293 descriptively. At width two, adaptive placement remains open at 16 visits. At 32 visits fixed two already searches every menu.

At 16 visits with mixed dependence, moment and nominal placed search differently in 3,175 pools but changed the final actions in 1,949. Moment and equal size differed in placement in 2,304 pools and in decisions in 1,352. The privileged control's mean exceeded moment's by 0.0041. Even exact copy counts leave the value of a search uncertain. The exploratory scaled score improved over proxy by 0.00704 here and fell behind by 0.00301 at 32 visits under low dependence. The scaled score also edged above fixed two in the mixed view at 16 visits, 8.16664 against 8.16514. The exploratory comparison has no paired interval against fixed two and establishes no consistent advantage.

[Coverage and decisions](../../../../measurements/samples.md) (`quality.tsv`) also differed. With mixed dependence and 32 visits, fixed four covered a best offer on 17,695 of 33,792 menus and picked one on 11,440. Moment covered 17,575 and picked 11,505. Fixed two covered 16,644 and picked 11,642. Coverage on a skipped menu means the fallback was optimal. Mean regret was 0.447 for fixed two, 0.472 for moment, and 0.689 for zero.

## What Disagreement Revealed

[Calibration](../../../../measurements/samples.md) (`calibration.tsv`) compares estimated error correlation with its generating value per menu. Under mixed dependence, mean absolute error was 0.125 for moment, 0.123 for raw, 0.171 for equal size, and 0.024 using identifiers. The corresponding values with both shifts were 0.126, 0.129, 0.168, and 0.024. More accurate correlation estimates did not reliably yield better placements.

The estimate uses a ratio of two noisy statistics and then clips it. Under low dependence, true mean correlation was 0.198. Moment averaged 0.226 and projected 6,837 of 33,792 estimates to zero correlation from below. Four estimates exceeded the other endpoint. Under mixed dependence those counts were 3,507 and 621. Equal size averaged 0.323 against true correlation 0.395 in the mixed view. Its linear interpolation is biased even at the population match rate. For six trials at copy probability 0.25, the exact expected match rate of 0.38281 maps to a copy probability of about 0.128. Inverting the exact uniform-prior curve offline changed mean absolute error from 0.171 to 0.166 in the mixed view. This diagnostic did not select any actions. The alternative prior changes match rates too.

No menu had all counts equal or a zero variation denominator, so the two [exclusion checks](../../../../measurements/samples.md) (`sensitivity.tsv`) retained every pool. Under low dependence, moment reversed 11,011 of 78,822 pairs with unequal nominal sizes despite zero true reversals. Under mixed dependence, it recovered 8,747 of 12,892 true reversals and flagged another 6,102 incorrectly. These pair counts share menus and pools. At low dependence both priors showed small positive point differences against nominal at 16 visits and negative ones at 32. The ranking errors alone cannot explain the return differences.

## Severe Losses

One menu losing more than 0.5 flags the entire pool. The table gives affected pools divided by pools where any action changed relative to the named reference. The denominator for the unconditional rate is always 4,224 per row. Both rates must have upper limits below 5%. The guard assumes independent trials and a uniform prior and protects the fallback. Dependencies and the changed prior can break its calibration.

| View | B | Against Zero | Against Fixed Two | Against Fixed Four |
| --- | ---: | ---: | ---: | ---: |
| Low | 16 | 50 / 2,265 | 1,584 / 2,972 | 1,295 / 2,800 |
| Low | 32 | 93 / 3,358 | 1,817 / 3,089 | 1,511 / 3,007 |
| Prior | 16 | 49 / 2,336 | 1,537 / 3,027 | 1,369 / 2,929 |
| Prior | 32 | 94 / 3,492 | 1,783 / 3,208 | 1,578 / 3,119 |
| Mixed | 16 | 62 / 2,528 | 1,660 / 3,135 | 1,364 / 2,922 |
| Mixed | 32 | 95 / 3,591 | 1,926 / 3,297 | 1,603 / 3,135 |
| Both | 16 | 51 / 2,550 | 1,635 / 3,199 | 1,406 / 3,026 |
| Both | 32 | 92 / 3,623 | 1,844 / 3,332 | 1,635 / 3,202 |

Against zero the maximum upper limit was 3.09% overall and 3.81% among changed pools, rounding upward. Against fixed two the observed rates reached 45.60% and 58.82%. Against fixed four they reached 38.71% and 51.13%. A pool can also have a large gain elsewhere. With mixed dependence and 32 visits, moment beat fixed four by more than 0.5 somewhere in 1,874 pools and lost that much somewhere in 1,603. Against fixed two in that view moment lost severely in 1,926 pools and gained severely in 1,623. Reversing the substitution would also violate the risk limit. Even the simpler equal size rule suffered a severe loss against fixed two in 1,947 pools there. Fixed two also had costs against zero, losing severely in 128 of its 3,775 changed pools.

The guard reduced severe losses against zero in the mixed view at 32 visits from 359 pools to 95 and reduced mean return from 8.3025 to 8.2540. It accepted 5,420 of 8,976 proposed changes. Predicted pool risk averaged 1.94% against 2.25% observed. These summaries offer no conditional guarantee for a particular decision.

Two examples use zero-based indices and 32 visits. In blind B, mixed view, pool 678, menu 5, the initial leaders tied at 11 of 12. Moment skipped the menu and retained offer 20 worth 2.256. Fixed two observed 5 and 15 successes and chose offer 7 worth 8.332. In blind A, low view, pool 1,646, menu 0, both methods switched after seeing 14 and 16 successes for the first two offers. Their choice was worth 5.876 against 8.424 for the fallback.

## Computation

The [collection ledger](../../../../measurements/samples.md) (`collection.tsv`) separates selection and blind costs. The two selection panels used 24,576 initial and 55,296 recurrent rows, including zero search, and took 69.83 milliseconds for decisions. Two blind panels used 3,244,032 initial and 8,921,088 recurrent rows in 405,504 eight-menu decisions. Both budgets ran all twelve methods in all four views. This took 10.219 seconds of decision work plus 146.01 milliseconds to generate the shared observations. The four risk tables took 4.54 milliseconds in total. These totals exclude serialization, compression, independent review, and compilation.

One deployment uses eight initial rows plus B recurrent rows and B visits for a paid method. Each paid method reads 8B additional payment observations. For example, over 4,224 mixed pools at 32 visits one method has 10,805,312 nominal forecast observations, 8,653,314 distinct ones, and 1,081,344 payment observations. These counts distinguish inputs from primitive uniform draws, which include unused alternatives for paired simulation. Zero spends the initial rows only. No mechanism saves visits on the paid schedules.

[Mean decision times](../../../../measurements/samples.md) (`costs.tsv`) in microseconds per pool include fitting from counts, scheduling, the initial predictions, recurrent search with payment fitting, readout, protection, and release. The mean includes 0.538 microseconds for the risk table per paid deployment, amortized across one blind panel. Moment scheduling took 0.396 to 0.410 microseconds. The last two columns give the lower bounds for 1.02 times the fixed decision time minus moment decision time. The equal table charges cancel outside this multiplier.

| View | B | Zero | Fixed Two | Fixed Four | Moment | Equal Size | Proxy | Lower vs Two | Lower vs Four |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Low | 16 | 8.41 | 21.38 | 20.99 | 21.30 | 21.15 | 22.59 | 0.391 | −0.013 |
| Low | 32 | 8.28 | 33.93 | 32.87 | 33.19 | 33.05 | 34.35 | 1.280 | 0.219 |
| Prior | 16 | 8.35 | 21.26 | 20.88 | 21.22 | 21.05 | 22.43 | 0.341 | −0.075 |
| Prior | 32 | 8.25 | 33.72 | 32.74 | 33.06 | 32.86 | 34.19 | 1.201 | 0.176 |
| Mixed | 16 | 8.38 | 21.41 | 20.99 | 21.30 | 21.09 | 22.61 | 0.414 | −0.015 |
| Mixed | 32 | 8.28 | 33.92 | 32.87 | 33.17 | 33.02 | 34.33 | 1.266 | 0.222 |
| Both | 16 | 8.35 | 21.25 | 20.79 | 21.23 | 21.00 | 22.43 | 0.308 | −0.169 |
| Both | 32 | 8.24 | 33.79 | 32.70 | 33.04 | 32.81 | 34.17 | 1.288 | 0.170 |

On Arm the [two percent timing requirement](../../../../measurements/samples.md) (`timing.tsv`) passed with 32 visits. At 16 visits the bounds against fixed four did not clear zero. With both shifts the point estimate also missed the margin by 0.0368 microseconds. In the three other views the point estimates were within the margin. Decisions at the 1.02 multiplier agreed at lags 4 and 16. For the descriptive comparison without a margin against fixed two under mixed dependence at 16 visits, the lower bound changed from −0.00160 at lag 4 to 0.01138 at lag 16. The auxiliary two percent comparison against fixed eight never passed. The estimates use 88 blocks of 24 pools per panel, with order balanced inside each cell. A single process per panel leaves process variability unmeasured. Generation of counts and payment bits occurs before decision timing. These costs describe one serial contract model.

We used pinned [HW1](../../../../measurements/hardware.md) on AArch64 Linux with glibc 2.43. Rust and Cargo were 1.101.0. Zig 0.17.1 linked the Arm executable against a glibc 2.31 target. Cross-compilation with reusable library objects took 31.8 seconds. Its SHA-256 was `396d63b84713075c929b0f6ff666c2af7154a909e907dc7058451bfe0dd3e274`. A clean native x86-64 build took 105.8 seconds. Python 3.12.12 reproduced the observations and decisions from the seeds. Python 3.15.3 also reproduced every original table.

### Separate Clock Replay

We replayed the same four panels on a four-vCPU x86-64 Linux virtual machine using glibc 2.39 and processor 2. The guest used [HW8](../../../../measurements/hardware.md). Two other serial experiments preceded this run. No other experiment shared the guest during collection. Load on the underlying host is unknown. The stripped native executable had SHA-256 `343fdc15f47e3ca1b7221effae7f794bf1c9cab82a11d9ba871bff760ec3f2f9`.

All [four signatures](../../../../measurements/samples.md) (`decisions.tsv`) matched, including every observation, score, paid prefix, and final action. The same pools provide no additional independent evidence for return or risk. The [supplemental clock table](../../../../measurements/samples.md) (`replay.tsv`) shows latency percentiles and repeats the timing calculation for both fixed references. It uses the 1.02 multiplier and lag 4 for the lower bound, with a separate flag for any change in outcome at lag 16. At 32 visits the bounds against fixed two were positive in all four views. Against fixed four the point margins were positive, from 0.148 to 0.319 microseconds, while the lower bounds ranged from −0.429 to −0.234. The joint comparison cleared neither budget on this host. In the mixed view at 32 visits, moment averaged 31.26 microseconds with a median of 24.41 and a 99th percentile of 68.27. The replay leaves the Arm result at 32 visits unconfirmed. Different pass rates alone do not establish an effect of architecture or host.

## Reproduction

Use the registered source tree with Cargo dependencies available offline. Run from the repository root. The [source inventory](source.sha256) covers the collector, reviewers, frozen protocol, seed commitments, inherited modules, and build inputs. The [revealed salts](../../../../measurements/samples.md) (`seeds.json`) let a clean checkout regenerate every job without a record archive. The local commitments have no independent custodian or timestamp. The panels completed without interruption.

Run the ordinary tests without observations.

```sh
src=crates/bench/compare/compute/width/latent
sha256sum --check --quiet "$src/source.sha256"
python3 -BS "$src/test_latent.py"
mkdir -p archives/lab
work=$(mktemp -d archives/lab/latent.XXXXXXXX)
python3 -BS "$src/build.py" --work "$work" --check
```

For fresh collection, set `cpu` to an available processor. Build on the target host or use `--arm` with an installed Rust target and Zig to cross-compile `latent-arm` for AArch64 Linux. Use the target machine for all four runs, with a separate process per panel. Allow the blind jobs only after confirming the fixed selection. Compress only after timing each pair of panels.

```sh
set -eu
cpu=0
python3 -BS "$src/build.py" --work "$work"
mkdir "$work/new" "$work/choice"
for p in dev validation blind-a blind-b
do
    python3 -BS "$src/review.py" --jobs "$p" > "$work/$p.jobs"
done
for p in dev validation
do
    taskset -c "$cpu" "$work/latent-run" < "$work/$p.jobs" > "$work/$p.tsv"
done
for p in dev validation
do
    gzip -n -5 -c "$work/$p.tsv" > "$work/choice/$p.tsv.gz"
done
python3 -BS "$src/review.py" --records "$work/choice" --select > "$work/choice.tsv"
cmp "$work/choice.tsv" "$src/selected.tsv"
for p in blind-a blind-b
do
    taskset -c "$cpu" "$work/latent-run" < "$work/$p.jobs" > "$work/$p.tsv"
done
for p in blind-a blind-b
do
    gzip -n -5 -c "$work/$p.tsv" > "$work/new/$p.tsv.gz"
done
cp "$work/choice/"*.tsv.gz "$work/new/"
python3 -BS "$src/review.py" --fresh "$work/new"
python3 -BS "$src/replay.py" --fresh "$work/new"
```

For a full archive review point `records` at the restored group containing `arm/` and `x86/`. The commands require every panel. The first checks all Arm measurements, source and archive digests, selection, [deterministic signatures](../../../../measurements/samples.md) (`decisions.tsv`), and result tables. The second checks the other host's physical records, the same deterministic signatures, and its timing summary.

```sh
python3 -BS "$src/review.py" --records "$records/arm"
python3 -BS "$src/replay.py" --records "$records/x86"
```

The Python reviewer regenerates every count and hidden label, ranks sizes with rational arithmetic, recomputes the two proxy scores at 46 decimal digits of precision, and checks all paid prefixes and protected actions. It verifies 2,195 rounded risk entries using exact integer polynomial integration, independently of the Rust quadrature. Fresh review retains every deterministic field. It checks time accounting and reports new times without requiring the old clock values.
