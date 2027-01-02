# When to Choose an Average

**For uniform averages on Recovery and Throughput, use the full training budget when all actions are sampled at five ordered anchors.** On these two familiar tasks, extending training improved return on all three grids at matched checkpoint ages and target phases. Choosing an average early on independent observations and then training on those observations failed to beat ranking with all training samples. Both empirical tables beat the early selector at both budgets on both tasks.

The [earlier study](../holdout/README.md) reserved the last quarter of the observations for ranking. Shortening training also changed the window and the timing of checkpoint reads. The [new protocol](protocol.md) separates these changes on fresh paired fits. One sweep yields 90 transitions. A learner first trains for N = 252 or 504 sweeps on stream X. It can stop there or continue on independent stream V to T = 336 or 672 sweeps. The two budgets share prefixes of X and V.

Each of two new blind panels supplied 1,024 fits per task. A fit contributes one return per policy and budget, averaged over 96 unseen starts in the middle half of the context range. Neither training nor ranking uses outcomes there. Separate [development fits](../../../../measurements/samples.md) (`development.tsv`) chose among seven averages by exact return at observed starts. We [locked the winners](../../../../measurements/samples.md) (`selected.tsv`) before [validation](../../../../measurements/samples.md) (`validation.tsv`). The full aligned winner K was uniform in all four settings. K and the uniform control supply identical evidence here. We retained both in the adjustment. The [previous development panel](../../../../measurements/samples.md) (`../holdout/selected.tsv`) had picked the exponential average with incoming weight 0.25 at 336 and the last seven checkpoints at 672. Development choices can change across samples.

## Does a Longer Fit Help at Matched Ages?

We observed the same trajectory on three grids of nine checkpoints. R uses the short schedule, A uses the longer schedule aligned to copies every 28 updates, and M moves the interior reads of A to the target phases of R. Each grid ends at the last update of the fit. Moving a grid from N to T preserves every checkpoint age and phase.

The first three columns of changes compare T with N under uniform weights. The last column compares A with M at full length. All values are paired changes in expected return. The intervals span the outer endpoints of the adjusted normal and bootstrap intervals, rounded outward.

| Task | T | Longer Fit on R | Longer Fit on M | Longer Fit on A | Full A Minus M [Interval] |
|---|---:|---:|---:|---:|---:|
| Recovery | 336 | +0.002612 | +0.003828 | +0.003874 | +0.000099 [−0.000205, +0.000404] |
| Recovery | 672 | +0.001707 | +0.002707 | +0.002668 | +0.000110 [−0.000231, +0.000450] |
| Throughput | 336 | +0.004202 | +0.008572 | +0.009159 | +0.000096 [−0.000224, +0.000416] |
| Throughput | 672 | +0.002273 | +0.004130 | +0.003943 | +0.000026 [−0.000229, +0.000282] |

All 12 distinct length comparisons passed the gain criteria. The smallest adjusted lower endpoint was +0.001251. There was at most one severe decline per comparison. Extending training adds observations, gradient steps, and target copies together. This comparison cannot price a single transition.

At T, A and M reached practical parity four times. At N they reached parity only on Recovery at 336. The largest absolute difference at N was −0.000491 on Throughput at 336. A and M match the endpoints and mean age under uniform weights. Their mean ages were 112 updates at 336 and 224 at 672. They differ in spacing and the second moment of age. At 336 the mean squared ages were 17,771 for A and 17,662 for M, rounded to the nearest squared update. Moving reads alone cannot identify the effect of changing how often the target refreshes.

The [two paths](../../../../measurements/samples.md) (`balance.tsv`) show why the original difference depends on the order of the changes. On Throughput at 336, moving from R to M at N cost 0.005674. Taking that step at T cost 0.001304. Starting the wide window at update 28 includes much earlier training. [Tuning each grid](../../../../measurements/samples.md) (`sensitivity.tsv`) selected the last five checkpoints for NM in this setting and raised its mean by 0.006693 over uniform. With separate tuning, the observed TM minus NM difference fell from 0.008572 to 0.001879. This sensitivity check is descriptive.

## Does Early Selection Help?

H ranks seven short averages on V and stops. S locks that rule index, continues training on V, and deploys the rule on the aligned full grid. Full reuse ranks the final candidates using X and V together. NR and TA identify the endpoint and grid. The [policy table](../../../../measurements/samples.md) (`matrix.tsv`) also reports return at stage zero, regret against optimal action values, and the fraction of optimal decisions.

| Task | T | S | S Minus Full Reuse [Interval] | Severe Declines / Gains | S Minus H | S Minus K on TA |
|---|---:|---:|---:|---:|---:|---:|
| Recovery | 336 | 0.983641 | −0.000896 [−0.001316, −0.000483] | 4 / 1 | +0.000656 | −0.000211 |
| Recovery | 672 | 0.986141 | −0.001229 [−0.001623, −0.000840] | 1 / 0 | +0.000376 | −0.000687 |
| Throughput | 336 | 0.021936 | −0.000243 [−0.000577, +0.000091] | 0 / 1 | +0.002117 | +0.000665 |
| Throughput | 672 | 0.025838 | −0.000601 [−0.000890, −0.000312] | 0 / 2 | +0.001192 | −0.000260 |

All four comparisons ruled out a useful gain for S over full reuse. Only Recovery at 672 established a useful loss. Its worst decline was 0.038597 at fit 933 in panel A. Against H, S passed on Throughput at 672. At 336 the Throughput interval was [+0.001546, +0.002696], but six severe declines put the upper risk limit at 1.026%. Both Recovery comparisons remained open. Their intervals for S minus H were [+0.000064, +0.001246] and [−0.000220, +0.000968]. Against K or uniform on TA, three comparisons ruled out a useful gain for S. Throughput at 336 remained open with [+0.000288, +0.001049].

- **Matched data counts.** Rank the same short candidates on every third sweep of X, then deploy the rule on TA. A second control ranks the final candidates on V alone. Each reached parity with S three times. Both ruled out a useful gain for S in the remaining setting, Recovery at 672. Ranking the short candidates on all X reached parity twice and ruled out a useful gain twice. Deploying the early rule on TR instead of TA left one comparison open and ruled out a useful gain for S three times.
- **Which fixed control matters?** On Throughput at 336, H gained 0.001541 over K carried back to NR. Against the separately tuned NR winner it gained only 0.000259 [−0.000043, +0.000562]. H passed against that tuned control in none of the four settings. Its comparison on Recovery at 672 reached parity. On Throughput at 672, H minus K on NR and H minus the tuned NR winner are the same comparison because both choices were uniform. Directly comparing H with K on TA established three losses and ruled out a useful gain on Recovery at 336.
- **What the selector sees.** At observed states, [pairwise ranking agreement](../../../../measurements/samples.md) (`ranking.tsv`) on V ranged from 66.3% to 77.3%, higher in each setting than on the equally large subset of X. Full reuse agreed with 73.7% to 85.0% of orderings on the final candidates. Estimated ties receive half credit. True ties are excluded. Better ranking on one candidate set gives no guarantee on later averages or unseen states.
- **Planning controls.** S lost 0.006427 to 0.009799 on average against local interpolation and quadratic regression of empirical action values. Every comparison passed in favor of the table. S had 27 to 124 severe declines per comparison against these tables and no severe gains. These methods exploit the ordered coordinate and the full action coverage at five anchors.

The [108 comparisons](../../../../measurements/samples.md) (`contrasts.tsv`) use family error 5% split between mean intervals and exact one-sided binomial limits. A useful gain requires both lower limits above 0.0005, positive means in both panels, and an upper bound below 1% for declines of at least 0.025. Losses reverse the signs. Parity requires both intervals inside ±0.0005 and both risk bounds below 1%. [Extreme fits and counts](../../../../measurements/samples.md) (`cases.tsv`) include declines and gains at a second, descriptive threshold of 2.5% of each task's return range on four common anchors. S lost that much against full reuse 80 to 199 times per setting. Mean coverage is approximate, and the limits condition on the development choices. A true severe loss rate of 0.1% still gives about a 13% chance of seeing none in 2,048 fits.

## What Does Selection Cost?

The [cost table](../../../../measurements/samples.md) (`costs.tsv`) separates the work of a single policy from [shared collection](../../../../measurements/samples.md) (`panels.tsv`). S and full reuse both draw 30,240 or 60,480 transitions and train on all of them. Compared with H, they each add 84 or 168 updates. The mean time of those extra updates was 0.55 to 0.58 milliseconds at 336 and 1.09 to 1.15 milliseconds at 672. Over the full fit, T updates cost 2.21 to 4.61 milliseconds. A trained network needs one prediction per deployed state.

| Method | Ranking Inputs at 336 / 672 | Predictions for Ranking | Average Updates | Bytes for Averages | Bytes for Buffered V |
|---|---:|---:|---:|---:|---:|
| H | 7,560 / 15,120 | 210 | 63 | 12,712 | 0 |
| S | 7,560 / 15,120 | 210 | 108 | 25,424 | 181,440 / 362,880 |
| Early reuse of all X | 22,680 / 45,360 | 210 | 108 | 25,424 | 0 |
| Matched reuse | 7,560 / 15,120 | 210 | 108 | 25,424 | 0 |
| Late ranking on V | 7,560 / 15,120 | 210 | 63 | 12,712 | 0 |
| Full reuse | 30,240 / 60,480 | 210 | 63 | 12,712 | 0 |
| Fixed or uniform | 0 | 0 | 9 | 1,816 | 0 |

S needs the NR candidates and earlier TA reads when V becomes available. Six TA reads have already occurred by N. The [ledger](ledger.py) charges 63 updates to the NR averages, 42 for the seven partial TA averages, and three after selection. The shared worker continues computing every rule for comparison. A standalone implementation can drop the other six. An alternative stores six TA snapshots, up to 10,896 bytes in addition to the seven NR averages. The last read is the online model at N. Using that model directly reduces the snapshot cost to 9,080 bytes. For the TR control, the corresponding upper bound is five snapshots or 9,080 bytes, reducible to 7,264. Keeping snapshots defers the averaging work.

Each model stores 227 double precision weights. Each buffered sweep occupies 2,160 bytes. S can instead regenerate V from a seed at the price of repeating those draws. Here it buffers V for continuation. Full reuse and late ranking can process V as it arrives. The table counts array contents and excludes temporary activations, optimizer state, allocator overhead, and instrumentation. Selectors also need empirical reward sums and successor counts. One 90-entry aggregate occupies 1,440 bytes on this build. The paired worker holds four aggregates for X, its subset, V, and their pooled result using all X and V. It also holds 168 buffered sweeps and clones the learner once per budget. Local interpolation inside the gap needs 288 bytes for deployment and quadratic regression needs 432.

The selector evaluates 210 empirical backups. S took 13 to 28 microseconds to accumulate V, 50 to 107 to buffer it, 23 to 30 for averages, and 16 to 17 for probes and ranking. Full reuse took 54 to 115 microseconds to accumulate and merge both streams. The table controls share that merge and use 90 planning backups. S took 70 to 75 nanoseconds per deployed state over batches of 96. Table predictions took about five. Neural timers include tie checks. The worker rotates candidate inference order and alternates which table runs first. These are component means subject to contention, timer overhead, and shared work. Their sums cannot establish an end-to-end speedup.

### Collection and Review

Development consumed 15,482,880 transitions and 193,536 updates across 256 fits, including all tuning and comparison arms. This shared development expense is separate from the costs per fit. K, the tuned NR control, and the selectors that use tuned rules for ties rely on this tuning. Uniform alone and the individual tables need none. The 128 validation fits cost 7,741,440 transitions and 96,768 updates. The 4,096 blind fits cost 247,726,080 transitions and 3,096,576 updates. Each fit shares 672 distinct sweeps and performs 504 + 84 + 168 updates for the two budgets. Two earlier debug fits on disjoint seeds consumed another 120,960 transitions and 1,512 updates. They checked the observed data format only and enter no estimates.

We collected on the shared machine [HW4](../../../../measurements/hardware.md) running x86-64 Linux with Rust 1.101.0 and Python 3.15.3. The [build helper](build.py) places the unchanged definitions from the [holdout worker](../holdout/worker.rs) before the [new worker](worker.rs) and compiles from standard input with Rust edition 2024, optimization level 3, and one code generation unit. Two local workers returned results in seed order. Each panel finished before the next started. The four panels took 0.87, 0.46, 7.65, and 10.07 seconds. Checking development and locking all choices added 1.44 seconds. Validation checks took 1.01 seconds. These figures exclude compilation and final review.

The first full offline review took 132.46 seconds. Checking a separate backup took 141.84 seconds. A separate calculation on the backup also reconstructed the 108 paired mean changes, panel means, extremes, and severe counts. Direct binomial sums checked all 216 reported risk limits. A clean source copy with Python 3.12.12 regenerated all four uncompressed payloads and the exact development choices. The fresh review took 165.02 seconds and matched every deterministic summary. A repeated optimizer run or a second calculation on the same seeds adds no statistical observations.

## Reproduce

Use Python 3.11 or newer with the standard library and Rust 1.91 or newer. Run the following commands at the repository root. These tests need no archive or network access.

```sh
study=crates/bench/compare/compute/history/phase
(cd "$study/.." && sha256sum --quiet -c phase/source.sha256)
(cd "$study" && sha256sum --quiet -c commitment.sha256)
python3 -BS "$study/test_phase.py"
python3 -BS "$study/build.py" --test
```

Set `records` to the directory containing the [ten archived files](records.sha256). The [review](check.py) checks files and compact results, including uncompressed payloads. A missing, unexpected, or corrupted file fails the review.

```sh
python3 -BS "$study/check.py" --records "$records"
```

The [independent counter](../holdout/recount.rs) recreates every observation count. Python checks the first job of each task and panel directly. Review verifies every recorded schedule, empirical table, ranking, chosen rule, and table action. It recomputes all reported gap returns by forward propagation and backward induction. To check a recorded risk limit, sum the binomial masses through its severe count with 2,048 trials and that limit as the probability. The sum should equal 0.025 / 216 up to rounding. For the first fit of each task and panel, it also reconstructs all seven averages from nine snapshots on each grid. The remaining fits store greedy actions and tie counts. Only retraining repeats optimizer updates.

For a new collection, start with an empty directory. These commands need no previous archive. The fresh review checks [payload digests](../../../../measurements/samples.md) (`payload.tsv`) and deterministic summaries while allowing differences in compression and times.

```sh
mkdir -p archives/lab
work=$(mktemp -d "$PWD/archives/lab/phase.XXXXXXXX")
python3 -BS "$study/collect_phase.py" --records "$work/records"
python3 -BS "$study/check.py" --records "$work/records" --fresh
```

The [collector](collect_phase.py) stops if a worker fails. It can leave an incomplete prefix of a panel without final metadata or records from other running fits. Preserve that directory for diagnosis. Repeat in a new empty directory with the same commitments. The seed and source digests document local choices. They provide no independent timestamp or external custody.
