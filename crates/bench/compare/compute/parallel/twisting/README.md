# An Alert Can Reduce Risk Estimation Error and Still Increase Losses

**Defer this implementation.** Simulated service requests get three noisy reports before a deadline. Guided gives each alert four times the parent selection weight and corrects every child's mass. Only the simulator knows whether a request has already been resolved. Accepting a new request earns one on success and loses 63 on failure. Declining earns zero.

With reliable reports, [a finite-width proof](bounds.md) guarantees over 15% lower variance than independent simulation for three schedules. It covers the absolute risk estimate under this absorbing process, fresh indicators, and multinomial parent draws. Normalization, fixed quotas, decisions, and CPU time lie outside the proof. In [development](protocol.md), a tuned quota earned more than Guided, while independent simulation bought more precision per CPU second. Policy changes remain unconfirmed.

## Reliable Signal

Accuracy is 15/16. Guided selects at steps 8, 16, and 24. Direct continues every path once. Each width has four equally weighted retention rates with 256 paired repeats each. Dividing mean squared errors across rates gives Guided to Direct ratios of 0.722 and 0.689 against exact ratios of 0.691 and 0.692. Averaging individual exact ratios gives 0.645 and 0.646. At width 32 and retention 232/256 the sample ratio reached 1.030 against an exact 0.760.

The primary rows subtract sampled Direct from Guided. The additional rows subtract exact Direct using its probability of fewer than N/64 failures in N independent trials. Loss means accepting and then missing the deadline. Parentheses give standard errors from within-rate variation of paired differences or, against exact Direct, Guided alone.

| Width | Direct | Direct Return | Direct Loss | Return Change | Loss Change in Percentage Points |
|---|---|---|---|---|---|
| 32 | Sampled | −0.0963 | 0.996% | +0.0539 (0.0184) | −0.116 (0.051) |
| 32 | Exact | −0.0576 | 0.9155% | +0.0152 (0.0128) | −0.036 (0.036) |
| 128 | Sampled | 0.0661 | 0.435% | +0.0234 (0.0088) | +0.142 (0.030) |
| 128 | Exact | 0.0684 | 0.4402% | +0.0211 (0.0060) | +0.137 (0.022) |

At width 32 most of the apparent loss reduction came from control noise. Decision gains remain uncertain. An oracle using true risk earns 0.1517 on average.

At width 128 Guided accepted 45.90% against 34.47% for sampled Direct. Loss rose to 0.577% even though loss following zero simulated failures fell from 0.148% to 0.031%. A [weighted failure](analysis.md#conditional-mean) can carry too little mass to prevent acceptance. Net return includes these losses. A separate safety limit needs its own check.

## Fixed Alternatives and Selection

Calibration minimized mean sample variance ratios to Direct, giving all eight cells equal weight regardless of decision cost. Late, Middle, and Guided scored 0.658, 0.633, and 0.608. Reserving a quarter, half, or three quarters of slots for alerts scored 0.889, 0.611, and 0.557. Both winners were locked before development. Guided won its menu, so all 12 tuned rows in the [paired contrasts](../../../../measurements/samples.md) (`paired.tsv`) repeat primary or secondary rows. Count them once.

| Method | Return at 32 | Return at 128 | Loss at 32 | Loss at 128 |
|---|---|---|---|---|
| Direct | −0.0963 | 0.0661 | 0.996% | 0.435% |
| Flat | −0.1294 | 0.0542 | 1.144% | 0.539% |
| Late | −0.0578 | 0.0629 | 0.905% | 0.623% |
| Middle | −0.0311 | 0.0895 | 0.862% | 0.591% |
| Guided | −0.0424 | 0.0895 | 0.880% | 0.577% |
| Three | 0.0185 | 0.1116 | 0.752% | 0.531% |
| Shrink | −0.0260 | 0.0481 | 0.770% | 0.605% |

Three preserves each class's mass and reserves three quarters of slots for alerts when both classes occur. Placing quiet slots first can affect pairing through common random draws. Three led Guided by 0.0608 (0.0154) and 0.0221 (0.0069) in return with fewer losses. Its exact variance remains open. At width 128 it retained 30.0 original labels against 41.4 for Guided. Ancestor diversity alone missed the stronger decision. Adding the earliest selection to Middle saved 2.1% in exact variance at 128 with little return change (−0.00001, standard error 0.0081).

The absolute estimate is unbiased before action selection. Among accepted requests Guided underestimated risk by 1.26 and 0.46 percentage points. Dividing by final total mass changed 1.07% and 2.44% of matched decisions and gave returns of −0.0431 and 0.0867. No absolute estimate exceeded one in development. These findings leave the [finite-sample bias of normalization](analysis.md#when-an-alert-helps) relevant.

## Unreliable Signals

The table uses exact error ratios against Direct and sampled mean returns. The uninformative sensor is correct half the time. The reversed sensor is correct only 1/16 of the time.

| Signal | Width | Guided Ratio | Shrink Ratio | Direct Return | Guided Return | Shrink Return | Three Return |
|---|---|---|---|---|---|---|---|
| Uninformative | 32 | 2.47 | 1.75 | −0.0588 | −0.1465 | −0.0973 | −0.1495 |
| Uninformative | 128 | 2.48 | 1.77 | 0.0602 | −0.0473 | 0.0120 | −0.0042 |
| Reversed | 32 | 5.30 | 2.78 | −0.0442 | −0.2805 | −0.1978 | −0.0485 |
| Reversed | 128 | 5.30 | 2.80 | 0.0655 | −0.1003 | −0.0639 | 0.0717 |

At 128 Guided lost 0.108 and 0.166 in return against Direct. Declining everything beat Guided in both cases. Reversal's mean sample variance ratio of 5.55 triggered Shrink on reused inputs. No denominator fallback was needed. Reducing the multiplier to two retained only about 4% variance savings with reliable reports. Both adverse accuracies remain below the [weak signal limit](bounds.md#a-limit-on-weak-indicators) of 0.586, guaranteeing higher variance than Flat and Direct.

## Cost and Reproduction

Each path costs 32 transitions and three indicators. Guided adds three parent draws, proposal construction, copying, and weight correction. Across channels Guided averaged 204 and 522 microseconds per plan, Direct 106 and 130, and Three 217 and 554. With reliable reports Direct at 128 ran faster than Guided at 32 with only 36% as much variance. Its exact return was 0.0684 against −0.0424 observed.

For reliable reports alone the recorded mean CPU times G and D were 205.1 and 106.6 microseconds at 32, 528.0 and 129.6 at 128. With exact variance ratio r, variance times CPU ratios `rG/D` were 1.33 and 2.82. Adding the same cost c per path to both methods would require `c > (rG−D)/(N(1−r))` to favor Guided. That means an **additional** 3.56 or 5.99 microseconds per path if selection costs stay fixed. These are descriptive projections.

Reopen when simulation dominates or selection becomes cheaper. Compare Three, Middle, Guided, Direct, and declining on independent inputs at equal service time, including unreliable signals. Set separate return and loss criteria before testing.

A single shared-host Arm core ([HW1](../../../../measurements/hardware.md), Python 3.14.4) spent 2.356, 11.063, and 2.348 CPU seconds on calibration, development, and correction. Selection added 0.049 seconds. The complete command took 15.90 seconds. See the [stage times](../../../../measurements/samples.md) (`stages.tsv`), [work counts](../../../../measurements/samples.md) (`costs.tsv`), [calibration](../../../../measurements/samples.md) (`tuning.tsv`), [development](../../../../measurements/samples.md) (`summary.tsv`), and [paired contrasts](../../../../measurements/samples.md) (`paired.tsv`). A zero in a risk column can come from observing no acceptances.

Before collection the first source lock (`af0b6d5a`) was superseded to narrow the primary label, expose each retention ratio and stage time, and clarify equal schedules in the proof. The three collection modules, stream definitions, parameters, and budgets stayed unchanged. The [current lock](inputs.sha256) covers the reviewed sources. Commitments are ordered by the program. All 50,176 non-clock records replayed on one x86-64 core ([HW4](../../../../measurements/hardware.md), Python 3.15.3). An independent local calculation also checked the individual observations, both decisions, backward moments, tuning, and 240 paired effects and standard errors.

Run a fresh development study from the repository root with Python 3.11 or newer.

```sh
mkdir -p archives/lab
tmp=$(mktemp -d "$PWD/archives/lab/twisting.XXXXXXXX")
cd crates/bench/compare/compute/parallel/twisting
sha256sum -c inputs.sha256
python3 -BS test_twisting.py
python3 -BS development.py "$tmp/records"
python3 -BS review.py "$tmp/records" "$tmp/rebuilt" --replay
for table in tuning summary paired
do
    cmp "$table.tsv" "$tmp/rebuilt/$table.tsv" || exit 1
done
```

For historical verification restore the `compute-twisting` records into an independent study snapshot. Pass its `records` directory to the review command and compare all five tables. To recover the reliable-signal times, filter `develop.jsonl.xz` on `a256 = 240` in the first field. Average the last field in nanoseconds by width and method. A fresh collection has new clock values.
