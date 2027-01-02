# Checking a Search Proposal without a Solution

**A separate sample of games improved decisions on Othello midgames.** At 32 visits per position, continuing to 48 and always taking the new move gained 0.00199 over the original decision. Checking first raised the gain to 0.00600. At 64 visits, continuing to 96 lost 0.00122 without a check and gained 0.00244 with one. Both checks used the same model calls as their unchecked counterparts. They paid for another 54.3 million and 25.2 million moves in simulated games. We did not test whether spending that additional work on further search would do as well.

A small gap in estimated payoffs helped decide which positions to extend. With about half the extra model calls, that rule kept 87% and 85% of the checked gains. The saving in total model calls was about 16% at each budget. Compared with extending four positions in a fixed order, the gap rule spent **65% and 59% more verification steps**. Keep both costs visible. The public defaults stay unchanged.

## What the Check Protects

Each of the 32,768 blind positions has 24 empty squares and at least two legal moves. The same boards appear at both budgets. After the candidate move we measure the original player's expected payoff when both sides pick uniformly among legal moves. A win pays 1, a draw 0, and a loss −1. The [earlier proof check](../recycle/README.md) used bounds on optimal play. Here all reported values concern a specified policy for the rest of the game. No exact solver scores these actions.

We fit a [ridge regression](model.rs) on 131,072 sampled positions with 8 through 24 empty squares. Each training target comes from a single game played to the end. The model uses disc counts in several regions, mobility, and interactions with the number of empty squares. The study conditions on this fit.

At budget B we schedule 1.5B visits with up to 16 root candidates, Tracking below the root, Standardized values, uniform priors, and no root noise. We pause after B visits and save the move. Full continues every unfinished graph to 1.5B. Slots continues the first four unfinished graphs in each pool of eight. Gap continues the four with the smallest absolute difference between the saved move's estimated payoff and its strongest visited rival. When an estimate is missing the gap is zero.

Verification starts only when continuing the search proposes a different move. Each pair of games shares a fresh random sequence across the two moves. One word per turn also covers forced passes. The [four readouts](actions.py) share these pairs up to their stopping points.

- Latest takes the new move without checking.
- Mean takes it if its advantage at the cap is positive.
- Fixed also requires the evidence against a severe decline to reach 160 at the cap.
- Sequential applies both checks first at 16 pairs and then after each doubling up to the cap. It accepts at the first success. With no success it keeps the saved move.

The [selection](../../../../measurements/samples.md) (`selected.tsv`) used a further 2,048 positions for development and 2,048 for validation. We compared Fixed with caps of 64, 128, and 256 pairs under Full. Among the two development finalists we picked the smaller cap if it came within 0.001 of the best validation gain. At B of 32 the gap was 0.00135, selecting 256. At B of 64 it was 0.000986, selecting 128. These caps apply to all three placements.

A severe change lowers **expected** payoff by at least 0.25. For each pair let X be the payoff difference, new minus saved. Under a severe change, each factor 1 + λ(X/2 + 1/8) has conditional expectation at most 1 for λ equal to 1/8, 1/4, 1/2, or 1. All factors are positive. The [protocol](protocol.md) takes the average of the four running products. This evidence process starts at one. Ville's inequality limits its probability of ever reaching 160 to 1/160 under the severe case. With at most eight fixed proposals, the bound on accepting any severe change is 5% per pool for Fixed or Sequential under uniform play.

This argument requires independent fresh pairs from the stated distribution. It leaves open the conditional risk among pools that changed a move and the risk after changing the play rule. For example, a policy that changes an action in 1% of pools and suffers a severe loss in every such pool has 1% risk overall and 100% risk among pools with a switch. Smaller declines are also possible. A single winning game paired with a loss can occur even if the new action has higher expected value.

## Gains and Risk

The [quality table](../../../../measurements/samples.md) (`quality.tsv`) reports the mean paired gain per position, including zeros for unchanged moves. Each proposal has **1,024 fresh pairs** for scoring. These games are independent of verification. The first four rows at each budget use Full. Gap and Slots use Sequential on their respective subsets.

Each of 4,096 blind pools counts once per setting. The Certain column counts pools with a switch whose audit interval lies entirely below −0.25. Possible also counts pools with an unresolved switch. Upper uses all pools. Conditional uses only pools that changed at least one action, counted by `changed_pools` in the table. A pool with several switches still counts once. Both are upper confidence limits on the probability of one or more severe changes.

| B | Rule | Gain | Switches | Changed Pools | Certain | Possible | Upper | Conditional |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | Latest | 0.00199 | 4,682 | 2,920 | 39 | 165 | 5.14% | 7.19% |
| 32 | Mean | 0.00630 | 2,435 | 1,902 | 0 | 0 | 0.18% | 0.40% |
| 32 | Fixed | 0.00602 | 1,978 | 1,627 | 0 | 0 | 0.18% | 0.46% |
| 32 | Sequential | 0.00600 | 2,065 | 1,684 | 0 | 0 | 0.18% | 0.45% |
| 32 | Gap | 0.00521 | 1,736 | 1,493 | 0 | 0 | 0.18% | 0.51% |
| 32 | Slots | 0.00300 | 1,031 | 946 | 0 | 0 | 0.18% | 0.80% |
| 64 | Latest | −0.00122 | 3,830 | 2,561 | 91 | 259 | 7.67% | 12.21% |
| 64 | Mean | 0.00336 | 1,779 | 1,495 | 0 | 4 | 0.38% | 1.04% |
| 64 | Fixed | 0.00242 | 723 | 679 | 0 | 0 | 0.18% | 1.11% |
| 64 | Sequential | 0.00244 | 750 | 702 | 0 | 0 | 0.18% | 1.07% |
| 64 | Gap | 0.00208 | 627 | 598 | 0 | 0 | 0.18% | 1.26% |
| 64 | Slots | 0.00113 | 362 | 353 | 0 | 0 | 0.18% | 2.12% |

For risk alone the audit could continue to 4,096, 16,384, or 65,536 pairs. It used simultaneous Hoeffding intervals at those looks and at 1,024. All unclassified cases count against the rule. The protocol divides 0.049 among 96 one sided binomial bounds, reserving 0.001 for audit error. Both upper limits must fall strictly below 5% before rounding. Latest missed this target at both budgets. Failure to establish the limit still leaves the true risk uncertain.

Mean had the largest observed gains under Full and met both empirical risk limits. It pays for all verification pairs. The primary tests do not establish a difference in payoff between Mean and Sequential. Only Fixed and Sequential use the evidence threshold.

Even a passing rule can lose. At 32 visits, 307 pools had a negative estimated mean with Full Sequential. At 64 visits, 129 did. On individual uniform pairs, the saved move won and its replacement lost 314,321 and 105,031 times. The reverse occurred 409,572 and 143,670 times. These totals use the same random words for the two games in each pair. They describe the coupling. The risk test concerns expected payoff.

## What Changed under Another Policy?

We kept the chosen actions and independently evaluated a rule where both players prefer legal corners. A higher average gain could coexist with serious declines. At 32 and 64 visits, Full Sequential had 7 and 2 pools with evidence of severe changes. The original verification sampled uniform play throughout. Its theoretical bound has no force under this second rule. For `corners` the `risk_ok` column shows only whether the two descriptive upper limits fall below 5%. The primary tests use that column only for `uniform` play. Mean had 10 and 13 pools with evidence of severe changes after the shift, compared with 7 and 2 for Full Sequential.

| B | Rule | Gain | Certain | Possible | Upper | Conditional |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | Latest | 0.00865 | 87 | 194 | 5.92% | 8.29% |
| 32 | Mean | 0.00991 | 10 | 26 | 1.15% | 2.48% |
| 32 | Fixed | 0.00913 | 5 | 16 | 0.82% | 2.07% |
| 32 | Sequential | 0.00913 | 7 | 19 | 0.93% | 2.24% |
| 32 | Gap | 0.00784 | 5 | 14 | 0.76% | 2.07% |
| 32 | Slots | 0.00463 | 3 | 11 | 0.65% | 2.80% |
| 64 | Latest | 0.00546 | 83 | 173 | 5.35% | 8.53% |
| 64 | Mean | 0.00555 | 13 | 29 | 1.25% | 3.41% |
| 64 | Fixed | 0.00339 | 2 | 6 | 0.46% | 2.78% |
| 64 | Sequential | 0.00345 | 2 | 7 | 0.50% | 2.91% |
| 64 | Gap | 0.00291 | 2 | 4 | 0.38% | 2.60% |
| 64 | Slots | 0.00166 | 0 | 1 | 0.24% | 2.79% |

One [example](../../../../measurements/samples.md) (`cases.tsv`) from panel A, pool 1,860, slot 7 illustrates why. At 64 visits, Sequential accepted square 0 over square 30 after 64 verification pairs with mean advantage 0.4375. With 4,096 independent pairs the estimated advantage was 0.1321 under uniform play and −0.6279 with corner preference. At 32 visits in panel B, pool 493, slot 1, replacing 63 with 56 scored 0.0044 after 4,096 uniform pairs and −0.8057 after 1,024 pairs with corner preference. These are final audit estimates for individual cases. Aggregate gains always use just the first 1,024 pairs. Indices start at zero. In the case list `severity` is 1 when the audit interval lies below −0.25, 0 when unresolved, and −1 when the interval lies above −0.25.

## Paired Tests

These [eight tests](../../../../measurements/samples.md) (`paired.tsv`) use differences in pool means under uniform play. Gain subtracts the registered minimum of 0.001 from the gain of Full Sequential. Latest subtracts the unchecked gain on the same proposals. Fixed subtracts the tuned fixed check and adds a tolerance of 0.001. Slots compares Gap with Slots under Sequential. Each interval is a marginal 95% Student interval for the stated contrast. Unequal counts pools where the two policies differed in estimated payoff before applying margins.

| B | Test | Panel A | Panel B | Contrast | Interval | Unequal | Adjusted Probability | Pass |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | Gain | 0.00491 | 0.00509 | 0.00500 | [0.00458, 0.00542] | 1680 | 8.069e-111 | Yes |
| 32 | Latest | 0.00398 | 0.00405 | 0.00401 | [0.00368, 0.00435] | 1977 | 6.171e-114 | Yes |
| 32 | Fixed | 0.00095 | 0.00100 | 0.00097 | [0.00094, 0.00101] | 87 | <0.0001 | Yes |
| 32 | Slots | 0.00239 | 0.00202 | 0.00221 | [0.00191, 0.00251] | 957 | 2.991e-45 | Yes |
| 64 | Gain | 0.00111 | 0.00177 | 0.00144 | [0.00117, 0.00171] | 699 | 1.498e-24 | Yes |
| 64 | Latest | 0.00377 | 0.00356 | 0.00366 | [0.00325, 0.00407] | 2224 | 1.867e-65 | Yes |
| 64 | Fixed | 0.00104 | 0.00100 | 0.00102 | [0.00100, 0.00104] | 26 | 1 | No |
| 64 | Slots | 0.00080 | 0.00111 | 0.00095 | [0.00075, 0.00116] | 367 | 6.694e-19 | Yes |

Each test needs positive contrasts in both panels, a two sided Holm probability below 0.05, and the specified risk and work checks. The risk checks combine both panels. Work checks apply to each panel separately. These separate families do not provide a joint 95% statement across payoff and risk.

At 32 visits, Sequential lost 0.000026 in mean payoff against Fixed, within the registered tolerance. Verification steps fell 14.29%. Both `p` and `holm` in the stored row for this comparison round to zero in double precision. The probability is positive. A calculation at 55 decimal digits gives about 2.08 × 10⁻⁴²¹. At 64, only 26 pools differed. The protocol sets the test probability to one below 32. Verification steps also fell only 2.87%, missing the 10% requirement. The observed interval alone cannot establish the registered result.

## Model Calls and Verification Work

The [work ledger](../../../../measurements/samples.md) (`work.tsv`) charges each deployment separately across the 32,768 positions. Calls count actual predictions including each root. The original decisions used 1,080,433 calls at 32 and 2,115,151 at 64. Some visits reused states. Extra Calls counts predictions after the pause. The step count includes the two initial moves per pair and every pass. Search, Games, and Replay give microseconds per position.

Before any extension the searches used 1,048,576 and 2,097,152 visits. Full added 524,288 and 1,048,576 visits. Gap and Slots each added 262,144 and 524,288. A visit can traverse several graph edges. We counted verification moves separately and did not instrument every transition inside the graph.

| B | Rule | Calls | Extra Calls | Pairs | Steps | Search | Games | Replay |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | Latest | 1,597,953 | 517,520 | 0 | 0 | 56.65 | 0.00 | 2.90 |
| 32 | Mean | 1,597,953 | 517,520 | 1,198,592 | 63,374,183 | 56.65 | 69.50 | 3.43 |
| 32 | Fixed | 1,597,953 | 517,520 | 1,198,592 | 63,374,183 | 56.65 | 69.50 | 8.28 |
| 32 | Sequential | 1,597,953 | 517,520 | 1,027,248 | 54,315,002 | 56.65 | 59.61 | 15.92 |
| 32 | Gap | 1,339,419 | 258,986 | 858,720 | 45,404,899 | 46.86 | 49.78 | 13.49 |
| 32 | Slots | 1,339,293 | 258,860 | 518,896 | 27,435,312 | 46.85 | 30.16 | 8.92 |
| 64 | Latest | 3,131,761 | 1,016,610 | 0 | 0 | 119.70 | 0.00 | 2.04 |
| 64 | Mean | 3,131,761 | 1,016,610 | 490,240 | 25,915,389 | 119.70 | 28.56 | 2.76 |
| 64 | Fixed | 3,131,761 | 1,016,610 | 490,240 | 25,915,389 | 119.70 | 28.56 | 4.96 |
| 64 | Sequential | 3,131,761 | 1,016,610 | 476,160 | 25,171,213 | 119.70 | 27.75 | 10.18 |
| 64 | Gap | 2,623,903 | 508,752 | 380,800 | 20,131,705 | 96.63 | 22.10 | 10.04 |
| 64 | Slots | 2,623,615 | 508,464 | 239,680 | 12,670,379 | 96.58 | 13.94 | 6.10 |

The [placement comparison](../../../../measurements/samples.md) (`placement.tsv`) holds the visit caps and verification caps fixed. At 32, Gap made 3,924 proposals and Slots made 2,352. At 64 the counts were 3,069 and 1,928. These differences explain why the check cost more. Gap needed 126 and 288 more model rows than Slots, within the 2% allowance on each panel. It needed another 17,969,587 and 7,461,326 verification steps, outside that allowance on each panel. The gain per extra step was 0.00000403 and 0.00000419 respectively. The Slots tests establish an advantage at the registered caps. They leave an advantage at matched actual work unresolved.

Compared with Full Sequential, Gap cut verification steps by 16.40% and 20.02%. Its gain fell by 13.22% and 14.73%. Regression accounted for about 6% of search time. Of 56.65 and 119.70 microseconds for Full search, the regression itself took 3.72 and 7.27. Those timers include instrumentation. All methods pay for extracting the estimates used by Gap. Games includes only the verification batches a rule used. Replay measures placement and acceptance on stored trajectories, excluding parsing and scoring. For blind panels in `work.tsv`, the worker recorded search and verification times on the remote CPU. The local CPU measured `place_ns` and `decide_ns`. These columns cannot establish service latency.

## Total Cost

The [worker](verify.rs) generated each trajectory once. The [collection ledger](../../../../measurements/samples.md) (`collection.tsv`) includes tuning and both blind panels. It reports 73,728 searches, 5,308,416 visits, 5,320,980 model calls, and 2,453,504 verification pairs covering 129,714,451 steps. No board appeared twice and no search stopped on a proof. The two independent audits used 114,369,536 uniform pairs and 86,426,624 pairs with corner preference. They took 6,046,501,197 and 4,562,443,408 steps respectively, for 10,608,944,605 steps of offline scoring. Standalone charges across the six tuning configurations on both selection sets sum to 1,773,798 model calls and 25,392,143 verification steps. These charges overlap the shared collection.

Training used 8,205,813 moves in 1.33 seconds. The separate pilot used another fit with 8,205,585 moves, then 73,728 search visits, 73,940 calls, 35,840 verification pairs, and 2,913,280 audit pairs. Its worker took 10.81 seconds after fitting. The [protocol](protocol.md) records the pilot streams and planning assumptions.

## Independent Checks and Reproduction

We used Rust 1.101.0, Zig 0.17.1, and Python 3.15.3 on x86 Linux. The local machine [HW4](../../../../measurements/hardware.md) handled training, selection, and Python replay. The two blind panels ran in succession on two of four virtual CPUs on [HW8](../../../../measurements/hardware.md) with glibc 2.39. Another process could use a separate CPU. Collection took about 195 seconds before packaging. All clocks are descriptive.

An independent board implementation regenerated all 36,864 positions and every training sample. Integer accumulation reproduced the 272 normal equation entries. Solving with exact fractions changed the 16 weights by at most 2.1 × 10⁻¹⁶. For the first 16 proposals per budget on each of four sets, 1,201 batches containing 2,844,672 pairs matched on all nine outcome counts and steps. Rerunning the worker on 32 positions per set reproduced every field except time. A separate reader with SciPy 1.18.1 checked the work counts, switches, outcomes, 96 upper limits, and eight tests. We checked the smallest probability separately with `mpmath` 1.4.1. We also verified a backup of all records.

The [registration](../../../../measurements/samples.md) (`registration.json`) binds the [sources](source.sha256), executable, protocol, and five independent local seed commitments. The [second lock](../../../../measurements/samples.md) (`frozen.json`) binds the fitted model, selection sets, and selected caps before either blind panel. No independent custodian held these seeds. The two blind panels used 2,048 pools apiece. No sampling stopped early based on test results.

From a source checkout, install the locked Rust dependencies in the local Cargo cache. A fresh run from the repository root needs Rust and Python's standard library.

```sh
d=crates/bench/compare/compute/width/verify
mkdir -p archives/lab
w=$(mktemp -d "$PWD/archives/lab/verify.XXXXXXXX")
python3 -BS "$d/test_verify.py"
python3 -BS "$d/compile.py" --work "$w/build" --check
python3 -BS "$d/compile.py" --work "$w/build"
python3 -BS "$d/review.py" --collect "$w/build" --workers 2 \
  --records "$w/records" --out "$w/results"
```

To regenerate the same positions, add `--seeds "$d/seeds.json"` to the last command. The worker supports one or two CPU processes. We used `--portable` in the release build to link for x86 Linux with Zig targeting glibc 2.31. Running locally needs no Zig. Timings and executable digests can vary across builds.

To check the [saved records](records.sha256), use the matching source snapshot and set `r` to the restored directory containing all eleven files. The [reader](review.py) verifies the hashes and both locks, reconstructs board paths and legal moves, checks the normal equations and all counters, and replays the statistical decisions. It rebuilds each table using the saved clocks.

```sh
python3 -BS "$d/review.py" --records "$r"
```
