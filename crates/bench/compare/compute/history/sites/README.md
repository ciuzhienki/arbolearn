# Does Adapting the Last Quarter of Sampling Improve Mean Return?

**The two schedules tuned for mean return met the [equivalence rule](protocol.md#decisions) in two families at two budgets.** Both spent the first three quarters evenly over 21 sites. The adjusted upper limits excluded a mean gain of 0.0005 from adapting the remainder. The risk limits compare the policies with each other. Their rates of large local errors against the legal optimum remain a separate, open question.

The [earlier probe](../twins/README.md) sampled a known peak. Here we hid the peak, divided the budget among 21 possible sites, and deployed at 42 other positions. We used the empirical planners that had motivated the question. This experiment has no neural training.

## What Changed?

Ramp and Load each have three stages, two conditions, and three legal actions. At a random center an unknown change in transition probability favors one end of the action menu. Its width, sign, and four base coefficients vary independently across laws. A narrow change reaches only one or two candidate sites. The [protocol](protocol.md#what-can-be-observed) specifies the distribution. A learner sees only the position, ordered actions, and observations it buys. A simulator supplies all 18 state and action outcomes at one position per sweep.

We [developed](../../../../measurements/samples.md) (`development.tsv`) the rules on 512 fresh laws per family. The search crossed eight fixed and 16 adaptive schedules with six planners, plus six planner choices for a diagnostic with access to the peak. We [locked the choices](../../../../measurements/samples.md) (`selected.tsv`) by budget before [validation](../../../../measurements/samples.md) (`validation.tsv`) on 128 new laws per family. Neither the family nor the hidden parameter values select a rule in deployment. Both blind panels used new draws from the same distributions.

- **B** uses the fixed schedule and planner with the highest development mean. Its schedule greedily reduces a working variance using only the locations and counts.
- **A** chooses its sites adaptively. It keeps B's planner. On development, separately tuning the planner for this schedule (R) and tuning schedule and planner together (T) both picked A at both budgets.
- **D** applies A's site counts from an independent donor law of the same family. **X** takes them from the same law with independent observations. Both buy their final labels on the primary task. D and X share the donor uniforms. All methods share the order used to break ties. These donor comparisons nearly double the sample cost. Only A versus B is a primary comparison at equal total sample budgets.
- **U** spreads the budget as evenly as possible over all sites. **K** knows the center and spends half the budget at the nearest site, spreading the other half evenly. K has its own development choice of planner.

The [selection table](../../../../measurements/samples.md) (`selected.tsv`) uses zero based indices. Designs 0 through 3 are G, H, U, and M. Designs 4 through 7 use variance alone. Designs 8 through 23 use the four adaptive scores within each initial design, in [protocol order](protocol.md#choosing-sites). Design 24 is K. Planner indices 0 through 5 follow the [estimator list](protocol.md#empirical-planning).

B and A chose the same initial design. They spent three quarters of the budget evenly over all 21 sites. This gave each site five or ten sweeps. They assigned the remaining seven batches of five or ten sweeps differently. With 140 sweeps, A favored large changes in the estimated action effect with an allowance for coverage. With 280, it favored variance reduction near ambiguous decisions. At most 14 of 8,192 laws per setting had the same final counts under A and B.

Both methods estimated how the contrast between the two extreme actions changes across positions. They added a local correction shared across states to the pooled empirical means, then solved by backward induction. They used a triangular kernel with radius 0.18 at 140 sweeps and 0.12 at 280. The estimator assumes common spatial structure across ordered actions and states. The covariance used for choosing sites ignores differences in Bernoulli variance across states.

Sampling also changes the smoother. For example, at deployment position 41/84 and radius 0.18, the central site gets 24.8% of the [local kernel weight](planner.rs) with five sweeps per site. Multiplying every count equally preserves this weight even with almost noiseless estimates. Putting all 35 remaining sweeps at the center would raise it to 72.5%. This example concerns the local contrast before the pooled correction. The measured schedule effect combines new observations and changes in how the planner weights them.

## Actual Return

Each entry averages exact discounted policy return over 252 starts per law, six at each deployment position. The two independent blind panels each contributed 4,096 laws per family. Budgets share laws and observation prefixes. Each law draws one sign. The [full matrix](../../../../measurements/samples.md) (`matrix.tsv`) also reports results separately by width. The legal optimum knows the transition and reward laws.

| Family | Sweeps | Uniform U | Fixed B | Adaptive A | Other Law D | New Samples X | Known Peak K | Optimum |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Ramp | 140 | 0.810902 | 0.810870 | 0.811109 | 0.810847 | 0.811364 | 0.810729 | 0.830229 |
| Ramp | 280 | 0.816590 | 0.816582 | 0.816742 | 0.816474 | 0.816416 | 0.816059 | 0.830229 |
| Load | 140 | 0.017024 | 0.017142 | 0.017219 | 0.017123 | 0.017390 | 0.016027 | 0.033566 |
| Load | 280 | 0.022081 | 0.021971 | 0.022077 | 0.022006 | 0.021935 | 0.020475 | 0.033566 |

The next table shows [paired changes](../../../../measurements/samples.md) (`contrasts.tsv`) with adjusted mean intervals rounded outward. Counts show declines for the first method followed by declines for the second. The denominator is 8,192 laws in each direction. An overall event requires a loss of at least 0.025 averaged over the 252 starts. A local event requires a loss of at least 0.10 at **any** of the 42 positions, averaging over the six starts there. Two methods can both suffer a local event on one law at different positions.

| Family | Sweeps | Pair | Mean Change [Interval] | Overall | Local |
|---|---:|---|---:|---:|---:|
| Ramp | 140 | A − B | +0.000238 [+0.000028, +0.000449] | 6 / 9 | 144 / 186 |
| Ramp | 140 | A − D | +0.000262 [+0.000050, +0.000473] | 8 / 9 | 156 / 208 |
| Ramp | 280 | A − B | +0.000160 [+0.000022, +0.000298] | 1 / 0 | 83 / 109 |
| Ramp | 280 | A − D | +0.000268 [+0.000122, +0.000415] | 0 / 1 | 73 / 97 |
| Load | 140 | A − B | +0.000077 [−0.000121, +0.000275] | 7 / 6 | 47 / 84 |
| Load | 140 | A − D | +0.000096 [−0.000109, +0.000302] | 10 / 11 | 33 / 89 |
| Load | 280 | A − B | +0.000106 [−0.000025, +0.000237] | 0 / 2 | 14 / 15 |
| Load | 280 | A − D | +0.000072 [−0.000065, +0.000208] | 1 / 0 | 19 / 23 |

All 16 panel means were positive, with variation between panels. On Ramp at 140 sweeps, A minus B gave +0.000101 on the first and +0.000375 on the second. The four Ramp intervals excluded zero. The four Load intervals included it. All eight lay strictly inside ±0.0005. The closest upper limit was 0.00047232 against D. Across both directions, [upper limits on relative losses](../../../../measurements/samples.md) (`risks.tsv`) stayed below 0.328% overall and 3.166% locally. The thresholds were 1% and 5%. All eight comparisons met the equivalence rule and none established a useful gain. B is a viable fixed alternative under the tested mixtures with direct simulation. The decision need not hold within each width.

### Where Did the Losses Occur?

The [worst overall change](../../../../measurements/samples.md) (`cases.tsv`) from B to A was −0.042775 on Ramp at 140 sweeps, panel B, index 4,092. The worst local decline in that comparison was 0.213086 on another law in panel B, index 2,886, at position 5/84. Conversely B lost 0.302372 to A at that same position on law 1,407 of panel B. The worst local decline across the eight forward comparisons was 0.246296 against D at 31/84 on Ramp, panel B, index 3,641. The mean of the worst 410 overall changes per comparison ranged from −0.014190 to −0.008770.

All 16 directional extremes for local loss occurred on narrow changes. The policies can also have large errors at the same position. For narrow changes on Ramp at 140 sweeps, A lost locally against B on 112 of 4,049 laws. A fell at least 0.10 short of the **legal optimum** at some position on 1,659 of the 4,049 laws (41.0%). For wide changes the latter count was 311 of 4,143 (7.5%). Both A and B sampled inside every changed region. A seven site grid missed the changed region entirely on 1,465 of the narrow Ramp laws and 1,513 of 4,133 narrow Load laws.

We [paired the events](#locate-the-largest-errors) after seeing the results. Each count below concerns local regret of at least 0.10 **against the optimum** anywhere on one law. Both methods can cross this threshold at the same position even if their relative loss is zero. The last column gives A's event rate minus B's in percentage points.

| Family | Sweeps | Width | A Only | B Only | Both | Neither | Difference |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Ramp | 140 | All | 562 | 711 | 1,408 | 5,511 | −1.82 |
| Ramp | 280 | All | 338 | 417 | 644 | 6,793 | −0.96 |
| Load | 140 | All | 348 | 429 | 569 | 6,846 | −0.99 |
| Load | 280 | All | 154 | 193 | 220 | 7,625 | −0.48 |
| Ramp | 140 | Narrow | 402 | 497 | 1,257 | 1,893 | −2.35 |
| Ramp | 140 | Wide | 160 | 214 | 151 | 3,618 | −1.30 |

On Ramp at 140 sweeps A had 1,970 events against 2,119 for B among 8,192 laws. The difference exceeds the one percentage point target in the [later study](../scale/README.md). A new paired test would need to register this target and draw fresh laws before using it to choose a schedule.

On the 4,049 narrow Ramp laws at 140 sweeps, A and B had their largest regret at the same position on 1,175 of the 1,257 laws with both events. For A the worst position fell inside the change on 1,603 of its 1,659 affected laws, for B on 1,704 of 1,754, and for K on 149 of 564. Knowing the center and concentrating samples there left a larger fraction of K's remaining failures outside the change.

## Did Matching the Samples Matter?

The [diagnostics](../../../../measurements/samples.md) (`diagnostics.tsv`) split A minus D into A minus X and X minus D. At 140 sweeps, using the same samples to choose the schedule and fit the planner cost 0.000256 in mean on Ramp and 0.000171 on Load compared with X. Matching the law alone gained 0.000517 and 0.000268 respectively. At 280 sweeps the signs reversed. A led X by 0.000327 and 0.000142. X trailed D by 0.000058 and 0.000070. At either budget A and X hold the law fixed. X and D hold the donor uniforms fixed. The acquisition rule and smoothing radius both changed between budgets. The descriptive reversal cannot identify a cause.

Three further checks help interpret the primary comparisons.

- **Even spacing.** B minus U ranged from −0.000110 to +0.000118 in sample means. The seven site grid G trailed U by 0.000378 to 0.000942. The 14 site grid H was within 0.000287 of U in every setting. M split the budget between seven centers and seven randomly chosen sites. It trailed U by 0.000421 to 0.000891. The variance rule with A's initial design (V) coincided with B. The simple effect rule S coincided with A at 140 sweeps.
- **Estimating the local effect.** On B's exact samples, B beat pooling P by 0.005929 to 0.014337 and ordinary local smoothing L by 0.007935 to 0.010610 in mean. The working assumption of a common spatial effect helped in these two families. Other dynamics could violate it.
- **Concentrating at the peak.** K had lower mean return than B in all four settings, with losses of 0.000141 to 0.001496. But the count of laws with a local loss of at least 0.10 against the optimum fell in every setting. On Ramp at 140 sweeps it fell from 2,119 to 788. On Load at 280 it fell from 413 to 141. K uses both privileged information and different smoothing. This comparison leaves open how to reduce local regret when the location is unknown.

Only A versus B and A versus D had registered decisions. In particular, agreement of U and B in sample means gives no equivalence guarantee for U.

## How to Read the Intervals

The sampled law with all its paired observations is one independent unit. The two budgets share laws, observation draws, and order streams. We assigned 2% family error to eight paired normal intervals and 1.5% each to overall and local risks. Each of the 32 exact binomial intervals uses 0.015 / 32 in each tail. Equivalence requires a mean interval strictly within ±0.0005 and all four directional risk checks in the comparison. We required a lower mean limit above 0.0005, positive means on both panels, and both forward risks passing for a useful gain.

The correction retains all comparisons and does not assume independence across budgets. The mean intervals are approximate and conditional on the frozen development choices. They do not measure the variation from selecting again on 512 different laws per family. They need not cover effects in a particular subgroup. For example, the mean gain of A over D on Ramp at 140 sweeps was 0.000531 on wide changes and −0.000014 on narrow ones. Local checks average over the six starts at a position. A loss of 0.59 at one start with no changes at the other five would average below 0.10. Smaller effects, individual starting conditions, and failures between test positions remain unresolved. The study tests two particular distributions, full action availability, and a simulator with direct access to states.

## Costs and Checks

One policy buys 2,520 or 5,040 primary labels. D and X each need another 2,430 or 4,860 donor labels. They can choose the seventh batch without observing its donor outcomes. The [cost table](../../../../measurements/samples.md) (`costs.tsv`) counts 756 action values for planning at 42 positions, storing 252 action bytes for deployment there. The 280 sweep adaptive rule also solves 21 tables per batch for 2,646 extra action values, 3.5 times the planning count. At 140 sweeps it uses a contrast directly. Zero selection actions means no such solves. Both budgets still require computing scores.

The [paired collection](../../../../measurements/samples.md) (`panels.tsv`) generated shared prefixes of 160 sweeps at every site. A learner could access only its purchased prefixes. Both donors used the same uniforms. The two blind panels generated 2,972,712,960 labels from 1,981,808,640 distinct uniform draws. Charging each method separately gives 2,096,824,320 labels. The two counts differ because the harness generates unused suffixes and reuses prefixes. Development evaluated 307,200 policies with 77,414,400 exact starting values, reusing each schedule across six planners. Columns for planning exclude the extra selection solves.

One worker ran on the shared machine [HW4](../../../../measurements/hardware.md) under x86-64 Linux with Python 3.15.3 and Rust 1.101.0. The four panels took 12.06, 0.95, 26.64, and 31.00 seconds including compression and checksums. Selecting and locking the controls took 3.41 seconds. Validation checks took 0.12 seconds. The complete command took 76.57 seconds with compilation. These times exclude the earlier 256 and 384 exploratory laws and four debug laws. The exploratory workers took 5.64 and 10.33 seconds respectively.

A's mean site choice time was about 50 microseconds at 140 sweeps and 144 at 280, compared with 88 and 85 for B. U took about two microseconds. These clocks include retrieving observed aggregates from the shared prefixes. They exclude generating those prefixes and executing the final planner. Fixed schedules could be computed in advance. Changes in contention and method order can affect timings. This is no test of deployment speed.

We [checked](verify_sites.py) the first law of each family on every panel by direct sampling and independent planning with a dense matrix inverse. The [worker](worker.rs) checked all values by forward occupancy and backward induction. A separate byte reader checked the 60 blind method means, eight registered intervals, 16 directional tails, and all 64 binomial limits by direct sums at 45 decimal digits. Reviewing the verified backup took 33.77 seconds. The original archive took 30.12 seconds.

A clean copy of the frozen sources with Python 3.12.12 reproduced all four uncompressed payloads and every deterministic summary. Repeating the collection took 84.22 seconds. Checking that repeat took 27.55 seconds. Neither repetition adds statistical evidence. These local commitments have no external timestamp.

## Reproduce

Use the Python standard library from 3.11 onward. Compilation needs Rust 1.91 or newer. The tests below run from the repository root without data or network access.

```sh
study=crates/bench/compare/compute/history/sites
(cd "$study/.." && sha256sum --quiet -c sites/source.sha256)
(cd "$study" && sha256sum --quiet -c commitment.sha256)
python3 -BS "$study/test_sites.py"
python3 -BS - "$study" <<'PY'
from pathlib import Path
import subprocess, sys, tempfile
sys.path.insert(0, sys.argv[1])
from site_data import build
with tempfile.TemporaryDirectory() as tmp:
    exe = Path(tmp) / "tests"
    build(exe, test=True)
    subprocess.run([exe, "--test-threads=1"], check=True)
PY
```

Set `records` to a directory containing exactly the [six archived files](records.sha256). The [review](audit_sites.py) checks their integrity, reconstructs the choices, and verifies every compact summary. Add `--replay` to compile the worker and regenerate all deterministic data.

```sh
python3 -BS "$study/audit_sites.py" --records "$records"
```

To [collect](collect_sites.py) without the archive, use an empty directory. Fresh checks permit different clocks and compression. They require the [same uncompressed records](../../../../measurements/samples.md) (`payload.tsv`) and the same deterministic results. Floating point differences on other systems could break exact replay. Keep partial files after an interruption and follow the [stopping rules](protocol.md#separation).

```sh
mkdir -p archives/lab
work=$(mktemp -d "$PWD/archives/lab/sites.XXXXXXXX")
python3 -BS "$study/collect_sites.py" --records "$work/records"
python3 -BS "$study/audit_sites.py" --records "$work/records" --fresh
```

### Locate the Largest Errors

Use the same `study` and `records` as above. This optional calculation reproduces the exploratory counts. Radius zero pools both widths. The pair of flags records events for A and B in that order. The [record reader](site_data.py) supplies the first position attaining each method's largest regret.

```sh
python3 -BS - "$study" "$records" <<'PY'
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, sys.argv[1])
import site_data as data

folder = Path(sys.argv[2])
roots = data.roots()
fixed, _, _ = data.tune(data.read(folder, "development", roots["development"]))
counts, events = Counter(), Counter()
for panel in data.BLIND:
    for row in data.read(folder, panel, roots[panel], fixed):
        job = row.job
        pair = tuple(row.arms[k].gap >= 0.10 for k in "AB")
        for radius in (0, job.radius):
            events[job.family, row.budget, radius, pair] += 1
        if row.budget != 140 or job.family != "ramp" or job.radius != 0.045:
            continue
        worst = {}
        for method in "ABK":
            arm = row.arms[method]
            if arm.gap >= 0.10:
                worst[method] = arm.worst
                x = (arm.worst + 0.5) / 42
                counts[method] += 1
                counts[method + "_inside"] += int(abs(x - job.center) < job.radius)
        if "A" in worst and "B" in worst:
            counts["both"] += 1
            counts["same_position"] += int(worst["A"] == worst["B"])
print(counts)
for key in sorted(events):
    print(*key, events[key])
PY
```
