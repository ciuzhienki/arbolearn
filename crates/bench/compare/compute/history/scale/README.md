# Does Averaging Local Scales Reduce Severe Errors?

**Keep the fixed smoother B for this risk target.** The mixture M improved mean return in all four settings. The adjusted intervals exclude the required one percentage point reduction in large local errors everywhere. On Ramp they allow either direction of change. On Load the risk rose at both budgets, from 4.57% to 6.52% at 280 sweeps. Even the lower bound on that increase exceeds one percentage point.

The risk target counts any deployment position where average regret across six starts reaches 0.10. It treats one bad position as a failure even when most decisions improve. The largest average gain, +0.000499 on Ramp at 280 sweeps, came with more such failures even when we removed the change from the law.

## What Did We Hold Fixed?

The [earlier study](../sites/README.md#where-did-the-losses-occur) found large errors where transition probabilities changed sharply, even though both the adaptive and fixed schedules sampled inside every affected region. We kept the fixed schedule from that experiment and changed how the learner estimates local action effects. We use a simulator with full access to all three actions at each of six states. This test concerns empirical planning on an ordered grid.

Ramp and Load have different base laws. Both use a random change favoring one end of the action menu near an unknown center. The change has either sign and a radius of 0.045 or 0.18 with equal probability. Each sweep buys all 18 state and action labels at one of 21 sites. A fit uses 140 or 280 sweeps. Policies deploy only at 42 known positions interleaved with the sampling sites. The first and last deployment positions lie just beyond the two outer sampling sites. Each method gets **exactly the same observations** for a given law and budget. The family, change parameters, and deployment outcomes stay hidden.

We [measure](protocol.md#observations-and-outcomes) three returns for every method. We first evaluate the exact discounted return over all 252 starts. We also evaluate the same policy outside the affected region to detect spillover. Finally we remove the change entirely, draw new outcomes with the same uniforms, and fit a separate policy on that smooth law. The smooth task contributes no samples to the original fit.

At each position we subtract the policy return from the optimal legal return for each of the six starting states, then take their unweighted mean. An event means this mean regret reaches 0.10 somewhere among the positions under consideration. We use the same absolute threshold on both families despite the different return levels. A law counts once in each view. We separately track the largest loss at an individual starting state.

## How Did the Methods Qualify?

We set [pilot gates](screen.md) for a screening exercise with 512 fitting laws and 512 further laws, split evenly across the families. Only the evidence weighted mixture M at 140 sweeps cleared the [screen](../../../../measurements/samples.md) (`screen.tsv`). At that budget it introduced 11 local events and avoided 25, moving from 91 to 77. The change in mean return was +0.000689. Its smooth event count rose from three to eight. One more event would have violated the pilot risk guard. At 280 sweeps M raised the event count from 37 to 40 and the smooth count from zero to seven. The tuned single scale F and the equal mixture E failed to qualify at either budget.

We retained both budgets and drew [fresh development laws](../../../../measurements/samples.md) (`development.tsv`), 2,048 from each family. We [locked](../../../../measurements/samples.md) (`selected.tsv`) one menu per budget before checking [validation](../../../../measurements/samples.md) (`validation.tsv`) on 256 further laws per family. The two blind panels each supplied 8,192 new laws per family. All use the same family distributions. This is a test on new laws within these distributions.

- **B** uses the original triangular smoother with radius 0.18 at 140 sweeps and 0.12 at 280. **F** tunes the fixed scale, including B, other triangular and covariance smoothers, a linear trend, and models of a single local change.
- **M** averages estimates across four widths of a possible local change. Its weights depend on how well each width explains the measured contrast between actions two and zero after removing a linear trend. Both the localized model and that trend assume a common spatial effect across states. The [working model](protocol.md#model) allows either sign and a separate possibility of no change.
- **E** tunes a mixture with equal width weights. **Q** uses those equal weights with M's noise and gain. **C** selects one width with M's noise and gain. **R** repeats F's search without the guards. **P** keeps the pilot M choices.

The [development rule](protocol.md#development) first checks mean return and both smooth region risks against B. It then minimizes the overall event rate among eligible candidates. We count the full search cost. F has 45 indexed entries including a duplicate of B. E and M each have nine. Q keeps M's four widths and parameters to separate the effect of weighting from that of tuning.

F chose B at both budgets. Its search checked the strength of the baseline. The two formal comparisons therefore repeat the same evidence. M chose index 59 at both budgets, with noise 0.14 and gain 1.8. E chose 46 with noise 0.10 and gain 1.4.

Eligibility allowed M to have more overall events than B. Among 4,096 [development laws](../../../../measurements/samples.md) (`development.tsv`) the counts were 785 against 766 at 140 sweeps and 405 against 368 at 280. A future screen could require a reduction relative to B on development before committing resources to confirmation. We retained the registered rule here.

The pilot choice at 140 sweeps, index 55, lost eligibility on the larger development set. Smooth events rose from 30 with B to 80 with this choice among 4,096 laws. At 280 sweeps the pilot and formal choices coincided. Screening supplied no observations for the final test.

## What Happened on New Laws?

Each row covers 16,384 laws. The [full matrix](../../../../measurements/samples.md) (`matrix.tsv`) includes both change radii separately and all eight methods.

| Family | Sweeps | B Return | M Return | B Events | M Events | E Events | Q Events |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ramp | 140 | 0.811361 | 0.811676 | 4,175 | 4,222 | 4,360 | 4,390 |
| Ramp | 280 | 0.817086 | 0.817585 | 2,127 | 2,196 | 2,254 | 2,345 |
| Load | 140 | 0.017396 | 0.017693 | 1,874 | 2,035 | 1,954 | 2,059 |
| Load | 280 | 0.022355 | 0.022758 | 748 | 1,068 | 1,007 | 1,120 |

The [paired comparisons](../../../../measurements/samples.md) (`contrasts.tsv`) give new events with M and avoided events relative to B. Positive risk reduction favors M. Risk reductions use percentage points. Mean changes are M minus B in return units. Brackets show adjusted intervals rounded outwards. The comparisons with F repeat these numbers.

| Family | Sweeps | View | New / Avoided | Risk Reduction [Interval] | Mean Change [Interval] |
| --- | ---: | --- | ---: | ---: | ---: |
| Ramp | 140 | All | 553 / 506 | −0.29 [−1.24, +0.67] | +0.000315 [+0.000253, +0.000377] |
| Ramp | 140 | Outside | 72 / 89 | +0.10 [−0.28, +0.49] | +0.000237 [+0.000177, +0.000296] |
| Ramp | 140 | Smooth | 77 / 60 | −0.10 [−0.46, +0.25] | +0.000273 [+0.000229, +0.000318] |
| Ramp | 280 | All | 551 / 482 | −0.42 [−1.37, +0.52] | +0.000499 [+0.000433, +0.000566] |
| Ramp | 280 | Outside | 92 / 23 | −0.42 [−0.73, −0.11] | +0.000211 [+0.000141, +0.000281] |
| Ramp | 280 | Smooth | 134 / 14 | −0.73 [−1.06, −0.40] | +0.000275 [+0.000228, +0.000322] |
| Load | 140 | All | 358 / 197 | −0.98 [−1.68, −0.29] | +0.000296 [+0.000245, +0.000348] |
| Load | 140 | Outside | 19 / 31 | +0.07 [−0.15, +0.29] | +0.000442 [+0.000389, +0.000494] |
| Load | 140 | Smooth | 13 / 19 | +0.04 [−0.14, +0.22] | +0.000605 [+0.000562, +0.000648] |
| Load | 280 | All | 418 / 98 | −1.95 [−2.59, −1.31] | +0.000403 [+0.000347, +0.000459] |
| Load | 280 | Outside | 24 / 7 | −0.10 [−0.28, +0.07] | +0.000376 [+0.000312, +0.000440] |
| Load | 280 | Smooth | 8 / 3 | −0.03 [−0.14, +0.08] | +0.000790 [+0.000748, +0.000833] |

M had more overall events than B in **each** panel in all four settings. On Ramp the intervals allow small reductions as well as increases. On Load they establish increases at both budgets. All 12 distinct mean return intervals favor M.

All four outside comparisons passed the risk guard. On Ramp at 280 sweeps the increase outside the change was detectable but below the allowed one percentage point. On the smooth version of that task the count rose from 38 to 158. This increase was also detectable, but the interval spans the allowed limit. The other three smooth comparisons passed. A mean improvement cannot compensate for failure of the main event criterion.

## What Did the Other Comparisons Reveal?

The [other differences](../../../../measurements/samples.md) (`diagnostics.tsv`), splits by radius, and [worst cases](../../../../measurements/samples.md) (`cases.tsv`) are descriptive. In the cases table `first_regret` gives M's largest local regret. The `second_regret` column gives B's or F's largest local regret as indicated by the second letter of the pair. The two maxima can come from different laws and positions.

- **Width weights.** Compared with Q, M reduced the overall event rate by 0.15 to 1.03 percentage points across the four settings but increased the rate on the smooth laws each time. The advantage depended on how the other parameters were set. With separate tuning E had fewer events than M on Load and more on Ramp. The single width C had more events than M in every setting and failed the development guards at 280 sweeps.
- **Narrower fixed fits.** Dropping the guards selected triangular radii 0.12 and 0.09 for R. Relative to B it reduced event rates by 3.08, 2.91, 2.22, and 1.35 percentage points in table order. The cost was a mean return loss on smooth tasks of 0.001084, 0.000683, 0.000826, and 0.000521. On Ramp at 140 sweeps it also added 1.75 percentage points of risk outside the change and 1.92 on smooth tasks.
- **Pilot transfer.** At 140 sweeps the original pilot choice P cut Ramp risk by only 0.65 percentage points and increased smooth risk by 2.06 points. On Load its overall risk rose by 0.23 points. The small pilot gain did not survive either test of the original choice.
- **Width of the true change.** Narrow changes accounted for 290 of the 320 net extra events on Load at 280 sweeps. On Ramp at 140 sweeps M had 37 fewer events for narrow changes and 84 more for wide ones. The number of outside positions ranged from 26 to 40. We weight laws equally.
- **Location.** Subtracting outside events from all events counts laws that crossed the threshold only inside the affected region. On Load at 280 sweeps this count rose from 740 to 1,043, while the count with any outside event rose from eight to 25. On Ramp at 280 sweeps the first count stayed at 2,069 and the second rose from 58 to 127. These are net changes in counts. The same laws need not stay in the same category.
- **Severity.** The largest fall in return averaged over all positions was 0.021759 on Ramp at 140 sweeps. The worst 820 changes there averaged −0.005195. No overall decline reached 0.025. Two outside declines did, both on Load at 280 sweeps. M's largest local regret reached 0.387121 on Ramp at 140 sweeps. Its largest individual starting state regret reached 0.600353.
- **Individual starts.** On Load at 280 sweeps, 4,825 laws had a loss of at least 0.10 at an individual start with M, versus 4,143 with B. These counts exceed the corresponding local counts of 1,068 and 748. On Ramp at 140 sweeps, using individual starts even reverses the ordering, with 11,454 for M and 11,791 for B. The registered event measures a particular type of harm.

### How Much Does the Threshold Matter?

We [recounted the same events](#could-one-local-change-combine-the-strengths-of-b-and-r) at two other thresholds after the test. Each entry gives the number of affected laws with M minus the number with B among 16,384 pairs. A positive count indicates more errors with M, reversing the sign used for risk reduction above. The direction on Ramp changes at 0.08. On Load all three thresholds give more events with M. Only 0.10 has registered intervals.

| Family | Sweeps | 0.08 | 0.10 | 0.12 |
| --- | ---: | ---: | ---: | ---: |
| Ramp | 140 | −39 | +47 | +18 |
| Ramp | 280 | −78 | +69 | +151 |
| Load | 140 | +251 | +161 | +89 |
| Load | 280 | +431 | +320 | +177 |

## Decision Rules

Each comparison has 16,384 paired laws. Budgets and views share observations and each law supplies all policies. The [registered test](protocol.md#decisions) requires an adjusted lower limit above one percentage point for overall risk reduction, positive reductions on both panels, and lower limits above minus one percentage point for the two other risks. All three mean return differences must have lower limits above −0.0005. A recommendation requires development eligibility and passing against B and F in the same setting.

The correction reserves 2% family error for 24 two-sided paired normal intervals on mean return. These intervals are approximate and conditional on the selected models. We used 3% for simultaneous exact binomial limits on the 48 discordant event rates. Subtract the new event upper limit from the avoided event lower limit to bound the reduction below. Reverse the endpoints for the upper limit. In the paired table, `lower` and `upper` give these conservative simultaneous limits. For Ramp at 280 sweeps on the smooth task both `risk_pass` and `risk_excluded` are zero because the interval crosses the guard. The correction keeps repeated comparisons and permits dependence across outcomes. A failed guard alone cannot establish harm. The paired standard errors are descriptive.

The results concern a single localized change on a known grid with full action labels. Mixture weights come from a working model with a linear background, Gaussian shapes, a fixed scoring amplitude, and constant working noise. The true changes have compact support. The exact returns do not establish performance between test positions, for multiple simultaneous changes, or in tasks without a simulator.

## What Did This Cost?

Each deployment fit used 2,520 or 5,040 labels. The smooth diagnostic cost the same again. The [worker](worker.rs) generated full observation tables in advance, then read the prescribed prefixes for each budget. Across both blind panels this generated 1,981,808,640 labels from 990,904,320 distinct indexed draws. The [panel accounts](../../../../measurements/samples.md) (`panels.tsv`) charge both budgets separately even where observations overlap. Extra generated labels remain unavailable to the estimators.

The pilot used 1,024 laws. A separate replay took 13.62 seconds including compilation and compression. It matched the fitting and screening records byte for byte. Formal development evaluated 63 candidates on both budgets and both worlds for 4,096 laws, sharing intermediate work. This produced 1,032,192 policies. Fitting and planning took 14.24 seconds, scoring took 3.86, and the subsequent selection checks took 8.67. Validation and the two blind panels fit all eight methods independently, including coincident choices, producing another 16,384 and 1,048,576 policies respectively.

Each fit plans 756 action values. M evaluates 336 signed shapes plus a null model. B evaluates no such shapes. In the [blind timings](../../../../measurements/samples.md) (`costs.tsv`) M took 304 and 299 microseconds per original fit including planning, against 21 and 22 for B. Scoring took another four to five microseconds per policy. Each policy packs 252 actions into 63 bytes and needs one lookup per decision. These timings exclude sampling, scheduling, constructing the legal optimum, and retrieving samples. The panel accounts list these costs separately. We did not measure peak memory or deployment latency.

Collection used a single worker on the shared machine [HW4](../../../../measurements/hardware.md) running x86_64 Linux, Python 3.15.3, and Rust 1.101.0 with the [listed flags](pilot.py). The formal command took 257 seconds including compilation and compression. Separate collection times for development, validation, and the two blind panels were 24.74, 3.27, 104.46, and 111.58 seconds. These times describe one run.

The six original files occupy 59,859,038 bytes. We verified a separate copy by digest. Rebuilding the summaries from that copy took 58 seconds. Reviewing the originals took 50 seconds. Both checks ran after collection. The `checks_sec` column counts only selection and validation during collection, hence the two zeros for the blind panels. The [independent check](verify_scale.py) recomputes the schedules, estimates, decisions, and returns on the first law of each family on each panel. A separate pass over the blind records also confirmed the method means, event counts, tails, 24 paired intervals, 96 exact binomial endpoints, and joint decisions. A second collection from an isolated source copy on the same host with Python 3.12.12 took 265 seconds. The audit took 51 seconds and matched all four uncompressed payloads and deterministic summaries. Compression and clock readings differed.

## Reproduce

Use the Python standard library from 3.11 onward and Rust 1.91 or newer. The following checks run from the repository root without external data or network access.

```sh
study=crates/bench/compare/compute/history/scale
(cd "$study/.." && sha256sum --quiet -c scale/source.sha256)
(cd "$study" && sha256sum --quiet -c commitment.sha256)
python3 -BS "$study/test_scale.py"
python3 -BS - "$study" <<'PY'
from pathlib import Path
import subprocess, sys, tempfile
sys.path.insert(0, sys.argv[1])
from scale_data import build
with tempfile.TemporaryDirectory() as tmp:
    exe = Path(tmp) / "tests"
    build(exe, test=True)
    subprocess.run([exe, "--test-threads=1"], check=True)
PY
```

Set `records` to the directory with exactly the [six archived files](records.sha256). The [audit](audit_scale.py) checks every compact table and the decisions. Add `--replay` to regenerate the four payloads from the committed inputs.

```sh
python3 -BS "$study/audit_scale.py" --records "$records"
```

You can also run the [collector](collect_scale.py) in a new work directory without an archive. The first two commands after creating the directory separately reproduce the [exploratory screen](pilot.py). They can be omitted when collecting only the formal panels.

```sh
mkdir -p archives/lab
work=$(mktemp -d "$PWD/archives/lab/scale.XXXXXXXX")
python3 -BS "$study/pilot.py" --records "$work/pilot"
cmp "$study/screen.tsv" "$work/pilot/screen.tsv"
python3 -BS "$study/collect_scale.py" --records "$work/records"
python3 -BS "$study/audit_scale.py" --records "$work/records" --fresh
```

Fresh checks allow changes in clocks and compression. They require the same [uncompressed payloads](../../../../measurements/samples.md) (`payload.tsv`) and deterministic summaries. Floating point differences on other platforms may prevent exact replay. Preserve partial runs and follow the [stopping rules](protocol.md#separation-and-failure). The commitments were local, without an independent timestamp.

## Could One Local Change Combine the Strengths of B and R?

We checked this idea **after** seeing the results. Among laws where B had a severe local error and R had none, B's worst position was within half the true radius of the center in 924 of 942, 611 of 616, 499 of 517, and 244 of 246 cases in table order. A learner cannot see this center.

As a proxy, sum the six action indices at each position for R and subtract the sum for B. Find the contiguous run of strictly positive or strictly negative differences with the largest sum of magnitudes, taking the earliest tie. Use R throughout that run and B elsewhere. A zero signal keeps B everywhere.

The position stays fixed over the whole trajectory. A severe peak of B outside the run or of R inside it therefore guarantees an event. Count the union once, ignoring other possible failures. On smooth Ramp at 140 sweeps this gives **at least 365 events** against 186 for B, an increase of at least 1.09 percentage points. On Load at 280 sweeps it gives **at least 608** against 748 for B, a reduction of at most 140 events or 0.855 points. Using M in place of B in the rule gives at least 791 events on that Load task. These sample bounds rule out meeting both observed targets with this rule. They give no population guarantee or test of other shapes.

Run this optional calculation after setting `study` and `records` as above. It uses only the stored decisions and peak regrets for the rule. The location check also uses the true law parameters.

```sh
python3 -BS - "$study" "$records" <<'PY'
from collections import Counter
from pathlib import Path
import csv, sys
sys.path.insert(0, sys.argv[1])
import scale_data as sd

def forced(base, narrow):
    if max(base.peak, narrow.peak) < 0.10:
        return False
    a, b = base.actions(), narrow.actions()
    best = previous = left = score = 0
    segment = range(0)
    for i in range(42):
        j = 6 * i
        delta = sum(b[j:j+6]) - sum(a[j:j+6])
        if delta * previous <= 0:
            left, score = i, 0
        score += abs(delta)
        previous = delta
        if score > best:
            best, segment = score, range(left, i + 1)
    return ((base.peak >= 0.10 and base.pos not in segment)
            or (narrow.peak >= 0.10 and narrow.pos in segment))

folder = Path(sys.argv[2])
fixed = {budget: [] for budget in sd.BUDGETS}
with (folder / "selected.tsv").open() as file:
    for item in csv.DictReader(file, delimiter="\t"):
        fixed[int(item["sweeps"])].append(int(item["candidate"]))
counts, roots = Counter(), sd.roots()
for panel in sd.BLIND:
    for row in sd.read(folder, panel, roots[panel], fixed):
        group = (row.family, row.budget)
        b, m, r = [row.arms[k].original for k in "BMR"]
        for cutoff in (0.08, 0.10, 0.12):
            counts[group, str(cutoff)] += (m.peak >= cutoff) - (b.peak >= cutoff)
        if b.peak >= 0.10 > r.peak:
            counts[group, "B only"] += 1
            x = (b.pos + 0.5) / 42
            counts[group, "central"] += abs(x - row.center) <= row.radius / 2
        if group == ("ramp", 140):
            b, r = [row.arms[k].smooth for k in "BR"]
            counts[group, "smooth BR"] += forced(b, r)
        if group == ("load", 280):
            counts[group, "BR"] += forced(b, r)
            counts[group, "MR"] += forced(m, r)
for key in sorted(counts):
    print(*key, counts[key])
PY
```
