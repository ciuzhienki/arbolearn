# When to Recheck a Wait

**One of four registered comparisons passed.** With a half round of extra calibration and the initial price retained for clean waits, local checks improved mean return by 1.089 [0.726, 1.451] against the same planner without those checks. This result concerns the allocation of that fixed budget. The combined method lost 3.998 return units to the task-specific portfolio at this budget. That portfolio knows the family and chooses `Oa` on Cliff and Anchor on Bridge. Keep the existing defaults.

## Two Interventions

The [protocol](protocol.md) describes the exploratory work on paid historical observations, fresh commitments, controls, decision rules, and transfer test. Each budget has two independent panels with 512 blocks of five known bands and one new law, Shift. The 5,120 known tasks determine the pooled estimates. The 1,024 Shift tasks have a separate veto. Each policy is frozen before exact evaluation over 64 steps. Actual return charges one per step plus 99 per fall. A goal preference of −64 in the planner's cost convention is excluded from return.

* Menu uses the ordinary estimated cost. It focuses calibration on initially visited states with a recorded fall in some action or no empirical path to the goal under the initial policy.
* Anchor uses the identical observations. A pure clean wait retains its two-sample cost of 7.1875. Ordinary pricing would reduce it to 1.99 after eight identical observations. A departure or fall ends this condition.
* Check starts with Menu. In those same menus, a recorded fall and no clean exit give priority to rechecking actions that have only stayed without a fall. A clean exit requires an observed departure and no observed falls for that action. Every check that buys an observation displaces another draw.
* Both uses Check's evidence and Anchor's cost rule. Wide also allows checks outside the marked menus. Raw shows Both before empirical route repair.

## Primary Results

Brackets give paired block intervals at 2.242 standard errors, about 97.5% two-sided. Each of four claims receives a one-sided level of 0.0125. All its gates must pass. Changes in success and the probability of at least one fall use percentage points. Trap counts refer to reachable closed classes under the true law. Known covers the original bands. Joint also requires the Shift screen. A severe task has expected return below −1,000 on Cliff or −200 on Bridge.

| Extra | Contrast | Return Change | Success | Any Fall | Trap Counts | Severe Added and Removed | Known | Shift | Joint |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| Quarter | Anchor vs Menu | +0.871 [−0.270, 2.011] | +1.502 | +0.168 | 178 to 69 | 1 and 6 | Veto | Pass | Veto |
| Half | Anchor vs Menu | +1.729 [0.252, 3.206] | +1.437 | +0.107 | 165 to 71 | 0 and 7 | Veto | Pass | Veto |
| Quarter | Both vs Anchor | +2.203 [1.571, 2.835] | +0.321 | −0.920 | 69 to 69 | 1 and 5 | Veto | Veto | Veto |
| Half | Both vs Anchor | +1.089 [0.726, 1.451] | +0.092 | −0.451 | 71 to 71 | 0 and 1 | Pass | Pass | Pass |

The two Anchor comparisons reduced traps in both panels. One-sided paired sign probabilities under exchangeable directions were 1.54e−33 and 1.53e−26. Most of the reduction occurred on delayed Bridge, with 97 and 87 fewer traps. There, any-fall probability rose by 1.144 and 0.964 percentage points, above the 0.5-point band limit. At the smaller budget a newly severe noisy Cliff case also failed the safety rule. A [post hoc replay](../ordercheck/README.md) shows that this trap reduction depends on the action order. Preferring the higher action number for identical observed waits turned the reductions of 109 and 94 known traps into increases of three and one. The sign probabilities condition on the original tie rule.

At a half round Both beat Anchor by 1.178 and 0.999 return units in the two panels. Local checks triggered on 1,339 known tasks, but only 110 had a return change above 1e−9 in magnitude. The worst loss was 98.03 units. The rare band tied. Delayed Bridge gained 3.224 and had 1.791 percentage points fewer episodes with a fall. Shift gained 3.753, had 1.787 points fewer episodes with a fall, and removed five severe cases without adding one. The [matrix](../../../../measurements/samples.md) (`matrix.tsv`) still records 46 severe cases for Both on Shift at cap 2. Mean time at reset across known tasks rose by 0.066 steps. The benefit did not come from reducing traps. Reversing those ties left the mean advantage over Anchor unchanged. Keeping the initial price on waits that later showed a clean departure reduced the advantage to 1.007. Hiding those departures as well brought it to −0.027. These are exploratory comparisons on the same observations.

At a quarter round Both improved the known mean more, but added a severe case on delayed Bridge and another on Shift. One new case in 1,024 gives a one-sided upper limit of 0.622%, above the 0.5% veto. Zero gives 0.427%. Thus even one newly severe task vetoes a band. At a true new-event rate of 0.1% in every independent band, the probability of passing the five known bands on this single criterion is only 0.999 to the power 5,120, about 0.60%. Passing at one budget and failing at the other gives no direct comparison of the two budgets. This conservative screen has little power to distinguish small nonzero rates. Its failure alone does not establish that the population rate exceeds 0.5%.

The estimated return interaction, Both minus Anchor minus Check plus Menu, was −0.073 [−0.734, 0.588] at a quarter round and +0.078 [−0.206, 0.361] at a half round. The corresponding noisy Cliff interactions were −0.278 and +0.395. There is no clear evidence of synergy. Under ordinary pricing, Check gained 2.276 and 1.011 over Menu. Allowing checks outside the marked menus gained a further 0.086 and 0.204 over Both in the descriptive Wide comparison. The latter gain did not clear the transfer screen.

## Stronger Controls

The [selection table](../../../../measurements/samples.md) (`selection.tsv`) averages both price variants equally. This choice leaves open which fixed schedule is strongest with anchored pricing alone. U is the winner among unreserved orders and F among nine fixed schedules. Both U selections used Group. F selected the full reset reservation with Spread at a quarter round and half the budget reserved for reset with Group at a half round. A reuses the previous graph priority. O exhausts reset first, then samples actions selected by the initial policy in proportion to expected visits divided by one plus their sample count. The suffix `a` means anchored pricing. P uses `Oa` on Cliff and Anchor on Bridge with explicit access to the known family. It is a strong asymmetric reference chosen from the pilot.

The last three columns give half-round changes in success, the number of tasks with a trap, and the trap rate. Both rates use percentage points. Every listed control had fewer traps than Both. For `Ua` the trap rate interval crosses zero.

| Both Compared With | Quarter Return Change | Half Return Change | Half Success | Half Traps | Half Trap Rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| Uniform `Ua` | +32.229 [27.877, 36.581] | +30.089 [25.874, 34.304] | −0.989 [−1.322, −0.656] | +13 | +0.254 [−0.135, 0.643] |
| Tuned fixed `Fa` | +3.122 [1.501, 4.744] | +6.102 [4.635, 7.569] | +0.462 [0.181, 0.742] | +16 | +0.313 [0.043, 0.582] |
| Graph `Aa` | +27.348 [23.827, 30.870] | +26.115 [22.798, 29.432] | −1.231 [−1.531, −0.931] | +39 | +0.762 [0.441, 1.082] |
| Occupation `Oa` | +0.443 [−1.153, 2.038] | −0.333 [−1.778, 1.112] | +0.580 [0.319, 0.841] | +13 | +0.254 [0.064, 0.444] |
| Portfolio P | −2.364 [−3.921, −0.806] | −3.998 [−5.381, −2.615] | −0.221 [−0.452, 0.009] | +14 | +0.273 [0.089, 0.458] |

Against `Ua` the smaller budget cleared the known gates but added one severe Shift case. At the higher budget the success lower limit fell below −1 percentage point and the Cliff trap rate increased. Against `Fa` at a half round, noisy Cliff added 16 traps on balance and lost 6.86 in the worst 5% mean. Both added 33 severe Shift cases against `Fa` at each budget, removing 17 and 15 respectively. Against P the half-round return losses were 14.97 and 8.31 in the two Cliff bands. The larger gain on delayed Bridge could not cover them. These comparisons rule out a general recommendation for Both even though the local checking mechanism passed in one setting.

## How Often a Check Changed the Policy

Each row counts tasks at the half round. A trigger means a priority draw actually occurred. An exit is a departure without a fall on such a draw. The clean column requires at least one of those actions to remain free of falls through its last paid draw. Changed policies and returns compare Both with Anchor. The [coverage table](../../../../measurements/samples.md) (`../ordercheck/coverage.tsv`) also gives the quarter round and individual draw counts.

| Band | Triggered | Exit | Clean | Policy Changed | Return Changed | Return Fell |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cliff | 334 | 111 | 110 | 23 | 23 | 6 |
| Noisy Cliff | 406 | 293 | 285 | 18 | 18 | 2 |
| Rare | 30 | 27 | 27 | 0 | 0 | 0 |
| Middle | 168 | 159 | 159 | 5 | 5 | 0 |
| Delayed | 401 | 362 | 362 | 64 | 64 | 0 |
| Known | 1,339 | 952 | 943 | 110 | 110 | 8 |
| Shift | 450 | 415 | 415 | 63 | 63 | 0 |

Only 8.2% of triggered known tasks changed return. Of those 110 changes, 100 involved a check that found a clean exit. Moving a draw can also change other evidence. On Rare, a risky fast action has a fall probability between 0.2% and 2% per draw. The chance of seeing a fall in its first two independent draws is only about 0.4% to 4%. A tie in this band offers little evidence of safety. Shift moves the dangerous fast actions within Bridge. Its results leave transfer to new tasks or changed Cliff dynamics untested.

## Individual Failures

On panel one, block 309, delayed Bridge, quarter-round Both used all 14 additional calls on candidate waits at positions 15 and 17. The slow action at 15 had five observed waits. The fast action had one fall and one departure. Both chose the fast action. Anchor paid for a sixth slow sample that reached 16, then chose slow. This was the only differing action. Success fell from 56.82% to 40.85% and return fell from −166.93 to −237.71.

On panel one, block 363, Shift, the same budget went to positions 16 and 17. Neither method observed a fall in the two fast samples at reset. Both chose fast at positions 0 and 2 while Anchor chose slow there. Return fell from −133.44 to −241.56 even though success increased. Fast steps at 0, 16, and 17 carry risk on Shift. The intervention cannot use that fact online. In particular, a fall observed at 16 supplies no direct evidence about 0.

On panel two, block 62, noisy Cliff, Anchor and Menu used identical quarter-round evidence. At reset Anchor chose action 1 after two falls and three departures while Menu chose action 0. Many other choices changed too. Expected falls after the first rose from 0.488 to 9.092 and return fell from −166.59 to −1,057.68.

## Accounting

All applied methods except the initial B pay 333 or 370 calls on Cliff and 122 or 135 on Bridge. B pays 296 or 108. There are 4,897,792 physical conditional samples per complete run, including reserves. [Charges](../../../../measurements/samples.md) (`charges.tsv`) record 3,761,856 logical calls in selection and 18,495,488 on blind tasks. Shared readouts and portfolio references introduce no new observations. Across both blind budgets Check inspected the local rule 395,264 times and spent 20,153 calls under its priority. Wide used 23,649 such calls. These calls are included in the total. The provisional fits, occupancy propagation, and graph scans add arithmetic. Menu, Check, O, and Wide each performed 444,526 schedule graph scans across both blind budgets, against 24,576 for each fixed control. No tree or skill simulations were used.

[Clocks](../../../../measurements/samples.md) (`clocks.tsv`) cover the shared collector and both numerical evaluators. They total 73.03 seconds. Compilation, compression, selection, and review brought the two command times to 30.23 and 201.76 seconds. Host load varied, and the run does not estimate relative method speed. Each deployed step needs one policy lookup. The [matrix](../../../../measurements/samples.md) (`matrix.tsv`) reports total steps, calls, and case counts by band. Return, success, falls, expected additional falls, reset time, and the probability of never leaving reset are means. Missing means at least one state had no observed path under any actions. Absent means no true route from reset. Lock requires reset itself to be a closed singleton.

In the [effects](../../../../measurements/samples.md) (`effects.tsv`), signed metric differences use the left method minus the right. The two panel columns report trap reduction for Anchor versus Menu and return gain otherwise. A known result concerns only the original bands. The joint column additionally requires the separate Shift screen. Diagnostic rows have no claim decision. [Band outcomes](../../../../measurements/samples.md) (`bands.tsv`) identify each worst paired loss by panel and zero-based block. [Interactions](../../../../measurements/samples.md) (`interactions.tsv`) give the six individual band estimates. Cap 4 denotes a quarter and 2 a half.

## Reading and Reproducing the Tables

Use Python 3.11 or later with the standard library and a Rust 2024 compiler. Collection used Python 3.15.3 and rustc 1.101.0 on Linux x86-64 pinned to one logical core. The [source inventory](source.sha256) records every measured input. A private build reuses the previous empirical model, paired bank generator, support diagnostics, and two independent policy evaluators. It inserts the new schedule and task variations only in temporary copies. It has no project build or network dependency.

From the repository root, ordinary checks need no measurements.

```sh
p=crates/bench/compare/compute/risk/wait
sha256sum --check --quiet "$p/source.sha256"
python3 -BS "$p/tests/test_wait.py"
```

For full offline verification, set `records` to the restored directory containing four compressed streams and four elapsed times. Missing, extra, or altered inputs fail review. The audit reuses every recorded transition.

```sh
python3 -BS "$p/measure.py" --records "$records"
```

A fresh run needs no previous experimental data. It checks the two-stage selection against the published lock before generating the blind panels. It compares deterministic summaries and operation counts, allowing elapsed times to vary.

```sh
work=$(mktemp -d archives/lab/risk-wait.XXXXXXXX)
TMPDIR="$work" python3 -BS "$p/measure.py" --phase repeat --records "$work/records"
```

Each task starts with its zero-based index, hidden level, and bank as in [paths](../paths/README.md). A negative level encodes Shift for the generator and evaluators, with its absolute value giving the hazard. The planner receives a step callback and has no access to this level. A bank has eight bytes per primitive pair in hex. Bit six marks a fall. The low six bits identify the successor. A fall belongs to the departing state and selected action even when the destination is reset.

There are 36 policy rows per selection task and 29 per blind task. Four leading counts give provisional fits, schedule graph scans, local checks, and priority probes. These precede the paths fields for cap denominator, label, order ID, calls, missing states, repair scans, edits, unused solve count, ordered extra calls, frozen policy, three true support flags, and six deployment metrics. Fixed schedule ID is three times the reservation index plus the order index, both starting at zero. The two initial samples per pair are implicit. The leading dot in the call trace is followed by one hexadecimal pair index per additional draw. Each draw reveals the next outcome for that pair.

The 1,339 triggered tasks come from the complete blind records. The charges table counts individual draws. To reproduce the task count, keep each known block member with at least one priority probe for the half-round Check schedule.

```sh
python3 -BS - "$records" <<'PY'
import lzma
import sys
from pathlib import Path

total = 0
for phase in ("blind1", "blind2"):
    with lzma.open(Path(sys.argv[1]) / f"{phase}.txt.xz", "rt") as stream:
        for bank in stream:
            rows = [next(stream).split() for _ in range(29)]
            if int(bank.split()[0]) % 6 < 5:
                row, = [r for r in rows if r[4:6] == ["2", "Check"]]
                total += int(row[3]) > 0
print(total)
PY
```

The independent forward and backward evaluations agree to 1e−8 on all eleven scores per policy. Only the six reset metrics enter this study. Python independently reconstructs every empirical union, true support flag, and call budget. On every blind task it derives the initial eligible menus from the recorded initial policy and rechecks Check and Wide probe eligibility and least-count priority throughout both schedules. The Menu, O, A, and fixed allocation orders rely on replay with the original Rust implementation. The same applies to exact permutation tie breaks, floating-point visit weights, and fitted policies. Small tests cover later-block ledger tampering, a new severe event, transfer failure, and symmetric selection under a swap of prices.

## Cross-Architecture Check

A separate AArch64 run regenerated all four streams with the same committed seeds and the locked fixed choices. Only a stripped Rust executable and run arguments were needed on the second host. The two selection streams agreed before running either blind panel. This duplicated the physical sample generation as a numerical check and added no independent evidence.

The SHA-256 digests of the uncompressed streams matched between x86-64 and AArch64 across 219,840 lines. This covers every recorded choice, count, trigger, and score rounded to 12 decimal places. It does not test internal floating-point bit identity or native Python inference on the second host. For example, on Shift the half-round increase in any-fall probability for Anchor against Menu was 0.49837 percentage points, close to 0.5. The two machines gave identical inputs to this comparison.

| Phase | Lines | SHA-256 |
| --- | ---: | --- |
| Development | 17,760 | `9666606407faeda7021b19d80ff93969e78e6ec4b0de56ae126dcc8fef07cf17` |
| Validation | 17,760 | `6b5307b20bd8d6fdcd08947a3ab3c7943d8c29ff1a1b19221ab4c28d8de3fe3e` |
| Blind 1 | 92,160 | `519390eefca196d9dc7e54e3ccfa303da84f6791efe6c35b5a925608c217556b` |
| Blind 2 | 92,160 | `b233bd842d3b1434d619b15e0a2a10c506072c5085894af2ed7b291e661bfbee` |

To print the same digests natively from the repository root, use the frozen control IDs 2 and 7 for the quarter round and 2 and 5 for the half round after checking the selection lock.

```sh
p=crates/bench/compare/compute/risk/wait
(cd "$p" && sha256sum --check selection.sha256)
python3 -BS - "$p" <<'PY'
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, sys.argv[1])
from prepare import BLIND, HERE, SELECT, build, inventory, prior, seeds

if inventory() != (HERE / "source.sha256").read_text():
    raise ValueError("changed sources")
panels = SELECT | BLIND
keys = seeds(HERE / "seeds.tsv", panels)
with tempfile.TemporaryDirectory() as scratch:
    exe = build(Path(scratch))
    for name, count in panels.items():
        config = "select" if name in SELECT else "2725"
        stream = subprocess.check_output(
            [exe, str(keys[name]), str(count), config, "generate"]
        )
        print(name, stream.count(b"\n"), prior.digest(stream))
PY
```
