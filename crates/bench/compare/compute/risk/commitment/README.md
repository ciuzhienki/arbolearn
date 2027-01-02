# When to Interrupt a Skill on Bridge

**On delayed Bridge, choosing a primitive after each step improved return at both budgets. On rare Bridge it reduced falls but also reduced return.** Both bands used the same skill during data collection. The comparison concerns the policy fitted to that data and how it runs. Keep the library defaults unchanged.

## Results on New Draws

The table compares Primitive with Suffix on 6,144 draws per band. Each draw supplies both budgets. A severe case has expected return below −200 from reset. The online budget applies to each of 18 roots. Each fit also pays 432 calibration calls in total. This gives 18 × 96 + 432 = 2,160 or 18 × 192 + 432 = 3,888 calls per fit.

| Band | Calls | Return Gain | Any Fall with Suffix | Any Fall with Primitive | Severe with Suffix | Severe with Primitive | Extra Lookups |
|---|---:|---:|---:|---:|---:|---:|---:|
| Delayed | 96 | +6.506 | 3.451% | 0.008% | 20 | 0 | +1.633 |
| Delayed | 192 | +0.498 | 0.289% | 0% | 0 | 0 | +0.156 |
| Rare | 96 | −0.298 | 3.115% | 2.006% | 0 | 0 | +14.005 |
| Rare | 192 | −0.166 | 3.035% | 2.060% | 0 | 0 | +13.921 |

Both independent panels improved return and reduced falls on delayed Bridge. At 96 calls the panels removed eleven and nine severe cases. Neither introduced any. At 192 calls neither model had a severe case, so a reduction in severe cases remains unproven there. With zero introductions each cell has an exact one-sided 97.5% upper bound of 0.0600% on their frequency. This cannot rule out rare extreme losses.

Primitive improved return on 458 draws at 96 calls and 43 at 192 calls. There were no losses above 1e-8 in magnitude. The finite lower bounds on mean gains were 5.480 and 0.262. The corresponding lower bounds on the reduction in any fall were 2.708 and 0.184 percentage points. At 96 calls completion rose from 99.114% to 99.9996%. At 192 calls it rose from 99.945% to 99.9999%. The mean of the worst 5% improved by 103.84 and 9.96 units. The conservative upper bound on tail deterioration was 3.63 at both budgets.

On rare Bridge, Primitive lost return on 2,477 and 1,892 draws. The largest losses were 3.94 on draw 30467 and 3.86 on draw 29082. The finite upper bounds on the mean loss were 0.333 and 0.200. Both satisfied the one-unit transfer limit. The worst 5% mean improved by 0.46 and 0.47 units in the sample. Conservative bounds still allow tail deterioration of 7.82 and 5.10 units. **Population tail protection remains unresolved on rare Bridge.** All four cells passed the registered average and transfer checks. These results support choosing individual primitives on delayed Bridge when lookups are cheap. Where falls are rare, Suffix gave higher mean return than Primitive and used fewer lookups.

## What Changed during Execution

Interrupt kept the Suffix table and stopped each skill after its first step. On delayed Bridge this matched Primitive's results. A Suffix skill had positive probability of starting from reset or a later state in 458 and 43 fitted policies. Its expected falls on later steps inside a commitment were 0.0604 and 0.00468 per episode. There were no falls at launch in these cells. Interrupt avoided the extra risk after launch on delayed Bridge. Dropping the skill during fitting gave no additional observed improvement here.

On draw 24693, the first severe Suffix case at 96 calls in the first delayed panel, Suffix selected the skill at reset. Its table prescribed a slow move at position 15. The commitment prevented that choice. Expected return was −210.39 and the chance of at least one fall was 73.27%. Interrupt made the same fast move at reset, then switched to slow moves from position 15. Its expected return was −24.00 with no falls. Primitive made the same choices.

A later check compared the saved action tables after replacing each Suffix skill with its first primitive. These tables matched Primitive at all 18 positions in every delayed draw at both budgets, including positions unreachable under a commitment. They differed on 997 and 888 rare draws. This finding concerns the final action tables. It does not compare internal value estimates or imply equivalence on other tasks.

On rare Bridge, Interrupt lost 0.220 and 0.110 units of return relative to Suffix. Refitting with Primitive lost a further 0.078 and 0.057 units relative to Interrupt. The first change tests early release without correcting values fitted for a commitment. The second changes the action menu and estimates. These descriptive differences do not isolate the effect of smoothing.

Force began the skill at reset on every draw. It therefore ran fast to the goal or a fall, then repeated on reset. This explains its identical scores across budgets for the same draws. On delayed Bridge it had 2,087 severe cases at each budget and an average return of −167.19. On rare Bridge Force had the highest observed mean return at −21.93. It exceeded Suffix by 0.023 and 0.010 units while using only 1.03 lookups. Its chance of a fall was 3.26%, about 0.14 and 0.22 percentage points above Suffix. This comparison with Suffix is descriptive and has no registered paired interval. Force deliberately overrides the planner and serves only as a diagnostic. The primary baseline remains the previously selected Suffix policy.

## Costs

At 96 and 192 calls on delayed Bridge, Primitive required about 24 lookups per episode. Suffix used 22.37 and 23.84. Charging a constant price per extra lookup would erase the mean advantage at 3.984 or 3.186 return units respectively. On rare Bridge Primitive already lost return and required more lookups. These prices describe sensitivity to a hypothetical controller cost. This calculation charges nothing for internal steps or fitting. On rare Bridge, Suffix also used 12.54 and 12.73 internal steps per episode. Charging for these steps or spreading the fit cost over a small number of episodes could change the comparison.

Accounting for calibration at each budget gives 74,317,824 calls for one policy across the study. The experiment shared observations between policies and shared calibration across budgets. The setup column in the [cost ledger](../../../../measurements/samples.md) (`costs.tsv`) therefore totals 10,616,832 calls when charging each budget separately. Actual sampling used 63,700,992 online calls and 5,308,416 calibration calls for a total of 69,009,408. Complete probe shares ranged from 71.07% to 76.73%. A probe can end before the target or cross it on its last command.

Collection and logging took 5.33 seconds on one logical CPU of [HW4](../../../../measurements/hardware.md). Fitting Primitive took 1.66 seconds and fitting Suffix took 2.35 seconds, about 42% more. Both timers include preparing the empirical model and evaluating both terminal preferences. Only the policy with a goal preference of 64 entered the comparisons. The times exclude calibration, changing the two diagnostic policies, offline evaluation, and writing. The process used Rust 1.101.0 with optimization level 3 and one code generation unit, and Python 3.15.3 for compression and analysis. Other work ran concurrently.

A [later execution check](dispatch/README.md) kept both policies fixed and skipped some table lookups. On rare Bridge the extra lookups for Primitive dropped from about 14 to about one per episode when both tables used this method. Primitive also needed about 13 more successor checks. This changes the cost calculation. The actions and returns stayed the same.

## What the Checks Establish

The [protocol](protocol.md) fixed the previous 75% allocation, two budgets, two new panels of 3,072 draws, and two joint tests on delayed Bridge. The four policies vary how they estimate outcomes and whether they commit to a chosen command. Each lookup chooses from a frozen table. All four policies cost the same number of simulator calls to collect. No policy runs a fresh search during execution. The [costs](../../../../measurements/samples.md) (`costs.tsv`) include calibration, full and partial simulations, and discarded calls. Releasing the last complete command early can bias the accepted observations even with a fixed allocation.

- Primitive fits only the observed primitive steps, including those seen inside skills. Force uses this same table but commits to the skill whenever the table asks for fast primitive 1. This may force a long command the planner never intended.
- Suffix keeps the [shared skill rows](../suffix/README.md). Interrupt uses this table but takes just the first skill step. It can act again earlier than its fitted values assume. Both changes can affect visited states.
- The [synthetic skill](synthetic.rs) uses the empirical primitive transitions, the same per-step penalties, and a commitment to fast steps until release. At every state and remaining horizon, taking the same first step and then choosing freely is at least as valuable in this model. The check verifies that numerical inequality within 1e-9. The fitted Suffix model instead estimates a whole command directly and smooths a single penalty.

The [matrix](../../../../measurements/samples.md) (`matrix.tsv`) reports means from reset over law draws. Only `n`, `reached`, and `severe` are counts. A reached policy has positive probability of starting the skill. Starts and continuations count launches and additional internal steps. The first lookup counts. Fall counts split into those under individual primitives, at skill launch, and later inside a commitment. A one-step interruption counts as an individual primitive. A fall on step 64 counts as a fall but leaves no step for another visit to reset. This explains why the expected number of falls can exceed reset occupancy minus one. These definitions exploit the structure of Bridge. Fast steps advance until a goal or a fall to reset.

The [paired changes](../../../../measurements/samples.md) (`paired.tsv`) subtract the right policy from the left. Each row shows a descriptive 95% paired normal interval on mean return. New and removed cases cross the −200 threshold on expected return. Losses count decreases above 1e-8 in magnitude. Absolute loss is the sum of their magnitudes divided by all draws. Worst gives the largest loss, and NA indicates that no draw lost return or no unique nonnegative price exists. Extra counts the change in mean lookups. Under a constant hypothetical price per lookup, the left policy is preferable above or below the listed price as indicated. This calculation omits any separate cost of the internal skill controller.

The [bounds](../../../../measurements/samples.md) (`bounds.tsv`) compare Primitive with Suffix. Read lower limits for return and completion and upper limits for the other means. Each budget uses one-sided 97.5% bounds for a joint claim on delayed Bridge. The two claims have a family error limit of 0.05. Each panel must improve both return and the probability of any fall. Require paired normal, bootstrap, and finite bounds to pass together. The [decisions](../../../../measurements/samples.md) (`decision.tsv`) record the fall ceiling per attempt, exact upper bound on new severe cases, bootstrap lower bound for changes in the worst 5% mean, and a separate conservative bound on tail losses. Transfer checks and diagnostic contrasts have no simultaneous guarantee. A pass on rare Bridge means the veto did not trigger. It cannot show superiority.

The `family` column repeats one decision across all four rows. Supported means that both delayed comparisons passed and neither transfer check blocked them. The tail veto uses the bootstrap lower limit of −5. The stricter `finite_tail` sensitivity check is separate. It bounds the mean positive paired loss and multiplies the limit by 20. Even with zero observed losses, a small probability of a large loss remains possible. The test cannot guarantee tail safety on rare Bridge.

## Reproduction

Use Python 3.11 or newer and Rust 1.91 or newer. The offline tests read no archives. The compiled smoke test uses three separate synthetic IDs and checks rejection of altered Force and Interrupt tables.

```sh
set -eu
d=crates/bench/compare/compute/risk/commitment
python3 -BS "$d/test_commitment.py"
python3 -BS "$d/test_commitment.py" --smoke
```

For the full replay set `records` to the directory containing both compressed panels and both timing files. The [verifier](verify.py) checks the [source hashes](../../../../measurements/samples.md) (`sources.tsv`), [seed commitments](../../../../measurements/samples.md) (`commitments.tsv`), and [uncompressed record digests](records.sha256). It reconciles the 75% allocation, ordered complete skills, discarded totals, and calibration counts. It reconstructs the decisions and independently checks forward scores against the recorded backward evaluation. It does not recreate the UCT choices inside simulations. Replay checks [timing rows](../../../../measurements/samples.md) (`timings.tsv`) exactly on the archive. A fresh collection checks the format and consistency of the new timings. The local seed commitments had no outside custodian.

```sh
mkdir -p archives/lab
work=$(mktemp -d "$PWD/archives/lab/commitment.XXXXXXXX")
python3 -BS scripts/measurements.py sources --output "$work/source"
python3 -BS "$work/source/$d/verify.py" --records "$records"
```

A fresh collection uses a new records directory and the same source package.

```sh
python3 -BS "$work/source/$d/trial.py" --records "$work/repeat"
python3 -BS "$work/source/$d/verify.py" --records "$work/repeat" --repeat
```

After a successful archive replay, run this independent check of all 98,304 recorded action tables. Each count is the number of draws on which Primitive differs from Interrupt at one or more states.

```sh
python3 -BS - "$records" <<'PY'
import lzma
import sys
from collections import Counter
from pathlib import Path

counts, changed = Counter(), Counter()
for panel in ("blind1", "blind2"):
    with lzma.open(Path(sys.argv[1]) / f"{panel}.csv.xz", "rt") as src:
        for line in src:
            if line.startswith("case,"):
                key = tuple(map(int, line.split(",")[2:4]))
                policies = {}
            elif line.startswith("policy,"):
                _, name, action, _ = line.split(",", 3)
                policies[name] = action
                if name == "Interrupt":
                    p = policies["Primitive"]
                    assert action == policies["Suffix"].replace("3", "1")
                    assert policies["Force"] == p.replace("1", "3")
                    assert policies["Force"][0] == "3"
                    counts[key] += 1
                    changed[key] += p != action
assert changed == {(2, 96): 997, (2, 192): 888, (3, 96): 0, (3, 192): 0}
assert counts == dict.fromkeys(changed, 6144) and len(counts) == 4
print("Verified the four tables on every draw.")
PY
```
