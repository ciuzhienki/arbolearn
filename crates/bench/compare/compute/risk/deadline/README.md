# Choosing Complete Skills under a Deadline

## Problem and Controls

A mission has five stages. Each stage offers a slower protected skill and a faster express skill. A delay holds the current skill for four extra ticks. The only times to choose are at the start and on release. This rules out treating an immediate restart of a delayed command as a free retry. A fall costs 99 in addition to elapsed time and sends the agent to the start or the preceding stage. Reaching the deadline costs all remaining time, including any unfinished command. The score gives no additional penalty for missing the goal. The [protocol](protocol.md) fixes the comparison and all gates.

Route selects the best of 32 menus on the fitted model. A menu always uses its nominated skill at a stage unless only express can still finish in the best case. Refresh recomputes the best such menu from each stage and time and uses only its next command. Both are compiled before deployment. Free optimizes return over remaining time. Finish prioritizes completion. Match uses Route's predicted chance of finishing as a floor. It finds the supporting line between two fitted policies, then draws one table per mission. The draw persists after a fall. An application that needs an absolute success rate should check completion directly.

The dual price is a planning variable. The separate price of 105 per unit of lost completion probability and the example charge of 0.01 per simulation tick over 20 deployments are sensitivity scenarios. Both are absent from actual return. These experiments evaluate a finite skill model with a known graph. They provide no evidence about adapting a tree search budget, changing actions in the middle of a skill, or learning the state graph.

## Evidence and Scope

A single history contains 128 blocks of six tasks and buys two complete observations for each of ten rows. Two separate 128-block panels select the fixed control schedules. All selectors can use exact offline scores on the development and validation tasks after freezing each candidate. Those scores are privileged and require an evaluator. The online agents use only the graph, fitted history, family, deadline, and observations bought by their chosen schedules.

The two blind panels each contain 1,024 new blocks. The ordinary part of each block crosses two families with three bands. Five deadlines reuse each task. The sample size for the paired estimates is therefore 2,048 blocks. The intervals condition on one fitted history and one set of selected schedules. They omit variation across training and selection runs. Shift adds two tasks per block under longer delays and new hazard locations. This is a joint shift with familiar state labels.

## Results on Ordinary Tasks

**Keep Match experimental.** It gains return relative to a fixed menu and loses return relative to the policies that reconsider their action on release. At zero calls Free and Refresh agree on every reported score by deadline and family in both domains. Count their results there as one comparison. They optimize different continuations, so this agreement need not extend to other fits. Matching the fitted chance of completion fails to protect actual completion on individual missions. No budget clears the [registered decision rules](../../../../measurements/samples.md) (`tables/decisions.tsv`). All fits converged without a fallback. The primary comparison failed on aggregate completion and the cell screens at zero calls. At 200 and 300 it failed only on the cell screens.

The comparison below spends the same simulation ticks on exactly the same observations. Match and Route use the schedule selected for Route. Changes are Match minus Route. Here probability changes are in percentage points. The TSV files use fractions for probabilities and their changes. The empirical lower bound uses paired blocks and a one-sided error rate of 0.05/3 per budget. All tests for one budget have to pass together.

| Ticks | Match Return | Match Completion | Match Any Fall | Return Change | Lower Bound | Completion Change | Any Fall Change |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | −38.071 | 42.26% | 8.24% | +0.427 | +0.420 | −0.101 | −0.328 |
| 200 | −37.475 | 44.90% | 8.02% | +0.335 | +0.321 | +0.387 | −0.303 |
| 300 | −37.229 | 46.85% | 8.10% | +0.221 | +0.209 | +0.514 | −0.192 |

All subsequent triples follow budget order. Mean return gains were +0.429, +0.329, and +0.225 in panel one and +0.425, +0.341, and +0.218 in panel two. The bootstrap lower bounds were +0.420, +0.321, and +0.209. The distribution-free lower bounds were below −41 in all three cases. The return evidence is empirical. The worst 5% of blocks averaged +0.133, −0.255, and −0.328. At zero calls the 26-tick horizon gained 1.823 on average while 22 and 34 tied. Both families gained on average at every budget.

With no probes the completion lower bound was −0.119 percentage points, below the permitted −0.1. Charging lost completion at 105 still left positive lower bounds at all budgets. The probability of two or more falls changed by −0.0264, −0.0018, and −0.00015 percentage points. Its upper bound at 300 was +0.00159 percentage points, above zero and well within the +0.25 allowance. Mean excess cost above 200 fell by 0.0151, 0.0130, and 0.0080. Average idle time rose by 0.069, 0.026, and 0.022 ticks. Even when the overall risk declined, any fall increased at the 42-tick deadline by 0.210 and 0.163 percentage points at budgets of zero and 200 ticks.

### Where the Completion Promise Fails

The average predicted Route floors were 42.13%, 44.41%, and 46.24%. On individual tasks Match fell below those predictions in 51.84%, 49.27%, and 48.13% of the comparisons. A retrospective check found that Route itself fell below its own predictions in 51.61%, 51.24%, and 50.30%. At zero calls the two policies tied at deadlines 22 and 34. Both still fell below the prediction on 59.03% and 49.34% of those pairs. This measure includes errors already present in Route.

Comparing actual outcomes directly, Match lost more than one percentage point of completion relative to Route in 10.12%, 10.80%, and 9.52% of the ordinary pairs. The [completion diagnostics](../../../../measurements/samples.md) (`tables/completion.tsv`) also show rates under independent schedule selection.

Each row below covers 61,440 task and deadline pairs. The severe union counts a loss above ten return units or ten percentage points of completion once even if both metrics fail. Endpoint exposure is the average chance of drawing an individual table that causes a severe loss. The last two columns count cells failing each screen out of 30. At 2,048 tasks per cell, four severe cases block the binomial screen. Its upper limit is then 0.529%. Three cases give 0.455%. Passing every cell has low power for uncommon harms.

| Ticks | Severe Union | Return Cases | Completion Cases | Endpoint Exposure | Binomial Vetoes | Endpoint Vetoes |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 237 | 0 | 237 | 0.424% | 6 | 5 |
| 200 | 122 | 29 | 97 | 0.962% | 10 | 15 |
| 300 | 123 | 40 | 88 | 0.869% | 14 | 17 |

The vetoes include large observed losses. All 237 severe zero-call cases occurred at deadline 26. This is 1.93% of that deadline's 12,288 pairs, with 80 cases in Reset Mild alone. Four cells exceeded 0.5% by point estimate at zero, five at 200, and one at 300. The other binomial vetoes reflect uncertainty. At 200 and 300 ticks, 66 and 61 severe cases clustered at deadline 34.

The counts of cells losing over 0.2 percentage points of mean completion were eight, five, and one. Reset Broad at deadline 34 lost 0.539 in mean return at 200. No cell exceeded either mean fall limit. Worst individual return changes were −3.10, −15.88, and −26.30. Worst completion changes were −17.75, −20.07, and −21.70 percentage points.

Two retrospective examples come from Checkpoint Late in blind panel one at 300 ticks. The hidden probabilities below serve only to diagnose the already selected policies.

* Task 5150 at deadline 42 retained 11 releases from the stage two express skill with no falls and one delay. Its fitted fall probability was 5.54%, while the task had 28.60%. Both endpoint policies used express there along the path with no delays or falls. Route used protected. The mixture matched the predicted 93.74% floor. Actual completion fell from 93.50% to 82.48%, any fall rose from 4.81% to 31.51%, and return fell from −40.55 to −66.84.
* Task 2566 at deadline 34 lost only 3.15 return units. Its endpoint completion probabilities were 35.01% and 59.55%. Mixing with 55.95% on the latter reached 48.74%, down from 70.44% for Route. No change of weight between these endpoints could recover Route's completion rate. A return-only screen would miss this case.

### Stronger Controls and Transfer

On the same allocation Match lost 0.449, 0.194, and 0.225 return relative to Refresh. It gained 4.94, 3.26, and 3.11 percentage points of completion, giving it leads of 4.74, 3.23, and 3.04 under the illustrative price of 105. The preferred policy therefore depends on the value of reaching the goal. It also lost 0.449, 0.270, and 0.285 relative to Free while gaining 4.94, 3.70, and 3.71 percentage points of completion. Finish achieved 82.94%, 83.05%, and 83.09% completion with any fall near 18%. A task that prioritizes finishing needs an explicit target. Preserving Route's fitted probability can leave more than half the missions incomplete.

Tuning each schedule independently changed the return gains over Route to +0.427, +0.335, and +0.271. Completion changes were −0.101, +0.207, and −0.200 percentage points. At 300 the change of −0.714 percentage points came entirely from switching the schedule for Match. Route kept the same selection. The lower bound with a completion price of 105 was only +0.00435. Match still lost 0.449, 0.214, and 0.213 return relative to tuned Refresh. It gained 4.94, 3.44, and 2.53 percentage points of completion and added 0.642, 0.262, and 0.252 points of fall probability.

The worst ordinary losses grew with independent schedule choices. All four examples below concern Checkpoint at deadline 34. At 200 ticks, task 8021 in panel one lost 57.46 percentage points of completion. Task 7750 in the same panel lost 26.40 in return. At 300 ticks, task 7342 in panel two lost 66.01 percentage points of completion, while task 2398 in that panel lost 36.71 in return. These comparisons change the paid evidence as well as the policy.

Shift contained 20,480 extra pairs per budget. On the shared schedule the average return changes over Route were −1.022, +0.189, and +0.289. Predicted Route completion averaged 42.13%, 37.97%, and 36.15%, while actual Match completion reached 14.31%, 15.52%, and 15.42%. Every pair at zero and 200 fell below the fitted floor for both policies. At 300 only three pairs for Route and one for Match escaped that shortfall. Severe losses relative to actual Route affected 1,188, 403, and 527 pairs. Both schedule choices failed every Shift screen at the budget level. None of these transfer results informs schedule selection.

## Resource Accounting

The [history table](../../../../measurements/samples.md) (`tables/history.tsv`) separates the ten fall estimates and ten delay estimates. A pooled concentration retains only the historical mean for that event. The single row calculation is a diagnostic. The planner always uses the combined concentration for the five rows in that skill slot. Even a discarded local observation costs time. The [usage table](../../../../measurements/samples.md) (`tables/usage.tsv`) gives mean ticks and retained releases by panel, budget, and allocation. A shared allocation is paid once across deadlines but still costs an individual deployment its full budget. In [standalone costs](../../../../measurements/samples.md) (`tables/costs.tsv`), `calls`, `calibration`, `express`, and `discarded` measure ticks. The express column includes all express ticks after calibration, even discarded ones. Additional protected ticks equal calls minus calibration and express. The `commands`, `censored`, and `complete_drops` columns count attempts, partial probes, and discarded complete probes per task. Censored probes and discarded complete probes both consume time and supply no observations to the fit.

The [generation ledger](../../../../measurements/samples.md) (`tables/generation.tsv`) distinguishes potential durations from charged simulation. The five banks hold 19,061,760 pairs of potential outcomes. The historical model uses just 15,360 complete releases costing 98,208 ticks. Development and validation each cost 2,688,000 more. Literal avoids fitting the history but requires both selection phases. Hidden laws supply exact offline policy scores for selection. They are unavailable to the planner and need no separate rollout. Their arithmetic is included in the joint analysis clock.

A static menu needs five bits and the shared feasibility check. A table uses five 32-bit words. Two endpoint tables and a 64-bit weight therefore need 48 bytes of policy data at most. This excludes alignment and shared metadata. Compare the [measured planner times](../../../../measurements/samples.md) (`tables/clocks.tsv`) within a fitted model on one worker. Route and Refresh each scan 32 menus. Free and Finish each use one dynamic program. Match pays for Route, Free, and the price search. The common evaluation code computes all outputs once on the same fitted inputs, so those policy comparisons can share work. The clock columns isolate standalone planning increments. Refresh runs its own 32 sweeps. Mixing incurs at most one extra random draw per deployment, while a lookup occurs only when starting a command. Offline scoring evaluates both endpoints analytically, so these deployment counts are expectations.

The first collection used Linux x86-64 on [HW4](../../../../measurements/hardware.md), Rust 1.101.0, and Python 3.15.3. The Rust build used edition 2024 with optimization level 3, one code generation unit, symbol stripping, and default CPU features. One solver process and one Python reader shared two logical CPUs on a busy host. Each stage finishes reading the evidence stream before the next starts. Phase times include process startup, checks, and shared scores and exclude compilation, decoding the bank in Python, final summaries, and the subsequent independent replay. Clock order is fixed, so any timing differences are descriptive. No deployment latency or GPU claim follows.

The [payback scenarios](../../../../measurements/samples.md) (`tables/payback.tsv`) treat history and selection as sunk and vary only the online call premium. At a price c per simulator tick a budget B costs Bc/R per use across R deployments. Payback requires that amount to be strictly less than the incremental return. A separate application must also cover its share of the history, selection, additional planning, and deployment costs.

Each blind panel cost 18,841,600 unique simulation ticks across all selected schedules. With training and selection this gives 43,157,408 in total. The banks supported 549,376 planning problems and 327,680 Literal scores. Calibration alone used 127.90 ticks on average in the ordinary tasks. At the two positive budgets the shared schedule spent an additional 18.01 and 46.70 ticks on protected skills. It discarded 2.72 and 2.73 express ticks. No protected skill produced two falls in the same historical pair. Their local fall observations received zero weight even though the planner paid for them. Local delay observations remained useful to the fit. The concentrations were 16.60 for express falls and 18.40 and 18.05 for protected and express delays. Another fitted history might differ sharply.

Across all models evaluated on the blind panels, including Shift and schedules selected by other methods, Route took 94.5, 106.6, and 96.6 microseconds per model. Free added 6.2, 6.6, and 6.2 microseconds. The remaining price search and interpolation added 14.9, 19.0, and 11.9 more. Match therefore took 1.22, 1.24, and 1.19 times Route's planner time. Refresh took 118.2, 130.3, and 121.1 microseconds. In the ordinary tasks Match on its own schedule averaged 3.40, 3.66, and 3.70 additional solves beyond the 32 Route sweeps. Under the shared schedule it ended 25.38%, 25.05%, and 24.10% of missions with an unfinished skill, consuming an average of 1.36, 1.33, and 1.27 ticks in these fragments across all missions.

### Paying for Observations

The following ordinary means use independently selected schedules. The last two columns give the minimum reuse count for a positive mean gain at c = 0.01. Only the first two rows compare the same planner with and without observations.

| Paid Policy | Zero-Call Reference | Gain at 200 | Gain at 300 | Uses at 200 | Uses at 300 |
| --- | --- | ---: | ---: | ---: | ---: |
| Match | Match | +0.596 | +0.892 | 4 | 4 |
| Refresh | Refresh | +0.361 | +0.656 | 6 | 5 |
| Match | Route | +1.024 | +1.319 | 2 | 3 |
| Match | Refresh or Free | +0.148 | +0.443 | 14 | 7 |
| Match | Literal | +0.810 | +1.105 | 3 | 3 |

Relative to zero-call Refresh, the gain combines the improvement within Match with its initial deficit of 0.449. The Refresh row is a retrospective difference of [mean scores](../../../../measurements/samples.md) (`tables/matrix.tsv`) with no new test. Match with no local calls gained 0.213 over Literal. Relative to that zero-call Match, paid Match raised the probability of multiple falls by 0.085 and 0.129 percentage points.

The practical screen requires a lower return bound above both 0.1 and Bc/R. Against zero-call Refresh or Free the bounds of 0.11954 and 0.40741 require at least 17 and eight uses respectively at c = 0.01. At 20 uses the mean gains net of that charge are 0.048 and 0.293. Both budgets still failed cell screens. At 300 the upper bound on the increase in any fall was +0.510 percentage points, over the +0.5 allowance. Positive payback alone cannot justify a change.

## Audit Guide

In the [selection table](../../../../measurements/samples.md) (`selection.tsv`), 0 to 4 target increasing fractions of additional express ticks, 5 balances release counts, and 6 balances elapsed ticks. Literal uses the numbers as menu masks. The rank uses development data. Validation chooses between two finalists. Literal excludes the second occurrence of a behavior. The counts of distinguishable menus at the five deadlines are 12, 21, 28, 31, and 32 for both families. Eight of the ten family and deadline pairs would have spent both validation places on equivalent behavior without this check. At zero budget code 0 designates no observations.

The [absolute scores](../../../../measurements/samples.md) (`tables/matrix.tsv`) use equal task weights at each budget and deadline. [Family scores](../../../../measurements/samples.md) (`tables/families.tsv`) average all five deadlines. A Shared suffix indicates Route's selected schedule. Other fitted rows use independently selected schedules. [Paired diagnostics](../../../../measurements/samples.md) (`tables/contrasts.tsv`) distinguish comparisons on the shared schedule from those with independent selection and give separate results for Shift. Their intervals are descriptive.

[Gate effects](../../../../measurements/samples.md) (`tables/effects.tsv`) give pooled means and one-sided empirical bounds. [Panel results](../../../../measurements/samples.md) (`tables/panels.tsv`) preserve the separate directions. The paired row tests Match against Route using Route's schedule. Tuned, feedback, and literal use the schedule selected for Match, against independently tuned Route, independently tuned Refresh, and the fixed Literal menu. Zero denotes Match with no local observations. The other zero-call labels name the comparison policy. The projected expense per mission applies to all zero-call comparisons in the paid scenario.

For [primary cells](../../../../measurements/samples.md) (`tables/cells.tsv`), [other controls](../../../../measurements/samples.md) (`tables/screens.tsv`), and [zero-call controls](../../../../measurements/samples.md) (`tables/zero.tsv`), family 0 is Reset and 1 is Checkpoint. Bands 0 to 3 are Mild, Broad, Late, and Shift. A severe case loses over ten expected return units or ten percentage points of completion probability on a task. Endpoint columns weight this event separately on the two possible outcomes of the initial table draw. The multiple-fall metric in the same tables measures an actual mission outcome. The [case index](../../../../measurements/samples.md) (`tables/cases.tsv`) records panel and zero-based task. The six counts in a guard column refer to mean return, completion, any fall, multiple falls, the exact severe bound, and the probability of drawing a severe endpoint, in that order. A blocked comparison can reflect insufficient precision.

## Reproduction

Use Python 3.11 or newer and the Rust compiler. Set `p` from the repository root. The first two commands need no archive. Set `records` to the directory containing the seven files restored from the complete measurement archive for the third. The optional lint step requires Clippy.

```sh
p=crates/bench/compare/compute/risk/deadline
python3 -BS "$p/tests/test_deadline.py"
python3 -BS "$p/tests/test_deadline.py" --lint
python3 -BS "$p/review.py" --records "$records"
```

The [input hashes](records.sha256) cover five binary banks and the external preparation and evaluation ledgers. A task occupies 425 bytes. The first 160 hold ten fall probabilities followed by ten delay probabilities as little-endian doubles. Ten bytes give the row permutation. The remaining 255 pack 102 outcomes per row, each with a delay bit and a fall bit, least significant bit first. The checker reconstructs the history and all payments, reproduces the selected schedules, and compares full evidence stream digests. It checks forward scores against independent backward propagation and verifies the supporting line by a separate terminal-value calculation. Python also enumerates paths for every 257th task from zero. No new task is sampled during this review.

To locate the examples in the evidence stream, select task 5150 or 2566 in the first blind bank. Each group of eight tasks occupies 3,400 bytes. Use the selected Route schedules 6 and 4 respectively. In the output of the Rust audit, T identifies the task, P gives the budget and schedule, and R gives the deadline. Use the released rows from [allocation](audit.py) to recover the fitted law and the independent evaluator there to compare each endpoint with the fixed menu.

Fresh collection recreates the complete panels in a new directory using the [revealed seeds](../../../../measurements/samples.md) (`seeds.tsv`), enforces the existing [selection lock](selection.sha256) before either blind panel, and compares the deterministic results. New wall clocks will differ. The original run used separate seed lists for selection and blind measurement.

```sh
mkdir -p archives/lab
work=$(mktemp -d archives/lab/risk-deadline.XXXXXXXX)
TMPDIR="$work" python3 -BS "$p/review.py" --phase repeat --records "$work/records"
```

### Retrospective Check of Route Predictions

This separate diagnostic counts pairs where Route misses its own predicted completion rate by more than 1e−8. It changes no selected schedule, sampled outcome, cost ledger, or gate. It reads the existing paid evidence and applies the original forward and backward scoring checks to each fixed policy. The original collection and registered review omit this tally. The extra check took 22 seconds on one logical CPU.

Run this Bash block after setting `p` and `records` as above. Each line reports the budget and two arrays in deadline order. The ordinary arrays should total 31,708, 31,479, and 30,906. The Shift arrays should total 20,480, 20,480, and 20,477.

```bash
(
  set -eu
  mkdir -p archives/lab
  t=$(mktemp -d archives/lab/route-floor.XXXXXXXX)
  t="$PWD/$t"
  trap 'rm -r "$t"' EXIT
  sha256sum -c --quiet "$p/source.sha256"
  lock="$PWD/$p"
  (cd "$p" && sha256sum -c --quiet selection.sha256)
  (cd "$records" && sha256sum -c --quiet "$lock/records.sha256")
  cp -R src/rng src/rng.rs "$p"/{observation,policy,score}.rs "$t"
  cat > "$t/check.rs" <<'RS'
pub mod observation;
pub mod policy;
pub mod rng;
pub mod score;
use observation::{BYTES, Bank, History};
use policy::Task;

fn main() {
    let read = |p| std::fs::read(p).unwrap();
    let history = History::read(&read("history.bin"));
    let mut misses = [[[0; 5]; 2]; 4];
    let select = std::fs::read_to_string(std::env::args().nth(1).unwrap()).unwrap();
    for name in ["blind1.bin", "blind2.bin"] {
        let file = read(name);
        assert_eq!(file.len(), 8192 * BYTES);
        for row in select
            .lines()
            .map(|s| s.split_whitespace().collect::<Vec<_>>())
        {
            if row[3] != "Route" || row[11] != "1" {
                continue;
            }
            let v = |j: usize| row[j].parse::<usize>().unwrap();
            let (family, limit, cap, scheme) = (v(0), v(1), v(2), v(4));
            let task = Task {
                limit,
                checkpoint: family == 1,
            };
            for (i, raw) in file.chunks_exact(BYTES).enumerate() {
                if i / 4 % 2 != family {
                    continue;
                }
                let bank = Bank::read(raw);
                let (_, r) = task.fixed(&history.fit(&bank.paid(cap, scheme)));
                let goal = score::checked(task, bank.truth(), r.policy, true).goal;
                if goal + 1e-8 < r.value.goal {
                    let j = policy::H.iter().position(|&h| h == limit).unwrap();
                    misses[cap / 100][usize::from(i % 4 == 3)][j] += 1;
                }
            }
        }
    }
    for b in [0, 2, 3] {
        println!("{} {:?}", 100 * b, misses[b]);
    }
}
RS
  rustc --edition=2024 -Dwarnings -O "$t/check.rs" -o "$t/check"
  (cd "$records" && "$t/check" "$lock/selection.tsv")
)
```
