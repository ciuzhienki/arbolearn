# Adaptive Q(λ) on Two Online Tasks

**Keep Adam. Stop this adaptation before blind testing.** On new seeds for two known tasks, the adaptive update lost to both tuned Adam schedules and a smaller table. This screen covers λ = 0.8 on a 32-unit ReLU network without normalization or sparse initialization. Lake favored the highest adaptive rate tested.

## Decisions and Failures

The [screen](../../../../measurements/samples.md) (`gate.tsv`) used 64 paired seeds per task. The [differences](../../../../measurements/samples.md) (`paired.tsv`) subtract the selected Adam baseline H* from A. Approximate simultaneous 95% Student intervals for mean differences use Bonferroni adjustment across 58 planned means, 55 estimable. They condition on these tasks and locked choices. Discrete, skewed returns can distort coverage.

| Task | Updates | H* | A | Difference | Adjusted Interval | Severe | Worst |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| Lake | 3,072 | 0.2791 | 0.1036 | −0.1755 | [−0.2802, −0.0709] | 42 | −0.5420 |
| Lake | 12,288 | 0.4385 | 0.2821 | −0.1564 | [−0.2581, −0.0547] | 39 | −0.5420 |
| Inventory | 3,072 | 46.914 | 35.567 | −11.347 | [−20.538, −2.155] | 47 | −124.432 |
| Inventory | 12,288 | 46.867 | 42.082 | −4.786 | [−7.667, −1.905] | 35 | −36.683 |

Return starts at reset, discounts by 0.99, and uses the exact law. A severe decline exceeds 5% of the gain from uniform random actions to optimal decisions. This is about 0.0265 on Lake and 3.097 on Inventory. At least one such decline occurred on 54 and 55 seeds respectively. The older absolute cutoffs of 0.05 and 1 give counts of 40 and 37 on Lake and 56 and 47 on Inventory at the two stops. Neither scale establishes safety.

A trailed equally tuned H1 by 0.1660 on Lake and 6.824 on Inventory after averaging stops within seed. The corresponding deficits against H100 were 0.1409 and 8.066. The screen required gains at both stops and at most three severe losses per stop. The `valid` column checks required arms only. The `cheaper` column lists smaller alternatives matching or beating A.

Neither task passed the `online` check for cumulative reward per interaction against H* at both stops. Lake differences were −0.00076 and −0.00211. Inventory differences were −0.03424 and −0.00575. Only the last interval includes zero. A post hoc check isolates Inventory steps 3,073 through 12,288. Subtracting the early cumulative total from the late one gives the adaptive method a small lead of 0.00375 per step in this segment.

We inspected two worst [policy losses](checks/cases.py) after screening. [Replay](audit.py) checks coverage and [optimal values](law.py) give regret.

- On Lake, seed 19 at 12,288 steps, the policies differ only at reset. A points up across the first row. Slips can never take it down. H1 points left at reset, allowing a slip down. Mean regret under optimal continuation is just 0.00179 over 11 states. The reset error of 0.01968 over about 27.5 expected discounted visits costs A the entire optimal return of 0.5420.
- On Inventory, seed 63 at 3,072 steps, A orders three or four units even when holding six to nine. H100 orders zero in all four states. A earns −75.79 against 48.64.

Following all positive probability successors from reset, A could never reach the Lake goal in 37 and 19 policies at the two stops. H1 missed in 12 and one. All 19 late failures under A pointed up across the first row. All 64 late A fits visited all 44 legal pairs at least once.

## What Changed

The [protocol](protocol.md) pairs initial weights, menus, features, and random draws by absolute step. Each action determines the next state distribution. Learners update once per interaction without replay.

[A](model.rs) combines traces of score gradients with second moments of those gradients. Following [Algorithm 1](https://arxiv.org/pdf/2605.06764#page=10), A clears the trace **after** updating on termination or a different action from the greedy winner. Exploratory errors can affect earlier choices. Subsequent errors lose that path to the exploratory action. Second moments survive. A0 removes both memories. C keeps the trace and clipped error without the adaptive denominator. Q also removes clipping. O uses [ObGD](https://github.com/mohmdelsayed/streaming-drl/blob/main/optim.py#L1-L27).

[Development](../../../../measurements/samples.md) (`development.tsv`) selected one of five rates and either the last model L or a nine-checkpoint uniform average U by exact return over 24 seeds and both stops per task. H* receives both Adam searches. The [choices](../../../../measurements/samples.md) (`selected.tsv`) favor immediate targets on Lake and copies every 100 steps on Inventory. A reached its highest rate on Lake and A0 did so on both tasks. These comparisons cannot isolate memory effects.

The [matrix](../../../../measurements/samples.md) (`matrix.tsv`) shows why averaging requires policy evaluation. For A on Inventory at 3,072 steps, switching from selected L to U raised optimal action hits from 64.5% to 83.8% and lowered mean regret from 0.185 to 0.077. Yet reset return fell from 35.57 to −0.46. Regret assumes optimal continuation. Only the early window spans changing exploration.

Over both stops, fixed A with L trailed the project's default Adam settings with L by 0.2960 and 12.99. Tuned A trailed Table by 0.1927 and 7.46. Losses against A0 and gains against C and O have intervals containing zero.

[Numerical failures](../../../../measurements/samples.md) (`failures.tsv`) affected 80 development Q fits and ten C fits. Code 1 marks invalid current predictions and 4 marks failed updates. Any failure among 24 seeds disqualified a rate. A beat Q on Inventory by 19.21, but only the lowest Q rate survived. At 0.16 it failed 23 times. One of 64 Lake Q fits failed in screening at step 2,599, excluding its matrix rows and three paired contrasts.

## Costs

[Segments](../../../../measurements/samples.md) (`segments.tsv`) cover steps 1 through 3,072 and 3,073 through 12,288. Coverage accumulates. A exceeded unit absolute TD error on 0.51% and 0.14% of Lake steps against 46.0% and 20.3% on Inventory. Exploratory actions encountered previous credit on about a fifth of early A updates in both tasks.

The [ledger](../../../../measurements/samples.md) (`work.tsv`) counts 37,547,515 interactions across 1,920 development and 1,216 screening fits including failures. Fixed H100 reused all 64 tuned Lake fits at rate 0.001. At 12,288 steps on Inventory, A saves 12,288 frozen evaluations and 123 copies against H100. H1 already avoids them. Persistent training storage including U when selected took 13,520 bytes for A against 8,112 for H1 on Lake and 7,356 against 14,712 for H100 on Inventory. Table used 256 and 780 bytes. Exports and scratch are extra.

One shared [HW4](../../../../measurements/hardware.md) thread at nice 15 took 227.14 seconds including build, compression, and checks. Worker times were 124.65 seconds on development and 73.05 on screening. The [worker](worker.rs) used Rust 1.101.0 and a standalone implementation of the update rules. Segment clock columns are median nanoseconds. Training includes accumulator updates. Export and both policy evaluations are separate. These timings do not estimate Burn performance.

## Reproduce

No archive is needed for the tests. Use Python 3.11 or later with its standard library and a recent Rust compiler. Run from the project root.

```sh
set -euo pipefail
f=crates/bench/compare/compute/history/eligibility
mkdir -p archives/lab
w=$(mktemp -d "$PWD/archives/lab/eligibility-repeat.XXXXXXXX")
python3 -BS "$f/test_review.py"
rustc --edition=2024 --test "$f/worker.rs" -o "$w/tests"
"$w/tests" --test-threads=1
```

Retrain without records. The [runner](run.py) checks the [source](source.sha256) and [seed commitments](commitment.sha256). It opens the screen after verifying development and writing the selection.

```sh
python3 -BS "$f/run.py" --records "$w/new"
python3 -BS "$f/review.py" --records "$w/new" --retrained
```

To check original observations, restore the four [files](records.sha256) from `compute-eligibility` into `$f/records`, then run `python3 -BS "$f/review.py" --records "$f/records"`. The archive hash covers timings. Fresh runs compare the [deterministic inputs and outputs](../../../../measurements/samples.md) (`payload.tsv`). The [audit](audit.py) checks each action against the recorded greedy choice, reproduces the state and reward path, and reconstructs the resets. The [independent evaluator](law.py) solves the policy equations and checks Bellman residuals. The saved path cannot establish every intermediate network score. Use retraining to check the greedy choices, clipping indicators, and exported scores. Run `python3 -BS "$f/checks/cases.py" --records "$f/records"` to inspect the two examples.

### Portability

A [synthetic check](checks/restore.rs) ran after screening on x86-64 and AArch64. Each host generated 64 fits using reversed menus, a fixed exploration rule, binary fractions, and one rate per arm including 0.00046 for A. Rebuilding in memory at ten points including steps 99, 100, and 101 reproduced uninterrupted execution. The hosts matched on 786,432 action records, 249,552 parameter or state entries including targets and averages, and 12,672 scores covering 3,072 decisions. This excludes process restarts, numerical failures, and the x86-64 screening workloads.

On each host use the same root and scratch variables as above.

```sh
rustc --edition=2024 -Copt-level=3 -Ccodegen-units=1 -Cstrip=symbols -Dwarnings "$f/checks/restore.rs" -o "$w/probe"
"$w/probe" > "$w/probe.bin"
expected="$PWD/$f/checks/expected.sha256"
(cd "$w" && sha256sum -c "$expected")
```
