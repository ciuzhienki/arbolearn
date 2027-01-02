# When Extra Computation Changes a Decision

**Keep the public defaults.** Use Sequential Halving with up to 16 root candidates, Tracking below the root, and Standardized values. Keep a fixed visit budget available for each state. For training, compare a uniform online parameter mean with a checkpoint and a fixed average tuned on independent data. A table trained on the same observations is a strong control on small tasks.

The most useful savings so far come from knowing when further work cannot change a decision. That guarantee depends on the task. A better mean alone leaves open how much a user risks by replacing an existing policy.

These studies follow the [first compute comparisons](compute.md). Each study fixes its own tests, budget, and seed commitments. Reported intervals and risk bounds apply to their named families. Overlapping budgets, alternate scoring rules and several views of the same fit do not supply independent replications. The commitments are local records. No external party held the blind seeds.

## Search after an Initial Decision

| Question | Blind Results | Limit |
|---|---|---|
| Can duplicate observations guide search? | [Counting distinct samples](../../crates/bench/compare/compute/width/dependence/README.md) retained 95.6% to 97.6% of the predicted gain method's improvement over fixed width two when overlap was visible. | With 32 visits and drift, 1,869 of 4,224 pools suffered a severe loss against fixed width two. |
| Can an extension stop early? | [A bound on the best remaining offer](../../crates/bench/compare/compute/width/increment/README.md) let the tuned fixed extension skip about 76% of extra model rows at both budgets. Every final action matched. | This uses the score ceiling and a monotone risk table for one contract model. Time includes a share of the table cost. |
| When should elimination wait? | [A terminal probe](../../crates/bench/compare/compute/width/proofs/README.md) retained 1,029 of the 1,214 Hex wins that the usual schedule proved and the longer schedule did not. | The longer fixed schedule had higher mean payoff than the probe in both games. On Hex the probe also missed the work limit. |
| Where should spare visits go? | [Taking turns on open boards](../../crates/bench/compare/compute/width/recycle/README.md) improved 224 of 40,960 Hex moves at 64 visits with no losses when a bound protected each change. | Using all spare visits raised the actual count by 30.32%. No comparison passed both the return and work requirements. |

The [coverage measurements](../../crates/bench/measurements/samples.md) (`../../bench/compare/compute/width/dependence/quality.tsv`) show why the last choice matters. Under stable execution with overlap at 32 visits, fixed width four included an optimal offer on 14,808 menus and chose one on 9,713. Counting distinct samples covered fewer menus, 13,832, but chose an optimum on 9,951. A skipped menu counts as covered only if the fallback was optimal.

A pool can gain on average and lose more than 0.5 on a single menu. One such loss flags the entire pool. With 32 extra rows the rule based on expected gain still incurred 145 severe losses across 141 pools against the fixed extension under stable execution. In 85 cases the two methods proposed the same action. Only the fixed extension accepted it. The [post hoc breakdown](../../crates/bench/compare/compute/width/increment/README.md) shows the importance of which policy the risk limit protects.

On one Arm processor, stopping the fixed extension cut [time per pool](../../crates/bench/measurements/samples.md) (`../../bench/compare/compute/width/increment/costs.tsv`) from 40.46 to 32.43 microseconds for 16 extra rows and from 51.14 to 35.18 for 32. Each panel shared setup over 2,112 pools. The board study poses a different question. A fixed allowance can leave work unused after a proof. Using more of it can improve payoff, even when the cost per decision rises.

### When Does Stopping Save Time?

With [hidden overlap](../../crates/bench/compare/compute/width/latent/README.md), a rule using sample moments improved the placement of four-candidate searches. Searching two candidates on twice as many menus still led in mean return in all eight scenarios. Compare the number of decisions served as well as the width at each decision.

A [second stopping test](../../crates/bench/compare/compute/width/stop/README.md) separated setup from reuse. On 8,448 contract pools, stopping preserved every acceptance and final action on Arm and x86-64. It skipped 81,148 to 115,256 of 135,168 extra model rows per condition. Reusing the risk table saved 23.14% to 34.54% of decision time. Building a fresh table for each pool cut the saving to 1.60% to 2.36%. Only one of eight fresh comparisons met the 2% threshold.

### Which Search Result Should Change?

On [Othello midgames](../../crates/bench/compare/compute/width/verify/README.md), continuing from 64 to 96 visits lost 0.00122 point per position on average. Requiring evidence from separate games before accepting the new move gained 0.00244 over the original. Model calls matched, but the check also spent 25.2 million simulated moves.

A [second experiment](../../crates/bench/compare/compute/width/slice/README.md) matched visits, model calls, and verification moves in each pool of eight boards. It tested two orders on the same 131,072 new positions. One finished checks in order of increasing score gap. The other gave each open check one batch per turn.

| Verification Moves per Pool | Higher Mean of the Pair | Gain per Position | Adjusted Interval |
|---|---|---:|---|
| 8,192 | Small gaps first | 0.000183 | [0.000046, 0.000320] |
| 16,384 | Taking turns | 0.000310 | [0.000175, 0.000445] |

The reversal was measurable but small. At the lower budget, finishing checks in position order scored 0.000044 more than checking small gaps first. No primary comparison tested that difference. The tuned serial method used small gaps at both budgets, so the reported gain from switching orders equals half the second row. The study did not match latency.

On [densely observed graphs](../../crates/bench/compare/compute/width/occupancy/README.md), spending more on frequently visited states where predictions disagreed beat equal quotas in ten settings. Randomly placing those same quotas did even better and cost less. Planning directly with the pooled observations led on mean return. When scoring a replacement policy, recompute which states it reaches. Using the old visits can reverse the estimated gain.

## What the Learner Can Infer from History

| Observation Pattern | Strong Control | Finding |
|---|---|---|
| Every action at five ordered anchors | [Same window age and target phase](../../crates/bench/compare/compute/history/phase/README.md) | Longer training improved uniform averaging on both tasks. The 12 distinct paired gains ranged from 0.001707 to 0.009159. All three window grids benefited. |
| Only one of three actions at each anchor | [Local, quadratic, and pooled tables](../../crates/bench/compare/compute/history/missing/README.md) | On ordered coordinates the four neural averages had higher means in all 48 table comparisons. Each comparison had 132 to 404 severe declines per 2,048 fits. |
| Uneven samples in two discrete tasks | [Tuned average with the same action filter](../../crates/bench/compare/compute/stream/support/README.md) | Requiring two observations for a changed action passed all four comparisons against that control. Planning directly from the observations beat both selectors at both budgets. |

Training longer also changed the number of examples, updates, and target copies. Reserving observations for early selection and then training on them gave no clear improvement over using all observations for selection. With two or three observed actions per anchor, local or quadratic planning led the ordered tasks. Permuting the coordinates tests the value of state order. It does not create a new task.

Treat the [training grids](../../crates/bench/compare/compute/history/phase/protocol.md), [unseen states](../../crates/bench/compare/compute/history/missing/protocol.md), and [new fits on familiar tasks](../../crates/bench/compare/compute/stream/support/protocol.md) as distinct tests. None establishes transfer to a new task family.

### Which Part of the History Helps?

[Filtering successor actions](../../crates/bench/compare/compute/history/coverage/README.md) with one visible action reduced severe losses against a table in four comparisons. None met the adjusted criterion. In [Double DQN](../../crates/bench/compare/compute/stream/menu/README.md), restricting the target to observed successors lowered mean return in 11 of 12 settings after tuning each average. Both policies still applied the same action filter at deployment. Keep the choice of training targets separate from the deployment rule.

[Choosing a mixture](../../crates/bench/compare/compute/history/blend/README.md) of empirical and learned values met the risk and improvement conditions against a tuned fixed mixture in one of 20 settings. In that setting the adaptive mixture had 367 large shortfalls. A quadratic table had 131.

A [label comparison](../../crates/bench/compare/compute/history/retarget/README.md) retained counts and rewards for each observed state and action. It recomputed continuation values with the current networks before ranking actions. With the same parameter average, regression target, and ranking weight, this change passed all 12 comparisons against ranking individual samples. Against the tuned sampled control it passed ten. Direct regression on the empirical targets passed nine.

The choice of average mattered. With all three actions observed and a separate average tuned for each method, empirical regression beat the new ranking labels in all six means. The empirical table led the ranking method in ten of 12 means overall. After a change in dynamics, the ranking method lost severely to the tuned sampled control in 287 of 2,048 Dispatch fits with two observed actions and 672 updates. These are reasons to keep the simpler controls in any trial of a new loss.

### Can Another Observation Resolve the Error?

Two [hidden changes](../../crates/bench/compare/compute/history/twins/README.md) gave identical evidence at the training positions. Measuring at the known peak beat another sample on the training grid in all eight means. None cleared the severe loss test. With the same interior evidence a table beat even a neural average selected with knowledge of the hidden change.

With an [unknown peak](../../crates/bench/compare/compute/history/sites/README.md), the adaptive and tuned fixed schedules met the equivalence requirements across two families and two budgets. All eight adjusted comparisons excluded a mean advantage of 0.0005 for adapting. This is a relative result. For narrow changes on Ramp at 140 sweeps, the adaptive policy lost at least 0.10 to the legal optimum at some position on 1,659 of 4,049 laws. Both schedules sampled the affected region.

## Risks during a Skill

[Guard](../../crates/bench/compare/compute/risk/execution/README.md) interrupts a skill using evidence available at the current state. Give the rare and delayed hazards equal weight. Against the tuned fixed length limit, the mean gain was 0.03865 at 96 calls per root and 0.02896 at 192. The respective lower bounds from the finite sample calculation were 0.00217 and −0.00660. Only the first budget met the joint criteria.

Changing the comparator changes the conclusion. Guard eliminated 55 severe outcomes against Suffix on the delayed task at 96 calls. In the rare range, the probability of any fall rose by 0.746 percentage points against always interrupting. In the middle range, always interrupting and using primitive actions alone both gave higher return. See the [paired effects](../../crates/bench/measurements/samples.md) (`../../bench/compare/compute/risk/execution/effects.tsv`) for repetition and tail risks.

On Bridge, [doubling the budget](../../crates/bench/compare/compute/risk/budget/README.md) from 96 to 192 calls raised mean return by 0.159 or 0.339 at the two fixed cutoffs. Changing both budget and cutoff lowered it by 0.149. Sending spare calls to uncertain tasks failed to establish an advantage over the tuned fixed 144 calls. With the same observations, [planning for interruption](../../crates/bench/compare/compute/risk/refit/README.md) improved on Guard by 0.01974. In the rare range it raised the chance of a fall by 0.605 percentage points against primitive actions. The limit was 0.5.

[Targeting states without an observed route](../../crates/bench/compare/compute/risk/paths/README.md) used extra calibration calls on primitive actions. The planner used no tree search. The table compares this allocation with a tuned uniform order across 5,120 blind tasks. The risk column concerns the noisy Cliff subset.

| Calls across Tasks per Order | Traps with Uniform | Traps with Targeting | Mean Return Gain | Upper Limit on Newly Severe Outcomes |
|---:|---:|---:|---:|---:|
| 1,056,768 | 152 | 121 | 3.290 | 0.704% |
| 1,172,480 | 90 | 72 | 1.862 | 0.543% |

Both upper limits exceeded 0.5%. The lower budget added two severe cases in that subset and removed 14. The higher added one and removed nine. A net reduction does not establish safety for a user switching policies. Even without the extra calls there were 124 traps, fewer than with the smaller uniform extension.

## When an Opponent Can Respond

In a [four-stage game](../../crates/bench/compare/compute/transfer/drift/README.md) a greedy rule outscored the adaptive search. Against a fixed guesser, [choosing the largest observed mean](../../crates/bench/compare/compute/transfer/continuation/README.md) improved the score over sampling from visit counts by 0.262 to 0.306 per stage with the same trials. A [second scoring of those policies](../../crates/bench/compare/compute/transfer/response/README.md) reversed the ranking when the guesser could read the policy and tried to avoid a match. This reused the same games.

A [private bit](../../crates/bench/compare/compute/transfer/private/README.md) kept throughout the game guarantees an expected 0.5 per stage against that response. With the first three reports fixed to this bit, changing the last report adds at most 1/64 per stage against a guesser who knows the law. This bound applies only to the specified information and payoff rules.

## Training Cost and Recovery

In [changing replay batches](../../crates/bench/compare/compute/system/churn/README.md), retaining a usable prefix covered 372 of 384 updates in the late change case. Inspecting one row before building an index never cleared the 5% speed requirement against the tuned fixed policy in six workloads. The study checked 3,528 measured fits and 1,512 restarts. These measurements concern a small CPU network.

A [variable batch study](../../crates/bench/compare/compute/system/window/README.md) stopped on an Arm numerical mismatch after interruption. It supports no timing conclusion on either CPU. A [fresh study](../../crates/bench/compare/compute/system/guarded/README.md) checked 3,584 fits and 960 restarts per processor. All 336 comparisons across architectures agreed, but none of its measured tables needed the fallback. On [eight cases selected to force a single row](../../crates/bench/compare/compute/system/single/README.md), both Adam moments and the online weights changed on Arm every time. Only one loss changed. All greedy actions stayed the same. A decision check alone would have missed every mismatch.

The [Burn example](../../crates/burn/examples/average.rs) keeps the inference average separate from the learner, optimizer, and target network. Its running sum of 99 double precision parameters uses 792 bytes. Saving nine such vectors would require 7,128 bytes. These figures exclude temporary memory. Use `--last` to bypass averaging. The [cost study](../../crates/bench/compare/compute/system/average/README.md) found a median increase of 1.18% from training through first prediction. The interval ran from −7.18% to +7.65% under an independence assumption that shared CPU load could violate. Both paths use one model per later prediction.

## Follow the Next Experiments

[Using partial evidence](feedback.md) worked better than a fixed verification quota under uniform play. A distribution change made severe errors more frequent. The same report compares how learners retain past observations, when a second risk check matters, and how a second live row affected CPU training after an interruption.

## Reproduce the Comparisons

Use the [measurement guide](../../crates/bench/measurements/README.md) to choose between source tests, a review from saved records, and a fresh run. For example, after importing `compute-increment`, run `scripts/test/compute increment`. Each linked report gives collection commands, the controls selected before blind scoring, costs, and failure cases. Use the [offline review package](validation.md#check-the-saved-studies-offline) for a complete replay.
