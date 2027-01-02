# When an Observation Is Worth Paying For

**For Othello under uniform continuation, use the first paired results to decide which alternative to check next.** This improved mean payoff on new Othello boards under a specified model of later play. A change in that model exposed serious losses. For a learner, first check how much a perfect choice among the available averages could recover. On two small tasks even that choice fell short of planning from the same observations.

Keep Sequential Halving with up to 16 root candidates, Tracking within the tree, and Standardized values. Use zero root noise for these play comparisons. Keep the Huber learner and the existing target update schedule. All methods below are experiments. The [earlier decisions](decisions.md), [initial compute studies](compute.md) and [first follow-up](adaptation.md) give the fixed controls and their limits.

## Search under a Shared Budget

A search can put the best move on the list and still choose a worse move. In a [validation screen](../../crates/bench/compare/compute/width/entry/README.md) on Transit, admitting a third candidate after eight visits raised coverage from 381 to 430 of 512 decisions at a budget of 32. Regret from excluding the best move fell from 0.009584 to 0.005623. Regret within the list rose from 0.012925 to 0.016997. The default cap of 16 covered all 512 optima and had higher total regret. A direct solution of the fitted model had lower observed mean regret than even a perfect choice between the two short schedules. The Transit differences against this bound were below one standard error. The study stopped before blind testing.

### How to Spend the Next Verification Batch

[Evidence](../../crates/bench/compare/compute/width/evidence/README.md) compares a recommendation after 32 visits with the one after continuing the same search to 48. When they differ, play both moves to the end on paired random draws. The scheduler learns the value of another batch from earlier pools. It looks up the stage, results to date, and remaining balance. A poor first check can make another position more promising.

Two fresh panels supplied 8,192 pools of eight positions. Each method used 3,145,728 visits and 3,195,781 model rows per budget. Verification charged every move and pass, including unfinished checks. Quota used a limit of 128 pairs selected on earlier pools. The intervals cover the eight registered paired comparisons together at approximately 95%.

| Move Cap per Pool | Actual Moves across Pools | Gain per Position over Quota | Interval | Extra Scheduling Time per Position |
| ---: | ---: | ---: | ---: | ---: |
| 8,192 | 45,492,466 | +0.000527 | [0.000322, 0.000733] | 5.83 µs |
| 16,384 | 79,591,425 | +0.000460 | [0.000328, 0.000593] | 4.18 µs |

All eight comparisons passed. The two rows above show why the cost unit matters. The gain amounts to roughly five payoff points per 10,000 decisions. Whether it pays for the scheduling time depends on the cost of simulation. In a [route pricing experiment](../../crates/bench/compare/compute/width/quotes/README.md), six exact methods solved all 6,144 maps. Buying prices along the current best route used fewer simulator calls than a tuned single check in all six settings. Including local time, a charge of 1 µs per call and 0.1 µs per feedback round left only two mean savings. Those charges are hypothetical.

### What Happens When Later Play Changes?

A severe loss here costs at least 0.25 in expected payoff against the 32-visit decision. A pool counts once if any changed move meets the threshold. Possible losses include unresolved cases. Under uniform later play, Evidence had zero possible severe pools at both budgets. When both sides preferred the border, the counts rose to 16 and 57, including 4 and 14 certain cases. This changes the distribution of later moves. It says nothing about opponent strength.

A [new experiment](../../crates/bench/compare/compute/width/veto/README.md) involved 49,152 pools, 393,216 positions and 18,201 accepted changes. Cue paid for an earlier game of up to 24 moves for each pool with a proposal to recheck. It predicted a border preference if both of the first two choices between border and interior went to the border. It allowed 4,096 further simulation moves per accepted change to decide whether to keep it.

| Check after Acceptance | Gain under Uniform Play | Certain / Possible Severe Pools under Border Play |
| --- | ---: | ---: |
| Keep every change | 0.005196 | 181 / 267 |
| Always recheck under uniform play | 0.005083 | 135 / 201 |
| Always recheck under border play | 0.004981 | 12 / 23 |
| Split the budget equally | 0.005096 | 51 / 86 |
| Use Cue with a stable preference | 0.005079 | 12 / 23 |
| Use Cue with the opposite history | 0.004981 | 129 / 192 |

Cue passed five primary comparisons and its four risk limits, with a combined nominal error allowance of 10%. It retained 97.75% of the uniform gain at 15.86% more verification and history moves than keeping every change. Always checking under border play matched its severe counts. Uniform and split checks gave slightly higher uniform means. The comparison used the same cutoff for every recheck. Development considered both uniform retention and separation from Split on severe cases. The fixed policies received no separate cutoff tuning. The case for Cue depends on how well one game predicts the next.

A [separate detector](../../crates/bench/compare/compute/width/alarm/README.md) used only public moves of one player to test for departures from uniform play. The tested change times matched the detector's nine possible starts. Mixing across these starts improved timely detection over one tuned start by 2.19 percentage points in Othello and 2.72 in Hex. The adjusted lower limits were 1.81 and 2.36 points. All ten directional tests passed on 8,192 streams per game. The six alternatives within a stream share draws. The Othello average includes a preference for captures that the mixture detected in only 5.33% of games. Detecting a change within 16 opportunities does not establish a playing advantage.

[Two short checks](../../crates/bench/compare/compute/width/afford/README.md) show why avoiding a loss can still sacrifice a win. In [two selected endgames](../../crates/bench/compare/compute/width/tail/README.md), passing exact values and proofs instead of values alone changed a draw to a loss and a loss to a win. Neither root was proved after 64 visits. The first pair both used 873 calls to play moves. These cases establish possibilities only.

## How Much Can Training History Recover?

**Bound the benefit before training another selector.** In a [retrospective check](../../crates/bench/compare/compute/history/ceiling/README.md) on Recovery and Throughput, choose the best of 21 recorded parameter averages separately for each fit, using the true deployment return. This bounds any choice of one of those policies for all 96 unseen starts. Both empirical planners still had higher mean return in every task and budget, by 0.002106 to 0.004632. Each comparison used 2,048 fits. The planners sometimes lost on individual fits. State-dependent combinations and other training objectives remain open.

Five training coordinates covered every legal action. This favors a table. When coverage is sparse, even estimating the risk of a change can be difficult. On Inventory at 768 updates, a [check on earlier trajectories](../../crates/bench/compare/compute/stream/paired/README.md) lacked one or both gap estimates for 301 of 373 proposals. A [development comparison](../../crates/bench/compare/compute/history/challenge/README.md) used later batches to choose between two averages without extra model calls. It gained 0.000069 over the tuned fixed average and missed the 0.0005 threshold. Neither check adds independent blind evidence.

### When to Forget

After a [development screen](../../crates/bench/compare/compute/history/memory/README.md), an [independent test](../../crates/bench/compare/compute/history/retention/README.md) used predictive evidence to weight eight histories on Dispatch and Reserve. Against a tuned fixed memory the balanced stable and synchronous mixture gained 0.000721, with a corrected lower limit of 0.000578. A fixed method told the regime still led by 0.000385. Only five of eleven requirements passed.

| Change | Mean against Fixed | Dispatch Seeds with Severe Loss | Reserve Seeds with Severe Loss |
| --- | ---: | ---: | ---: |
| None | +0.002009 | 8 | 1 |
| Common time | −0.000567 | 61 | 8 |
| Separate times by context | −0.001008 | 39 | 7 |

Each count covers 1,024 seeds. Count a seed once for any loss of at least 0.025 across the two budgets and two coverage levels. In Dispatch, 51 of the 61 common-time failures occurred with two observed actions at 336 updates. One loss of 0.078039 involved selecting an unobserved action after only 37 new observations. Across processors, all 39,813,120 evaluated actions agreed.

A [one-step correction](../../crates/bench/compare/compute/history/residual/README.md) used the fixed learner's cached successor scores to compare recent and earlier observations. It required support for both actions before making a change. Its development gain over fixed memory was −0.000041 in the balanced mixture and +0.000002 over the tuned correction. One loss after a local change exceeded 0.025. Only five of nine screening criteria passed. This method stopped before blind testing.

The same study exposed a reproducibility problem. A different order of floating point summation can change a table action at a tie while leaving the training observations unchanged. The [compatibility runner](../../scripts/measurement/rounded.py) applies compensated summation in the affected module for Python 3.11 during both tuning and review.

A [separate study of smoothing](../../crates/bench/compare/compute/history/scale/README.md) raised mean return in all four settings and increased the frequency of a large local error in every setting. On Load at 280 sweeps, the chance that regret reached 0.10 somewhere rose from 4.57% to 6.52%. Here each position averages six starts. A deployment with a vulnerable region needs that local check.

## Failure and Progress

The [waiting study](../../crates/bench/compare/compute/risk/wait/README.md) passed one of four comparisons. [Flip](../../crates/bench/compare/compute/risk/flip/README.md) then asked whether one further fall could overturn the current choice. The extra fall is hypothetical. Only paid primitive observations enter the fit. This tests calibration. It leaves open the effect of probing longer skills.

On noisy Cliff, 333 and 370 real calls improved return over the occupation schedule by 18.39 and 24.66. The chance of at least one fall fell by 6.22 and 10.29 percentage points. Rechecking actions with local evidence accounted for most of the improvement. The extra test contributed 3.33 and 2.35 units over that control. On mild Cliff, both local rules introduced the same two severe cases at the smaller budget. At the larger noisy budget, Flip left 90 traps against 73 for a tuned fixed control. Four of fourteen mechanism tests and zero deployment screens passed.

The absolute results matter. At the two noisy budgets Flip earned −141.46 and −118.60 with 43.21% and 46.85% success. Always choosing left stays in the first column and earns −64 without a fall or a single success. On the Delayed tasks Flip lost 20.22 and 16.12 against the alternative that checked waits first. An increase in return only answers part of the deployment question.

[Reusing the noisy panels](../../crates/bench/compare/compute/risk/returns/README.md) shows that most of the reduction in clean waits at reset came from fewer visits after falls elsewhere. The reset action changed in just seven of 2,048 tasks at each budget. A fall in place keeps the agent at reset. A closed loop elsewhere can avoid all waits at reset and still never reach the goal.

## Transferring Evidence

On a [new sensor](../../crates/bench/compare/compute/transfer/alias/README.md), paying attention to a route's reward improved delivery by 1.69 percentage points when rewards persisted and reduced it by 2.70 points after a move. Both policies observed the same payment. In an [exact finite model](../../crates/bench/compare/compute/transfer/horizon/README.md), the preferred probe changed between four and five remaining offers. If a probe earns nothing it takes six offers to justify paying for one.

With [feedback that consumes a whole slot](../../crates/bench/compare/compute/transfer/feedback/README.md), choosing when to ask beats the best fixed schedule from eight slots at a known move probability of one half. Under an unknown probability the worst-case comparison first improves at seven slots. Beating a different fixed schedule tuned to each possible probability takes 38 slots, with a guaranteed advantage of 0.005754 points. These are exact results for a specified six-world model.

## Replaying CPU Training

A [constructed near tie](../../crates/bench/compare/compute/system/public/README.md) changed an Arm target by about 0.125 when a single successor was evaluated twice in a batch. In [32 fresh seeds](../../crates/bench/compare/compute/system/margins/README.md) grouping changed 14,805 of 16,128 Arm score vectors without changing a greedy decision.

In a [paired training test](../../crates/bench/compare/compute/system/repair/README.md), duplicating the sole live successor only for the label read reduced disagreement across processors from 20 of 32 to zero on Lake and from 30 of 32 to zero in a forced control. It added no optimizer rows. The checks cover both networks and Adam state at updates 31 and 64. No final action changed. Cliff and Inventory never triggered the condition. Arm median time per update rose by about 0.23% on Lake and 5.22% in the control. These are paired medians. Timing all fits together would include cold starts in the first ordinary run. Keep this as a reproducibility experiment.

Preserve summation order, sampler position, and average state alongside the learner. In a [recovery check](../../crates/bench/compare/compute/system/order/README.md), resetting only the sampler changed the online model at step 58 and the target at step 63. The [running sum example](../../crates/burn/examples/average.rs) keeps deployment weights separate. A constructed example shows how a different reduction can reverse an averaged decision even when all nine original policies agree.

## Reproduce the Results

Use the [measurement guide](../../crates/bench/measurements/README.md) and [offline checks](validation.md#check-the-saved-studies-offline). Each linked study specifies its cost unit and comparison family. Two budgets on the same starts, several controls in one pool, and additional analyses of an existing panel share evidence. The seed commitments were local. No independent party held the outcomes.
