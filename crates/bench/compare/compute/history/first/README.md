# A First Policy for Unseen States

**Stop before an independent confirmation.** A linear planner that learned immediate rewards and transition probabilities separately had the highest mean across the three source tasks. It also improved the bottom tenth of returns against eight rounds of fitted Q iteration (FQI) in each task. It failed the checks for absolute risk after dynamics changed and for performance against simpler planners on the new inventory task.

The [screen](protocol.md) concerns a first deployment from a fixed log. The [earlier replacement decision](../fitted/README.md) stands. We trained no neural models, reopened no reserved histories, and changed no defaults.

## What Each Policy Earned

We generated 160 fresh training histories per task in two independent blocks. The primary log reveals one action per state, always the same one. The learner can still choose any of the three actions. Training and its successors stay at five fixed coordinates. We scored each policy by exact expected return from 16 equally weighted stage-zero starts at eight other coordinates. Each episode lasts three stages.

The table shows mean return and the average of each method's **own lowest 16 returns**. The last columns count histories with regret at least half the gap from uniform actions to optimal play. They measure risk over new training logs. The expectation already integrates deployment noise. The change flips each binary outcome with probability 0.10 after the policy is fixed.

| Task | Dynamics | FQI Mean | LinearModel Mean | FQI Low Tenth | LinearModel Low Tenth | FQI High Regret | LinearModel High Regret |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Recovery | Source | 1.48007 | 1.51098 | 1.36080 | 1.45359 | 41 | 5 |
| Recovery | Changed | 1.35655 | 1.38494 | 1.23140 | 1.31512 | 54 | 18 |
| Throughput | Source | 0.20172 | 0.21922 | 0.11627 | 0.16764 | 28 | 7 |
| Throughput | Changed | 0.14528 | 0.15604 | 0.08754 | 0.10504 | 34 | 18 |
| Buffer | Source | 0.21940 | 0.27510 | 0.08334 | 0.21138 | 7 | 0 |
| Buffer | Changed | 0.23341 | 0.28025 | 0.09886 | 0.22268 | 5 | 0 |

Across source tasks, we divided each return difference by its task's gap from uniform to optimal play and averaged the three differences equally. The [advantage of LinearModel](../../../../measurements/samples.md) (`source.tsv`) over FQI was 0.14567 with a one-sided lower limit of 0.11890. The two blocks gave 0.15251 and 0.13883. FQI was the closest fixed opponent on that measure. The limit uses 160 independent triplets of histories, paired Student t statistics, and a correction for six possible winners.

LinearModel alone passed the mean advantage test. [Every method failed at least one safeguard](../../../../measurements/samples.md) (`summary.tsv`). In each of changed Recovery and Throughput, LinearModel experienced high regret on 18 of 160 histories. This gives a rate of 11.25% and a corrected one-sided exact upper limit of 18.58%. The protocol required the upper limit below 10%, allowing at most seven events. These observations cannot establish that the population rate exceeds 10%.

## A Simple Planner Wins on Buffer

In Buffer each decision sells, holds, or buys inventory. Current pay depends on inventory, action, and stage. Random outcomes affect only future inventory. With even one donor at the right stage, condition, and action, an empirical planner knows the immediate payoff exactly at every coordinate. The sale payoff contains a stage by inventory interaction absent from the shared linear features.

On source Buffer, Local earned 0.29452 against 0.27510 for LinearModel. Local interpolates empirical reward and transition means, plans backward on the anchors, and interpolates those scores. Its paired advantage was 0.01942 with an approximate 95% interval of [0.01169, 0.02715] after adjustment across 180 contrasts. The difference corresponds to 0.04665 of the task gap, exceeding the allowed deficit of 0.02. Quadratic had the highest lower tenth at 0.28960 against 0.21138 for LinearModel. That deficit of 0.18787 of the gap also exceeded the limit of 0.05.

FQI has another restriction. With coordinate and inventory fixed, the difference between the scores for buying and holding is affine in time. If holding wins at the endpoints, buying cannot win in the middle under the tie rule. Optimal play for an empty buffer requires holding, buying, then holding at four of the eight source positions and seven after the change. [Forbidding one optimal choice](test_first.py) at each conflicting position gives approximate lower bounds on regret of 0.00080 and 0.00283 in real arithmetic. This structural limitation alone cannot explain the observed size of the losses.

## Different Ways to Lose

On source Recovery, FQI earned 0.02392 more than Local on average. Its own bottom tenth earned 0.03526 less. The two bottom tenths shared no histories. Ranking by **paired change** instead gives a bottom tenth of −0.11052. These answer different questions.

The [paired results](../../../../measurements/samples.md) (`pairs.tsv`) include the two directions of bottom-tenth changes, overlap weights, and joint high-regret counts. For example, on source Throughput LinearModel improved on FQI by at least 0.025 on 51 histories and lost that much on 13. Across [either deployment condition](../../../../measurements/samples.md) (`joint.tsv`) the counts were 62 and 19. Twenty-seven histories gained that much under both conditions and six lost that much under both. Even a stronger average leaves real substitution risk.

The [full results](../../../../measurements/samples.md) (`policies.tsv`) include all six policies, each block, descriptive bootstrap limits, and a wider log observing two actions per state at the same total budget. Under wider coverage LinearModel passed all cell safeguards with at most one high-regret history per cell. Source Throughput then favored FQI by 0.00029 with an adjusted interval of [−0.00214, 0.00272]. Wider coverage changes the number of samples per action and cannot rescue the primary decision or authorize switching methods by task.

## Work and Checks

There were 5,529,600 distinct outcome draws and 7,372,800 observations across the paired logs. We fit 960 sets of six policies. The [driver](first.rs) calls the [original worker](../lspi/worker.rs) for FQI without running policy iteration. Per log it factors an 18-dimensional matrix once and solves eight systems. LinearModel solves six systems of dimension six. Quadratic solves 18 systems sharing one factorization of dimension three. The other methods use empirical arithmetic.

FQI stores 144 bytes of coefficients. LinearModel stores 288 bytes and requires planning at a new coordinate. Pooled needs 144 bytes for scores. Local needs 720 plus the anchor locations. Quadratic needs 432 for three coefficients per curve. The driver retains redundant fitted scores and reconstructs each polynomial from three nodes. ModelLocal plans directly from interpolated empirical means at each new position. The driver retains 1,080 bytes of counts plus the anchors for that method. These sizes exclude solver workspaces, traces, and feature computation. For a fixed menu of 48 states every policy could instead use a 48-byte action table. No speed comparison follows.

The [protocol](protocol.sha256) and [seed commitments](commitment.sha256) were locked at 17:43:21 UTC on 29 December 2026. Local file times put the [implementation lock](lock.sha256) at 17:51:31.787, before collection started at 17:51:31.826. All six record groups were sealed at 17:51:36.050 before the first return review at 17:51:36.164. These are local timestamps. Hashes verify file identity.

One Linux x86-64 logical CPU at nice 15 took 1.14 seconds to compile and 2.99 seconds to collect the observations and fits. A separate [44-digit audit](audit_first.py) and report took 17.02 seconds. We used Rust 1.101.0 with edition 2024, optimization level three, stripped symbols, and Python 3.15.3. [All 7,680 FQI rounds](../../../../measurements/samples.md) (`checks.tsv`) agreed on their training decisions. The largest absolute discrepancy across 829,440 deployed action scores was below 3.80e−13 and every greedy decision agreed. Python 3.12 also reproduced the tables.

## Reproduction

From the project root use the standard library of Python 3.12 or newer. For the first command the small analytical tests need no archives. With the eight restored records, the next command verifies all hashes and tables.

```sh
g=crates/bench/compare/compute/history/first
python3 -BS "$g/test_first.py"
python3 -BS "$g/review_first.py" --records "$g/records"
```

To reproduce from the disclosed roots with the measured toolchain, run the native tests and regenerate the observations. Timing, compressed files, and executable identity may vary. The reader compares the uncompressed observation digests and deterministic summaries.

```sh
mkdir -p archives/lab
w=$(mktemp -d "$PWD/archives/lab/first-repeat.XXXXXXXX")
export TMPDIR="$w"
python3 -BS "$g/test_first.py" --native
python3 -BS "$g/collect_first.py" --seeds "$g" --records "$w/records"
python3 -BS "$g/review_first.py" --records "$w/records" --retrained
```
