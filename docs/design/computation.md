# Choosing the Next Computation

How much work should a learner do before another policy review? In the [grid experiment](../../crates/validation/examples/computation.rs), a fixed rotation that sized each job to the cost of a full review reached 0.8130 success on slippery CliffWalking. Letting a [UCT root](../../src/sampled/_work.rs) order those jobs reached 0.8134. That difference is three successes in 8,192 test episodes. The fixed rotation had the higher mean raw return.

**Start with the fixed rotation as a control.** Comparing the UCT schedule only with a version that offers short jobs would credit the scheduler for an improvement that a fixed order also achieves. The [feedback experiment](#does-the-gain-change-which-job-to-buy) isolates the value of telling UCT how much each job helped. The [reuse experiment](#can-two-policies-share-a-review) measures how many review steps can be saved safely.

The schedule comparisons report the original experiments. Current builds reproduce every archived field except for [ten runs affected by rounding](#what-changed-with-single-rounding).

## What the Learner Can Buy

The learner can sample any legal state and action pair from a generative simulator. A collection sweep visits all pairs in fixed order. There are `R = 44` such pairs on each [lake](../../crates/envs/src/grid.rs) and `R = 148` on each cliff. Dry lake and ordinary cliff moves are deterministic. On ice and the slippery cliff the requested direction and its two perpendicular directions are equally likely. Every run starts with one collection sweep. Its Q table becomes both the permanent fallback and the first screening choice. Let `E` count the distinct state, action, and successor triples observed before a job.

| Job | Work per Sweep | Cost per Sweep | Setup per Job |
|---|---|---:|---:|
| `Collect` | Sample all R pairs, fit the model, update Q, and append to replay | `2R` | 0 |
| `Train` | Draw R rows uniformly with replacement and update Q in order | `R` | 0 |
| `Plan` | Freeze greedy state values, then replace every Q with its fitted one-step expectation | `R + E` | `E` on a new snapshot |
| `Replan` | Plan after one collection sweep at the start of the job | At most `2R + E` | At most `3R + E` |

Collection and replay use Q-learning with rate 0.5 and discount 0.97. Planning uses the same discount and the [empirical model](../../src/rl/mdp/_empirical.rs) alone. The simulator supplies samples and legal support. Its true transition probabilities never enter a backup. The [replay buffer](../../src/rl/_replay.rs) holds the most recent `8R` transitions. The model counts **all** observations. Each distinct triple costs one unit to copy into a snapshot and one per complete sweep. A new collection invalidates that snapshot.

For a linked job, the next fit has `E' ≤ E + R`. Pay `2R` for one collection, `E'` for the snapshot, and `R + E'` per planning sweep. The last row gives the reservation before the samples arrive. This job links two stages of work. It does not run a second scheduling root.

## Review a Job and Confirm the Final Choice

1. Freeze the learner before the job. Afterward compare both greedy actions at every decision state, using the first maximum in legal order. If all agree, skip the rollouts, leave the screening choice unchanged, and return zero for both signals.
2. Otherwise run the new learner, its pre-job copy, and the current screening choice on eight common fresh [starts](../../src/rl/_evaluation.rs). Each episode lasts at most 100 steps. The [screening score](../../crates/validation/examples/common/mod.rs) is `1 - steps / 200` for success and zero for failure. A positive mean gain over the screening choice replaces it. The learner continues even after a rejection.
3. The **marginal gain** is the mean score of the new learner minus its own pre-job score. The **relative gain** subtracts the screening choice's score instead. A learner can already trail that choice before a job begins. Only the marginal comparison removes this earlier deficit.
4. After scheduling ends, freeze the final screening choice. Run [one paired test](../../crates/validation/src/race.rs) against the initial fallback on up to 128 new pairs. Use the same bounded score, range `[0, 1]`, zero margin, and risk 0.05. Only a promotion replaces the fallback. Under the [paired test assumptions](../performance/validation.md), the risk applies to that one frozen comparison. It does not cover the whole experiment or raw return.
5. Evaluate the deployed policy on 128 fresh starts. Report success and mean **undiscounted episode reward**. Reaching the lake goal pays one and is the only success. On a cliff the goal ends the episode. A fall costs 100 and returns the agent to the start within the same episode. Each other move costs one. The score used for screening can miss a large loss from falls.

During review the learner and the screening choice [share simulator steps](../performance/validation.md#when-does-a-shared-evaluation-save-time) until their first different action. Both policies still act on every step. A fork copies the grid state and random stream. Charge each path in full so the shortcut leaves the next job and its budget unchanged. The separate [reuse experiment](#can-two-policies-share-a-review) can refund a third path.

On Arm64 we repeated both independent rollouts at each of 542,768 paired starts across all 4,992 current runs. Rewards, lengths, and episode boundaries matched throughout. Sum `common_steps` from [each pair](../../src/rl/_evaluation/_fork.rs) to count the saved transitions. Sharing avoided 7,903,414 of 86,986,392 charged review steps (9.09%). That fraction ranged from 2.35% on the slippery cliff to 16.87% on the dry lake. It counts simulator steps. Both policies still pay for their own decisions.

## Choose the Job and Its Size

A full review costs at most `S = 3 × 8 × 100 = 2,400` steps. Let `p` be the setup quote and `u` the per-sweep quote above. A job of `k` sweeps reserves

```text
q = p + k × u + 2R + S + scans
```

The original short and long choices use `k = 1` and `L = max(2, floor(sqrt(S / R)))`. This gives seven sweeps on the lake and four on the cliff for a long job. The balanced rule uses one action per stage and recomputes `k = max(1, floor(max(0, S - p) / u))` at each quote. This gives 27 collection sweeps and 54 replay sweeps on the lake. On the cliff it gives eight and 16 respectively. More fitted outcomes can reduce the number of planning sweeps. Both fixed and adaptive orders can use this rule.

| Schedule | Order | Jobs in Menu Order | Sweeps | Signal to Root |
|---|---|---|---|---|
| `Replay` | Fixed | `Train` | L | None |
| `Model` | Fixed | `Plan` | L | None |
| `Refresh` | Fixed | `Collect`, `Plan` | 1 then L per stage | None |
| `Cyclic` | Fixed | `Collect`, `Train`, `Plan` | 1 then L per stage | None |
| `FixedLinked` | Fixed | `Replan`, `Train`, `Plan` | 1 then L per stage | None |
| `FixedBalanced` | Fixed | `Collect`, `Train`, `Plan` | Balanced | None |
| `Relative` | UCT | `Collect`, `Train`, `Plan` | 1 or L per stage | Relative |
| `Adaptive` | UCT | `Collect`, `Train`, `Plan` | 1 or L per stage | Marginal |
| `Linked` | UCT | `Replan`, `Train`, `Plan` | 1 or L per stage | Marginal |
| `Balanced` | UCT | `Collect`, `Train`, `Plan` | Balanced | Marginal |

A fixed schedule cycles through its list, skips unaffordable jobs, and stops after a pass with no purchase. UCT gives priority to the cheapest affordable unvisited job. With `N` completed jobs and `n` visits to an action, its [index](../../src/alloc/_index.rs) after the first visit is

```text
(mean gain + sqrt(2 ln(1 + N) / n)) / current quote
```

Choose the highest positive affordable index. Break ties by lower quote, then menu order. Stop when none qualifies. The [scheduler](../../src/sampled/_work.rs) compares the computed UCT gains per integer cost exactly. Changing the work unit preserves the order if all quotes and the budget scale by the same positive integer without overflow. Rounding each quotient separately can [change the winner](../../src/sampled/_work/tests.rs).

Each successful visit updates the mean of raw gains in `[-1, 1]`. Changing costs affect the next index. The root keeps one set of statistics throughout training. Jobs change the learner, data, and future gains, so this index is a scheduling heuristic without a confidence guarantee.

**Parameter changes.** Moving from `Adaptive` to `Balanced` removes the choice of a second length per stage and reduces the menu from six actions to three. It adds no adjustable scalar. Both formulas derive lengths from the existing review cap and task size. Switching between fixed and UCT order adds no user-set exploration coefficient. UCT fixes it at `sqrt(2)`. The stage menu, starting order, equal unit prices, learner rate, discount, replay capacity, score, budgets, and confirmation risk remain design choices. Neither follow-up adds a fitted parameter.

## What the Budget Covers

Every schedule has 65,536 logical units, including the initial `2R`. The [work root](../../src/sampled/_work.rs) charges the quote before execution. A successful settlement returns the difference between the quote and the final charge. Dropping the allocation, submitting invalid feedback, or exceeding the quote forfeits the reservation and records no visit. Fixed schedules use the same [reservation](../../src/root/_reservation.rs) and refund without recording a gain. The CSV identity is

```text
environment + updates + outcomes + reviews + checks + scans + unspent = 65,536
```

- `environment` counts training transitions. `updates` includes collection, replay, and planning rows. `outcomes` includes snapshot construction and every planning sweep.
- `reviews` counts charged screening steps. To count the transitions the simulator runs during screening, subtract the sum of `common_steps` over the paired reviews. The files omit that sum. `checks = 2R × jobs` charges the two action vectors. `scans` charges one per purchased fixed job and one per menu entry for each UCT purchase. Failed lookups at the end, table copies, and model bookkeeping have no separate charge. Equal unit prices give a reproducible comparison of work. They say little about elapsed time or the price of a real observation.
- `confirmation` counts episodes, with at most 256. Their `confirm_steps` cost up to 25,600 extra units. **Total** below is `65,536 - unspent + confirm_steps`, at most 91,136. The independent final test adds at most 12,800 steps, bringing the full bound to 103,936. The files omit actual final test lengths.
- The root uses at most six branches. Each replay holds at most 352 lake rows or 1,184 cliff rows. Each fitted model has at most `3R` distinct outcomes on these grids. The source model, fitted counts, cached snapshot, and live and frozen Q tables also occupy memory.

## Ten Schedules on Four Grids

The eight original files contain 3,200 rows. Each grid has a [fixed](../../crates/bench/measurements/index.md#computation) and a [mixed](../../crates/bench/measurements/index.md#computation) file. **`Refresh` is a fixed schedule in the mixed file.** Join by grid, schedule, and seed. The first 16 seeds, 0 through 15, are for development. The 64 test seeds run from 20,000 through 20,063. Keep the same seed across schedules within a task. Each run reserves separate confirmation and test streams before forking the collection, replay, and review streams.

Each success or return entry averages the 128 test starts per training seed and then averages seeds within the indicated split. The lake's success and raw return are identical. The two return columns below refer to the slippery cliff. Promotions count test seeds out of 64. Every schedule on both deterministic grids promoted and reached 1.0000 success on both splits. Raw returns were 1 on the dry lake and -13 on the cliff.

| Schedule | Ice Dev | Slippery Dev | Dev Return | Ice Test | Ice Promoted | Slippery Test | Test Return | Slippery Promoted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Replay` | 0.0171 | 0.0786 | -605.80 | 0.0336 | 19 | 0.1068 | -738.36 | 13 |
| `Model` | 0.0083 | 0.1172 | -535.63 | 0.0164 | 11 | 0.2089 | -504.74 | 33 |
| `Refresh` | 0.7070 | 0.7651 | -73.13 | 0.7107 | 64 | 0.7184 | -75.59 | 64 |
| `Cyclic` | 0.7173 | 0.7559 | -74.29 | 0.6908 | 64 | 0.7107 | -79.29 | 64 |
| `FixedLinked` | 0.6484 | 0.5723 | -130.02 | 0.6608 | 64 | 0.5604 | -131.55 | 60 |
| `FixedBalanced` | 0.7373 | 0.7710 | -77.67 | 0.7380 | 64 | 0.8130 | -69.95 | 64 |
| `Relative` | 0.7070 | 0.5640 | -83.60 | 0.7130 | 64 | 0.6177 | -95.32 | 62 |
| `Adaptive` | 0.6758 | 0.5645 | -85.34 | 0.7125 | 64 | 0.5986 | -101.29 | 62 |
| `Linked` | 0.6538 | 0.4692 | -172.83 | 0.6669 | 64 | 0.3878 | -243.19 | 53 |
| `Balanced` | 0.7090 | 0.8394 | -68.24 | 0.7208 | 64 | 0.8134 | -72.06 | 64 |

### Paired Differences on Test Seeds

For each task, subtract the second schedule from the first **within each training seed**. Report the mean and one paired standard error, `sample_sd(differences) / sqrt(64)`. Calculate differences before rounding. All 64 seeds count, even when confirmation kept the fallback. The 8,192 episodes per schedule share trained policies. Treating them as independent trials would lose that grouping. These are descriptive comparisons across several schedules. They do not establish equivalence.

| First | Second | Ice Success | Slippery Success | Slippery Return | Slippery Total |
| --- | --- | ---: | ---: | ---: | ---: |
| `FixedBalanced` | `Cyclic` | +0.0472 ± 0.0159 | +0.1023 ± 0.0151 | +9.34 ± 3.38 | -1,859 ± 285 |
| `Balanced` | `Adaptive` | +0.0083 ± 0.0175 | +0.2147 ± 0.0205 | +29.23 ± 9.72 | -2,871 ± 515 |
| `Balanced` | `FixedBalanced` | -0.0172 ± 0.0122 | +0.0004 ± 0.0119 | -2.12 ± 1.61 | +849 ± 291 |
| `Adaptive` | `Cyclic` | +0.0217 ± 0.0190 | -0.1121 ± 0.0201 | -22.01 ± 7.74 | +1,861 ± 485 |
| `Linked` | `FixedLinked` | +0.0061 ± 0.0126 | -0.1726 ± 0.0207 | -111.65 ± 17.75 | +4,397 ± 732 |
| `Linked` | `Adaptive` | -0.0457 ± 0.0161 | -0.2108 ± 0.0274 | -141.90 ± 20.97 | +4,867 ± 818 |
| `FixedLinked` | `Cyclic` | -0.0300 ± 0.0202 | -0.1503 ± 0.0172 | -52.26 ± 9.40 | +2,331 ± 511 |
| `Adaptive` | `Relative` | -0.0005 ± 0.0151 | -0.0190 ± 0.0199 | -5.98 ± 5.16 | -261 ± 538 |
| `Refresh` | `Cyclic` | +0.0199 ± 0.0180 | +0.0077 ± 0.0186 | +3.70 ± 3.56 | +68 ± 210 |
| `FixedBalanced` | `Refresh` | +0.0273 ± 0.0081 | +0.0946 ± 0.0187 | +5.64 ± 1.08 | -1,927 ± 325 |

- With order fixed, `FixedBalanced` gained 0.1023 success over `Cyclic` on the slippery cliff and 0.0472 on ice. It changed how long each job ran, which also changed the proportions of work spent on each stage. Comparing `Balanced` with `Adaptive` changes the action menu as well as the review interval.
- The matched UCT schedules `Adaptive` and `Linked` lost to their fixed controls on the slippery cliff. Linking fresh data to immediate planning cut mean training draws to 749 for `Linked`. The resulting policy reached only 0.3878 success. Planning repeatedly from just the initial sweep was worse still.
- `Balanced` and `FixedBalanced` reached the slippery goal 6,663 and 6,660 times. Their raw returns favored the fixed schedule by 2.12. On seeds 20,021, 20,034, 20,040, 20,045, and 20,055 the UCT schedule increased measured success while losing raw reward. These are sampled differences.
- On slippery seeds 20,043 and 20,050, `Adaptive` spent over 42,000 steps on reviews and both final comparisons retained the fallback. Returns were -504.52 and -331.50. `Balanced` collected 6,068 training transitions per seed, passed both comparisons, and returned -70.29 and -68.54. These failures remain in the averages and in [regression tests](../../crates/validation/examples/computation/tests.rs).

### Work on Test Seeds

These means use only the 64 test seeds. Draws are training transitions, reviews are screening steps, and episodes are confirmation episodes. Rounded columns can differ from the exact ledger. For example, the fixed rotation on the slippery cliff moved from 41,229 review steps and 6,965 updates with `Cyclic` to 27,325 and 18,179 with `FixedBalanced`.

#### Icy Lake

| Schedule | Jobs | Draws | Updates | Outcomes | Reviews | Unspent | Episodes | Confirm Steps | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Replay` | 154.8 | 44 | 47,707 | 0 | 1,361 | 2,651 | 214.0 | 3,597 | 66,481 |
| `Model` | 88.5 | 44 | 27,302 | 27,302 | 216 | 2,796 | 227.9 | 3,992 | 66,732 |
| `Refresh` | 45.2 | 4,047 | 7,864 | 12,499 | 35,209 | 1,898 | 26.4 | 803 | 64,441 |
| `Cyclic` | 51.4 | 3,152 | 8,975 | 9,337 | 37,526 | 1,973 | 27.7 | 843 | 64,406 |
| `FixedLinked` | 49.6 | 793 | 9,382 | 17,501 | 31,440 | 2,004 | 30.2 | 904 | 64,436 |
| `FixedBalanced` | 19.1 | 8,341 | 26,372 | 10,780 | 14,750 | 3,589 | 25.8 | 809 | 62,756 |
| `Relative` | 56.1 | 2,551 | 8,403 | 10,569 | 36,742 | 1,999 | 28.7 | 842 | 64,379 |
| `Adaptive` | 56.7 | 2,525 | 8,387 | 10,261 | 37,026 | 2,010 | 29.4 | 879 | 64,406 |
| `Linked` | 57.6 | 803 | 8,813 | 15,309 | 33,239 | 1,953 | 30.3 | 889 | 64,472 |
| `Balanced` | 20.3 | 6,132 | 23,388 | 17,912 | 12,936 | 3,320 | 28.2 | 831 | 63,047 |

#### Slippery Cliff

| Schedule | Jobs | Draws | Updates | Outcomes | Reviews | Unspent | Episodes | Confirm Steps | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Replay` | 19.4 | 148 | 11,627 | 0 | 45,881 | 2,121 | 218.3 | 21,268 | 84,683 |
| `Model` | 37.5 | 148 | 22,330 | 22,330 | 6,363 | 3,238 | 170.8 | 16,424 | 78,722 |
| `Refresh` | 18.1 | 3,855 | 6,822 | 10,222 | 37,579 | 1,671 | 36.7 | 3,156 | 67,022 |
| `Cyclic` | 19.1 | 2,500 | 6,965 | 7,572 | 41,229 | 1,608 | 35.1 | 3,026 | 66,954 |
| `FixedLinked` | 17.8 | 1,052 | 7,261 | 11,515 | 39,012 | 1,419 | 57.8 | 5,167 | 69,285 |
| `FixedBalanced` | 13.5 | 6,068 | 18,179 | 7,106 | 27,325 | 2,863 | 29.1 | 2,422 | 65,095 |
| `Relative` | 19.5 | 2,528 | 6,588 | 5,653 | 43,338 | 1,535 | 57.3 | 5,075 | 69,076 |
| `Adaptive` | 19.7 | 2,567 | 6,551 | 5,289 | 43,800 | 1,369 | 51.7 | 4,647 | 68,815 |
| `Linked` | 19.0 | 749 | 6,718 | 7,648 | 43,258 | 1,411 | 102.8 | 9,557 | 73,682 |
| `Balanced` | 13.8 | 5,217 | 16,701 | 10,269 | 27,083 | 2,131 | 30.4 | 2,539 | 65,944 |

#### Deterministic Grids

The dry lake used 16 confirmation episodes and 848 confirmation steps per run. The cliff used 16 episodes and 904 steps. The identical outcomes conceal large differences in how much fresh data was collected.

| Schedule | Dry Jobs | Draws | Reviews | Dry Total | Cliff Jobs | Draws | Reviews | Cliff Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Replay` | 152.1 | 44 | 2,438 | 63,774 | 34.1 | 148 | 32,116 | 63,668 |
| `Model` | 87.0 | 44 | 1,648 | 63,963 | 37.0 | 148 | 6,816 | 62,961 |
| `Refresh` | 131.0 | 11,660 | 4,048 | 63,943 | 44.0 | 8,436 | 16,104 | 63,672 |
| `Cyclic` | 151.0 | 8,870 | 4,394 | 63,898 | 40.9 | 5,310 | 24,982 | 63,952 |
| `FixedLinked` | 139.0 | 2,068 | 4,048 | 63,951 | 45.4 | 2,463 | 14,827 | 63,772 |
| `FixedBalanced` | 24.7 | 10,365 | 1,738 | 63,177 | 21.0 | 8,436 | 7,152 | 63,281 |
| `Relative` | 154.1 | 7,420 | 8,137 | 63,910 | 41.2 | 4,653 | 26,648 | 63,867 |
| `Adaptive` | 154.1 | 7,420 | 8,137 | 63,910 | 41.1 | 4,687 | 26,731 | 63,876 |
| `Linked` | 149.6 | 1,876 | 7,140 | 63,945 | 50.1 | 1,880 | 16,348 | 63,756 |
| `Balanced` | 25.0 | 9,548 | 1,648 | 63,863 | 21.0 | 7,252 | 7,128 | 63,299 |

## Does the Gain Change Which Job to Buy?

The first follow-up uses seeds 30,000 through 30,063 on all four grids. Before running `--feedback` we chose the difference in [slippery cliff success](../../crates/bench/measurements/index.md#computation) between `Balanced` and `ZeroGain` as the primary comparison. The secondary control is `FixedBalanced`. Neither comparison reuses development or original test seeds. Both use the same per-seed pairing as above.

`ZeroGain` settles every completed job with zero. It keeps the same three actions, sizing, initial order, exploration bonus, scans, and price calculations as `Balanced`. Both still perform the same policy checks, screen with real scores, refund unused work, and run independent confirmation and testing. Only the gain passed to the root changes. Later costs can differ when the roots choose different jobs.

| Grid | Schedule | Success | Return | Jobs | Draws | Reviews | Confirm Steps | Total |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dry | `Balanced` | 1.0000 | 1.0000 | 25.0 | 9,548 | 1,648 | 848 | 63,863 |
| Dry | `ZeroGain` | 1.0000 | 1.0000 | 25.0 | 9,548 | 1,648 | 848 | 63,863 |
| Dry | `FixedBalanced` | 1.0000 | 1.0000 | 24.7 | 10,420 | 1,724 | 848 | 63,279 |
| Ice | `Balanced` | 0.7322 | 0.7322 | 20.5 | 6,244 | 12,535 | 790 | 63,046 |
| Ice | `ZeroGain` | 0.7299 | 0.7299 | 19.6 | 7,859 | 14,170 | 807 | 63,358 |
| Ice | `FixedBalanced` | 0.7101 | 0.7101 | 19.4 | 8,360 | 14,410 | 819 | 63,043 |
| Cliff | `Balanced` | 1.0000 | -13.00 | 21.0 | 7,252 | 7,128 | 904 | 63,299 |
| Cliff | `ZeroGain` | 1.0000 | -13.00 | 21.0 | 8,436 | 6,816 | 904 | 62,987 |
| Cliff | `FixedBalanced` | 1.0000 | -13.00 | 21.0 | 8,436 | 7,143 | 904 | 63,272 |
| Slippery | `Balanced` | 0.8209 | -70.33 | 13.7 | 5,439 | 27,046 | 2,576 | 65,701 |
| Slippery | `ZeroGain` | 0.7971 | -75.11 | 13.4 | 5,328 | 27,302 | 2,657 | 65,163 |
| Slippery | `FixedBalanced` | 0.8081 | -75.39 | 13.5 | 6,068 | 27,408 | 2,700 | 65,585 |

Each difference is `Balanced` minus the named control.

| Grid | Second | Success | Return | Reviews | Total |
| --- | --- | ---: | ---: | ---: | ---: |
| Dry | `ZeroGain` | 0 ± 0 | 0 ± 0 | 0 ± 0 | 0 ± 0 |
| Dry | `FixedBalanced` | 0 ± 0 | 0 ± 0 | -76 ± 16 | +584 ± 121 |
| Ice | `ZeroGain` | +0.0023 ± 0.0082 | +0.0023 ± 0.0082 | -1,635 ± 140 | -312 ± 144 |
| Ice | `FixedBalanced` | +0.0221 ± 0.0119 | +0.0221 ± 0.0119 | -1,875 ± 147 | +3 ± 153 |
| Cliff | `ZeroGain` | 0 ± 0 | 0 ± 0 | +312 ± 0 | +312 ± 0 |
| Cliff | `FixedBalanced` | 0 ± 0 | 0 ± 0 | -15 ± 8 | +27 ± 8 |
| Slippery | `ZeroGain` | +0.0238 ± 0.0162 | +4.78 ± 3.76 | -256 ± 112 | +539 ± 324 |
| Slippery | `FixedBalanced` | +0.0128 ± 0.0129 | +5.06 ± 5.04 | -362 ± 130 | +117 ± 382 |

Feedback changed allocation. For example, on ice it raised mean outcome work from 12,018 to 18,116. The primary success estimate, +0.0238 ± 0.0162, leaves substantial uncertainty about a deployment benefit. On ice the direction of the comparison against the fixed order reversed relative to the original test.

On slippery seed 30,040, `ZeroGain` returned -294.09. This pair contributed 218.97 of the summed return difference across 64 seeds. On seed 30,061, `Balanced` reached only 0.2266 success against 0.7969 for `ZeroGain` and used 10,449 more units including confirmation. Both schedules passed confirmation on both seeds. Each challenged its own one-sweep fallback.

## Can Two Policies Share a Review?

The second follow-up uses seeds 40,000 through 40,063. Before running `--reuse`, we chose `FixedReuse` minus `FixedBalanced` as the primary comparison. Its outcomes are charged review steps and success on the [slippery cliff](../../crates/bench/measurements/index.md#computation). `Reuse` minus `Balanced` checks the same change under UCT.

The initial screening choice is a copy of the learner. Every acceptance restores this match. A skipped review proves that the greedy policy stayed unchanged. While the match is known, the pre-job copy and screening choice on the same start have identical trajectories. Reuse the screening rollout for both comparisons. After a rejection, even a tie, run all three policies at the next review. This shortcut relies on the deterministic policy, common starts, and complete action check. It never reuses an episode across starts, jobs, or confirmation.

Both sides keep the three-policy reservation and job sizing unchanged. Both can spend any unused reservation on later jobs. UCT refunds the difference when a job settles and the fixed rotation subtracts only the final charge. The extra `saved_steps` column counts duplicate transitions avoided on the jobs that ran. A refund can buy more jobs, so this number can exceed the reduction in total review steps.

| Grid | Schedule | Success | Return | Jobs | Draws | Reviews | Confirm Steps | Total |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dry | `Balanced` | 1.0000 | 1.0000 | 25.0 | 9,548 | 1,648 | 848 | 63,863 |
| Dry | `Reuse` | 1.0000 | 1.0000 | 25.0 | 9,548 | 848 | 848 | 63,063 |
| Dry | `FixedBalanced` | 1.0000 | 1.0000 | 24.7 | 10,346 | 1,742 | 848 | 63,143 |
| Dry | `FixedReuse` | 1.0000 | 1.0000 | 25.0 | 10,736 | 927 | 848 | 63,136 |
| Ice | `Balanced` | 0.7257 | 0.7257 | 20.2 | 6,262 | 13,139 | 814 | 63,029 |
| Ice | `Reuse` | 0.7183 | 0.7183 | 20.7 | 6,392 | 12,216 | 837 | 63,285 |
| Ice | `FixedBalanced` | 0.7347 | 0.7347 | 19.2 | 8,360 | 14,699 | 795 | 62,807 |
| Ice | `FixedReuse` | 0.7332 | 0.7332 | 19.6 | 8,360 | 13,883 | 798 | 63,072 |
| Cliff | `Balanced` | 1.0000 | -13.00 | 21.0 | 7,252 | 7,123 | 904 | 63,294 |
| Cliff | `Reuse` | 1.0000 | -13.00 | 21.0 | 7,252 | 6,219 | 904 | 62,390 |
| Cliff | `FixedBalanced` | 1.0000 | -13.00 | 21.0 | 8,436 | 7,143 | 904 | 63,272 |
| Cliff | `FixedReuse` | 1.0000 | -13.00 | 21.0 | 8,436 | 6,239 | 904 | 62,368 |
| Slippery | `Balanced` | 0.8098 | -72.39 | 13.6 | 5,106 | 26,870 | 2,548 | 65,176 |
| Slippery | `Reuse` | 0.8229 | -69.35 | 14.6 | 5,513 | 24,322 | 2,332 | 64,976 |
| Slippery | `FixedBalanced` | 0.7953 | -82.67 | 13.4 | 6,068 | 27,474 | 2,689 | 65,432 |
| Slippery | `FixedReuse` | 0.8171 | -71.43 | 14.2 | 6,068 | 25,287 | 2,578 | 65,155 |

Each difference compares reuse with the corresponding original rule on the same new seeds. Saved steps are positive counts. Reviews and total are changes in charged work.

| Grid | Order | Saved Steps | Reviews | Jobs | Success | Return | Total |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dry | Fixed | 816 ± 3 | -816 ± 3 | +0.33 ± 0.06 | 0 ± 0 | 0 ± 0 | -7 ± 143 |
| Dry | UCT | 800 ± 0 | -800 ± 0 | 0 ± 0 | 0 ± 0 | 0 ± 0 | -800 ± 0 |
| Ice | Fixed | 1,147 ± 59 | -817 ± 72 | +0.44 ± 0.06 | -0.0016 ± 0.0016 | -0.0016 ± 0.0016 | +265 ± 199 |
| Ice | UCT | 1,278 ± 54 | -924 ± 61 | +0.48 ± 0.06 | -0.0074 ± 0.0114 | -0.0074 ± 0.0114 | +257 ± 195 |
| Cliff | Fixed | 904 ± 0 | -904 ± 0 | 0 ± 0 | 0 ± 0 | 0 ± 0 | -904 ± 0 |
| Cliff | UCT | 904 ± 0 | -904 ± 0 | 0 ± 0 | 0 ± 0 | 0 ± 0 | -904 ± 0 |
| Slippery | Fixed | 3,693 ± 132 | -2,187 ± 131 | +0.77 ± 0.07 | +0.0219 ± 0.0120 | +11.24 ± 9.83 | -277 ± 296 |
| Slippery | UCT | 4,258 ± 117 | -2,548 ± 110 | +0.98 ± 0.06 | +0.0131 ± 0.0080 | +3.05 ± 2.68 | -201 ± 263 |

With fixed order on the slippery cliff, the learner avoided 3,693 duplicate steps, bought 0.77 additional jobs on average, and used 2,187 fewer charged review steps. Total work including confirmation **rose on 36 of 64 seeds**. Review work fell on average on all four grids. The effect on total work remains uncertain. The files contain no timings.

The fixed schedules tied on slippery cliff success on 53 seeds. Reuse won on eight and lost on three. The raw return difference on seed 40,003 alone was +627.41. On seed 40,035 reuse reduced success from 0.9453 to 0.8516 and cost 14 extra units overall despite saving 2,792 review steps. Sharing preserves the comparison within a job. Spending the refund can change which policy is deployed.

One further saving is possible. Fixed schedules, `Relative`, and `ZeroGain` never use marginal gains for scheduling. They could skip the pre-job rollout entirely while retaining the action check. Test this first with unchanged reservations. Lowering the quote would also change admission and could change the job order.

## What Changed with Single Rounding?

[`Backup::apply`](../../src/utility.rs) now rounds the reward plus discounted continuation once. The original runs rounded the product separately. A small change to a learned value can change a greedy action. The [ten current rows](../../crates/bench/measurements/index.md#computation) preserve the new results alongside the original files. Three runs on the slippery cliff changed their final success rates.

| Schedule | Seed | Original Success | Current Success | Original Return | Current Return |
| --- | ---: | ---: | ---: | ---: | ---: |
| `Linked` | 8 | 0.328125 | 0.1484375 | -276.71875 | -395.0625 |
| `Linked` | 20,058 | 0.453125 | 0.421875 | -117.9140625 | -106.890625 |
| `Replay` | 20,058 | 0.1875 | 0 | -943.375 | -424.84375 |

To isolate rounding on Arm64, we reran `Replay` and `Linked` on both cliffs for all 80 original seeds. Changing only the nonzero branch of `Backup::apply` to `self.reward.plus_scaled(child, self.discount)` recovered all 320 archived rows. Restoring the single rounding recovered the current rows. With current arithmetic, separate review rollouts on Arm64 and `x86-64` reproduced the paired results byte for byte across the 3,200 rows of the original ten schedules.

## Reproduce the Results

Run from the repository root. The four commands emit complete panels with headers. The original ten schedules run unchanged with no argument or with `--held-out`.

```sh
cargo test --locked --release -p arbolearn --lib sampled::_work::tests
cargo test --locked --release -p arbolearn-validation --features tuning --example computation
cargo build --locked --release -p arbolearn-validation --features tuning --example computation
bin="${CARGO_TARGET_DIR:-target}/release/examples/computation"
"$bin" > development.csv
"$bin" --held-out > held-out.csv
"$bin" --feedback > feedback.csv
"$bin" --reuse > reuse.csv
```

The [root tests](../../src/sampled/_work/tests.rs) cover admission, nested budgets, invalid observations, refunds, and stopping. The [example tests](../../crates/validation/examples/computation/tests.rs) check snapshot charges, growth of the fitted model, marginal credit, conserved budgets, and reproducibility. They also check that zero feedback leaves the first choice and screening intact and that reuse stops after rejection.

To check a replay, compare the four outputs with the [stored files](../../crates/bench/measurements/index.md#computation) by key. The feedback files have 192 data rows per grid and the reuse files have 256. The following check also reproduces the primary paired differences from all eligible seeds.

```python
from csv import DictReader
from math import sqrt
from pathlib import Path
from statistics import mean, stdev

def read(paths):
    rows = {}
    for path in paths:
        with path.open() as source:
            for row in DictReader(source):
                key = row["task"], row["schedule"], int(row["seed"])
                assert key not in rows
                cost = "environment updates outcomes reviews checks scans unspent"
                assert sum(int(row[k]) for k in cost.split()) == 65536
                assert int(row["confirm_steps"]) <= 100 * int(row["confirmation"]) <= 25600
                rows[key] = row
    return rows

rows = read(Path("docs/performance/computation").glob("*.csv"))
outputs = ("development.csv", "held-out.csv", "feedback.csv", "reuse.csv")
assert len(rows) == 3200 + 768 + 1024
current = read([Path("docs/performance/computation-rounding.csv")])
assert len(current) == 10 and all(rows[k] != v for k, v in current.items())
rows.update(current)
assert rows == read(map(Path, outputs))

def paired(first, second, start, metric):
    def value(rule, seed):
        return float(rows["slippery", rule, seed][metric])
    d = [value(first, i) - value(second, i) for i in range(start, start + 64)]
    print(first, second, metric, mean(d), stdev(d) / sqrt(len(d)))

paired("FixedBalanced", "Cyclic", 20000, "success")
paired("Balanced", "FixedBalanced", 20000, "success")
paired("Balanced", "ZeroGain", 30000, "success")
paired("FixedReuse", "FixedBalanced", 40000, "reviews")
paired("FixedReuse", "FixedBalanced", 40000, "success")
```
