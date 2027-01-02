# Does an Additive Q Head Pay for Its Training Cost?

## One Fixed Candidate

The [earlier development study](../duel/README.md) found a promising additive control after its centered candidate missed the expansion criterion. Treat that subtraction of two comparisons as hypothesis generation only. It used 12 histories that also selected the recipes. It supplies no independent power estimate. Start a separate experiment with fresh histories, different positions, a fixed replay bank, and a wider action support check. Leave the earlier reserved panel unopened.

Use one hidden ReLU layer of width 32 with three input features and eight actions. Q is the public MLP. For B add a learned scalar to each row of eight output coefficients, including the bias. Initialize the additional column at zero. Reuse the [differentiable coefficient addition](../duel/models.rs) and fold before multiplying by hidden activations. Deploy exactly one ordinary MLP with 392 parameters. Resuming a fit still requires the 425-parameter model, its optimizer, the frozen network, and replay position.

The state branch receives the sum of the eight action gradients. With plain gradient descent this multiplies the common update by nine while leaving contrast updates unchanged. Adam can change the induced steps. For a single active bias residual and negligible epsilon, B first moves the selected bias by two learning rates and all others by one. Q moves only the selected bias by one. Adding a common offset cannot change rankings at that instant. It can change later backups, residuals, and shared hidden activations. The question is whether this produces better decisions than simply paying for more Q updates or increasing the learning rate of Q.

## Evidence That Is New

Use [the Courier and Pairs reward laws](../duel/protocol.md#courier), eight compass displacements, three stages, and discount 0.95. Change the lattice and movement distance. Set the two integer axes to

```text
I = −15, −11, −7, −3, 1, 5, 9, 13
J = −13, −9, −5, −1, 3, 7, 11, 15
```

Train on I × J. Test on J × I. Divide both coordinates by 16 for the features and payoff formulas. Keep the third feature t − 1. On a successful move add four times the displacement to the integer coordinates. Reflect a value w beyond 15 to 30 − w or below −15 to −30 − w. These maps preserve each axis modulo four. No training observation or successor reaches a test state. The new positions include two-coordinate interpolation and mild boundary extrapolation. No coordinate equals any former multiple of 1/6. Score the 64 starts at t = 0 uniformly.

Courier includes a large common delivery reward. Pairs has opposing quotes and a zero action mean at optimal Q. Its early targets can still have a common negative term. Use three of eight actions per state on both tasks. Also run Courier with six observed actions. Pair this coverage change with the same initial weights, action ordering, movement draws, and payment noise. All eight actions stay eligible for bootstrapping and evaluation. No per-task adaptation is allowed.

One history has a bank of 120 batches, each with 192 rows in ascending order by stage, first coordinate, and second coordinate. At each state r sort the eight [indexed draws](../task.rs) at counters 8r through 8r + 7 on the support stream, resolving ties by lower slot. For zero-based batch k use replay counter h = 3(192k + r). The index in the sorted list is the floor of six times draw h, reduced modulo support size. With three actions this matches the six-action draw on half the rows in expectation. Move when draw h + 1 is below 0.75 and use positive noise of 0.30 when draw h + 2 is below 0.5. Otherwise give noise −0.30. Reserve every counter even on terminal rows.

Use the bank once in order, then two independently permuted passes as needed. Sort the 120 batch indices by replay draws at counters 69,120 through 69,239 for the second pass and the next 120 for the third. Resolve ties by lower index. Extra optimizer updates never get extra environmental samples. All fits see identical prefixes within a condition.

## Trials and Budget

Use the public CPU Double DQN update, unit Huber loss, Adam, and hard target copies after H successful updates. The online winner uses the first legal maximum and the frozen model supplies its value. Frozen and online weights, moments, and clocks belong to one fit. Match initialization, first scores, and first labels. Later labels follow each learner. Use five fits in this order before rotation.

| Fit | Step Size | H | Role |
| --- | ---: | ---: | --- |
| B | 0.004 | 14 | Fixed candidate |
| Q14 | 0.004 | 14 | Same optimizer settings |
| Q7 | 0.004 | 7 | Previous Q winner |
| Q14x | 0.008 | 14 | Larger global step |
| Q7x | 0.008 | 7 | Larger step with faster target |

Read B after 120 and 288 updates. For each Q trajectory read at the same dates and after 139 and 334 updates. The latter counts round 120 and 288 times the [previous ratio of median training times](../../../../measurements/samples.md) (`../duel/costs.tsv`) for B versus Q with the same 14-step clock at 288 updates. The ratio is 148.90 / 128.48. The earlier seven-step Q median was 129.01 ms, which would give 139 and 332 updates after rounding. Use the same 139 and 334 for all Q fits. Treat these counts as a cost estimate frozen before collection. Measure the actual time ratio and limit any claims about compute parity accordingly. Do not change the counts after timing. Report the median paired ratio of extra Q time to B time, its quartiles, and the fraction reaching one in each cell. Describe the boundary with the ratio of B time to ordinary Q time and the actual extra time purchased. Never extrapolate a learning curve from elapsed time.

Use the current folded model L as the only candidate policy. For every stop and fit also take U, the uniform mean of nine folded parameter vectors on the [established schedule](../triangle/running.rs). Use chronological float64 sums and cast once to float32. The resulting prediction can differ from an average of nine predictions. U knows the stop and cannot affect training. Include both L and U for every Q control. Report B under U as a diagnostic only.

Commit [new seed bases](seeds.sha256) for two blocks A and B with 24 histories each per task. Give Courier and Pairs separate replay, initialization, and support bases in each block. For each stream add a one-based offset from 1 through 24 to the base. All bases are random multiples of 4,096 in [2^62, 2^63), outside the earlier study's range. Verify all indexed counters and four initialization words are disjoint except for deliberate pairing within a history. Rotate fits left by the overall zero-based history number modulo five. Collect both blocks without inspecting either outcome. Use all 48 paired histories per condition. Both blocks draw independent histories from the same distribution. Retain each block mean, their difference, and a sensitivity standard error equal to half the square root of the sum of the two squared block standard errors. Keep the same block weights even when the estimates disagree. The two Courier variants share histories. Never combine them as independent observations.

## Primary Question

For every policy compute exact expected discounted return R on the unseen positions by backward induction and verify it by forward state propagation. Use the normalized score (R − R0) / (`Rbest` − R0), with R0 the return from uniform legal actions and `Rbest` optimal play on that grid. Also report returns in original units. These laws serve evaluation only.

Subtract each fixed Q control from B under L. There are 16 comparisons in each condition across four Q schedules, two readouts, and two budgets. Use the same B stop against Q at its matching stage in the budget. For each comparison and history average the two normalized stop differences. Estimate uncertainty across histories. Keep separate stop and block means. Count a history as a severe loss once if either stop falls by at least 0.10 of the gap from random to optimal play. Show each stop separately and count both gains and losses at either stop and at both stops. Report worst losses. Use paired Student t limits with 47 degrees of freedom for pooled means. Give approximate two-sided 95% intervals with Bonferroni adjustment across the 48 paired means. Use 1e−10 for numerical ties.

The primary test is whether B beats **every** fixed control on Courier with three observed actions. Require the smallest mean improvement to exceed 0.01 and the smallest one-sided 95% paired t lower limit to exceed zero. This is an intersection of requirements. If any true effect is zero or negative, passing requires at least that individual test to reject. This argument depends on the marginal approximations. It gives no simultaneous 95% guarantee for individual estimates. Skew and rare large losses can weaken both approximations. No per-history choice enters the comparison.

Require both block means above zero and both stop means above −0.01 on primary Courier against each control. Require every mean above −0.01 on the wider Courier and on Pairs. On every condition require at most two severe losses against each control. The joint decision is whether a simple library option merits further work. Report individual evidence even if a requirement fails. Positive means on only part of the grid can still identify useful research directions. This single B setting gives no evidence for other step sizes or target clocks. No outcome can promote a default. Stop without new schedules or retries.

## Accounting and Checks

Freeze measured code, seeds, worker, and plan before collection. Limit the run to 144 single-process histories including paired coverage runs. Use at most four single-threaded CPU workers. The total is 720 trajectories with 233,856 optimizer steps. Raw records remain outside Git.

Check every initial model and score, folded deployment and action choice, scheduled averages, replay order, and synchronization count. Check interrupted B training on a synthetic history. Require live and folded predictions to agree bitwise. Independently check each forecast with scalar double precision within 0.0001 times one plus its absolute value. Count diagnostic winner changes and score the recorded float32 policies. Abort on failed invariants, non-finite records, or missing histories. Report setup, training, fold, average, audit, and deployed evaluation time separately. Training includes row preparation, backward updates, target handling, and loss reads. Time extra snapshots and deployment separately. These are CPU observations under shared load.
