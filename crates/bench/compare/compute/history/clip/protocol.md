# Can Historical Targets Bound a New Backup?

## One Mechanism

Test the value clipping rule from [the TD7 paper](https://papers.neurips.cc/paper_files/paper/2023/file/c20ac0df6c213db6d3a930fe9c7296c8-Paper-Conference.pdf#page=17). Follow the authors' [target calculation](https://github.com/sfujim/TD7/blob/main/TD7.py#L231-L245) and [refresh order](https://github.com/sfujim/TD7/blob/main/TD7.py#L283-L292). Use one ordinary Double DQN with a single deployed MLP. The original study also uses two critics, continuous actions, and learned representations. This screen tests only the historical bounds.

Use four scalars. Start with no running extrema and published limits L = U = 0. A zero step count encodes empty history. Initialize both extrema from the first successful label. For a live successor, choose the first legal winner under online scores and let q be its frozen score. Form the complete label

```text
y = r + d * clamp(q, L, U)
```

Here d includes the task discount and the continuation. Closed edges keep exactly r. After each successful optimizer step extend the running extrema with all its complete labels, including terminal rewards. Publish the cumulative extrema only after a target copy. Never reset them. On interruption save all four scalars alongside the public learner checkpoint and stream position. Failed updates cannot advance any of these values. No state from another history is allowed.

The first full copy period fits immediate rewards. Historical extrema are empirical. They can suppress accurate forecasts for unobserved actions. Conversely, if every successor score equals a previously fitted label at refresh, clipping cannot change the next target. This is why a control with the same warm start and a direct count of changed labels are essential.

Use the [public targets](../../../../../burn/src/dqn/_root.rs) and [complete returns](../../../../../burn/src/dqn/_returns.rs) on the default CPU path. Given finite float32 inputs, products, and sums and positive d the map from q to r + d times q is monotone, including the two rounding operations. Clamp the original label between r + d times L and r + d times U. Reproduce the original float32 conversion and arithmetic order. Avoid division by d. Keep closed rows unchanged, reject non-finite inputs or outputs, and test the sign of zero separately. Live rows here never have negative zero rewards. Equality of signed zeros outside these inputs is unspecified. Abort on overflow. This shortcut need not work for other reward scales. Verify the original update against a round trip of unchanged labels before collection.

## Short Contracts

Use 16 offers indexed from zero, with a normalized grade x = (2i + 1) / 32. The network sees only two features, 2x − 1 and stage minus one. It receives sampled rewards. The simulation and the evaluator know the payment law. Grade is a feature. The learner receives no probability table or formula.

- At stage zero take 0.18 now (action zero) or pay 0.04 to enter stage one (action one).
- At stage one take 0.08 now or continue. Continuing pays 0.20 on success and zero otherwise, then enters stage two regardless of the payment.
- At stage two action zero is the only legal action. It makes a final payment by the same law. Independent draws at each stage and update have success probability x. The grade never changes.

Use discount 0.95. At every update observe both root actions, the stage-one cash offer, and the final payment on every grade. For each consecutive pair of grades independently choose one whose stage-one continuation is also observed. Fix that mask for the history. All actions remain legal for evaluation and all successor backups. Each update has 72 rows, including 24 live rows, in grade, stage, and action order. Use indexed [SplitMix64 draws](../task.rs) at counter j for mask pair j, keeping the second grade if the draw is at least 0.5. For update k from zero, use reward counters 32k + 2i and 32k + 2i + 1 for stages one and two. No dependence on model choices.

Use the exact average discounted return over the 16 root starts. For fixed actions, the final value is 0.20x. Continuing at stage one pays 0.39x in expectation. The optimal stage-one value is the larger of 0.08 and 0.39x. The value of entering is −0.04 plus 0.95 times the actual stage-one policy value. Break predicted ties by the first legal action. Record the gap to optimal play, action agreement, and the value at the least favorable grade. These laws are for evaluation only.

## Fixed Comparisons

Use public `Mlp` with 2 inputs, 32 hidden units, and 2 outputs. Share initial parameters, replay, and legal actions within each history. Use unit Huber, Adam at 0.004, and the same hard copy period H for four arms. Report policies after 96 and 192 updates. Deploy only the current online network.

| Arm | First H Updates | Later Updates |
| --- | --- | --- |
| N | Native Double DQN | Native Double DQN |
| W | Immediate rewards | Original targets without bounds |
| C | Immediate rewards | Cumulative TD7 bounds |
| S | Immediate rewards | Fixed support bounds |
| D | Public default with task discount | Same default throughout |

The public default D has step size 0.001 and period 100. For S use the known payment caps only. The successor range for entry is [0, 0.39] and for continuation is [0, 0.20]. Thus the root entry label lies in [−0.04, −0.04 + 0.95 × 0.39] and the stage-one continuation label in [r, r + 0.95 × 0.20]. These conservative ranges need no success probabilities. S and W get the identical warm start as C. D keeps the initial target through step 96 and has only one copy by step 192. It bootstraps throughout. D supplies background on whole recipes and cannot establish the effect of clipping. N and D use native updates. W, C, and S use the same host path and skip successor projections during warm start.

Choose H once by the largest mean root return of N across both budgets and 12 independent development histories. Candidates are 7, 14, and 28 in that order. Resolve means within 1e−10 by the earlier period. Use that one H for the four arms and both budgets. Define G as the optimum minus the selected development mean. Stop if G is below 0.0002. Otherwise require a practical gain of at least the larger of 0.0002 and the smaller of 0.001 and G / 10. Freeze the development and screening seed bases, protocol, sources, and executable before collection. Use six independent random bases in [2^55, 2^61) aligned to 4,096. Use one per stream and panel. For each stream use the seed base plus the one-based history offset. Alignment never multiplies the offset. For counter j use the SplitMix64 finalizer on that seed plus (j + 1) × 0x9e3779b97f4a7c15 modulo 2^64. Check that no input to this finalizer repeats among the 6,144 reward counters, four initialization words, and eight mask draws in any planned history. Rotate arms left by offset minus one modulo arm count, following the table order on the screen and increasing H on development.

## A Short Screen

Run the first 16 paired histories before committing more CPU time. Count C labels that change the original float32 target after warm start. Require at least one change in eight histories and changes on at least 1% of all post-warm live rows. Otherwise stop and report those 16. On passage use offsets through 48 in total. Never replace a seed. Keep the first 16 in the reported results. No independent confirmation belongs to this study.

For each changed label compare the original and modified absolute errors against the observed r plus d times the true optimal continuation. Count improvements, ties within 1e−10, and harms. Report how often the true continuation lay outside the published range and how much error was reduced or added. Use a second reference at the true value of the selected successor action. Query online and frozen policies on the same live rows before each C update after warm start. Record the online winner and its frozen score. Check the original backup and the directly clipped backup against the resulting float32 labels. These two extra projections are diagnostic. Neither enters learning. Separate grades with a missing stage-one continuation. Compare C to W for the first different label, loss, and greedy root action. Verify identical warm prefixes and unchanged raw labels through their first changed label. Use one-based update numbers and zero for absent events.

Use one independent history per pair and keep the stops separate. For C against W, N, S, and D at each stop report mean differences, standard errors, two-sided Bonferroni normal intervals at 95% across eight means, both consecutive half means, worst losses, and counts of losses at or below −0.02 and gains at or above 0.02. Set differences within 1e−10 to zero. Selection on activity, skew, and small samples limit these descriptive intervals. Also report W minus N to isolate warm start. After expansion, show results for offsets 17 through 48 separately to check for selection on the first 16. Never treat the two stops as independent histories.

Only flag further work after 48 histories if C clears the practical gain over W and N at both stops, clears a lower margin of −0.0005 against S, and has at most one severe loss against each of W, N, and S at each stop. Report D separately. Clearing a margin requires the mean to exceed the margin by more than one standard error and both half means to exceed the margin. This exploratory flag prioritizes follow-up. It carries no confidence guarantee. Report individual effects even after joint failure. Stop without retuning, new tasks, or default changes.

## Audits and Cost

Measure one process per history, one CPU thread per process. Record setup, update time including checked loss reads, visits to the host for labels, complete return uploads, successor and current projection rows, target copies, policy inference, and diagnostic work separately. Report setup once and cumulative update and diagnostic time through each stop. Report inference time and 32 policy rows for that stop only. The learner reads the loss inside the update. Repeat checks on the returned scalar count as diagnostics. Compute per-history traffic from checked calls and fixed row counts. Count logical float32 elements crossing the public interface. Device allocations and physical memory traffic are outside this count. Test a mid-period checkpoint against uninterrupted training. Check the first warm release and synchronous bound publication. Reconstruct the stream, actual limits, changed targets, activation gate, and exact policy returns independently. Abort on a non-finite value, incomplete record, or failed invariant. Store all raw observations outside Git.
