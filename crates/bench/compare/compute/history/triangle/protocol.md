# One Readout for Unknown Stopping Times

## Question

Can an inference average stop at any optimizer update without knowing how long training will run? Preserve the entire training path and compare readouts on the **same weights**. The [previous test](../instant/README.md) used a constant learning rate already. This experiment removes the need to plan inference snapshots. It leaves the learning rate, target copies, and inference model count fixed.

Use the linear weights of [Lacoste-Julien, Schmidt, and Bach](https://arxiv.org/abs/1212.2002). Related work on [online-to-batch conversion](https://proceedings.mlr.press/v97/cutkosky19a.html) and [schedule-free training](https://arxiv.org/abs/2405.15682) also considers **where** to evaluate gradients. Our averages never enter gradients or backup labels. No convex optimization result guarantees a greedy policy improvement on sampled Double DQN targets.

## One Fit and Two Stops

Use one H14 training run with [the same sparse tasks](../lag/protocol.md#paired-fits) per seed. Keep all three actions legal and exactly one fixed observed action per state. Train on fresh batches of 30 observations, with 20 live backups, in the same order. Use unit Huber, Adam at 0.004, discount 0.95, and a hard copy after each 14 successful updates. Recovery and Throughput are familiar. Report policy return on the 30 observed starts only. These results apply to this fixed learning rate, copy period, and state distribution.

Register 224 new fits for each task. Independently of the data, draw an early stop uniformly from the integers 252 through 335 and a late stop from 504 through 671. Each range covers every residue modulo 14 equally in expectation. Use a dedicated random stream per fit with separate draws for both stops and rejection of out-of-range integers. The coordinator knows the stops to construct the replay and the competing fixed readouts. The online averages receive only the initial weights, then one vector after each successful update. They receive neither deadline. No stop triggers a special final update.

Use the high 53 bits of the [SplitMix64 output](../shrink/data.py) with the interruption seed and zero-based even counters for the early stop and odd counters for the late stop. For a width n, keep the first integer below `2^53 − (2^53 mod n)` and add its remainder modulo n to the lower endpoint. One successful update means that the optimizer returned a finite batch result, even if the weights happen to stay unchanged. Abort on an error, a NaN or infinite result, or short fit. Never skip a batch. Report the cumulative mean of the per-batch unit Huber means on the 30 selected actions, before optimization.

Pause and resume training after the first stop. Save the in-memory CPU checkpoint including Adam, online parameters, frozen target, and position. Save each running average and its counter, with the immutable prepared replay and reference readout histories retained. The [stream](../missing/sampling.rs) can regenerate each batch from the replay seed and absolute update. Compare against an uninterrupted fit for the first index of each task. Require exact agreement of their recorded online vectors, decisions, losses, and outputs. Exercise mid-cycle recovery and copies separately in the Rust tests. This check uses memory and a prepared replay. It does not test persistent or cross-process recovery.

## Readouts

Write `w(t)` for the online vector after t updates. Initialize the following three independent averages at `w(0)`. The implementation uses one packed buffer per readout, with single-precision updates in parameter order. A deployed method needs only its own buffer. Keep an integer counter k of consumed vectors after initialization. Increment it before applying `m ← m + a(w − m)`.

| Method | Inputs after Initialization | Incoming Fraction |
| --- | --- | ---: |
| Triangle | Every successful update | `2/(k+2)` |
| Copy | Every 14th update | `2/(k+2)` |
| Mean | Every successful update | `1/(k+1)` |

Triangle gives input t weight proportional to t + 1 including the initial weight one. At a stop T the mean input time is exactly `2T/3` before rounding. Copy uses the corresponding weights through the last completed target boundary B. Its mean input time is `2B/3`. Report both the staleness `T−B` and the lower update traffic. Mean gives equal weight to all T + 1 inputs. The initial weight matters most at short horizons. Even when the mean times match, the spacing, age variance, correlation, and weight rounding can differ.

The [fixed reference](../lag/protocol.md#independent-inference-choices) knows T in advance. Give it the original 16 readouts on nine dates. To avoid a systematic timing shift, take the floors of `T(4+j)/12` for j from 0 to 8. Distribute enough unit increments to the largest integer remainders `T(4+j) mod 12` to reach a sum of `6T`, favoring smaller j on ties. Thus the simple uniform parameter average U also has mean input time `2T/3`, even between target copies. Keep the same double-precision accumulator and single-precision deployment as before. Include the final checkpoint, both exponential averages, and the last 2, 3, 5, and 7 means.

Use [prior independent development scores](../../../../measurements/samples.md) (`../instant/development.tsv`) for H14 under Huber. Take the first candidate within 1e−10 of the highest mean using the previous order. Transfer the 336-step choices to short stops and the 672-step choices to long stops. Select separately among the nine checkpoints (Point) and among all 16 choices (Best). Map their ranks onto the nine dates for the actual stop. This gives each control advance timing information. The old dates all lay on target boundaries. Rank transfer to a new phase may cost accuracy. No method uses a new validation label. Retain the three [training-only planners](../missing/README.md#controls) as descriptive references.

For precision attribution only, also accumulate Triangle with double-precision arithmetic, narrowing once for each prediction. Verify how often extra precision changes scores, greedy actions, or policy returns. Exclude it from selection and count its two additional batches and update costs separately.

## Paired Decision Rule

The full set of paired comparisons per task and stop consists of Triangle against U, Best, Point, the final checkpoint, and Mean, then Copy against Triangle, U, and Best. Use the 224 within-fit differences. Set absolute return differences at most 1e−10 to zero before every paired statistic. Keep the original greedy tie rule. Count losses at or below −0.025 and gains at or above 0.025 separately. Report specific failures, the worst change, the mean of the lowest twelve, the means of offsets 1 through 112 and 113 through 224, the overall mean and its sample standard deviation divided by the square root of 224, wins, ties, and declines. Measure optimal action regret, hit rate, ordering agreement, top gap error, stage-zero return, and deployment outside the observed actions. Score each policy by backward induction and verify it by forward occupancy.

These are screening decisions. A mean clears a margin when both consecutive half means exceed it and the full mean exceeds it by more than one standard error. Require at most two severe losses per comparison and stop. A task qualifies only if the corresponding conditions hold at **both** stops.

- Triangle must clear −0.0005 against U and Best to justify a larger test of a horizon-independent readout. Mark a separate gain if both clear +0.0005.
- Copy must clear −0.0005 against Triangle, U, and Best for a lower-traffic alternative.

Show mean and severe-count filters separately. Only a pass on both tasks merits a cross-task follow-up. Also count fits with a severe loss at either stop. These weak screens do not show significant gains or safety. A true 2% severe-loss rate can pass a single count filter with probability about 17%. Show approximate normal intervals for all 32 mean differences using two-sided Bonferroni adjustment at 5% total. Rare or skewed losses can make these approximations unreliable.

Report the same comparisons by phase, distinguishing boundaries from residues 1 through 13. These small, uneven groups only describe sensitivity. Never pool the two stops as independent replicates. A failed screen does not establish inferiority. No further sampling or unseen-state test belongs to this protocol.

## Accounting and Reproduction

Count realized distinct samples, optimizer rows, projection rows, copies, prediction calls, and the extra uninterrupted audit fits separately. Use no development set or extra model calls for online selection. Only the evaluator receives task laws. Time shared setup, training, copies, checkpoint recovery, each average, exports, prediction, and scoring. Record times in nanoseconds and report medians in microseconds and totals in milliseconds. For a deployed readout, count one vector read and write at initialization, then two reads and one write per update. Keep these logical bytes separate from allocator traffic, forecasting, the audit, and overall process memory.

Record source and worker digests, the protocol, and the random seed commitments before collection. Draw separate disjoint bases for replay, initialization, layout, mask, and interruption per task following the [previous commitment scheme](../lag/protocol.md#costs-and-reproduction). Use offsets 1 through 224. Require every observation, forecast, and copy count. On retained trajectories check the full recursion, all nine dates, forecasts, and online greedy backup decisions with a separate implementation. Stop on an unexplained mismatch. Keep data outside Git. No public API or default changes.
