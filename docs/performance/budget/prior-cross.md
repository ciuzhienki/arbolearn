# What Changes When Search and the Prior Share More Observations?

**Refreshing the prior after pooling helped some policies and harmed others.** It prevented 100 losses from extra visits across the two grids and introduced 92. The direction reversed between panels on each grid. No single choice of prior won on both panels at both budgets across tasks.

The [protocol](prior-cross-protocol.md) specifies the four combinations of search model and prior. Both use the same critic fitted on stream B. A uses the first stream alone for transitions. AB pools both. We crossed these dynamics with the two possible sources of the prior. This gives a comparison at fixed dynamics even when search uses A. Every fit produced eight complete policies before evaluation under the true dynamics.

## Look at Each End of the Budget Change

The table compares priors from AB and A **while searching under AB**. Each entry averages 256 paired fits. Positive score changes indicate higher expected return. A loss occurs when the 128-visit policy scores below the eight-visit policy. Removed and added count transitions into and out of this condition.

| Panel | Task | Score Change at 8 | Score Change at 128 | Removed | Added |
| ---: | --- | ---: | ---: | ---: | ---: |
| 8990 | Lake | −0.000003 | −0.000178 | 12 | 9 |
| 8991 | Lake | +0.001430 | +0.000271 | 5 | 10 |
| 8990 | Cliff | +0.001456 | +0.002432 | 48 | 31 |
| 8991 | Cliff | +0.001545 | +0.001381 | 35 | 42 |
| 8990 | Contracts | 0 | 0 | 0 | 0 |
| 8991 | Contracts | 0 | 0 | 0 | 0 |

On cliff panel 8991 both scores increased on average. The short search gained more, and the count of losses rose. Mean loss R also rose from 0.004027 to 0.004093. Panel 8990 had the opposite movement in R, from 0.004081 to 0.003667. Contracts is a negative control. Its priors, actions, work, and scores agreed exactly across prior sources at fixed dynamics. The search model itself still mattered on this task.

Lake seed **8990160** illustrates the problem. Refreshing the prior left every 128-visit action unchanged on both models. Under A it increased the eight-visit score from 0.04927 to 0.05927. This created a loss against an unchanged long score of 0.04927. Under AB it reduced the short score from 0.06187 to 0.05523. That removed a loss against the unchanged long score of 0.05769. Counting only removed losses would reward a weaker short search.

## Separate the Interaction from the Scores

G is the return at 128 visits minus the return at eight. The interaction I is the effect of refreshing the prior on G under AB minus the same effect under A. A positive I can coincide with a lower final score. The [paired effects](../../../crates/bench/measurements/samples.md) (`data/prior-cross-effects.csv`) include the individual changes at both budgets, standard errors, signs, and a leave-one-out check.

| Panel | Task | Change in G under A | Change in G under AB | Mean I | Median I | Paired SE of I |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 8990 | Lake | −0.000489 | −0.000174 | +0.000314 | 0 | 0.000833 |
| 8991 | Lake | −0.002616 | −0.001158 | +0.001458 | +0.000008 | 0.000875 |
| 8990 | Cliff | +0.147074 | +0.000976 | −0.146098 | +0.003477 | 0.088439 |
| 8991 | Cliff | −0.109235 | −0.000164 | +0.109071 | +0.002580 | 0.179753 |
| 8990 | Contracts | 0 | 0 | 0 | 0 | 0 |
| 8991 | Contracts | 0 | 0 | 0 | 0 | 0 |

Cliff seeds **8990141** and **8991065** explain why both endpoints matter. With A for both dynamics and priors, the first fell from −9.97 to −25.77. Changing either component alone brought both scores back above −10. The second improved from −129.66 to −92.47. Changing either component alone also put both scores above −10, leaving much less room for apparent improvement. Dropping 8991065 would change mean I on panel 8991 from +0.1091 to −0.0363. We retained it. This sensitivity check is descriptive.

The [regression tests](../../../examples/budget/pooled/priors.rs) replay all three cases. For 8990141, A missed the risk of falling on a downward move from state 25. Replacing just that move with up accounts for over 15 points of the loss. For 8991065 both baseline policies moved right from the start. The long policy revisited the start less, but both repeated the risky action. Replacing it with left preserves the distribution over successor states while avoiding the fall. That single change recovers over 75 points at each budget.

## Reproduce the Comparison

Follow the [commands and field definitions](prior-cross-protocol.md). The [1,536 original fits](../../../crates/bench/measurements/index.md#budget-prior-cross) preserve the 42 fields after the row prefix. The [24 cell summaries](../../../crates/bench/measurements/samples.md) (`data/prior-cross-summary.csv`) give mean scores, G, R, severity among losses, the worst case, and actual work. In this experiment R is the loss in one cell. The earlier [support study](support.md) used R for the reduction in loss between two cells.

The same 512 seed labels occur on three tasks. Each panel and task has 256 fits. Pair all eight policies within a fit. Counts across tasks summarize events without pooling them for inference. Across the eight searches per fit we used 3,276,800 observations, 200,704 initial rows, and 12,990,135 recurrent rows. Two independent invocations reproduced every output byte. After removing the row prefixes the previous pooling and support runs also reproduced their archived files exactly.

This experiment holds the critic and calibration fixed. The prior can change selection throughout the tree. The results cannot isolate root selection or establish a default for other models. Keep the two absolute scores, the loss rate, and loss severity together when evaluating a search change.
