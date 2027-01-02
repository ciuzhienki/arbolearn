# Correcting Chance Estimates Helped Short Searches More

**Centering chance rewards improved eight-visit play in all four grid panels.** At 128 visits its mean effect was between −0.00067 and +0.00018. As a result, increasing the budget hurt 660 of 1024 grid fits after centering, up from 453. The correction prevented 38 losses and introduced 245. Every grid panel failed the [advance screen](protocol.md#paired-endpoints). Keep centering optional.

## Compare Both Ends of the Budget Change

Each row pairs 256 new fits. One observation stream supplied the transition model, another supplied the state predictions, and their pooled model supplied the common prior. We changed the simulated rewards so each outcome's first backup matched the model's full expectation. The planner still had to estimate the continuation from a subset of outcomes. The [protocol](protocol.md) freezes complete policies before scoring them under the true dynamics.

J is expected discounted return from reset. Gain G = J128 − J8 and downside L = max(0, −G) use both search budgets within a fit. Each difference below takes centered minus original for the **actual search recommendation**. SE measures paired variation across fits, including ties. An event requires L above 1e−9.

| Task | Panel | ΔJ8 ± SE | ΔJ128 ± SE | ΔG ± SE | ΔL ± SE | Events (Before → After) |
|---|---:|---:|---:|---:|---:|---:|
| Lake | 9400 | +0.008017 ± 0.000649 | −0.000665 ± 0.000321 | −0.008682 ± 0.000745 | +0.002850 ± 0.000447 | 41 → 97 |
| Lake | 9401 | +0.007737 ± 0.000610 | +0.000172 ± 0.000371 | −0.007565 ± 0.000712 | +0.002198 ± 0.000348 | 42 → 83 |
| Cliff | 9400 | +0.005717 ± 0.000336 | −0.000534 ± 0.000228 | −0.006251 ± 0.000400 | +0.005176 ± 0.000343 | 187 → 240 |
| Cliff | 9401 | +0.005553 ± 0.000358 | −0.000426 ± 0.000221 | −0.005979 ± 0.000426 | +0.004824 ± 0.000367 | 183 → 240 |

On Lake the original search gained 0.00549 and 0.00598 on average with more visits. After centering, the corresponding changes were −0.00319 and −0.00159. Cliff already lost on average with more visits. Every panel's increase in mean downside remained positive after any single fit was omitted.

On **Lake 9400149**, centering raised J8 from 0.02411 to 0.06383. At 128 visits it changed only state 4, from action 0 to 2. This restored the original short policy and dropped J128 from 0.03938 to 0.02411. Both changes contributed to the largest centered loss on Lake.

## Separate the Fixed Estimate from the New Allocation

First choose the highest visited Q on each original tree. Subtract the [chance term](protocol.md#what-the-fixed-replay-changes) from each Q and choose again on exactly those visits. This gives the **direct** change. Choosing by Q on the new centered tree gives the further **allocation** change. Finally measure the change in the difference between actual play and Q ranking. This **readout** term includes the effect of [prioritizing completed visits](../../../../src/search/_root/_play.rs) and resolving ties. The three columns add to ΔL above up to rounding. Their errors can be highly correlated.

| Task | Panel | Direct ± SE | Allocation ± SE | Readout ± SE |
|---|---:|---:|---:|---:|
| Lake | 9400 | +0.002180 ± 0.000418 | +0.000130 ± 0.000224 | +0.000539 ± 0.000512 |
| Lake | 9401 | +0.002737 ± 0.000377 | +0.000113 ± 0.000168 | −0.000652 ± 0.000437 |
| Cliff | 9400 | +0.183483 ± 0.164975 | −0.020604 ± 0.020641 | −0.157703 ± 0.166339 |
| Cliff | 9401 | +0.008591 ± 0.000478 | −0.000320 ± 0.000165 | −0.003447 ± 0.000538 |

At eight visits the fixed correction changed 3461 decisions across all states. Rerunning centered search changed **zero** further Q choices. At 128 visits the corresponding counts were 927 and 970. Matching choices alone cannot establish that the visits matched. On Lake, the direct correction raised mean J8 under Q by 0.01322 and 0.01360, well above its J128 effects of 0.00101 and 0.00065.

On **Cliff 9400033**, the fixed correction raised the short Q policy from −144.65 to −92.47 while the long Q policy stayed near −134.65. This alone introduced a downside of 42.18. Both Q policies started with action 0. Actual play started with action 3 at both budgets and stayed near −9.97 in all four comparisons. Large changes in diagnostic rankings can cancel in the final recommendation.

The [follow-up on visit counts](leaders.md) separates the restriction to actions tied for most visits from the final ranking of those actions. It also checks how much of the short policy's improvement each long policy kept.

## Reproduction and Checks

The [commands](protocol.md#work-and-reproduction) reproduce the [fit index](../../../../crates/bench/measurements/index.md#budget-chance-cross), [paired summaries](../../../../crates/bench/measurements/samples.md) (`summary.csv`) and [work counts](../../../../crates/bench/measurements/samples.md) (`work.csv`). The index stores all ten scores per fit and the checksum of the two original CSV rows in budget order, each ending in LF. In the summary, negative and positive counts for the total event change give losses prevented and introduced respectively.

The 512 Contracts fits have no chance nodes. Centering preserved all choices and work, including 17 and 23 actual budget losses in the two panels. Across all tasks, the largest replay residual was 2.84e−14 and the largest remaining absolute chance term after centering was 1.70e−17.

The experiments used 3,276,800 fitting observations and 614,400 pilot observations. Centering processed 294,424 chance slots. Each arm used 50,176 initial rows and 3,411,968 visits. The original and centered arms required 3,246,343 and 3,246,187 recurrent rows respectively. The diagnostic replay added no model calls.
