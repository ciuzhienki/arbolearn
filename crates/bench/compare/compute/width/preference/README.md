# When Is a Past Game Worth Its Cost?

**Cue beat fixed Edge on mean payoff up to 13.63% history mismatch after tuning each policy for the same objective.** The [original study](../veto/README.md) used a shared cutoff of −0.10, giving a boundary of **14.05%**. Both estimates assume equal shares of Uniform and Edge play, the same mismatch probability in each population, and no charge for obtaining the history. In the Edge population alone, any positive mismatch rate increased the measured frequency of severe losses relative to fixed Edge at either shared cutoff.

This is a retrospective sensitivity analysis of the same synthetic Othello positions. The [registered tests](../veto/protocol.md) remain unchanged. The new comparisons have no independent confirmation. They estimate neither the prevalence of either population nor a causal effect of providing a history.

## How Did We Choose the Cutoffs?

Base keeps all proposals accepted after the first verification. Edge always simulates moves that prefer the border when available. Cue predicts Edge if both of the first two opportunities in the history chose a border move. Otherwise it uses Uniform. Both pay for four blocks of 1,024 moves per proposal. They keep the switch when its average payoff difference over complete pairs strictly exceeds the cutoff.

The original −0.10 balanced Uniform retention with a clear difference from Split on severe cases. The study used this same cutoff for fixed Edge. We reconsidered the original four values separately for Cue and Edge, maximizing the equally weighted mean gain across populations with ties going to the stricter cutoff. Only the **8,192 development pools** entered this calculation. We chose this objective after the original results were public. It assigns no penalty to severe losses.

The [development table](../../../../measurements/samples.md) (`pilot.tsv`) includes the 3,010 accepted switches across 2,810 active pools. Gains throughout are millionths of payoff per decision relative to keeping the original 32 visit action everywhere. Harm counts refer to pools with at least one retained switch whose expected payoff declines by at least 0.25. Possible harm includes certain harm and unresolved cases.

| Cutoff | Edge on Uniform | Edge on Edge | Edge Mean | Cue Mean | Certain / Possible Edge Harm for Fixed Edge |
| --- | ---: | ---: | ---: | ---: | ---: |
| −0.15 | 4,912.54 | 6,338.25 | 5,625.40 | 5,657.08 | 1 / 10 |
| −0.10 | 4,806.13 | 6,345.00 | 5,575.57 | 5,614.77 | 1 / 6 |
| −0.05 | 4,651.83 | 6,333.43 | 5,492.63 | 5,540.25 | 1 / 3 |
| 0 | 4,394.65 | 6,236.42 | 5,315.53 | 5,374.94 | 1 / 3 |

Both methods chose −0.15, the lowest cutoff tried. A lower cutoff might improve the mean further. These comparisons cover only the four choices on the grid. The pilot also includes Split, which divides the four blocks evenly, and `cue3`, which gives the predicted rule three blocks. The [original accounting](../veto/README.md#development-and-costs-before-testing) reports 24,657,920 pilot recheck moves and 144,422 history moves. The pilot used shorter audits. Keep its harm counts separate from the later panels below.

## What Changed on the Two Panels?

The [recorded effects](../../../../measurements/samples.md) (`effects.tsv`) cover 49,152 pools of eight positions, including pools without a switch. Each scenario uses all 393,216 positions. The mean uses the first 1,024 independent audit pairs per accepted proposal. Longer audits determine the harm classification. The suffix `_pilot` denotes the newly selected cutoff.

| Policy | Uniform Gain | Edge Gain | Edge Switches | Edge Pools with Switches | Certain / Possible Edge Harm |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base | 5,195.81 | 5,965.91 | 18,201 | 17,033 | 181 / 267 |
| Edge −0.10 | 4,980.76 | 6,432.51 | 15,719 | 14,813 | 12 / 23 |
| Cue −0.10 | 5,079.00 | 6,432.51 | 15,719 | 14,813 | 12 / 23 |
| Edge −0.15 | 5,080.22 | 6,369.22 | 16,662 | 15,667 | 17 / 35 |
| Cue −0.15 | 5,152.14 | 6,369.22 | 16,662 | 15,667 | 17 / 35 |

Cue gained 71.93 over fixed Edge on Uniform at −0.15 and 98.25 at −0.10. Under Edge the measured gains and harm counts tied at both cutoffs. At −0.10 the two policies took identical actions on every position under Edge. The three registered harm tests favored Cue over Uniform, Split, and Shuffle. They cannot identify any added value from history over fixed Edge in that population. A policy that vetoes everything can avoid adverse harm votes while forgoing every gain.

## Where Does the Preferred Policy Change?

Let `q` be the fraction of Edge pools. Within each population independently replace a pool's cue by the one from the opposite population on the same positions (Swap). Use probability `p_U` under Uniform and `p_E` under Edge. All accepted proposals, rechecks, and audits stay fixed. Flip instead toggles the prediction bit. The distinction matters because the paired histories agreed in 612 of 17,033 active pools.

Even without swaps, 611 Uniform histories and one Edge history predicted the wrong population. After swapping, the respective expected mistake counts are `611(1 − p_U) + 17,032 p_U` and `1 − p_E + 16,422 p_E`. With equal shares and a common probability `p`, the error rate is `r + p(1 − 2r)` for either model, where `r = 612 / 34,066`. Swapping 14.05% gives about 15.34% prediction errors. The two models need not change the same decisions.

The [boundaries](../../../../measurements/samples.md) (`boundaries.tsv`) give the four paired gain differences against each control. For any mixture use

```text
gain = (1 − q) [(1 − p_U) u_clean + p_U u_wrong]
     +      q  [(1 − p_E) e_clean + p_E e_wrong]
```

Here `clean` uses the actual history and `wrong` applies the named intervention. A positive value favors Cue before costs. For example, against Base the original Cue gives −116.80 and +466.60 under stable Uniform and Edge respectively. Swapping gives −215.05 and −134.58.

**The direction of mismatch matters.** With equal population shares, Cue beats fixed Edge under Swap when `71.93(1 − p_U) > 455.62 p_E` at −0.15 or `98.25(1 − p_U) > 601.17 p_E` at −0.10. At −0.15, swapping only 20% of Edge histories loses 9.60 on average even though just 10% of histories change source. Swapping only 28% of Uniform histories gains 25.89 over fixed Edge despite a higher overall mismatch rate of 14%.

The following limits assume `p_U = p_E`. Each comparison uses the same cutoff for both recheck policies.

| Cue Cutoff | Control | Edge Share at Stable Preference | Swap Limit at Equal Shares | Flip Limit at Equal Shares |
| --- | --- | ---: | ---: | ---: |
| −0.15 | Edge −0.15 | <100% | 13.63% | 13.17% |
| −0.10 | Edge −0.10 | <100% | 14.05% | 13.61% |
| −0.15 | Base | >9.77% | 68.17% | 65.87% |
| −0.10 | Base | >20.02% | 50.01% | 48.47% |

The limits use strict comparisons before rounding. A dash in the table file means no crossing. The local standard errors pair both rules and interventions within a pool. At a crossing, divide the standard error of the interpolated pool mean by the absolute slope. The Swap limits against fixed Edge have standard errors of 1.91 percentage points at −0.15 and 1.82 at −0.10. These estimates condition on the selected cutoffs and can be unstable when the slope is small. A tie on every pool at an endpoint gives zero empirical error and no guarantee outside the sample.

### How Does Mismatch Affect Severe Losses?

Under Edge, the expected counts over 49,152 pools interpolate between the observed history and Swap.

| Cutoff | Cue Certain | Cue Possible | Fixed Edge Certain / Possible |
| --- | ---: | ---: | ---: |
| −0.15 | `17 + 128 p_E` | `35 + 180 p_E` | 17 / 35 |
| −0.10 | `12 + 117 p_E` | `23 + 169 p_E` | 12 / 23 |

At either cutoff any positive `p_E` raises both Cue counts above fixed Edge. These rare event counts have no uncertainty intervals for the crossings. Rates among retained pools have different denominators. Errors concentrated on particular positions or chosen by an adversary would require new measurements.

### What If Only Fixed Edge Changes Its Cutoff?

As a stress test, hold Cue at −0.10 and move fixed Edge to −0.15. On Uniform the difference is −1.21, with +10.82 in panel A and −13.24 in B. Under Edge, Cue gains 63.29. At equal shares the gain is 31.04 and vanishes at **8.88%** common Swap probability or 8.60% for Flip. This comparison changes both the cutoff and the use of history. It cannot isolate the value of the cue.

The apparent 1.88% Edge share needed to beat this control at stable preference has a standard error of **18.63 percentage points**. Panel A favored Cue at every share and B required more than 15.95%. Base still beats Cue −0.10 below 20.02% Edge even before charging for rechecks. The different cutoffs also give Cue a head start on severe losses. Its certain count exceeds 17 at `p_E > 5 / 117` (4.27%), and its possible count exceeds 35 at `p_E > 12 / 169` (7.10%).

## What Does the Extra Work Buy?

All policies used 18,874,368 search visits, 19,175,646 model calls, and 472,731,616 initial verification moves. Each paid policy adds 74,551,296 recheck moves. The [original ledger](../../../../measurements/samples.md) (`../veto/work.tsv`) also charged each one 408,687 Uniform or 408,719 Edge history moves. Swap exchanged only the bit. With these matched charges, Cue and fixed Edge pay exactly the same moves. A deployed fixed policy could skip the history. The [effects table](../../../../measurements/samples.md) (`effects.tsv`) uses that saving and shows only extra moves.

At equal shares and stable preference, Cue uses 74,959,999 more moves than Base in expectation, a 15.86% increase over initial verification. Compared with fixed Edge skipping history, it uses 408,703 more moves. With linear costs, multiply the gain by 393,216 and divide by extra moves. The resulting price is in millionths of payoff per simulated move.

| Shared Cutoff | Cue Minus Base | Base Price Limit | Cue Minus Fixed Edge | Fixed Edge Price Limit |
| --- | ---: | ---: | ---: | ---: |
| −0.15 | 179.82 | 0.943 | 35.96 | 34.60 |
| −0.10 | 174.90 | 0.917 | 49.12 | 47.26 |

**Base sets the tighter price limit.** Between 0.943 and 34.60, Cue −0.15 beats fixed Edge −0.15 after costs but loses to Base. At −0.10 the corresponding interval runs from 0.917 to 47.26. In the separate stress test against Edge −0.15, Cue −0.10 still loses to Base between 0.917 and 29.86 even as it beats that fixed control. The study has no payoff estimate for reallocating the extra work to deeper Base search or for taking every extension without verification. These prices exclude offline audits, development, model latency, and any cost of supplying a real history.

### What Can an Incomplete Pair Hide?

Each block pays for its last partial pair but drops it from the score. Short pairs can enter the average more often. Suppose each pair independently costs one move with difference −1 or two moves with difference +1, equally often. The true mean is zero. With three moves per block the expected complete count is 15/8 and the expected sum is −3/8. Pooling many such blocks gives −0.20, below the −0.10 cutoff. The recheck score is a heuristic. Independent audit estimates still evaluate the actions actually retained.

For Cue −0.10, partial pairs used 1,435,707 Uniform moves and 1,699,025 Edge moves. As a diagnostic, allow each incomplete pair one hypothetical outcome anywhere from −2 to +2. On 4,835 Uniform and 4,763 Edge proposals out of 18,201 this envelope spans both decisions. The `pending` column counts incomplete pairs and `fragile` counts these proposals. Some extremes may be impossible given a played prefix. Completing a pair would cost extra moves. The calculation estimates neither missing outcomes nor a feasible improvement.

## Reproduce the Analysis

Use the same source revision as the [veto worker](../veto/source.sha256), Rust 2024, and Python 3.11 or later. Restore the [evidence records](../evidence/records.sha256) into `$e` and the [veto records](../veto/records.sha256) into `$v`. After the original archive checks, run from the repository root.

```sh
d=crates/bench/compare/compute/width/preference
python3 -BS "$d/test_preference.py"
python3 -BS "$d/review.py" --evidence "$e" --veto "$v"
```

The [pilot reader](pilot.py) uses the two evidence panels and their archived `trained.tsv` to recreate 206,001 bytes of jobs and 445,245 bytes of labels. The [worker](pilot.rs) reuses the public veto simulator to recover 175,869 bytes of probe results. The [three digests](pilot.sha256) match the original working files. They document a later check and provide no evidence about the original timing of the cutoff choice. The historical labels include an unused floating point control score. A different math library may change its last bits and fail exact verification.

The [analysis](review.py) reads only `a.txt.gz` and `b.txt.gz` from the veto records. It checks the original aggregate gains, counts, and recheck costs, then verifies all three new tables byte for byte. Use `--out` with a separate directory to write new copies.
