# Evidence for Search Decisions

The [architecture guide](architecture.md#tasks-and-interface) maps tasks to interfaces. Implementation status alone cannot tell us which rule to choose. This report separates exact checks, measurements on held-out positions and questions that need training or a clock. The [register](open-questions.md) tracks follow-up work.

## What We Tested

The [follow-up checks](../archives/research/experiments-adaptive.md) ran on ARM64 and [HW6](../crates/bench/measurements/hardware.md). They cover [candidate width](#when-to-adapt-the-candidate-count), [restarts](#restarting-a-search), [terminal decisions](#a-counterexample-to-stopping-on-a-frozen-score), [index penalties](#confidence-penalties-and-index-rules), [simultaneous games](design/sampled.md#private-signals-and-random-matrices), and [device schedules](performance.md#halving-schedule-on-hw6). The original experiments below used a different host.

We ran the [paired experiment](../src/search/_experiments/_design.rs) in a release build on x86-64 Linux. The [recorded outputs](../archives/research/experiments-design.md) include all contrasts and tool versions. The primary measurements are decisions, regret, and requests to the evaluator. None depends on CPU speed. We repeated the run with affinity restricted to four logical CPUs. Every reported measurement matched the run using up to 12 workers.

```sh
cargo test --release --lib -- --include-ignored --nocapture --test-threads=1 the_solver_agrees_with_full_minimax halving_can_reverse regularized_policy_has experiment_design
taskset -c 0-3 cargo test --release --lib experiment_design -- --ignored --nocapture
```

- The [solver](../src/_testing/endgame.rs) generated random reachable Othello endgames. We kept positions with at least two placements and distinct optimal and suboptimal returns. We checked that positions were unique within each set. We verified both win/draw/loss and final disc difference against exhaustive minimax at eight empties, including positions losing by multiple discs. Disc scores use the full interval `[-64, 64]`.
- The first 1,600 positions have ten empty squares, generator seed 7301. A second 1,600 with eleven empties and seed 8301 test the main findings at another depth. The margin test uses 1,200 positions with nine empties and seed 7302. Each position gets its own index as search seed. Each rollout stream starts from that index XOR `0x5eed`. Alternative settings see the same positions and seeds, though the states evaluated diverge.
- Unless stated otherwise, the control uses keys, catch-up, halving with up to 16 candidates, no root noise, tracking below the root, the standardized transform, no proofs, and one visit per step. The static evaluator uses mobility, corners, and discs with a sharp prior. The random evaluator plays one uniform game to termination and uses flat priors. A hit means any move attaining the exact maximum. Regret is that maximum minus the exact return of the chosen move.
- We count each position once per pair and use a two-sided exact sign test on discordant hits. Intervals are approximate 95% paired differences in percentage points, computed from the standard error of the signed hit differences. We report raw p-values. As a conservative check across the 37 printed comparisons, `0.05 / 37 ≈ 0.00135`. This is an exploratory study. We selected follow-ups after seeing earlier results. Small differences and non-significant tests cannot establish equivalence.

## Interior Selection and Unvisited Actions

Each cell gives optimal moves out of 1,600 at 256 visits. All rules here use **the same halving root**. Changing the root as well answers a different question.

| Interior Rule | Static, 10 Empty | Static, 11 Empty | Random, 10 Empty | Random, 11 Empty |
|---|---:|---:|---:|---:|
| Tracking | 1,322 | 1,332 | 1,316 | 1,299 |
| PUCT with reduction | 1,303 | 1,333 | 1,370 | 1,353 |
| PUCT with conditional completion | 1,300 | 1,333 | N/A | N/A |
| PUCT with mixed completion | 1,287 | 1,321 | N/A | N/A |
| Regularized sampling with mixed completion | 1,246 | 1,302 | N/A | N/A |

With random playouts, switching only the interior to PUCT added 54 hits on each set. The differences were +3.38 ± 1.85 and +3.38 ± 1.98 points (`p = 0.00045` and `0.00102`). With the static evaluator they were −1.19 ± 1.22 and +0.06 ± 1.17 points. Try `Interior::Puct { c: 1.25, fpu: 0.2, loss: None }` for a rollout evaluator below a halving root. Keep both rules available given the variation across sets below.

For conditional completion, let `U` be the raw evaluation, `P` the prior mass of visited actions and `S` their prior-weighted sum of Q values. Give the conditional estimate weight `1 - P` and the mixed value weight `P`. The result `clamp(U - S + P v_mix, -1, 1)` avoids dividing by a vanishing mass. This choice of shrinkage gave no clear gain over the usual reduction. Other shrinkage functions remain untested.

We also sampled from the reverse-KL policy of [Grill et al.](https://proceedings.mlr.press/v119/grill20a.html) [@grill2020monte, equations 4 and 8]. Below the root, set `λ = 1.25 sqrt(N) / (N + K)` for `N` outgoing visits and `K` moves. At zero visits use the prior. Otherwise solve for `α` so that `λ p / (α - Q)` sums to one. We verified normalization and equal marginals. This variant lost 57 and 31 hits against standard PUCT (`p < 0.001` both times). Against the mixed-completion control the raw gaps shrink to 41 and 19. The comparison with standard PUCT changes both completion and selection.

### Replication and Regularized Tracking

On ARM64, the original 4,400-position experiment reproduced the main results above and below. We then used two new sets of 1,600 positions at 256 visits with seeds 9301 and 9302. We held the root fixed and compared the same regularized policy under two rules. Sampling draws an action from the policy. Tracking chooses the largest difference between desired and actual counts. Both use mixed completion. The two PUCT rows isolate the first-play reduction at fixed exploration strength 1.25.

| Interior Rule | Static, 10 Empty | Static, 11 Empty | Random, 10 Empty | Random, 11 Empty |
|---|---:|---:|---:|---:|
| PUCT with reduction 0.2 | 1,289 | 1,291 | 1,359 | 1,302 |
| PUCT without reduction | 1,284 | 1,285 | 1,359 | 1,334 |
| Default tracking | 1,304 | 1,302 | 1,344 | 1,314 |
| Regularized sampling | 1,247 | 1,254 | 1,351 | 1,308 |
| Regularized tracking | 1,276 | 1,279 | 1,360 | 1,323 |

With static evaluation, tracking recovered 29 and 25 hits over regularized sampling. It still trailed default tracking on both sets. With random playouts, the earlier 54-hit advantage of PUCT over default tracking fell to +15 and −12. Removing the reduction won 32 hits on one rollout set and broke even on the other. Keep the regularized rules experimental. These data give little reason to require a tuned reduction for every evaluator or to change the default.

## Catch-Up at Transpositions

When an edge reaches a shared child with more visits, the edge can absorb visits without descending [@katago-graphsearch]. We disabled only this shortcut. Both variants retain the same keys, graph backup, and evaluator cache. Each entry gives **hits out of 1,600 / mean evaluations**, including the root.

| Evaluator and Empties | Catch-Up, 256 Visits | Disabled, 256 Visits | Disabled, Similar Evaluation Count |
|---|---:|---:|---:|
| Static, 10 | 1,322 / 223.67 | 1,324 / 246.18 | N/A |
| Static, 11 | 1,332 / 226.23 | 1,346 / 251.64 | 1,336 / 229.92 |
| Random, 10 | 1,316 / 243.25 | 1,320 / 251.69 | N/A |
| Random, 11 | 1,299 / 248.22 | 1,325 / 255.14 | 1,327 / 246.30 |

The shortcut saved 2.7--10.1% of evaluations. With eleven empties, disabling it improved accuracy by 0.88 ± 0.73 and 1.62 ± 1.44 points at fixed visits. In a follow-up we used the ratio of average costs at ten empties to give the disabled variant 233 static or 247 random visits at eleven empties. Its advantages became 0.25 ± 0.76 and 1.75 ± 1.57 points. The latter comparison had 96 gains and 68 losses (`p = 0.035`). The adjustment only approximates equal mean cost. It does not match cost per position or elapsed time. Keep catch-up for its evaluation savings. The evidence leaves a possible loss in accuracy.

## Score Utilities and Training Targets

The solver maximizes disc margin. Both transforms use a random playout in raw discs, without retuning. Root noise stays off. The last three columns give mean exact regret in discs for the played move and the expected regret of sampling each policy. The latter sums over **all** legal actions using their exact returns.

| Visits | Transform | Hits / 1,200 | Evaluations | Played | Visit Weights | Improved Policy |
|---|---|---:|---:|---:|---:|---:|
| 64 | Standardized | 726 | 64.34 | 3.30 | 8.52 | 4.47 |
| 64 | Gumbel | 639 | 59.92 | 4.28 | 8.57 | 5.18 |
| 256 | Standardized | 837 | 216.73 | 1.86 | 7.86 | 2.24 |
| 256 | Gumbel | 675 | 135.17 | 3.81 | 8.13 | 3.94 |

Standardization gained 7.25 ± 2.94 points at 64 visits and 13.50 ± 3.20 at 256 (`p < 0.00001` for both). The hit differences with win/draw/loss playouts at 256 were +8.94 and +8.88 points. Under the sharp evaluator with ten empties the difference was −0.69 ± 1.44 points. Standardization requested many more evaluations on score games. These findings support the default at fixed visits. They do not establish superiority under a clock or invariance to changing the objective.

### Training on Search Policies

First, the [two-feature student](../src/search/_experiments/_learning.rs) learned from 1,600 Othello positions with eight empty squares. On 800 disjoint positions, uniform play lost 0.9495 in expected win/draw/loss utility. The table gives exact expected loss under each fitted distribution. Each pair of targets comes from the same searches with root noise.

| Teacher Visits | Standardized Improved | Standardized Visits | Gumbel Improved | Gumbel Visits |
|---|---:|---:|---:|---:|
| 16 | 0.9000 | 0.9326 | 0.8885 | 0.9275 |
| 128 | 0.8183 | 0.9150 | 0.8454 | 0.9130 |

Next we [trained neural policies on HW6](design/accelerator.md#run-on-modal). A teacher learned optimal move masks on 744 positions with 14 empty squares. For each transform, we searched these positions for 128 visits with the same Gumbel draws and fitted two new networks from identical initial weights. All five fits used 6,643 solved child labels for the value head, 64 channels, two residual blocks, and 139 optimizer steps. We scored each network on 256 disjoint roots by greedy play and by the same 128-visit standardized search with root noise off. Loss is mean exact win/draw/loss regret for the chosen move.

| Training Target | Greedy Hits | Greedy Loss | Search Hits | Search Loss |
|---|---:|---:|---:|---:|
| Teacher, exact mask | 170 | 0.594 | 174 | 0.535 |
| Standardized improved | 166 | 0.594 | 185 | 0.473 |
| Standardized visits | 163 | 0.609 | 188 | 0.430 |
| Gumbel improved | 157 | 0.648 | 175 | 0.527 |
| Gumbel visits | 161 | 0.629 | 180 | 0.488 |

Improved targets reduced the two-feature student's sampling loss in all four comparisons. For the network, the sign of the three-hit difference under standardization reversed after search. We therefore repeated the experiment with a freshly fitted teacher and **five paired student initializations** (seeds 2026--2030). All twenty students shared the split, batches, and child value labels. The teacher hit 168 moves directly and 181 with search. The following means give equal weight to each initialization.

| Training Target | Greedy Hits / 256 | Greedy Loss | Search Hits / 256 | Search Loss |
|---|---:|---:|---:|---:|
| Standardized improved | 168.0 | 0.584 | 183.4 | 0.479 |
| Standardized visits | 163.6 | 0.604 | 182.6 | 0.469 |
| Gumbel improved | 161.2 | 0.627 | 181.0 | 0.492 |
| Gumbel visits | 162.2 | 0.626 | 181.6 | 0.482 |

With standardization the improved target won all five greedy comparisons and two of five after search. After search, the hit count and mean loss favor different targets. A loss can be one or two units per mistake. These [repeated fits](../archives/research/experiments-followup.md#paired-student-initializations) measure sensitivity to student initialization under one teacher. The same 256 test positions recur throughout. The value labels still come from a solver. Repeated self-play training remains a separate experiment.

A [Rust follow-up](performance/distill.md) varies teacher and student budgets independently and exchanges priors and values between students. It also repeats the comparison on eight new splits. The [paired training runs](performance/training.md) compare the numerical results of Burn and JAX on the same optimization steps.

In [two more fits](performance/training.md#trace-the-lost-games) on 14-empty positions the solver checked all holdout actions. Increasing the search budget made the solved outcome worse 87 times. Replacing the value head with exact evaluations recovered at least the old outcome in all 87 cases. Flattening only the priors did so 21 times. The [depth sweep](performance/training.md#separate-depth-from-visits) holds the evaluator and allocation rule fixed.

## Root Decisions and Packets

The following tests use the ten-empty set. The two columns give hits out of 1,600. Only the indicated setting changed.

| Setting | Static | Random |
|---|---:|---:|
| Control at 16 visits | 1,212 | 995 |
| Cap candidates at 5 instead of 16 | 1,203 | 956 |
| Draw Gumbel noise at 16 visits | 1,175 | 897 |
| Control at 256 visits | 1,322 | 1,316 |
| Draw Gumbel noise at 256 visits | 1,327 | 1,290 |
| Request packets of eight at 256 visits | 1,322 | 1,348 |
| Halve for 128, then track for 128 | 1,305 | 1,362 |
| Halve for 128, then halve for 128 more | 1,311 | 1,358 |

- The largest `m` satisfying `m ceil(log2 m) ≤ 16` is five. It restricted 1,291 positions. With flat priors and noise off, this selects a fixed prefix. At 256 visits both candidate caps cover every move here. The wider experiment below separates the cost of dropping moves from the cost of evaluating them.
- Root noise serves self-play exploration [@danihelka2022policy]. With estimated values and a short budget, adding noise cost immediate hits. This test measures neither learning nor the theorem about correct values.
- Both continuations retain statistics. On the eleven-empty set, tracking after halving gained 24 hits under random playouts (`p = 0.116`). The ten-empty gain weakened. Neither experiment addresses inherited quotas after a move or a time limit. [Anytime sequential halving](https://arxiv.org/abs/2411.07171) [@sagers2024anytime] is a relevant further comparison under a clock.
- The packet experiment resolves requests in reverse order. The static evaluator gained 29 hits and lost 29, leaving the total unchanged. The 136 gains and 104 losses with playouts give `p = 0.045`. This checks accuracy at the current cap. Device idle time and speculative child expansion still need independent tests.

### Wide Roots and Simple Regret

The [exact tests](../src/search/_experiments/_bandits.rs) compared halving with the single action selected from the same draw over 1,280 combinations of seed, transform, budget, and packet size. None lowered the exact return. With equal priors, one best action among 64 and ties resolved in a fixed order, the default cap found 16 winners as we moved the best action through all 64 slots. No scoring rule can recover an excluded winner.

For noisy rewards we randomized the winner's slot and used the [same per-arm draws](verification.md#root-experiments) across policies. Each cell counts optimal decisions out of 1,024 seeds. The best mean is 0.75 and the rest are 0.5, so simple regret equals 0.25 times the miss rate. The budget rule above gives caps of 5, 16, and 42. The last column admits as many arms as visits allow. Root noise is off.

| Arms | Visits | Cap 16 | Budget Rule | PUCT | UCT | Up to Budget |
|---|---:|---:|---:|---:|---:|---:|
| 8 | 16 | 355 | 281 | 341 | 257 | 355 |
| 8 | 64 | 620 | 620 | 635 | 592 | 620 |
| 8 | 256 | 949 | 949 | 993 | 973 | 949 |
| 64 | 16 | 20 | 31 | 27 | 11 | 20 |
| 64 | 64 | 84 | 84 | 55 | 11 | 20 |
| 64 | 256 | 183 | 269 | 303 | 100 | 348 |

At 64 visits on 64 arms, admitting every action leaves just one sample each. Relative to the default, it fixed six misses and lost 70 hits. At 256 visits it fixed 245 misses and lost 80 hits. Keep the default for general use. On wide roots with a weak prior and enough visits to sample each candidate again, compare larger candidate sets. Neither alternative cap won across widths and budgets.

### When to Adapt the Candidate Count

`Spec::adaptive(budget)` and JAX `candidates=None` select the largest integer `m` for which `m ceil(log2 m) ≤ budget`. A wider cap admits more challengers but gives each less evidence. We measured both effects on another 1,024 seeds (1024--2047) with 64 arms. In the two weighted conditions, eight arms each have eight times the prior weight of any other arm. The winning slot varies uniformly within the named group. Each cell counts hits at 256 visits. The alternatives use exactly the same reward streams.

| Location of Winner | Root Draw | Cap 16 | Adaptive Cap 42 | All 64 |
|---|---|---:|---:|---:|
| Anywhere, flat prior | Off | 195 | 269 | 342 |
| Among the eight favored | Off | 937 | 767 | 757 |
| Among the other 56 | Off | 29 | 95 | 125 |
| Anywhere, flat prior | On | 139 | 137 | 148 |
| Among the eight favored | On | 461 | 403 | 421 |
| Among the other 56 | On | 81 | 90 | 89 |

The two weighted rows have the same prior entropy but favor different widths. The default remains 16. For a weak prior on a wide root, compare the adaptive cap on representative positions. At 16 visits the adaptive cap shrinks to five. In two further sets of 1,600 Othello positions, it changed rollout hits by −21 and +20, static hits by −2 and +1. The [full tables](../archives/research/experiments-adaptive.md) include the intermediate budget. The experiment measures simple regret, the objective studied by [Zhao et al.](https://proceedings.mlr.press/v202/zhao23g.html), under our finite budgets and prior distributions.

### Restarting a Search

We used the same two Othello sets with ten and eleven empty squares (seeds 11301 and 11302). Each row gives optimal moves out of 1,600. The control spends the entire budget in one call. The other three searches spend half first and keep the statistics at the same position. **Credit** reopens all candidates, counting the first half toward a full schedule. **Restart** runs a new half-budget halving schedule. **Track** uses the interior tracker for the second half. All runs disable root noise.

| Empty | Evaluation | Total Visits | Control | Credit | Restart | Track |
|---:|---|---:|---:|---:|---:|---:|
| 10 | Rollout | 64 | 1,189 | 1,210 | 1,206 | 1,203 |
| 10 | Rollout | 256 | 1,333 | 1,352 | 1,360 | 1,349 |
| 10 | Static | 64 | 1,247 | 1,241 | 1,239 | 1,233 |
| 10 | Static | 256 | 1,309 | 1,307 | 1,306 | 1,310 |
| 11 | Rollout | 64 | 1,167 | 1,179 | 1,179 | 1,188 |
| 11 | Rollout | 256 | 1,341 | 1,347 | 1,339 | 1,337 |
| 11 | Static | 64 | 1,300 | 1,294 | 1,292 | 1,289 |
| 11 | Static | 256 | 1,339 | 1,353 | 1,346 | 1,348 |

Credit gained 6--21 hits under rollouts and lost hits in three static comparisons. The smallest two-sided sign-test p-value against the control was 0.049 across 24 comparisons, before any adjustment. We keep credit experimental. Reusing a child after playing a move can produce a different distribution of counts.

### Halving after a Move

The [paired replay](../src/search/_experiments/_after_move.rs) starts with 4,096 uniformly sampled game prefixes for each of two seeds. At eleven empty squares, a search with 256 visits, single requests, and no root draws plays a move. We call `advance` and solve every reply. We retain only decisions with at least two legal placements whose win, draw, or loss values differ. The first search never sees these labels. Each evaluation method can choose a different initial move, so comparisons are paired **within** each row.

The retained roots already had 76 to 127 edge visits, with a median of 85 in every panel. At the next decision, each continuation receives the same additional budget, with or without fresh Gumbel draws. Every legal move is a candidate. The same seed starts each continuation. Independent draws for the two turns keep the rollout stream for the second turn separate.

- **Keep** retains statistics. Both halving quotas and the final ranking count only the new visits.
- **Both** credits old visits in the schedule and in the ranking. The experimental schedule starts at the inherited counts with a budget of old plus new visits.
- **Rank** changes only the final ranking of Keep to use all visits. **Quota** uses the schedule of Both but ranks by new visits. These two checks separate the effects of allocating visits and choosing a move.
- **Reset** retains the graph and its evaluations while clearing statistics. **Fresh** starts from the board alone and also evaluates the root.

Entries count optimal replies. The repeat on seed 89 followed the comparison on seed 73. The test checks every extra visit and rejects duplicate boards within a panel.

| Seed | Evaluation | Positions | New | Draw | Keep | Both | Rank | Quota | Reset | Fresh |
| ---: | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 73 | Static | 1300 | 64 | Off | 953 | 847 | 828 | 854 | 892 | 892 |
| 73 | Static | 1300 | 64 | On | 937 | 841 | 828 | 828 | 876 | 876 |
| 73 | Static | 1300 | 256 | Off | 1017 | 1019 | 850 | 924 | 980 | 980 |
| 73 | Static | 1300 | 256 | On | 1011 | 990 | 845 | 883 | 973 | 973 |
| 73 | Rollout | 1294 | 64 | Off | 970 | 786 | 776 | 834 | 843 | 879 |
| 73 | Rollout | 1294 | 64 | On | 922 | 782 | 774 | 817 | 780 | 815 |
| 73 | Rollout | 1294 | 256 | Off | 1014 | 1026 | 849 | 933 | 993 | 1016 |
| 73 | Rollout | 1294 | 256 | On | 989 | 1007 | 839 | 898 | 967 | 961 |
| 89 | Static | 1287 | 64 | Off | 952 | 883 | 865 | 813 | 903 | 903 |
| 89 | Static | 1287 | 64 | On | 946 | 880 | 867 | 806 | 905 | 905 |
| 89 | Static | 1287 | 256 | Off | 1020 | 1033 | 879 | 865 | 996 | 996 |
| 89 | Static | 1287 | 256 | On | 1025 | 1033 | 882 | 869 | 991 | 991 |
| 89 | Rollout | 1215 | 64 | Off | 892 | 771 | 745 | 759 | 790 | 811 |
| 89 | Rollout | 1215 | 64 | On | 860 | 757 | 737 | 729 | 723 | 740 |
| 89 | Rollout | 1215 | 256 | Off | 983 | 966 | 828 | 833 | 941 | 953 |
| 89 | Rollout | 1215 | 256 | On | 940 | 920 | 806 | 810 | 874 | 894 |

At 64 additional visits, crediting old visits in both places cost 5.1 to 14.2 percentage points across the eight comparisons. Without draws it gained 35 and lost 141 hits on the first static panel, then gained 35 and lost 104 on the repeat. Under rollouts the corresponding counts were 70 and 254, then 88 and 209. All eight two-sided sign tests gave `p < 0.000001`. At 256 new visits the effect ranged from −1.65 to +1.39 points and changed direction across seeds. Neither partial credit rule beat Keep in any row.

Reset used 51% to 59% fewer new evaluations than Fresh at 64 visits and 26% to 34% fewer at 256. It matched the static hit counts in every row. With rollouts, a cached prediction also reuses a random sample and a fresh root consumes a draw. Keep beat Reset in every row at the same additional budget, at the cost of more evaluations. These comparisons measure neither equal elapsed time nor equal inference cost.

The [search settings](design/interface.md#one-search) specify how `Reset`, `Keep`, and `Extend` treat inherited visits. The paired experiment leaves proof bounds off to spend the full visit budget.

### A Counterexample to Stopping on a Frozen Score

Two terminal moves have fixed Q values 0 and 1. Give the former a log-prior advantage of 6 and turn draws off. At one visit each the Gumbel value bonus is 5.1, so the first move wins. At 32 each the bonus reaches 8.2, so the second wins. Both utilities were known throughout. The [regression test](../src/search/_stop_tests.rs) continues past the reversal to confirm that the certified move agrees with full search.

The first version of the [halving certificate](design/root.md#stopping) handled a sole original candidate or two eligible terminal finalists. It projected the exact common quota and tie order. In the [original run](../archives/research/experiments-adaptive.md), 1,201 of 2,016 cases stopped early with all moves matching. This skipped 45,662 of 69,696 visits (65.5%). These synthetic terminal visits need no network calls. See the [extended certificate](#algorithm-catalogue-checks) for the rerun and an evaluation count with unresolved rivals. Leave the option off when targets, counts, or future reuse matter.

## Confidence Penalties and Index Rules

We ran the [paired index probe](../crates/bench/compare/src/probe/sharp.rs) on the [historical panel](design/accelerator.md#compare-with-a-trained-network) of 1,000 solved Othello positions with 14 empty squares. UCT and PUCT run at every decision with one visit per packet. The first three numeric columns report hits when playing by visit count, by the fixed lower bound (5 standard errors, share 0.15), or by `LowerBound::adaptive(n)`. The latter subtracts `sqrt(2 ln n)` standard errors and admits actions with at least `1 / sqrt(n)` of the leader's visits for budget `n ≥ 1`. As the budget grows, more actions can compete and uncertain estimates receive a larger penalty per unit of error. Correlated returns and systematic errors preclude a coverage claim.

| Rule | Evaluation | Visits | Leader | Fixed | Adaptive | Simplified PUCT |
|---|---|---:|---:|---:|---:|---:|
| PUCT | Rollout | 64 | 676 | 687 | 688 | 656 |
| PUCT | Rollout | 256 | 758 | 783 | 783 | 723 |
| PUCT | Rollout | 1,024 | 827 | 833 | 835 | 805 |
| PUCT | Static | 64 | 769 | 780 | 781 | 768 |
| PUCT | Static | 256 | 797 | 807 | 807 | 796 |
| PUCT | Static | 1,024 | 822 | 823 | 825 | 817 |
| UCT | Rollout | 64 | 653 | 610 | 658 | N/A |
| UCT | Rollout | 256 | 788 | 768 | 780 | N/A |
| UCT | Rollout | 1,024 | 832 | 831 | 832 | N/A |
| UCT | Static | 64 | 746 | 751 | 752 | N/A |
| UCT | Static | 256 | 754 | 758 | 757 | N/A |
| UCT | Static | 1,024 | 781 | 781 | 781 | N/A |

With rollouts at 256 visits the adaptive bound gained 34 hits and lost nine against the most visited PUCT move. Its small differences from the fixed bound need independent replication. UCT results were mixed. The last column keeps visit-based play and replaces both PUCT constants (1.25, 0.2) by half the payoff range (1) and zero first-play reduction. It lost hits in all six cells. These joint changes cannot isolate the contribution of either parameter. Keep tracking as the default and the confidence rule opt-in. See [the paired counts](../archives/research/experiments-adaptive.md#confidence-penalties).

## Proofs and Uncertainty

The [bounds experiment](../src/search/_bounds_experiments.rs) used 1,000 solved Othello positions with ten empty squares, two evaluators and 64, 256 or 1,024 visits. It replays the historical Gumbel transform and lateral spill. Across 6,000 searches we found zero root or action intervals excluding their exact values and zero solved roots playing a suboptimal move. At 1,024 visits the original run solved 5.0% of rollout searches and 6.8% of static searches. The [updated run](../archives/research/experiments-halving-proofs.md#historical-solver-check) solved 5.1% and 6.8% respectively.

### Halving with Proofs

The [stage 4 experiment](../archives/research/experiments-stage-4.md) found little difference from using bounds in halving at ten empty squares. The solver checks there verify each interval and the move at a solved root. They leave out a separate failure mode. At an **unsolved** root, a move can already be known to lose. The visit leader under the original schedule could still be that move.

The [regression tests](../src/search/_experiments/_bandits/_proofs.rs) include a shortlist containing only losses and a draw with a possible win outside the shortlist. When proofs remove every candidate, the [interior rule](design/root.md#sequential-halving-at-the-root) can spend the remainder on alternatives. A separate [interval oracle](../src/search/_bounds/_concrete_tests.rs) tries 26,411 combinations of bounds and legal masks. It compares the one-pass stopping decision with pairwise comparisons and verifies that a recommended move survives pruning.

We ran 1,024 Othello positions with six empty squares and 1,024 with eight. Each position was searched at 64 and 256 visits with a single rollout and a static evaluator. See [the paired counts and per-position hits](../archives/research/experiments-halving-proofs.md#decisions). The four observations per position share a board. Treat the totals as descriptive.

| Metric over 8,192 Searches | Original | Updated |
|---|---:|---:|
| Known loss recommended on an unsolved root | 37 | 0 |
| Optimal moves | 6,984 | 7,026 |
| Decisions proved | 2,137 | 2,245 |
| Visits placed | 1,120,032 | 1,112,824 |
| States evaluated, including roots | 951,225 | 959,440 |

The new search gained 45 optimal choices and lost three. All three losses occurred under rollouts at six empty squares and 256 visits. At that depth and budget the static evaluator gained 29 choices without losing any. Redirecting visits away from resolved candidates increased the number of evaluations by 0.86%. The [timings](../archives/research/experiments-halving-proofs.md#paired-timings) distinguish that cost from the cost of scanning wide sets of moves.

### Uncertainty in Yahtzee

The [Yahtzee experiment](../src/search/_chance/_experiments.rs) compared the root estimate with an exact dynamic program on 300 sampled chance states, keeping duplicate draws. For the noise column we averaged the reported noise variance divided by the number of visits below the root, then took the square root. The last column adds chance variance before dividing.

| Visits | Actual RMS Error, Points | Noise Estimate | Noise Plus Chance |
|---|---:|---:|---:|
| 16 | 2.152 | 1.082 | 1.361 |
| 64 | 1.801 | 0.450 | 0.697 |
| 256 | 1.430 | 0.239 | 0.386 |
| 1,024 | 1.093 | 0.124 | 0.214 |

The internal estimate measures variation among visited returns. It misses systematic errors from unvisited moves and imperfect decisions. Adding chance variance left the error underestimated at every budget. Avoid using this number as a calibrated confidence interval for optimal play.

## Other Evidence and Limits

| Question | Current Evidence | What Remains |
|---|---|---|
| Very many legal moves | [Expansion counts for Nim](design/sampled.md#isolating-one-wide-decision) and [continuous proposals](design/sampled.md#continuous-proposals) | Costly indexing, proposal correction, and strength under narrow coverage |
| Hidden and simultaneous moves | [Kuhn poker, 128 random matrices, private simultaneous guesses and four-card Goofspiel](design/sampled.md#policy-quality-across-seeds) | Belief calibration and multistage joint moves with private histories |
| Path rules | [Paired Go results](open-questions.md#path-dependent-values) and [exact bounds in a history tree](#algorithm-catalogue-checks) | Sharing proofs between different histories requires a separate soundness check. |
| Chance | [Five alternatives](open-questions.md#deficit-tracking-at-chance-nodes) improved some value errors and lost on decision regret | Wide chance nodes with learned probabilities |
| General-sum values, proofs, and variance | [Exact oracles](staging.md#stage-7-generalizations) and a [lower-bound comparison](performance.md) | Strength in multiplayer play and calibrated network uncertainty |
| Parallelism and device batches | [Concurrent self-play and HW6 inference](performance.md), plus [cross-backend checks](design/accelerator.md#check-against-rust) | Replication on independent hosts, live queue latency, time-matched strength and learned dynamics |

The CPU results here need deterministic rules, reproducible seeds, and independent oracles. Shared hosts are suitable for checking those quantities. Throughput comparisons need alternating order, warm-up, matched model and batch, recorded hardware, and independent repetitions. A fresh host alone cannot turn a single game or one evaluator into a general result.

## Algorithm Catalogue Checks

The [ARM64 release run](../archives/research/experiments-algorithms.md) includes the reproduction command, seeds, counts and raw paired comparisons for the seven catalogue entries below. The tests cover specific contracts. An empirical improvement on a workload does not establish a general ranking of algorithms.

- **Stopping.** The [score bound](design/root.md#stopping) stopped 206 of 576 searches with unresolved rivals, saving 3,785 evaluations. All moves agreed with full search. With the extended check enabled, 1,208 of the same 2,016 terminal cases stopped early, saving 45,714 of 69,696 visits with full agreement. A keyless Gumbel root can use the new bound when the leader also satisfies the visit and capacity conditions. Inconclusive checks continue searching.
- **Allocation.** [Regularized tracking](design/details/water-filling.md#regularized-policy) matched a dense reference on 252 packets including masks and zero priors. Separate tests check normalization, equal marginal values, ties and invariance to positive affine changes of value units.
- **Wide actions.** On 128 [unit interval targets](design/sampled.md#continuous-proposals), mean absolute error fell from 0.062731 at 64 visits to 0.015895 at 1,024 and 0.008595 at 4,096. The last budget allowed 64 proposals per search. The generator determines which regions the search can reach.
- **History.** [HistoryTree](design/bounds.md#graph-history-interaction) kept exhaustive minimax values inside 320 intervals on cyclic games with illegal returns or draws. Checks cover fresh and advanced roots. A third-occurrence test distinguishes identical positions reached by different paths. A chance test drops a forbidden outcome of weight 12, leaving weights 1 and 3. After rewards and discounts the two returns are 0.25 and −0.25. The value and both bounds equal −0.125 with and without afterstate evaluation. The wrapper gives up transposition sharing.
- **Chance.** Across 64 nine-outcome lotteries, four budgets and four packet sizes, 1,024 allocations matched integer deficits and the returned values matched conditional expectations over visited mass. These cases include skew and zero probability. A low budget can miss a rare outcome.
- **Simultaneous decisions.** At 16,384 draws the largest relative error in an EXP3-IX weight compared with the dense formula given the same accumulated losses was 1.12 × 10⁻¹⁵ or less. A separate dense replay accumulating its own losses drifted by up to 1.53 × 10⁻¹¹. Across [128 random matrix games](design/sampled.md#private-signals-and-random-matrices) mean best-response gap fell from 0.41169 at 64 visits to 0.04781 at 16,384. Individual games can regress.

### Noisy Values and the Choice of Allocator

Each cell counts optimal moves against the Othello solver. The win/draw/loss rows share 1,600 ten-empty positions. The disc-margin row uses 1,200 nine-empty positions. Control tracks the standardized improved policy. RangeRegularized changes the interior allocator to `Interior::Regularized`. Gumbel changes the value transform. PUCT uses exploration 1.25 and first-play reduction 0.2. All runs keep the control's root schedule, with noise off.

| Evaluation and Objective | Visits | Control | RangeRegularized | Gumbel | PUCT |
|---|---:|---:|---:|---:|---:|
| Rollout, win/draw/loss | 64 | 1,188 | 1,192 | 1,133 | 1,193 |
| Rollout, win/draw/loss | 256 | 1,348 | 1,331 | 1,168 | 1,369 |
| Static, win/draw/loss | 64 | 1,256 | 1,276 | 1,266 | 1,242 |
| Static, win/draw/loss | 256 | 1,307 | 1,333 | 1,339 | 1,291 |
| Rollout, disc margin | 256 | 816 | 822 | 713 | N/A |

Regularized tracking gained 20 and 26 optimal choices under the static evaluator and changed the rollout results by +4 and −17. Gumbel gained 32 with the static evaluator at 256 visits but lost 180 with rollouts. The static evaluator also changes the prior, so the comparison cannot isolate noise alone. We kept standardized tracking as the default. The optional allocator derives its scale from visits, width, and value range. The older [sampling and tracking experiments](#replication-and-regularized-tracking) used a fixed coefficient. These are exploratory comparisons at equal visits with unadjusted tests.
