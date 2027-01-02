# What Action Order Changes in a Search

CartPole fell from **205.93 to 87.21** steps when the visit limit rose from 32 to 128. Its two root actions received equal visits. At 32 visits the advantage depended on giving the root and its descendants the same order. At 128, reversing the interior alone reversed a strict preference on **2,949 of 4,096** fixed observations. A change confined to the final tie break cannot resolve those reversals.

Permuting the menus throughout each tree raised mean return at 128 visits to **264.74**. This intervention also raised the number of new transitions per step from 39.47 to 50.96. Treat the positive result as experimental. With random menus, 90 starts still declined when the visit limit rose. Pendulum showed little benefit from changing the order.

## Planned Comparisons

We fixed the [protocol](protocol.md) before collecting the new observations. Two serial commas were added for publication. The repeat instructions check both versions. The [previous run](../frontier/README.md) motivated two tests. Compare matched and mismatched orders at each budget. Also test whether keeping the recommendation whenever possible recovers the score of the first maximum after a change in leaf estimates.

Base preserves the simulator's menus. Root reverses the initial menu, Inside reverses all subsequent menus, and Both reverses both. Each uses the original recommendation. The matched effect is half of (Base + Both − Root − Inside) on each start. For ShiftFirst and ShiftKeep the simulation and allocation are the same on a given observation. Only the rule applied to the revised scores can differ.

The [reader](../order.py) pairs 32 starts in each of eight blocks. Numbers after ± are standard errors across paired block means. Blocks and Starts count improvements and losses, omitting ties. Worst is the smallest individual difference. Each block uses a separate estimate of mean reward. The two budgets share the starts. The policies follow their own trajectories.

| Task | Comparison | Visits | Effect | Blocks | Starts | Worst |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cart | Matched vs Mismatched | 32 | +119.963 ± 0.279 | 8/0 | 256/0 | 112.50 |
| Cart | Matched vs Mismatched | 128 | -0.506 ± 0.037 | 0/8 | 12/181 | -2.50 |
| Cart | Matched vs Mismatched | 128 vs 32 | -120.469 ± 0.293 | 0/8 | 0/256 | -159.50 |
| Cart | ShiftKeep vs ShiftFirst | 32 | +0.000 ± 0.000 | 0/0 | 0/0 | 0.00 |
| Cart | ShiftKeep vs ShiftFirst | 128 | +0.000 ± 0.000 | 0/0 | 0/0 | 0.00 |
| Cart | ShiftKeep vs ShiftFirst | 128 vs 32 | +0.000 ± 0.000 | 0/0 | 0/0 | 0.00 |
| Pendulum | Matched vs Mismatched | 32 | +0.000 ± 0.000 | 0/0 | 0/0 | 0.00 |
| Pendulum | Matched vs Mismatched | 128 | +0.000 ± 0.000 | 0/0 | 0/0 | 0.00 |
| Pendulum | Matched vs Mismatched | 128 vs 32 | +0.000 ± 0.000 | 0/0 | 0/0 | 0.00 |
| Pendulum | ShiftKeep vs ShiftFirst | 32 | +0.000 ± 0.000 | 0/0 | 0/0 | 0.00 |
| Pendulum | ShiftKeep vs ShiftFirst | 128 | +0.000 ± 0.000 | 0/0 | 0/0 | 0.00 |
| Pendulum | ShiftKeep vs ShiftFirst | 128 vs 32 | +0.000 ± 0.000 | 0/0 | 0/0 | 0.00 |

At 32 visits, the matched pair had the advantage on every CartPole start. The difference at 128 was small and in the other direction. On both tasks, keeping an already optimal recommendation returned exactly the same scores as ShiftFirst on every start. The next sections distinguish decisions that changed on ties from decisions that created a strict preference.

## Closed-Loop Control

First, Last and Random use Base trees and choose the lowest ID, highest ID or a uniform draw among the highest empirical Q values. A Shift prefix replaces the zero live leaf estimate at readout with the mean reward for every remaining discounted step. The search itself still sees zero. ShiftKeep retains a recommendation tied at the top of the new scores, otherwise it takes the first maximum. Shuffle permutes every menu, including the root, and plays the recommendation. ShuffleShift uses those permutations and samples among the revised maxima. The [driver](../../../../../burn/bench/auxiliary/order.rs) uses a separate stream for each episode and decision. Descendant permutations follow action IDs on the simulated path.

| Task and Policy | 32 | 128 | 128 vs 32 | Blocks | Starts | Worst | Effect vs Base at 32 | Effect vs Base at 128 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cart Base | 205.93 | 87.21 | -118.719 ± 0.371 | 0/8 | 0/256 | -148.00 | +0.000 ± 0.000 | +0.000 ± 0.000 |
| Cart Root | 87.07 | 87.65 | +0.578 ± 0.378 | 2/0 | 2/0 | 0.00 | -118.859 ± 0.331 | +0.438 ± 0.041 |
| Cart Inside | 86.52 | 87.11 | +0.590 ± 0.386 | 2/0 | 2/0 | 0.00 | -119.406 ± 0.402 | -0.098 ± 0.207 |
| Cart Both | 207.59 | 86.54 | -121.051 ± 0.438 | 0/8 | 0/256 | -147.00 | +1.660 ± 0.486 | -0.672 ± 0.254 |
| Cart Shuffle | 199.75 | 264.74 | +64.992 ± 11.095 | 8/0 | 160/90 | -373.00 | -6.180 ± 7.269 | +177.531 ± 6.607 |
| Cart First | 205.93 | 87.21 | -118.719 ± 0.371 | 0/8 | 0/256 | -148.00 | +0.000 ± 0.000 | +0.000 ± 0.000 |
| Cart Last | 87.07 | 87.65 | +0.578 ± 0.378 | 2/0 | 2/0 | 0.00 | -118.859 ± 0.331 | +0.438 ± 0.041 |
| Cart Random | 117.34 | 87.73 | -29.617 ± 0.910 | 0/8 | 0/256 | -139.00 | -88.586 ± 0.868 | +0.516 ± 0.059 |
| Cart ShiftFirst | 499.98 | 87.21 | -412.773 ± 0.117 | 0/8 | 0/256 | -418.00 | +294.055 ± 0.312 | +0.000 ± 0.000 |
| Cart ShiftLast | 87.65 | 87.65 | +0.000 ± 0.000 | 0/0 | 0/0 | 0.00 | -118.281 ± 0.356 | +0.438 ± 0.041 |
| Cart ShiftKeep | 499.98 | 87.21 | -412.773 ± 0.117 | 0/8 | 0/256 | -418.00 | +294.055 ± 0.312 | +0.000 ± 0.000 |
| Cart ShiftRandom | 106.75 | 87.73 | -19.023 ± 0.576 | 0/8 | 0/256 | -84.00 | -99.180 ± 0.586 | +0.516 ± 0.059 |
| Cart ShuffleShift | 242.56 | 275.57 | +33.016 ± 10.756 | 7/1 | 155/100 | -379.00 | +36.629 ± 8.277 | +188.363 ± 6.579 |

Changing just how the root breaks empirical Q ties mattered most at 32 visits. Random chose uniformly on such ties and averaged 117.34. At 128 visits it averaged 87.73. Shuffling all menus changed which transitions the model visited and raised the mean at that budget by 177.53. A [new comparison](../effort/README.md) caps deployment predictions and matches transition counts on fixed observations.

| Task and Policy | 32 | 128 | 128 vs 32 | Blocks | Starts | Worst | Effect vs Base at 32 | Effect vs Base at 128 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pendulum Base | -1232.01 | -1154.52 | +77.491 ± 7.092 | 8/0 | 197/0 | 0.00 | +0.000 ± 0.000 | +0.000 ± 0.000 |
| Pendulum Root | -1232.01 | -1154.52 | +77.491 ± 7.092 | 8/0 | 197/0 | 0.00 | +0.000 ± 0.000 | +0.000 ± 0.000 |
| Pendulum Inside | -1232.01 | -1154.67 | +77.342 ± 7.148 | 8/0 | 197/0 | 0.00 | -0.002 ± 0.003 | -0.152 ± 0.255 |
| Pendulum Both | -1232.01 | -1154.67 | +77.342 ± 7.148 | 8/0 | 197/0 | 0.00 | -0.002 ± 0.003 | -0.152 ± 0.255 |
| Pendulum Shuffle | -1231.93 | -1154.58 | +77.352 ± 7.181 | 8/0 | 197/0 | 0.00 | +0.075 ± 0.261 | -0.064 ± 0.168 |
| Pendulum First | -1548.13 | -1198.88 | +349.247 ± 36.738 | 8/0 | 110/48 | -1742.82 | -316.120 ± 24.730 | -44.365 ± 25.050 |
| Pendulum Last | -1548.13 | -1198.88 | +349.247 ± 36.738 | 8/0 | 110/48 | -1742.82 | -316.120 ± 24.730 | -44.365 ± 25.050 |
| Pendulum Random | -1548.13 | -1198.88 | +349.247 ± 36.738 | 8/0 | 110/48 | -1742.82 | -316.120 ± 24.730 | -44.365 ± 25.050 |
| Pendulum ShiftFirst | -999.16 | -1084.09 | -84.923 ± 13.629 | 0/8 | 35/218 | -891.18 | +232.843 ± 11.961 | +70.429 ± 18.246 |
| Pendulum ShiftLast | -999.16 | -1084.09 | -84.923 ± 13.629 | 0/8 | 35/218 | -891.18 | +232.843 ± 11.961 | +70.429 ± 18.246 |
| Pendulum ShiftKeep | -999.16 | -1084.09 | -84.923 ± 13.629 | 0/8 | 35/218 | -891.18 | +232.843 ± 11.961 | +70.429 ± 18.246 |
| Pendulum ShiftRandom | -999.16 | -1084.09 | -84.923 ± 13.629 | 0/8 | 35/218 | -891.18 | +232.843 ± 11.961 | +70.429 ± 18.246 |
| Pendulum ShuffleShift | -999.40 | -1083.65 | -84.243 ± 13.508 | 0/8 | 33/220 | -891.18 | +232.604 ± 12.132 | +70.870 ± 18.131 |

All three choices among empirical maxima had the same returns on Pendulum. Changing the values of live leaves after search improved over Base at each budget but lost 84.92 points as the budget rose. The earlier [allocation comparison](../frontier/README.md) also changed the values during search. Those two interventions should be evaluated separately.

Two established libraries illustrate the choice. [OpenSpiel](https://github.com/google-deepmind/open_spiel/blob/master/open_spiel/python/algorithms/mcts.py#L315-L319) shuffles the actions and their priors when constructing the children. The [interior rule in Mctx](https://github.com/google-deepmind/mctx/blob/main/mctx/_src/action_selection.py#L170-L185) computes an improved policy and tracks it with a deterministic maximum. These are implementation references. The comparisons here change only the local planner.

## Same Observations

There are 512 diagnostic roots per block. The [comparison](../../../../../burn/bench/auxiliary/order/fixed.rs) aligns each visit count and Q value by physical action before checking differences. Same Q Ties counts roots with identical vectors and tied maxima. Changed on These counts their changed recommendations. Play counts all changed recommendations. First counts changes in the lowest maximizing ID and Strict counts the subset with a unique maximum on both sides. A visit or Q change means that at least one action's count or value changed. Maximum Gap is the largest absolute Q change. Mirror reflects the state, uses Both, then reflects the actions back.

| Task, Visits, and Menu | Roots | Transitions | Same Q Ties | Changed on These | Play | First | Strict | Visit Changes | Q Changes | Maximum Gap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cart 32 Base | 4096 | 106340 | 2429 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Cart 32 Root | 4096 | 106340 | 2429 | 2429 | 2429 | 0 | 0 | 0 | 0 | 0 |
| Cart 32 Inside | 4096 | 105800 | 1146 | 0 | 1226 | 1226 | 0 | 0 | 2862 | 1.96 |
| Cart 32 Both | 4096 | 105800 | 1146 | 1146 | 1259 | 1226 | 0 | 0 | 2862 | 1.96 |
| Cart 32 Mirror | 4096 | 106340 | 2429 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Cart 128 Base | 4096 | 143420 | 542 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Cart 128 Root | 4096 | 143420 | 542 | 542 | 542 | 0 | 0 | 0 | 0 | 0 |
| Cart 128 Inside | 4096 | 140786 | 359 | 0 | 3113 | 3113 | 2949 | 0 | 3649 | 7.44 |
| Cart 128 Both | 4096 | 140786 | 359 | 359 | 3421 | 3113 | 2949 | 0 | 3649 | 7.44 |
| Cart 128 Mirror | 4096 | 143420 | 542 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

Root changed the recommendation on precisely the 2,429 exact ties at 32 and 542 at 128. No root count or Q changed. Inside changed 1,226 first maxima at 32 with zero strict reversals. At 128, 2,949 of its 3,113 changes were strict. Even here all root visit counts agreed. The paths under each action had changed. Mirror reproduced the original CartPole results exactly.

| Task, Visits, and Menu | Roots | Transitions | Same Q Ties | Changed on These | Play | First | Strict | Visit Changes | Q Changes | Maximum Gap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pendulum 32 Base | 4096 | 131072 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Pendulum 32 Root | 4096 | 131072 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Pendulum 32 Inside | 4096 | 131072 | 0 | 0 | 0 | 0 | 0 | 0 | 1147 | 0.00544 |
| Pendulum 32 Both | 4096 | 131072 | 0 | 0 | 0 | 0 | 0 | 0 | 1147 | 0.00544 |
| Pendulum 32 Mirror | 4096 | 131072 | 0 | 0 | 0 | 0 | 0 | 0 | 3453 | 1.42e-14 |
| Pendulum 128 Base | 4096 | 524288 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Pendulum 128 Root | 4096 | 524288 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Pendulum 128 Inside | 4096 | 524288 | 0 | 0 | 8 | 5 | 5 | 8 | 4096 | 5.88 |
| Pendulum 128 Both | 4096 | 524288 | 0 | 0 | 8 | 5 | 5 | 8 | 4096 | 5.88 |
| Pendulum 128 Mirror | 4096 | 524288 | 0 | 0 | 0 | 0 | 0 | 0 | 3318 | 2.13e-14 |

On Pendulum, Inside changed only eight recommendations at 128 visits, despite changing some Q value at every root. Reflection preserved each recommendation with small numerical differences.

## Which Ties Mattered

Write B(h) for the discounted sum of h copies of the calibration mean m. For a path that ends early after k steps, subtract m at each simulated step, then subtract the missing tail γᵏ B(16 − k) once. For a live prediction, subtract m only at the simulated steps. Restoring B(16) yields the revised return. On CartPole the per-step reward always equals m. Only an early terminal can incur a penalty. If none occurs on either side, both revised action values equal B(16).

The [audit](../../../../../burn/bench/auxiliary/order/score.rs) compares this calculation with shaping the actual backups. Maximum Error also covers reconstructing the original Q. New Ties counts all ties under the revised score. The four counts SS, ST, TS and TT classify **changes in the first maximum** by the original and revised score. S means strict and T means tied. The next three columns each give a total followed by its subset on revised ties.

* ShiftFirst vs Play counts differences between the first revised maximum and the recommendation of the same tree.
* Overrides counts the policy's actual changes to that recommendation.
* No Penalty counts decisions where every action's mean centered return is exactly zero. This has a survival interpretation only on CartPole.

| Task, Visits, and Policy | Decisions | Transitions | Per Decision | Raw Ties | New Ties | SS / ST / TS / TT | ShiftFirst vs Play | Overrides | No Penalty | Maximum Error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cart 32 Base | 52718 | 1617837 | 30.69 | 24805 | 1889 | 0 / 0 / 22916 / 0 | 22916 / 0 | 0 / 0 | 1234 / 1234 | 1.78e-15 |
| Cart 32 Root | 22290 | 522993 | 23.46 | 8838 | 8599 | 0 / 0 / 237 / 0 | 8601 / 8599 | 0 / 0 | 7618 / 7618 | 1.78e-15 |
| Cart 32 Inside | 22150 | 519555 | 23.46 | 8800 | 8559 | 0 / 0 / 2 / 0 | 2 / 0 | 0 / 0 | 7564 / 7564 | 1.78e-15 |
| Cart 32 Both | 53143 | 1631256 | 30.70 | 24989 | 1903 | 0 / 0 / 1 / 0 | 24988 / 1903 | 0 / 0 | 1265 / 1265 | 1.78e-15 |
| Cart 32 Shuffle | 51136 | 1514802 | 29.62 | 34671 | 30664 | 0 / 0 / 1896 / 0 | 17361 / 15368 | 0 / 0 | 28901 / 28901 | 1.78e-15 |
| Cart 32 First | 52718 | 1617837 | 30.69 | 24805 | 1889 | 0 / 0 / 22916 / 0 | 22916 / 0 | 0 / 0 | 1234 / 1234 | 1.78e-15 |
| Cart 32 Last | 22290 | 522993 | 23.46 | 8838 | 8599 | 0 / 0 / 237 / 0 | 237 / 0 | 8838 / 8599 | 7618 / 7618 | 1.78e-15 |
| Cart 32 Random | 30040 | 854760 | 28.45 | 20679 | 17343 | 0 / 0 / 3336 / 0 | 3336 / 0 | 10349 / 8734 | 16077 / 16077 | 1.78e-15 |
| Cart 32 ShiftFirst | 127996 | 4095333 | 32.00 | 127933 | 63987 | 0 / 0 / 63946 / 0 | 63946 / 0 | 63946 / 0 | 63985 / 63985 | 1.78e-15 |
| Cart 32 ShiftLast | 22438 | 526528 | 23.47 | 8893 | 8653 | 0 / 0 / 238 / 0 | 238 / 0 | 8891 / 8653 | 7669 / 7669 | 1.78e-15 |
| Cart 32 ShiftKeep | 127996 | 4095333 | 32.00 | 127933 | 63987 | 0 / 0 / 63946 / 0 | 63946 / 0 | 63946 / 0 | 63985 / 63985 | 1.78e-15 |
| Cart 32 ShiftRandom | 27328 | 768185 | 28.11 | 20289 | 17996 | 0 / 0 / 2293 / 0 | 2293 / 0 | 11345 / 9052 | 16799 / 16799 | 1.78e-15 |
| Cart 32 ShuffleShift | 62095 | 1865868 | 30.05 | 44729 | 39915 | 0 / 0 / 2425 / 0 | 22386 / 19968 | 22366 / 19948 | 38039 / 38039 | 1.78e-15 |
| Cart 128 Base | 22326 | 881214 | 39.47 | 2956 | 2956 | 0 / 0 / 0 / 0 | 0 / 0 | 0 / 0 | 740 / 740 | 5.33e-15 |
| Cart 128 Root | 22438 | 850260 | 37.89 | 1406 | 1406 | 0 / 0 / 0 / 0 | 1406 / 1406 | 0 / 0 | 319 / 319 | 5.33e-15 |
| Cart 128 Inside | 22301 | 844544 | 37.87 | 1400 | 1400 | 0 / 0 / 0 / 0 | 0 / 0 | 0 / 0 | 323 / 323 | 5.33e-15 |
| Cart 128 Both | 22154 | 874980 | 39.50 | 3019 | 3019 | 0 / 0 / 0 / 0 | 3019 / 3019 | 0 / 0 | 722 / 722 | 5.33e-15 |
| Cart 128 Shuffle | 67774 | 3453592 | 50.96 | 21761 | 21761 | 0 / 0 / 0 / 0 | 10872 / 10872 | 0 / 0 | 19048 / 19048 | 5.33e-15 |
| Cart 128 First | 22326 | 881214 | 39.47 | 2956 | 2956 | 0 / 0 / 0 / 0 | 0 / 0 | 0 / 0 | 740 / 740 | 5.33e-15 |
| Cart 128 Last | 22438 | 850260 | 37.89 | 1406 | 1406 | 0 / 0 / 0 / 0 | 0 / 0 | 1406 / 1406 | 319 / 319 | 5.33e-15 |
| Cart 128 Random | 22458 | 860748 | 38.33 | 1969 | 1969 | 0 / 0 / 0 / 0 | 0 / 0 | 1040 / 1040 | 446 / 446 | 5.33e-15 |
| Cart 128 ShiftFirst | 22326 | 881214 | 39.47 | 2956 | 2956 | 0 / 0 / 0 / 0 | 0 / 0 | 0 / 0 | 740 / 740 | 5.33e-15 |
| Cart 128 ShiftLast | 22438 | 850260 | 37.89 | 1406 | 1406 | 0 / 0 / 0 / 0 | 0 / 0 | 1406 / 1406 | 319 / 319 | 5.33e-15 |
| Cart 128 ShiftKeep | 22326 | 881214 | 39.47 | 2956 | 2956 | 0 / 0 / 0 / 0 | 0 / 0 | 0 / 0 | 740 / 740 | 5.33e-15 |
| Cart 128 ShiftRandom | 22458 | 860748 | 38.33 | 1969 | 1969 | 0 / 0 / 0 / 0 | 0 / 0 | 1040 / 1040 | 446 / 446 | 5.33e-15 |
| Cart 128 ShuffleShift | 70547 | 3600006 | 51.03 | 22742 | 22742 | 0 / 0 / 0 / 0 | 11366 / 11366 | 11391 / 11391 | 19941 / 19941 | 5.33e-15 |

At 32 visits, all **63,946** changes during ShiftFirst play broke an original tie with a new strict preference. None occurred on a revised tie. Keeping the recommendation on revised ties therefore worked as well. But the policy still relied on the choices at the other 63,987 decisions with revised ties. Choosing the last action on such ties reduced the return to 87.65. At 128 visits, the revision never changed the first maximum during Base play.

| Task, Visits, and Policy | Decisions | Transitions | Per Decision | Raw Ties | New Ties | SS / ST / TS / TT | ShiftFirst vs Play | Overrides | No Penalty | Maximum Error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pendulum 32 Base | 51200 | 1638400 | 32.00 | 0 | 0 | 18398 / 0 / 0 / 0 | 27921 / 0 | 0 / 0 | 0 / 0 | 3.55e-14 |
| Pendulum 32 Root | 51200 | 1638400 | 32.00 | 0 | 0 | 18398 / 0 / 0 / 0 | 27921 / 0 | 0 / 0 | 0 / 0 | 3.55e-14 |
| Pendulum 32 Inside | 51200 | 1638400 | 32.00 | 0 | 0 | 18388 / 0 / 0 / 0 | 27921 / 0 | 0 / 0 | 0 / 0 | 3.55e-14 |
| Pendulum 32 Both | 51200 | 1638400 | 32.00 | 0 | 0 | 18388 / 0 / 0 / 0 | 27921 / 0 | 0 / 0 | 0 / 0 | 3.55e-14 |
| Pendulum 32 Shuffle | 51200 | 1638400 | 32.00 | 0 | 0 | 18315 / 0 / 0 / 0 | 27899 / 0 | 0 / 0 | 0 / 0 | 3.55e-14 |
| Pendulum 32 First | 51200 | 1638400 | 32.00 | 0 | 0 | 23442 / 0 / 0 / 0 | 24578 / 0 | 47975 / 0 | 0 / 0 | 3.55e-14 |
| Pendulum 32 Last | 51200 | 1638400 | 32.00 | 0 | 0 | 23442 / 0 / 0 / 0 | 24578 / 0 | 47975 / 0 | 0 / 0 | 3.55e-14 |
| Pendulum 32 Random | 51200 | 1638400 | 32.00 | 0 | 0 | 23442 / 0 / 0 / 0 | 24578 / 0 | 47975 / 0 | 0 / 0 | 3.55e-14 |
| Pendulum 32 ShiftFirst | 51200 | 1638400 | 32.00 | 0 | 0 | 31605 / 0 / 0 / 0 | 15619 / 0 | 15619 / 0 | 0 / 0 | 3.55e-14 |
| Pendulum 32 ShiftLast | 51200 | 1638400 | 32.00 | 0 | 0 | 31605 / 0 / 0 / 0 | 15619 / 0 | 15619 / 0 | 0 / 0 | 3.55e-14 |
| Pendulum 32 ShiftKeep | 51200 | 1638400 | 32.00 | 0 | 0 | 31605 / 0 / 0 / 0 | 15619 / 0 | 15619 / 0 | 0 / 0 | 3.55e-14 |
| Pendulum 32 ShiftRandom | 51200 | 1638400 | 32.00 | 0 | 0 | 31605 / 0 / 0 / 0 | 15619 / 0 | 15619 / 0 | 0 / 0 | 3.55e-14 |
| Pendulum 32 ShuffleShift | 51200 | 1638400 | 32.00 | 0 | 0 | 31181 / 0 / 0 / 0 | 15279 / 0 | 15279 / 0 | 0 / 0 | 3.55e-14 |
| Pendulum 128 Base | 51200 | 6553600 | 128.00 | 0 | 0 | 25245 / 0 / 0 / 0 | 25133 / 0 | 0 / 0 | 0 / 0 | 4.97e-14 |
| Pendulum 128 Root | 51200 | 6553600 | 128.00 | 0 | 0 | 25245 / 0 / 0 / 0 | 25133 / 0 | 0 / 0 | 0 / 0 | 4.97e-14 |
| Pendulum 128 Inside | 51200 | 6553600 | 128.00 | 0 | 0 | 25232 / 0 / 0 / 0 | 25112 / 0 | 0 / 0 | 0 / 0 | 4.62e-14 |
| Pendulum 128 Both | 51200 | 6553600 | 128.00 | 0 | 0 | 25232 / 0 / 0 / 0 | 25112 / 0 | 0 / 0 | 0 / 0 | 4.62e-14 |
| Pendulum 128 Shuffle | 51200 | 6553600 | 128.00 | 0 | 0 | 25237 / 0 / 0 / 0 | 25160 / 0 | 0 / 0 | 0 / 0 | 4.62e-14 |
| Pendulum 128 First | 51200 | 6553600 | 128.00 | 0 | 0 | 23653 / 0 / 0 / 0 | 26348 / 0 | 36218 / 0 | 0 / 0 | 4.62e-14 |
| Pendulum 128 Last | 51200 | 6553600 | 128.00 | 0 | 0 | 23653 / 0 / 0 / 0 | 26348 / 0 | 36218 / 0 | 0 / 0 | 4.62e-14 |
| Pendulum 128 Random | 51200 | 6553600 | 128.00 | 0 | 0 | 23653 / 0 / 0 / 0 | 26348 / 0 | 36218 / 0 | 0 / 0 | 4.62e-14 |
| Pendulum 128 ShiftFirst | 51200 | 6553600 | 128.00 | 0 | 0 | 30388 / 0 / 0 / 0 | 17889 / 0 | 17889 / 0 | 0 / 0 | 4.26e-14 |
| Pendulum 128 ShiftLast | 51200 | 6553600 | 128.00 | 0 | 0 | 30388 / 0 / 0 / 0 | 17889 / 0 | 17889 / 0 | 0 / 0 | 4.26e-14 |
| Pendulum 128 ShiftKeep | 51200 | 6553600 | 128.00 | 0 | 0 | 30388 / 0 / 0 / 0 | 17889 / 0 | 17889 / 0 | 0 / 0 | 4.26e-14 |
| Pendulum 128 ShiftRandom | 51200 | 6553600 | 128.00 | 0 | 0 | 30388 / 0 / 0 / 0 | 17889 / 0 | 17889 / 0 | 0 / 0 | 4.26e-14 |
| Pendulum 128 ShuffleShift | 51200 | 6553600 | 128.00 | 0 | 0 | 30409 / 0 / 0 / 0 | 17895 / 0 | 17895 / 0 | 0 / 0 | 4.26e-14 |

## How Episodes Ended

Use the rail and tilt thresholds on the last public observation. Both means both thresholds were exceeded. Unknown preserves an unresolved terminal. The time limit is 500 steps.

| Visits and Policy | Rail | Tilt | Both | Unknown | Limit |
| --- | ---: | ---: | ---: | ---: | ---: |
| 32 Base | 1 | 249 | 6 | 0 | 0 |
| 32 Root | 110 | 24 | 122 | 0 | 0 |
| 32 Inside | 108 | 21 | 127 | 0 | 0 |
| 32 Both | 3 | 242 | 11 | 0 | 0 |
| 32 Shuffle | 87 | 127 | 31 | 0 | 11 |
| 32 First | 1 | 249 | 6 | 0 | 0 |
| 32 Last | 110 | 24 | 122 | 0 | 0 |
| 32 Random | 191 | 19 | 46 | 0 | 0 |
| 32 ShiftFirst | 1 | 0 | 0 | 0 | 255 |
| 32 ShiftLast | 111 | 22 | 123 | 0 | 0 |
| 32 ShiftKeep | 1 | 0 | 0 | 0 | 255 |
| 32 ShiftRandom | 204 | 7 | 45 | 0 | 0 |
| 32 ShuffleShift | 84 | 114 | 41 | 0 | 17 |
| 128 Base | 248 | 0 | 8 | 0 | 0 |
| 128 Root | 111 | 22 | 123 | 0 | 0 |
| 128 Inside | 109 | 19 | 128 | 0 | 0 |
| 128 Both | 248 | 0 | 8 | 0 | 0 |
| 128 Shuffle | 76 | 108 | 47 | 0 | 25 |
| 128 First | 248 | 0 | 8 | 0 | 0 |
| 128 Last | 111 | 22 | 123 | 0 | 0 |
| 128 Random | 205 | 7 | 44 | 0 | 0 |
| 128 ShiftFirst | 248 | 0 | 8 | 0 | 0 |
| 128 ShiftLast | 111 | 22 | 123 | 0 | 0 |
| 128 ShiftKeep | 248 | 0 | 8 | 0 | 0 |
| 128 ShiftRandom | 205 | 7 | 44 | 0 | 0 |
| 128 ShuffleShift | 82 | 111 | 39 | 0 | 24 |

With Base, 249 starts failed on tilt alone at 32 visits. At 128, all 256 failures exceeded the rail limit, including eight that also exceeded the tilt limit. This change in the failure condition is relevant to any learned critic that sees only part of the state.

## Repeat

The deployment tables count real decisions and simulated transitions. Calibration takes 1,024 additional uniform steps per block and only the revised scores require its result. Diagnostic observations come from another 512 steps per block. The fixed comparisons above account for their searches separately. Timing and the cost of replaying the diagnostics are outside these comparisons.

```sh
d=crates/bench/compare/representation/auxiliary
(cd "$d/order" && sha256sum -c protocol.sha256 blocks.sha256)
# Restore the exact wording at registration.
expected=2ffff21ab63ef9b3c113608c55e6cb1e45a3078c66e10f778c553537641bea99
test "$(sed -e 's/Ties, and/Ties and/' -e 's/step, and simulated/step and simulated/' \
  "$d/order/protocol.md" | sha256sum | cut -d' ' -f1)" = "$expected"
cargo run --release --locked --manifest-path crates/burn/Cargo.toml \
  --no-default-features --features cpu-fast,search --example auxiliary \
  -- --order > order.jsonl
python3 -BS "$d/order.py" --readme --raw order.jsonl
python3 -BS "$d/order.py" --pairs
```
