# Two Searches with a Shared Visit Budget

On CartPole, two independently shuffled trees raised mean return by **133.38** and **105.30** steps in the two panels. They also used **107.98** model transitions per step against **51.01** for the single tree. With a ceiling of 32 transitions, splitting lost **100.96** and **98.84** steps. These comparisons give different answers to the question of whether splitting pays.

On Pendulum, both designs used 128 transitions per step at full visits. Splitting lost **47.52** and **45.60** points with the visit readout. Even repeating exactly the same half search twice lost almost as much. This result points to the shorter search. Merging two distinct rankings explains little of the loss.

The [protocol](protocol.md) fixes the interventions, seeds, and decision criteria. All variants use the original transition model, a zero leaf value, and a horizon of 16. Keep a single tree as the default.

## Episode Returns and Work

Each panel used eight blocks of 32 paired starts per task. The first two number columns give mean episode returns. The other columns add counts across both panels. Cart denotes CartPole. Full allows 128 visits. The 32 condition keeps that announced budget and caps new predictions at 32, with half the allowance per tree in the split arms. An initial evaluation is charged separately for every tree. These are counts of work. They do not measure elapsed time.

Single runs one tree. Repeat, Fresh, and Reverse run two trees of 64 visits each. The second tree repeats, redraws, or reverses the first tree's action order at every shared path. The [Rust experiment](../../../../../burn/bench/auxiliary/order/forest.rs) merges the physical actions by visits using [the same primitive as sampled proposals](../../../../../../src/root/_pooling.rs).

Visits compares counts before Q. Value compares Q alone. Both break any remaining ties with a shared independent ranking. Overrides count differences from the first tree's native recommendation. Readout Changes compare the two rules on the observations of the deployed policy. Different policies can reach different observations.

| Policy | Development | Replication | Steps | Initial | Visits | Predictions | Predictions per Step | Overrides | Readout Changes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cart Full Visits Single | 256.17 | 274.04 | 135733 | 135733 | 17373824 | 6924090 | 51.01 | 21752 | 0 |
| Cart Full Visits Repeat | 256.17 | 274.04 | 135733 | 271466 | 17373824 | 13848180 | 102.03 | 21752 | 0 |
| Cart Full Visits Fresh | 389.55 | 379.33 | 196833 | 393666 | 25194624 | 21253436 | 107.98 | 51623 | 0 |
| Cart Full Visits Reverse | 408.18 | 412.93 | 210202 | 420404 | 26905856 | 22961550 | 109.24 | 57812 | 0 |
| Cart Full Value Single | 256.17 | 274.04 | 135733 | 135733 | 17373824 | 6924090 | 51.01 | 21752 | 0 |
| Cart Full Value Repeat | 256.17 | 274.04 | 135733 | 271466 | 17373824 | 13848180 | 102.03 | 21752 | 0 |
| Cart Full Value Fresh | 389.55 | 379.33 | 196833 | 393666 | 25194624 | 21253436 | 107.98 | 51623 | 0 |
| Cart Full Value Reverse | 408.18 | 412.93 | 210202 | 420404 | 26905856 | 22961550 | 109.24 | 57812 | 0 |
| Cart 32 Visits Single | 203.54 | 196.74 | 102471 | 102471 | 5048336 | 3114776 | 30.40 | 34640 | 0 |
| Cart 32 Visits Repeat | 66.73 | 72.59 | 35665 | 71330 | 1665056 | 1089920 | 30.56 | 13963 | 0 |
| Cart 32 Visits Fresh | 102.57 | 97.90 | 51321 | 102642 | 2250028 | 1589786 | 30.98 | 20497 | 0 |
| Cart 32 Visits Reverse | 133.70 | 122.28 | 65530 | 131060 | 2729268 | 2046370 | 31.23 | 27079 | 0 |
| Cart 32 Value Single | 203.54 | 196.74 | 102471 | 102471 | 5048336 | 3114776 | 30.40 | 34640 | 0 |
| Cart 32 Value Repeat | 66.73 | 72.59 | 35665 | 71330 | 1665056 | 1089920 | 30.56 | 13963 | 0 |
| Cart 32 Value Fresh | 102.57 | 97.90 | 51321 | 102642 | 2250028 | 1589786 | 30.98 | 20497 | 0 |
| Cart 32 Value Reverse | 133.70 | 122.28 | 65530 | 131060 | 2729268 | 2046370 | 31.23 | 27079 | 0 |
| Pendulum Full Visits Single | -1151.50 | -1133.44 | 102400 | 102400 | 13107200 | 13107200 | 128.00 | 0 | 89610 |
| Pendulum Full Visits Repeat | -1198.93 | -1178.89 | 102400 | 204800 | 13107200 | 13107200 | 128.00 | 0 | 89938 |
| Pendulum Full Visits Fresh | -1199.02 | -1179.04 | 102400 | 204800 | 13107200 | 13107200 | 128.00 | 119 | 89932 |
| Pendulum Full Visits Reverse | -1198.99 | -1179.07 | 102400 | 204800 | 13107200 | 13107200 | 128.00 | 152 | 89926 |
| Pendulum Full Value Single | -1175.43 | -980.11 | 102400 | 102400 | 13107200 | 13107200 | 128.00 | 65758 | 65758 |
| Pendulum Full Value Repeat | -1478.93 | -1404.38 | 102400 | 204800 | 13107200 | 13107200 | 128.00 | 88584 | 88584 |
| Pendulum Full Value Fresh | -1483.26 | -1409.55 | 102400 | 204800 | 13107200 | 13107200 | 128.00 | 88940 | 88879 |
| Pendulum Full Value Reverse | -1481.65 | -1418.60 | 102400 | 204800 | 13107200 | 13107200 | 128.00 | 89220 | 89142 |
| Pendulum 32 Visits Single | -1218.38 | -1202.37 | 102400 | 102400 | 3276800 | 3276800 | 32.00 | 0 | 34522 |
| Pendulum 32 Visits Repeat | -1285.01 | -1267.26 | 102400 | 204800 | 3276800 | 3276800 | 32.00 | 0 | 95312 |
| Pendulum 32 Visits Fresh | -1284.07 | -1266.92 | 102400 | 204800 | 3276800 | 3276800 | 32.00 | 241 | 95059 |
| Pendulum 32 Visits Reverse | -1283.99 | -1266.11 | 102400 | 204800 | 3276800 | 3276800 | 32.00 | 337 | 94985 |
| Pendulum 32 Value Single | -1216.94 | -1193.78 | 102400 | 102400 | 3276800 | 3276800 | 32.00 | 38173 | 38173 |
| Pendulum 32 Value Repeat | -1160.01 | -1189.84 | 102400 | 204800 | 3276800 | 3276800 | 32.00 | 96069 | 96069 |
| Pendulum 32 Value Fresh | -1160.72 | -1183.56 | 102400 | 204800 | 3276800 | 3276800 | 32.00 | 95570 | 95540 |
| Pendulum 32 Value Reverse | -1158.91 | -1177.31 | 102400 | 204800 | 3276800 | 3276800 | 32.00 | 95115 | 95092 |

## Paired Changes

Each entry subtracts the second policy's return from the first on the same start. Standard errors use the eight block means within each panel. The last column requires a positive difference exceeding two standard errors in both panels. Only the first two Full Visits contrasts per task were primary. The other rows are diagnostics, with no adjustment for testing many contrasts.

| Task and Cap | Contrast | Development ± SE | Better/Same/Worse | Worst | Replication ± SE | Better/Same/Worse | Worst | Pass in Both Panels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cart Full | Visits Fresh − Single | +133.375 ± 15.174 | 196/12/48 | -319.00 | +105.297 ± 11.906 | 187/10/59 | -279.00 | Yes |
| Cart Full | Visits Reverse − Fresh | +18.629 ± 13.704 | 114/40/102 | -327.00 | +33.594 ± 6.727 | 134/35/87 | -311.00 | No |
| Cart Full | Visits Repeat − Single | +0.000 ± 0.000 | 0/256/0 | 0.00 | +0.000 ± 0.000 | 0/256/0 | 0.00 | No |
| Cart Full | Value Fresh − Single | +133.375 ± 15.174 | 196/12/48 | -319.00 | +105.297 ± 11.906 | 187/10/59 | -279.00 | Yes |
| Cart Full | Value Reverse − Fresh | +18.629 ± 13.704 | 114/40/102 | -327.00 | +33.594 ± 6.727 | 134/35/87 | -311.00 | No |
| Cart Full | Value Repeat − Single | +0.000 ± 0.000 | 0/256/0 | 0.00 | +0.000 ± 0.000 | 0/256/0 | 0.00 | No |
| Cart Full | Single Value − Visits | +0.000 ± 0.000 | 0/256/0 | 0.00 | +0.000 ± 0.000 | 0/256/0 | 0.00 | No |
| Cart Full | Repeat Value − Visits | +0.000 ± 0.000 | 0/256/0 | 0.00 | +0.000 ± 0.000 | 0/256/0 | 0.00 | No |
| Cart Full | Fresh Value − Visits | +0.000 ± 0.000 | 0/256/0 | 0.00 | +0.000 ± 0.000 | 0/256/0 | 0.00 | No |
| Cart Full | Reverse Value − Visits | +0.000 ± 0.000 | 0/256/0 | 0.00 | +0.000 ± 0.000 | 0/256/0 | 0.00 | No |
| Cart 32 | Visits Fresh − Single | -100.965 ± 8.051 | 40/2/214 | -489.00 | -98.840 ± 5.007 | 45/1/210 | -448.00 | No |
| Cart 32 | Visits Reverse − Fresh | +31.125 ± 4.574 | 157/40/59 | -287.00 | +24.379 ± 4.494 | 142/48/66 | -188.00 | Yes |
| Cart 32 | Visits Repeat − Single | -136.805 ± 7.140 | 16/8/232 | -489.00 | -124.156 ± 5.505 | 24/0/232 | -469.00 | No |
| Cart 32 | Value Fresh − Single | -100.965 ± 8.051 | 40/2/214 | -489.00 | -98.840 ± 5.007 | 45/1/210 | -448.00 | No |
| Cart 32 | Value Reverse − Fresh | +31.125 ± 4.574 | 157/40/59 | -287.00 | +24.379 ± 4.494 | 142/48/66 | -188.00 | Yes |
| Cart 32 | Value Repeat − Single | -136.805 ± 7.140 | 16/8/232 | -489.00 | -124.156 ± 5.505 | 24/0/232 | -469.00 | No |
| Cart 32 | Single Value − Visits | +0.000 ± 0.000 | 0/256/0 | 0.00 | +0.000 ± 0.000 | 0/256/0 | 0.00 | No |
| Cart 32 | Repeat Value − Visits | +0.000 ± 0.000 | 0/256/0 | 0.00 | +0.000 ± 0.000 | 0/256/0 | 0.00 | No |
| Cart 32 | Fresh Value − Visits | +0.000 ± 0.000 | 0/256/0 | 0.00 | +0.000 ± 0.000 | 0/256/0 | 0.00 | No |
| Cart 32 | Reverse Value − Visits | +0.000 ± 0.000 | 0/256/0 | 0.00 | +0.000 ± 0.000 | 0/256/0 | 0.00 | No |
| Pendulum Full | Visits Fresh − Single | -47.517 ± 2.221 | 2/48/206 | -225.94 | -45.602 ± 2.310 | 1/50/205 | -209.93 | No |
| Pendulum Full | Visits Reverse − Fresh | +0.031 ± 0.037 | 20/220/16 | -4.51 | -0.029 ± 0.052 | 30/210/16 | -8.45 | No |
| Pendulum Full | Visits Repeat − Single | -47.427 ± 2.255 | 2/48/206 | -225.94 | -45.450 ± 2.311 | 2/50/204 | -209.93 | No |
| Pendulum Full | Value Fresh − Single | -307.825 ± 37.419 | 45/9/202 | -1623.15 | -429.439 ± 64.316 | 57/2/197 | -1635.46 | No |
| Pendulum Full | Value Reverse − Fresh | +1.603 ± 1.851 | 17/226/13 | -23.24 | -9.052 ± 4.729 | 17/218/21 | -1200.46 | No |
| Pendulum Full | Value Repeat − Single | -303.500 ± 36.808 | 45/9/202 | -1623.15 | -424.268 ± 67.067 | 56/2/198 | -1635.46 | No |
| Pendulum Full | Single Value − Visits | -23.930 ± 52.279 | 67/4/185 | -1634.81 | +153.328 ± 60.695 | 93/1/162 | -1633.99 | No |
| Pendulum Full | Repeat Value − Visits | -280.002 ± 31.427 | 26/11/219 | -1634.62 | -225.489 ± 36.028 | 40/9/207 | -1636.34 | No |
| Pendulum Full | Fresh Value − Visits | -284.238 ± 29.899 | 26/11/219 | -1634.62 | -230.508 ± 35.271 | 37/9/210 | -1636.34 | No |
| Pendulum Full | Reverse Value − Visits | -282.666 ± 30.235 | 26/11/219 | -1634.62 | -239.531 ± 33.778 | 36/9/211 | -1636.37 | No |
| Pendulum 32 | Visits Fresh − Single | -65.692 ± 5.304 | 0/52/204 | -1319.70 | -64.549 ± 4.953 | 0/56/200 | -1346.36 | No |
| Pendulum 32 | Visits Reverse − Fresh | +0.073 ± 0.566 | 38/196/22 | -59.53 | +0.817 ± 0.352 | 42/189/25 | -10.88 | No |
| Pendulum 32 | Visits Repeat − Single | -66.634 ± 5.147 | 0/52/204 | -1319.86 | -64.883 ± 4.885 | 0/56/200 | -1346.36 | No |
| Pendulum 32 | Value Fresh − Single | +56.216 ± 16.325 | 185/0/71 | -856.99 | +10.217 ± 15.510 | 146/0/110 | -786.78 | No |
| Pendulum 32 | Value Reverse − Fresh | +1.814 ± 1.375 | 60/148/48 | -119.27 | +6.250 ± 4.482 | 74/138/44 | -130.02 | No |
| Pendulum 32 | Value Repeat − Single | +56.924 ± 16.485 | 181/0/75 | -820.97 | +3.937 ± 14.460 | 144/0/112 | -862.21 | No |
| Pendulum 32 | Single Value − Visits | +1.437 ± 12.129 | 161/33/62 | -581.77 | +8.595 ± 11.985 | 159/45/52 | -568.46 | No |
| Pendulum 32 | Repeat Value − Visits | +124.995 ± 12.795 | 184/0/72 | -819.65 | +77.415 ± 13.880 | 172/0/84 | -860.47 | Yes |
| Pendulum 32 | Fresh Value − Visits | +123.345 ± 13.835 | 182/0/74 | -855.74 | +83.361 ± 16.207 | 173/0/83 | -784.88 | Yes |
| Pendulum 32 | Reverse Value − Visits | +125.085 ± 13.261 | 185/0/71 | -857.62 | +88.793 ± 11.916 | 175/0/81 | -771.28 | Yes |

On CartPole, Repeat and Single had identical full-budget returns on every start. Fresh lost on 48 starts in development and 59 in replication, despite its higher means. Reverse improved on Fresh in both panels, but missed the threshold in development. The 32-prediction ceiling left Reverse behind Single but ahead of Fresh.

On Pendulum, reading Q instead of visits changed 89,610 of 102,400 decisions along the single tree's full-budget visit policy. The return difference between the two policies changed sign across panels. The worst loss exceeded 1,630 points in each panel. Changing the readout alone is a risky intervention even with an exact model.

## Replay on Common Observations

Each task has 2,048 fixed roots. The [review](review.py) recomputes the pooled Q from the exact fractions of the supplied floating-point means and integer counts. The mode reports the most common sorted visit vector and its frequency. The paired columns count changes from Single under each rule, then changes under equal weighting of trees at fixed pooled counts.

| Task and Search | Skipped | Visit Mode (Roots) | Visits | Predictions | Change from Single (Visits / Value) | Readout Changes | Equal Weight Changes (Visits / Value) | One Shared Finalist | Value Rejects Finalist |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cart 128 Single | 0 | 64/64 (2048) | 262144 | 83280 | 0 / 0 | 0 | 0 / 0 | 0 | 0 |
| Cart 128 Repeat | 0 | 64/64 (2048) | 262144 | 166560 | 0 / 0 | 0 | 0 / 0 | 0 | 0 |
| Cart 128 Fresh | 0 | 64/64 (2048) | 262144 | 166690 | 302 / 302 | 0 | 0 / 0 | 0 | 0 |
| Cart 128 Reverse | 0 | 64/64 (2048) | 262144 | 166178 | 313 / 313 | 0 | 0 / 0 | 0 | 0 |
| Cart 120 Single | 0 | 60/60 (2048) | 245760 | 83280 | 0 / 0 | 0 | 0 / 0 | 0 | 0 |
| Cart 120 Repeat | 0 | 60/60 (2048) | 245760 | 163584 | 0 / 0 | 0 | 0 / 0 | 0 | 0 |
| Cart 120 Fresh | 0 | 60/60 (2048) | 245760 | 163729 | 304 / 304 | 0 | 0 / 0 | 0 | 0 |
| Cart 120 Reverse | 0 | 60/60 (2048) | 245760 | 163220 | 310 / 310 | 0 | 0 / 0 | 0 | 0 |
| Cart Matched Single | 92 | 64/64 (1916) | 247094 | 82810 | 0 / 0 | 0 | 0 / 0 | 0 | 0 |
| Cart Matched Repeat | 92 | 32/30 (393) | 83010 | 82810 | 978 / 978 | 0 | 0 / 0 | 0 | 0 |
| Cart Matched Fresh | 92 | 32/30 (198) | 83782 | 82810 | 818 / 811 | 11 | 0 / 0 | 0 | 0 |
| Cart Matched Reverse | 92 | 31/31 (354) | 85052 | 82810 | 662 / 658 | 16 | 0 / 0 | 0 | 0 |
| Pendulum 128 Single | 0 | 54/53/21 (2048) | 262144 | 262144 | 0 / 0 | 1857 | 0 / 0 | 0 | 0 |
| Pendulum 128 Repeat | 0 | 54/54/20 (2048) | 262144 | 262144 | 108 / 143 | 1934 | 0 / 0 | 0 | 0 |
| Pendulum 128 Fresh | 0 | 54/54/20 (2047) | 262144 | 262144 | 108 / 143 | 1933 | 0 / 0 | 1 | 1 |
| Pendulum 128 Reverse | 0 | 54/54/20 (2047) | 262144 | 262144 | 108 / 140 | 1931 | 0 / 0 | 1 | 1 |
| Pendulum 120 Single | 0 | 50/50/20 (2048) | 245760 | 245760 | 0 / 0 | 1853 | 0 / 0 | 0 | 0 |
| Pendulum 120 Repeat | 0 | 50/50/20 (2048) | 245760 | 245760 | 100 / 137 | 1925 | 0 / 0 | 0 | 0 |
| Pendulum 120 Fresh | 0 | 50/50/20 (2047) | 245760 | 245760 | 100 / 137 | 1926 | 0 / 0 | 1 | 1 |
| Pendulum 120 Reverse | 0 | 50/50/20 (2047) | 245760 | 245760 | 100 / 137 | 1925 | 0 / 0 | 1 | 1 |
| Pendulum Matched Single | 0 | 54/53/21 (2048) | 262144 | 262144 | 0 / 0 | 1857 | 0 / 0 | 0 | 0 |
| Pendulum Matched Repeat | 0 | 54/54/20 (2048) | 262144 | 262144 | 108 / 143 | 1934 | 0 / 0 | 0 | 0 |
| Pendulum Matched Fresh | 0 | 54/54/20 (2047) | 262144 | 262144 | 108 / 143 | 1933 | 0 / 0 | 1 | 1 |
| Pendulum Matched Reverse | 0 | 54/54/20 (2047) | 262144 | 262144 | 108 / 140 | 1931 | 0 / 0 | 1 | 1 |

On CartPole, Repeat preserved each decision at 128 visits. In the matched comparison the trees each bought a share of the same number of predictions. The total of 82,810 predictions therefore applies to each arm. Single still completed 247,094 visits against 83,010 for Repeat. These two mechanisms can change the amount of repeat work on an existing branch. The matching rule could not fund all actions on 92 roots and used the uncapped runs to set each remaining ceiling. It is an offline control.

On Pendulum, pooled visits could favor the one action that survived both searches if different actions were eliminated. This happened at just **one** of the 2,048 full-budget roots for Fresh. Weighting the means equally instead of by visits changed no recommendation. At 120 visits each finalist received 50 visits after merging and in the single tree. Fresh still changed 100 visit decisions relative to Single, compared with 108 at 128. The extra visit for one finalist cannot explain all the differences.

### Crossing Counts with Q on Pendulum

This extra analysis followed the main results. It compares Single with Repeat. Repeating a half tree doubles every count and leaves all its Q values intact. Each switch is a root where Visits chooses different physical actions. Keep the tie ranking fixed. Swap just the counts, then just the values. The last four columns tell which swaps reproduce the final action. Both Required means neither individual swap suffices.

| Panel | Visits | Eliminated Action | Roots | Switches | Counts Alone | Q Alone | Either | Both Required |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Development | 128 | Same | 983 | 34 | 31 | 0 | 0 | 3 |
| Development | 128 | Different | 41 | 38 | 1 | 0 | 0 | 37 |
| Replication | 128 | Same | 999 | 15 | 11 | 0 | 0 | 4 |
| Replication | 128 | Different | 25 | 21 | 1 | 0 | 0 | 20 |
| Development | 120 | Same | 983 | 30 | 0 | 30 | 0 | 0 |
| Development | 120 | Different | 41 | 37 | 1 | 0 | 0 | 36 |
| Replication | 120 | Same | 1000 | 13 | 0 | 13 | 0 | 0 |
| Replication | 120 | Different | 24 | 20 | 1 | 0 | 0 | 19 |

At 128 visits, Single has one leader by count. A change to Q alone cannot displace it. Swapping just the counts reproduced 44 of 108 changes. The other 64 needed both inputs. At 120 visits, 43 of 100 changes occurred despite an identical physical visit vector. The new Q ranking sufficed for every one of those. Another 55 needed both changes and two needed counts alone. This separates inputs to the decision on stored trees. It does not estimate how Q would evolve under an intervention on the search itself.

## Dependence between Trees

At each of 256 roots per task and panel, use 16 permutations to vary the difference between Q for the last and first physical actions. Each root has its own mean for each stream. The variances below pool the centered sums of squares with 15 degrees of freedom per root, including constant groups. Pair variances refer to the equal-weight average of the two differences.

| Panel and Task | Roots | Constant First/Fresh/Reverse | First Variance | Fresh Correlation | Fresh Pair Variance | Reverse Correlation | Reverse Pair Variance |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Development Cart | 256 | 21/21/21 | 0.775049 | +0.0271 | 0.382484 | -0.3677 | 0.240219 |
| Development Pendulum | 256 | 0/0/0 | 2.2621e-06 | -0.0971 | 1.06415e-06 | -0.8898 | 1.25312e-07 |
| Replication Cart | 256 | 22/22/22 | 0.620472 | -0.0032 | 0.302686 | -0.3562 | 0.194779 |
| Replication Pendulum | 256 | 0/0/0 | 1.64402e-06 | -0.0712 | 7.67514e-07 | -0.9476 | 4.3453e-08 |

Reversing the order induced negative correlations and smaller pair variance than drawing independently on both tasks. Pendulum had the stronger effect, with correlations below −0.88. Yet the full-budget Visits comparison of Reverse with Fresh changed sign across panels. Reducing variance in this one contrast leaves errors shared by both trees, including any bias from evaluating paths of different lengths with a zero continuation.

## Reproduce

The runs used Rust 1.100.1 on x86-64 and one logical CPU per panel. To replay both saved panels and export all 1,024 paired starts, run the first three lines below. The remaining commands repeat the original searches and check every byte against the archives.

```sh
d=crates/bench/compare/representation/auxiliary/forest
python3 -BS "$d/review.py" --readme
python3 -BS "$d/review.py" --pairs > pairs.csv
out=$(mktemp -d)
export RAYON_NUM_THREADS=2 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for name in development replication
do
    flag=--forest
    if [ "$name" = replication ]
    then
        flag=--forest-repeat
    fi
    cargo run --release --locked --manifest-path crates/burn/Cargo.toml \
        --no-default-features --features cpu-fast,search,mlp-plan \
        --example auxiliary -- "$flag" > "$out/$name.jsonl"
done
python3 -BS "$d/review.py" --raw "$out" --readme
```
