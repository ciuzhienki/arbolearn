# Why More Visits Can Hurt

On CartPole the search with zero leaf values lost **120.36 steps** when the budget rose from 32 to 128. The loss appeared on all 256 new starts. Counting each prediction only once at the final decision left every return unchanged. Reversing just one of the two action orders reduced the 32-visit score from 207 to about 87.

On Pendulum, estimating the remaining reward and choosing the highest empirical Q at 128 visits gained **656.50 points** on average. It still lost on 72 starts. There were no repeated visits to a known boundary under the original policy on this task.

## Confirmation

The [protocol](protocol.md) and [checksum](protocol.sha256) precede this run. The two comparisons follow the [length experiment](../horizon/README.md). Each block contains 32 starts paired across policies. The eight blocks per task use new seeds. Each policy controls its own trajectory. Values after ± are standard errors across paired block means. Blocks and Starts count improvements and losses. Worst is the smallest individual difference. Ties contribute to neither count.

| Task | Comparison | Effect | Blocks | Starts | Worst |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cart | Base 128 vs 32 | -120.359 ± 0.525 | 0/8 | 0/256 | -146.00 |
| Pendulum | Fill Q vs Base at 128 | +656.495 ± 48.087 | 8/0 | 184/72 | -686.73 |

## The Two Orders

Base gives a live leaf zero. Fill predicts the discounted sum of the mean reward over the remaining steps to depth 16. Each block estimates the mean from 1,024 separate uniform transitions. Both use the search recommendation. The Q variants choose the first largest empirical Q. RootOrder reverses only the initial menu. InsideOrder reverses all later menus. Neither changes which physical action an ID selects.

| Task and Variant | 32 | 128 | 128 vs 32 | Blocks | Starts | Worst | Effect vs Base at 32 | Effect vs Base at 128 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cart Base | 207.09 | 86.73 | -120.359 ± 0.525 | 0/8 | 0/256 | -146.00 | +0.000 ± 0.000 | +0.000 ± 0.000 |
| Cart Fill | 93.55 | 138.91 | +45.359 ± 1.799 | 8/0 | 256/0 | 31.00 | -113.543 ± 1.873 | +52.176 ± 0.345 |
| Cart BaseQ | 207.09 | 86.73 | -120.359 ± 0.525 | 0/8 | 0/256 | -146.00 | +0.000 ± 0.000 | +0.000 ± 0.000 |
| Cart FillQ | 93.55 | 138.91 | +45.359 ± 1.799 | 8/0 | 256/0 | 31.00 | -113.543 ± 1.873 | +52.176 ± 0.345 |
| Cart BaseToFill | 499.77 | 86.73 | -413.031 ± 0.120 | 0/8 | 0/256 | -419.00 | +292.672 ± 0.481 | +0.000 ± 0.000 |
| Cart FillToBase | 25.10 | 85.70 | +60.602 ± 1.789 | 8/0 | 202/0 | 0.00 | -181.996 ± 2.040 | -1.035 ± 0.616 |
| Cart BaseOnce | 207.09 | 86.73 | -120.359 ± 0.525 | 0/8 | 0/256 | -146.00 | +0.000 ± 0.000 | +0.000 ± 0.000 |
| Cart FillOnce | 93.55 | 138.91 | +45.359 ± 1.799 | 8/0 | 256/0 | 31.00 | -113.543 ± 1.873 | +52.176 ± 0.345 |
| Cart TerminalOnce | 207.09 | 86.23 | -120.867 ± 0.527 | 0/8 | 0/256 | -144.00 | +0.000 ± 0.000 | -0.508 ± 0.070 |
| Cart CutoffOnce | 207.09 | 91.28 | -115.816 ± 0.507 | 0/8 | 0/256 | -140.00 | +0.000 ± 0.000 | +4.543 ± 0.109 |
| Cart Short | 138.82 | 138.82 | +0.000 ± 0.000 | 0/0 | 0/0 | 0.00 | -68.277 ± 0.201 | +52.082 ± 0.349 |
| Cart Long | 207.09 | 85.85 | -121.246 ± 0.526 | 0/8 | 0/256 | -146.00 | +0.000 ± 0.000 | -0.887 ± 0.104 |
| Cart RootOrder | 87.03 | 87.31 | +0.285 ± 0.285 | 1/0 | 1/0 | 0.00 | -120.066 ± 0.576 | +0.578 ± 0.082 |
| Cart InsideOrder | 87.47 | 87.47 | +0.000 ± 0.000 | 0/0 | 0/0 | 0.00 | -119.621 ± 0.308 | +0.738 ± 0.240 |
| Cart Even | 42.98 | 114.62 | +71.637 ± 3.277 | 8/0 | 256/0 | 17.00 | -164.113 ± 3.206 | +27.883 ± 0.284 |

The root actions received equal visits throughout. Short capped depth at eight and removed the decline at a cost of 68.28 steps at 32 visits. Long doubled the usual depth to 32 and retained the decline. Even set the multiplier of Q to zero under uniform priors and chose the highest Q at the end. The two root counts stayed equal. More balanced visits inside the tree raised return at 128 and lowered it at 32.

Both order changes removed almost the entire advantage at 32. On the trees encountered by BaseToFill at that budget there were 63,968 exact ties in the revised score and 63,900 changes from the search recommendation. These counts can overlap. They do not measure how often a tie caused a change. A [follow-up with both orders](../order/README.md) measures the overlap and tests the two tie rules separately.

## Pendulum

| Task and Variant | 32 | 128 | 128 vs 32 | Blocks | Starts | Worst | Effect vs Base at 32 | Effect vs Base at 128 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pendulum Base | -1218.43 | -1156.88 | +61.546 ± 3.982 | 8/0 | 188/0 | 0.00 | +0.000 ± 0.000 | +0.000 ± 0.000 |
| Pendulum Fill | -1218.06 | -1149.18 | +68.880 ± 4.952 | 8/0 | 159/31 | -0.70 | +0.371 ± 0.357 | +7.705 ± 3.075 |
| Pendulum BaseQ | -1530.51 | -1131.45 | +399.054 ± 30.122 | 8/0 | 129/51 | -640.60 | -312.079 ± 29.689 | +25.428 ± 54.746 |
| Pendulum FillQ | -869.27 | -500.39 | +368.886 ± 71.585 | 8/0 | 206/48 | -1324.30 | +349.155 ± 60.814 | +656.495 ± 48.087 |
| Pendulum BaseToFill | -915.46 | -1068.26 | -152.793 ± 46.886 | 0/8 | 48/206 | -1199.32 | +302.964 ± 56.744 | +88.625 ± 22.350 |
| Pendulum FillToBase | -1534.79 | -1671.07 | -136.280 ± 22.697 | 0/8 | 67/75 | -1743.32 | -316.363 ± 20.754 | -514.190 ± 33.338 |
| Pendulum BaseOnce | -1530.51 | -1131.45 | +399.054 ± 30.122 | 8/0 | 129/51 | -640.60 | -312.079 ± 29.689 | +25.428 ± 54.746 |
| Pendulum FillOnce | -869.27 | -518.08 | +351.198 ± 67.286 | 8/0 | 195/59 | -1324.30 | +349.155 ± 60.814 | +638.807 ± 45.756 |
| Pendulum TerminalOnce | -1530.51 | -1131.45 | +399.054 ± 30.122 | 8/0 | 129/51 | -640.60 | -312.079 ± 29.689 | +25.428 ± 54.746 |
| Pendulum CutoffOnce | -1530.51 | -1131.45 | +399.054 ± 30.122 | 8/0 | 129/51 | -640.60 | -312.079 ± 29.689 | +25.428 ± 54.746 |
| Pendulum Short | -1218.43 | -1156.88 | +61.546 ± 3.982 | 8/0 | 188/0 | 0.00 | +0.000 ± 0.000 | +0.000 ± 0.000 |
| Pendulum Long | -1218.43 | -1156.88 | +61.546 ± 3.982 | 8/0 | 188/0 | 0.00 | +0.000 ± 0.000 | +0.000 ± 0.000 |
| Pendulum RootOrder | -1218.43 | -1156.88 | +61.546 ± 3.982 | 8/0 | 188/0 | 0.00 | +0.000 ± 0.000 | +0.000 ± 0.000 |
| Pendulum InsideOrder | -1218.43 | -1157.05 | +61.386 ± 3.897 | 8/0 | 188/0 | 0.00 | -0.002 ± 0.003 | -0.163 ± 0.234 |
| Pendulum Even | -1160.27 | -1030.93 | +129.338 ± 27.771 | 8/0 | 66/0 | 0.00 | +58.160 ± 39.677 | +125.952 ± 31.296 |

The order effects on the original recommendation were small here. Even also changes which of the three root actions survive sequential halving. Playing the highest Q with zero leaf estimates at 32 visits lost 312.08 relative to the recommendation. Using the same rule with filled leaves gained 349.16 relative to Base.

## Allocation and Final Values

BaseToFill runs Base, then reads out the highest Q after replacing each live leaf value with Fill on those same paths. FillToBase does the reverse. The [replay](../../../../../burn/bench/auxiliary/frontier.rs) shapes each transition by adding the discounted change in the successor's estimate and subtracting the change in the parent's estimate. Adding the root change back restores the shifted return. The changes telescope along a path. True terminals have zero continuation discount. At a depth cutoff the remaining horizon is zero. A time limit with positive discount before that point would require a separate check. The program compares both sets of replayed Q values against direct path totals at every decision.

Readout measures (FillQ − Fill) − (BaseQ − Base). Allocation measures (FillQ − FillToBase) − (BaseToFill − BaseQ). The second expression tests how much more a filled value helps the final Q when allocation also used that value. Change compares the interactions at 128 and 32 visits. These are differences in control returns over paired starts. Only the replay within a single decision holds the paths fixed.

| Task | Readout 32 | Readout 128 | Change | Allocation 32 | Allocation 128 | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cart | +0.000 ± 0.000 | +0.000 ± 0.000 | +0.000 ± 0.000 | -224.219 ± 3.139 | +53.211 ± 0.553 | +277.430 ± 2.932 |
| Pendulum | +660.864 ± 65.256 | +623.363 ± 42.119 | -37.502 ± 66.997 | +50.475 ± 26.007 | +1107.487 ± 56.676 | +1057.013 ± 47.130 |

On Pendulum, the interaction with the final choice persisted at both budgets. The interaction with allocation grew by 1,057.01. Applying the final correction to BaseQ alone gained 63.20 at 128 visits. Changing allocation as well gained a further 567.87. Reversing the correction on the new allocation lost 1,170.69. The result gives no general ordering of the two value estimates on arbitrary trees.

| Task and Visits | Base to Fill vs Base Q | Fill Q vs Base to Fill | Fill to Base vs Base Q | Fill Q vs Fill to Base | Base Once vs Base Q | Fill Once vs Fill Q |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cart 32 | +292.672 ± 0.481 | -406.215 ± 1.665 | -181.996 ± 2.040 | +68.453 ± 3.091 | +0.000 ± 0.000 | +0.000 ± 0.000 |
| Cart 128 | +0.000 ± 0.000 | +52.176 ± 0.345 | -1.035 ± 0.616 | +53.211 ± 0.553 | +0.000 ± 0.000 | +0.000 ± 0.000 |
| Pendulum 32 | +615.044 ± 63.313 | +46.191 ± 10.500 | -4.283 ± 18.320 | +665.518 ± 66.432 | +0.000 ± 0.000 | +0.000 ± 0.000 |
| Pendulum 128 | +63.197 ± 50.777 | +567.870 ± 33.944 | -539.617 ± 38.602 | +1170.685 ± 33.322 | +0.000 ± 0.000 | -17.688 ± 6.149 |

## Where the Visits Went

A new transition counts the first prediction at every expanded node, including internal nodes and first hits at terminals and depth cutoffs. Terminal and Cutoff count **additional** visits to those boundaries per decision. For each root action, new transitions plus both kinds of repeat must equal its visits. The sum of new transitions must agree with measured recurrent predictions. Checking the tree adds CPU work. The tables count model calls and omit timing. Only policies using Fill need calibration for play.

BaseOnce and FillOnce keep the first prediction at each node when averaging Q. TerminalOnce and CutoffOnce remove only one kind of repeat from BaseQ. All still spend the original visits during search. Counting distinct predictions changes the averaging weights. It does not make the predictions independent. On CartPole at 128 visits, the search made only 39.49 new predictions per decision. Even so, discarding both kinds of repeat at the end recovered none of the lost steps.

Eligible interior nodes received at least one outgoing visit per action on average. Omitted counts those that still skipped an action. Unequal counts roots with unequal visits. Overrides count changes from **each tree's own recommendation**. Ties and Close count roots with a top score gap of zero or at most 10⁻¹⁰, respectively. The score is the variant's final Q, or ordinary empirical Q for recommendation play. Close includes exact ties. The tolerance never affects play.

| Task, Visits, and Variant | Decisions | New | New per Decision | Terminal | Cutoff | Omitted / Eligible | Unequal | Overrides | Ties | Close |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cart 32 Base | 53016 | 1627083 | 30.69 | 1.31 | 0.00 | 0 / 723003 | 0 | 0 | 24924 | 24924 |
| Cart 32 Fill | 23949 | 742997 | 31.02 | 0.98 | 0.00 | 0 / 324012 | 0 | 0 | 10505 | 10505 |
| Cart 32 BaseQ | 53016 | 1627083 | 30.69 | 1.31 | 0.00 | 0 / 723003 | 0 | 0 | 24924 | 24924 |
| Cart 32 FillQ | 23949 | 742997 | 31.02 | 0.98 | 0.00 | 0 / 324012 | 0 | 0 | 10505 | 10505 |
| Cart 32 BaseToFill | 127940 | 4093129 | 31.99 | 0.01 | 0.00 | 0 / 1790749 | 0 | 63900 | 63968 | 63968 |
| Cart 32 FillToBase | 6425 | 153566 | 23.90 | 8.10 | 0.00 | 0 / 60340 | 0 | 1737 | 1972 | 1988 |
| Cart 32 BaseOnce | 53016 | 1627083 | 30.69 | 1.31 | 0.00 | 0 / 723003 | 0 | 0 | 24924 | 24924 |
| Cart 32 FillOnce | 23949 | 742997 | 31.02 | 0.98 | 0.00 | 0 / 324012 | 0 | 0 | 10505 | 10505 |
| Cart 32 TerminalOnce | 53016 | 1627083 | 30.69 | 1.31 | 0.00 | 0 / 723003 | 0 | 0 | 24924 | 24924 |
| Cart 32 CutoffOnce | 53016 | 1627083 | 30.69 | 1.31 | 0.00 | 0 / 723003 | 0 | 0 | 24924 | 24924 |
| Cart 32 Short | 35537 | 997294 | 28.06 | 3.07 | 0.86 | 0 / 463110 | 0 | 0 | 16325 | 16325 |
| Cart 32 Long | 53016 | 1627083 | 30.69 | 1.31 | 0.00 | 0 / 723003 | 0 | 0 | 24924 | 24924 |
| Cart 32 RootOrder | 22279 | 522892 | 23.47 | 8.53 | 0.00 | 0 / 225232 | 0 | 0 | 8835 | 8835 |
| Cart 32 InsideOrder | 22393 | 525384 | 23.46 | 8.54 | 0.00 | 0 / 226290 | 0 | 0 | 8886 | 8886 |
| Cart 32 Even | 11003 | 326584 | 29.68 | 2.32 | 0.00 | 0 / 145022 | 0 | 5392 | 5524 | 5524 |
| Cart 128 Base | 22204 | 876748 | 39.49 | 83.64 | 4.87 | 0 / 416170 | 0 | 0 | 3004 | 3004 |
| Cart 128 Fill | 35561 | 4396366 | 123.63 | 4.37 | 0.00 | 0 / 2121189 | 0 | 0 | 16089 | 16104 |
| Cart 128 BaseQ | 22204 | 876748 | 39.49 | 83.64 | 4.87 | 0 / 416170 | 0 | 0 | 3004 | 3004 |
| Cart 128 FillQ | 35561 | 4396366 | 123.63 | 4.37 | 0.00 | 0 / 2121189 | 0 | 0 | 16089 | 16104 |
| Cart 128 BaseToFill | 22204 | 876748 | 39.49 | 83.64 | 4.87 | 0 / 416170 | 0 | 0 | 3004 | 3004 |
| Cart 128 FillToBase | 21939 | 1916657 | 87.36 | 40.64 | 0.00 | 0 / 784645 | 0 | 7699 | 1628 | 1628 |
| Cart 128 BaseOnce | 22204 | 876748 | 39.49 | 83.64 | 4.87 | 0 / 416170 | 0 | 0 | 3004 | 3004 |
| Cart 128 FillOnce | 35561 | 4396394 | 123.63 | 4.37 | 0.00 | 0 / 2121203 | 0 | 68 | 16024 | 16111 |
| Cart 128 TerminalOnce | 22074 | 858330 | 38.88 | 84.73 | 4.39 | 0 / 407091 | 0 | 358 | 2527 | 2527 |
| Cart 128 CutoffOnce | 23367 | 1062680 | 45.48 | 73.83 | 8.69 | 0 / 507973 | 0 | 6156 | 2215 | 2215 |
| Cart 128 Short | 35537 | 997294 | 28.06 | 57.67 | 42.27 | 0 / 463110 | 0 | 0 | 16325 | 16325 |
| Cart 128 Long | 21977 | 859500 | 39.11 | 88.89 | 0.00 | 0 / 407773 | 0 | 0 | 2318 | 2318 |
| Cart 128 RootOrder | 22352 | 846858 | 37.89 | 86.02 | 4.09 | 0 / 401077 | 0 | 0 | 1424 | 1424 |
| Cart 128 InsideOrder | 22393 | 848120 | 37.87 | 86.00 | 4.13 | 0 / 401667 | 0 | 0 | 1420 | 1420 |
| Cart 128 Even | 29342 | 3583013 | 122.11 | 5.89 | 0.00 | 0 / 1742196 | 0 | 15516 | 12973 | 12973 |

| Task, Visits, and Variant | Decisions | New | New per Decision | Terminal | Cutoff | Omitted / Eligible | Unequal | Overrides | Ties | Close |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pendulum 32 Base | 51200 | 1638400 | 32.00 | 0.00 | 0.00 | 0 / 445918 | 51200 | 0 | 0 | 0 |
| Pendulum 32 Fill | 51200 | 1638400 | 32.00 | 0.00 | 0.00 | 1194 / 433936 | 51200 | 0 | 0 | 0 |
| Pendulum 32 BaseQ | 51200 | 1638400 | 32.00 | 0.00 | 0.00 | 0 / 450448 | 51200 | 47239 | 0 | 0 |
| Pendulum 32 FillQ | 51200 | 1638400 | 32.00 | 0.00 | 0.00 | 880 / 437212 | 51200 | 14542 | 0 | 0 |
| Pendulum 32 BaseToFill | 51200 | 1638400 | 32.00 | 0.00 | 0.00 | 0 / 440398 | 51200 | 16503 | 0 | 0 |
| Pendulum 32 FillToBase | 51200 | 1638400 | 32.00 | 0.00 | 0.00 | 1590 / 437835 | 51200 | 47458 | 0 | 0 |
| Pendulum 32 BaseOnce | 51200 | 1638400 | 32.00 | 0.00 | 0.00 | 0 / 450448 | 51200 | 47239 | 0 | 0 |
| Pendulum 32 FillOnce | 51200 | 1638400 | 32.00 | 0.00 | 0.00 | 880 / 437212 | 51200 | 14542 | 0 | 0 |
| Pendulum 32 TerminalOnce | 51200 | 1638400 | 32.00 | 0.00 | 0.00 | 0 / 450448 | 51200 | 47239 | 0 | 0 |
| Pendulum 32 CutoffOnce | 51200 | 1638400 | 32.00 | 0.00 | 0.00 | 0 / 450448 | 51200 | 47239 | 0 | 0 |
| Pendulum 32 Short | 51200 | 1638400 | 32.00 | 0.00 | 0.00 | 0 / 445918 | 51200 | 0 | 0 | 0 |
| Pendulum 32 Long | 51200 | 1638400 | 32.00 | 0.00 | 0.00 | 0 / 445918 | 51200 | 0 | 0 | 0 |
| Pendulum 32 RootOrder | 51200 | 1638400 | 32.00 | 0.00 | 0.00 | 0 / 445918 | 51200 | 0 | 0 | 0 |
| Pendulum 32 InsideOrder | 51200 | 1638400 | 32.00 | 0.00 | 0.00 | 0 / 445920 | 51200 | 0 | 0 | 0 |
| Pendulum 32 Even | 51200 | 1638400 | 32.00 | 0.00 | 0.00 | 0 / 460800 | 51200 | 49887 | 0 | 0 |
| Pendulum 128 Base | 51200 | 6553600 | 128.00 | 0.00 | 0.00 | 0 / 1526052 | 51200 | 0 | 0 | 0 |
| Pendulum 128 Fill | 51200 | 6455922 | 126.09 | 0.00 | 1.91 | 1313 / 1583867 | 51200 | 0 | 0 | 0 |
| Pendulum 128 BaseQ | 51200 | 6553600 | 128.00 | 0.00 | 0.00 | 0 / 1509441 | 51200 | 34082 | 0 | 0 |
| Pendulum 128 FillQ | 51200 | 6076875 | 118.69 | 0.00 | 9.31 | 154 / 1757980 | 51200 | 10000 | 0 | 0 |
| Pendulum 128 BaseToFill | 51200 | 6553600 | 128.00 | 0.00 | 0.00 | 0 / 1520044 | 51200 | 18723 | 0 | 0 |
| Pendulum 128 FillToBase | 51200 | 6523238 | 127.41 | 0.00 | 0.59 | 719 / 1598018 | 51200 | 50724 | 0 | 0 |
| Pendulum 128 BaseOnce | 51200 | 6553600 | 128.00 | 0.00 | 0.00 | 0 / 1509441 | 51200 | 34082 | 0 | 0 |
| Pendulum 128 FillOnce | 51200 | 6374058 | 124.49 | 0.00 | 3.51 | 159 / 1783856 | 51200 | 25100 | 0 | 0 |
| Pendulum 128 TerminalOnce | 51200 | 6553600 | 128.00 | 0.00 | 0.00 | 0 / 1509441 | 51200 | 34082 | 0 | 0 |
| Pendulum 128 CutoffOnce | 51200 | 6553600 | 128.00 | 0.00 | 0.00 | 0 / 1509441 | 51200 | 34082 | 0 | 0 |
| Pendulum 128 Short | 51200 | 6543548 | 127.80 | 0.00 | 0.20 | 0 / 1524416 | 51200 | 0 | 0 | 0 |
| Pendulum 128 Long | 51200 | 6553600 | 128.00 | 0.00 | 0.00 | 0 / 1526052 | 51200 | 0 | 0 | 0 |
| Pendulum 128 RootOrder | 51200 | 6553600 | 128.00 | 0.00 | 0.00 | 0 / 1526052 | 51200 | 0 | 0 | 0 |
| Pendulum 128 InsideOrder | 51200 | 6553600 | 128.00 | 0.00 | 0.00 | 0 / 1525729 | 51200 | 0 | 0 | 0 |
| Pendulum 128 Even | 51200 | 6553600 | 128.00 | 0.00 | 0.00 | 0 / 1536000 | 51200 | 49053 | 0 | 0 |

## Repeat

Run from the repository root. The simulation and tree audit use Rust. Omit `--raw` to check only the archive with the Python standard library. Floating-point differences can change ties.

```sh
d=crates/bench/compare/representation/auxiliary
(cd "$d/frontier" && sha256sum -c protocol.sha256 blocks.sha256)
cargo run --release --locked --manifest-path crates/burn/Cargo.toml \
  --no-default-features --features cpu-fast,search --example auxiliary \
  -- --frontier > frontier.jsonl
python3 -BS "$d/frontier.py" --readme --raw frontier.jsonl
python3 -BS "$d/frontier.py" --pairs
```
