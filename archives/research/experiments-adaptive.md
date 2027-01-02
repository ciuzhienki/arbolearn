# Budget adaptation and stopping

The CPU runs used ARM64. The GPU runs used [HW6](../../crates/bench/measurements/hardware.md). See [reproduction commands](../../docs/verification.md#root-experiments), [paired results](../../docs/design-evidence.md#when-to-adapt-the-candidate-count) and the [simultaneous game design](../../docs/design/sampled.md#private-signals-and-random-matrices). All measurements here concern the working tree. The published comparison snapshots have separate provenance.

## Terminal choices and paired searches

The terminal check paired early stopping with the full budget. It counted 1201/2016 early exits and 45662/69696 visits saved with identical moves. Terminal visits need no additional evaluations.

Each joint gap uses exact best responses to the two empirical distributions from one simulation stream. In the prior test, `fixed/auto/all` refers to cap 16, the budget formula and a cap as large as the budget. The + and − counts give adaptive gains and losses against the fixed cap. In the Othello test, `Inherit` credits earlier visits, `Restart` uses fresh quotas and `Extend` tracks at the root for the second half. Each optimal count is out of 1,600. The last three entries give regret of play, visit sampling and the improved policy.

```text
running 4 tests
test sampled::_tests::_joint::experiment_joint_gap ... visits=64 mean=0.41169 worst=0.75236 worse=0
visits=256 mean=0.29424 worst=0.47656 worse=13
visits=1024 mean=0.17592 worst=0.27720 worse=4
visits=4096 mean=0.09399 worst=0.15144 worse=0
visits=16384 mean=0.04781 worst=0.06973 worse=1
ok
test search::_experiments::_bandits::experiment_bandit_regret ... arms visits rule seeds optimal mean_regret wins_vs_default losses_vs_default
8 16 default 1024 355 0.163330 0 0
8 16 budget 1024 281 0.181396 61 135
8 16 puct 1024 341 0.166748 59 73
8 16 uct 1024 257 0.187256 33 131
8 16 uncapped 1024 355 0.163330 0 0
8 64 default 1024 620 0.098633 0 0
8 64 budget 1024 620 0.098633 0 0
8 64 puct 1024 635 0.094971 113 98
8 64 uct 1024 592 0.105469 114 142
8 64 uncapped 1024 620 0.098633 0 0
8 256 default 1024 949 0.018311 0 0
8 256 budget 1024 949 0.018311 0 0
8 256 puct 1024 993 0.007568 51 7
8 256 uct 1024 973 0.012451 52 28
8 256 uncapped 1024 949 0.018311 0 0
64 16 default 1024 20 0.245117 0 0
64 16 budget 1024 31 0.242432 13 2
64 16 puct 1024 27 0.243408 7 0
64 16 uct 1024 11 0.247314 4 13
64 16 uncapped 1024 20 0.245117 0 0
64 64 default 1024 84 0.229492 0 0
64 64 budget 1024 84 0.229492 0 0
64 64 puct 1024 55 0.236572 21 50
64 64 uct 1024 11 0.247314 3 76
64 64 uncapped 1024 20 0.245117 6 70
64 256 default 1024 183 0.205322 0 0
64 256 budget 1024 269 0.184326 141 55
64 256 puct 1024 303 0.176025 168 48
64 256 uct 1024 100 0.225586 65 148
64 256 uncapped 1024 348 0.165039 245 80
ok
test search::_experiments::_bandits::experiment_prior_reliability ... Zero 16 flat fixed/auto/all [25, 41, 25] +18 -2
Zero 16 head fixed/auto/all [192, 296, 192] +135 -31
Zero 16 tail fixed/auto/all [0, 0, 0] +0 -0
Zero 128 flat fixed/auto/all [152, 160, 119] +41 -33
Zero 128 head fixed/auto/all [805, 706, 403] +45 -144
Zero 128 tail fixed/auto/all [7, 28, 19] +22 -1
Zero 256 flat fixed/auto/all [195, 269, 342] +133 -59
Zero 256 head fixed/auto/all [937, 767, 757] +13 -183
Zero 256 tail fixed/auto/all [29, 95, 125] +78 -12
Drawn 16 flat fixed/auto/all [26, 42, 26] +19 -3
Drawn 16 head fixed/auto/all [97, 132, 97] +44 -9
Drawn 16 tail fixed/auto/all [15, 19, 15] +7 -3
Drawn 128 flat fixed/auto/all [99, 97, 59] +15 -17
Drawn 128 head fixed/auto/all [322, 315, 162] +39 -46
Drawn 128 tail fixed/auto/all [59, 60, 28] +10 -9
Drawn 256 flat fixed/auto/all [139, 137, 148] +34 -36
Drawn 256 head fixed/auto/all [461, 403, 421] +39 -97
Drawn 256 tail fixed/auto/all [81, 90, 89] +23 -14
ok
test search::_experiments::_design::experiment_inherited_quotas ... empties=10 seed=11301
score=false sharp=false budget=16 n=1600 m=5 affected=1327
Control 1021 -0 +0 p=1.00000e0 delta=+0.00±0.00 evals=17.00 regret=0.6181/0.8906/0.7442
Candidates 1000 -136 +115 p=2.06720e-1 delta=-1.31±1.94 evals=16.98 regret=0.6469/0.8893/0.7980
score=false sharp=false budget=64 n=1600 m=16 affected=0
Control 1189 -0 +0 p=1.00000e0 delta=+0.00±0.00 evals=64.49 regret=0.4331/0.8072/0.5308
Inherit 1210 -155 +176 p=2.71613e-1 delta=+1.31±2.23 evals=64.44 regret=0.4131/0.8222/0.5199
Restart 1206 -159 +176 p=3.82052e-1 delta=+1.06±2.24 evals=64.40 regret=0.4075/0.8084/0.5031
Extend 1203 -137 +151 p=4.43712e-1 delta=+0.88±2.08 evals=64.49 regret=0.4163/0.6734/0.4973
score=false sharp=false budget=256 n=1600 m=42 affected=0
Control 1333 -0 +0 p=1.00000e0 delta=+0.00±0.00 evals=243.08 regret=0.2650/0.7209/0.2919
Inherit 1352 -106 +125 p=2.36222e-1 delta=+1.19±1.86 evals=243.74 regret=0.2419/0.7415/0.2824
Restart 1360 -100 +127 p=8.41790e-2 delta=+1.69±1.84 evals=243.68 regret=0.2412/0.7259/0.2732
Extend 1349 -96 +112 p=2.98296e-1 delta=+1.00±1.77 evals=236.97 regret=0.2506/0.5153/0.2722
score=false sharp=true budget=16 n=1600 m=5 affected=1327
Control 1191 -0 +0 p=1.00000e0 delta=+0.00±0.00 evals=16.89 regret=0.4244/0.7587/0.4943
Candidates 1189 -14 +12 p=8.45019e-1 delta=-0.12±0.62 evals=16.80 regret=0.4269/0.6489/0.5089
score=false sharp=true budget=64 n=1600 m=16 affected=0
Control 1247 -0 +0 p=1.00000e0 delta=+0.00±0.00 evals=61.96 regret=0.3631/0.6842/0.3967
Inherit 1241 -16 +10 p=3.26940e-1 delta=-0.38±0.62 evals=61.80 regret=0.3681/0.7031/0.3919
Restart 1239 -29 +21 p=3.22236e-1 delta=-0.50±0.87 evals=61.85 regret=0.3706/0.6794/0.3866
Extend 1233 -38 +24 p=9.79544e-2 delta=-0.88±0.96 evals=62.42 regret=0.3787/0.5425/0.3970
score=false sharp=true budget=256 n=1600 m=42 affected=0
Control 1309 -0 +0 p=1.00000e0 delta=+0.00±0.00 evals=222.51 regret=0.2969/0.6886/0.3164
Inherit 1307 -25 +23 p=8.85433e-1 delta=-0.12±0.85 evals=222.42 regret=0.2988/0.7027/0.3043
Restart 1306 -28 +25 p=7.83846e-1 delta=-0.19±0.89 evals=221.98 regret=0.2988/0.6910/0.3061
Extend 1310 -47 +48 p=1.00000e0 delta=+0.06±1.19 evals=215.91 regret=0.2994/0.5134/0.3099
empties=11 seed=11302
score=false sharp=false budget=16 n=1600 m=5 affected=1382
Control 985 -0 +0 p=1.00000e0 delta=+0.00±0.00 evals=17.00 regret=0.6619/0.8736/0.7577
Candidates 1005 -123 +143 p=2.43981e-1 delta=+1.25±2.00 evals=16.99 regret=0.6488/0.8582/0.8005
score=false sharp=false budget=64 n=1600 m=16 affected=0
Control 1167 -0 +0 p=1.00000e0 delta=+0.00±0.00 evals=64.52 regret=0.4619/0.7914/0.5747
Inherit 1179 -167 +179 p=5.54339e-1 delta=+0.75±2.28 evals=64.54 regret=0.4381/0.7956/0.5462
Restart 1179 -170 +182 p=5.57734e-1 delta=+0.75±2.30 evals=64.53 regret=0.4431/0.7894/0.5356
Extend 1188 -151 +172 p=2.65753e-1 delta=+1.31±2.20 evals=64.61 regret=0.4288/0.6643/0.5063
score=false sharp=false budget=256 n=1600 m=42 affected=0
Control 1341 -0 +0 p=1.00000e0 delta=+0.00±0.00 evals=248.27 regret=0.2562/0.6948/0.3207
Inherit 1347 -105 +111 p=7.33789e-1 delta=+0.38±1.80 evals=248.17 regret=0.2587/0.7236/0.3174
Restart 1339 -119 +117 p=9.48117e-1 delta=-0.12±1.88 evals=248.09 regret=0.2600/0.7157/0.3159
Extend 1337 -106 +102 p=8.35282e-1 delta=-0.25±1.77 evals=244.87 regret=0.2700/0.5214/0.2961
score=false sharp=true budget=16 n=1600 m=5 affected=1382
Control 1252 -0 +0 p=1.00000e0 delta=+0.00±0.00 evals=16.91 regret=0.3675/0.7291/0.4331
Candidates 1253 -15 +16 p=1.00000e0 delta=+0.06±0.68 evals=16.81 regret=0.3681/0.5873/0.4601
score=false sharp=true budget=64 n=1600 m=16 affected=0
Control 1300 -0 +0 p=1.00000e0 delta=+0.00±0.00 evals=62.19 regret=0.3094/0.6251/0.3574
Inherit 1294 -19 +13 p=3.77086e-1 delta=-0.38±0.69 evals=62.05 regret=0.3150/0.6504/0.3405
Restart 1292 -30 +22 p=3.31750e-1 delta=-0.50±0.88 evals=62.12 regret=0.3212/0.6317/0.3338
Extend 1289 -34 +23 p=1.84850e-1 delta=-0.69±0.92 evals=62.76 regret=0.3231/0.4947/0.3437
score=false sharp=true budget=256 n=1600 m=42 affected=0
Control 1339 -0 +0 p=1.00000e0 delta=+0.00±0.00 evals=227.92 regret=0.2625/0.6338/0.2763
Inherit 1353 -15 +29 p=4.87668e-2 delta=+0.88±0.81 evals=227.59 regret=0.2506/0.6494/0.2645
Restart 1346 -22 +29 p=4.01062e-1 delta=+0.44±0.87 evals=226.95 regret=0.2569/0.6351/0.2691
Extend 1348 -30 +39 p=3.35558e-1 delta=+0.56±1.02 evals=224.55 regret=0.2556/0.4582/0.2739
ok
```

## Confidence penalties

The [probe](../../crates/bench/compare/src/probe/sharp.rs) reuses the same 1,000 solved positions for every row. Each comparison starts with the visit leader. The fixed and adaptive penalties change only the recommendation and enable the required variance statistics. The half-range variant changes both PUCT constants and keeps the visit leader. Sign tests are paired and unadjusted.

```text
mcts-puct sharp=false budget=64 fixed 676/1000 vs 687/1000 -10 +21 p=7.07555e-2
mcts-puct sharp=false budget=64 adaptive 676/1000 vs 688/1000 -13 +25 p=7.29514e-2
mcts-puct sharp=false budget=64 half-range 676/1000 vs 656/1000 -124 +104 p=2.08185e-1
mcts-puct sharp=true budget=64 fixed 769/1000 vs 780/1000 -16 +27 p=1.26289e-1
mcts-puct sharp=true budget=64 adaptive 769/1000 vs 781/1000 -15 +27 p=8.84295e-2
mcts-puct sharp=true budget=64 half-range 769/1000 vs 768/1000 -10 +9 p=1.00000e0
mcts-puct sharp=false budget=256 fixed 758/1000 vs 783/1000 -8 +33 p=1.12221e-4
mcts-puct sharp=false budget=256 adaptive 758/1000 vs 783/1000 -9 +34 p=1.70155e-4
mcts-puct sharp=false budget=256 half-range 758/1000 vs 723/1000 -121 +86 p=1.79056e-2
mcts-puct sharp=true budget=256 fixed 797/1000 vs 807/1000 -6 +16 p=5.24788e-2
mcts-puct sharp=true budget=256 adaptive 797/1000 vs 807/1000 -6 +16 p=5.24788e-2
mcts-puct sharp=true budget=256 half-range 797/1000 vs 796/1000 -6 +5 p=1.00000e0
mcts-puct sharp=false budget=1024 fixed 827/1000 vs 833/1000 -8 +14 p=2.86279e-1
mcts-puct sharp=false budget=1024 adaptive 827/1000 vs 835/1000 -9 +17 p=1.68638e-1
mcts-puct sharp=false budget=1024 half-range 827/1000 vs 805/1000 -81 +59 p=7.55508e-2
mcts-puct sharp=true budget=1024 fixed 822/1000 vs 823/1000 -10 +11 p=1.00000e0
mcts-puct sharp=true budget=1024 adaptive 822/1000 vs 825/1000 -11 +14 p=6.90038e-1
mcts-puct sharp=true budget=1024 half-range 822/1000 vs 817/1000 -17 +12 p=4.58258e-1
mcts-uct sharp=false budget=64 fixed 653/1000 vs 610/1000 -90 +47 p=3.00182e-4
mcts-uct sharp=false budget=64 adaptive 653/1000 vs 658/1000 -34 +39 p=6.39973e-1
mcts-uct sharp=true budget=64 fixed 746/1000 vs 751/1000 -21 +26 p=5.60065e-1
mcts-uct sharp=true budget=64 adaptive 746/1000 vs 752/1000 -16 +22 p=4.17692e-1
mcts-uct sharp=false budget=256 fixed 788/1000 vs 768/1000 -26 +6 p=5.35053e-4
mcts-uct sharp=false budget=256 adaptive 788/1000 vs 780/1000 -14 +6 p=1.15318e-1
mcts-uct sharp=true budget=256 fixed 754/1000 vs 758/1000 -13 +17 p=5.84665e-1
mcts-uct sharp=true budget=256 adaptive 754/1000 vs 757/1000 -9 +12 p=6.63624e-1
mcts-uct sharp=false budget=1024 fixed 832/1000 vs 831/1000 -3 +2 p=1.00000e0
mcts-uct sharp=false budget=1024 adaptive 832/1000 vs 832/1000 -2 +2 p=1.00000e0
mcts-uct sharp=true budget=1024 fixed 781/1000 vs 781/1000 -2 +2 p=1.00000e0
mcts-uct sharp=true budget=1024 adaptive 781/1000 vs 781/1000 -2 +2 p=1.00000e0
ok
```

## JAX phase schedule

HW6 ran JAX 0.12.1 and Pgx 2.6.0. [Oracle mode](../../docs/design/accelerator.md#run-on-modal) passed 15 device tests and 1,152 Rust comparisons. The separate schedule benchmark compared the former per-visit table with the table of elimination boundaries, using the constant evaluator in [device_bench.py](../../crates/bench/compare/python/device_bench.py). Each batch cycles through 20 Othello midgames with 40 empty squares. The two compiled calls used identical inputs and keys from splitting seed zero into 22 keys. We alternated order, waited for all fields of the result and discarded two warm-ups per build. Every pair matched exactly on every output field.

Each line starts with batch size, visit budget and cap. Times are milliseconds for the full batch, rounded to four decimal places. Temporary bytes come from the compiler's memory analysis. Old values precede new values throughout. Changes in the size of the constant table need not predict a change in peak device memory or throughput.

```text
8 8 16 median [4.2753, 4.2879] temp [103176, 103176] samples [[4.4635, 4.2912, 4.3030, 4.2761, 4.2496, 4.2835, 4.2669, 4.2225, 4.3944, 4.5330, 4.6786, 4.2909, 4.4313, 4.1932, 4.2627, 4.1714, 4.2384, 4.1492, 4.2207, 4.2744], [4.4258, 4.3939, 4.3177, 4.3000, 4.2157, 4.2915, 4.3676, 4.2835, 4.3519, 4.1254, 4.6355, 4.7547, 4.2790, 4.2625, 4.1802, 4.1951, 4.4409, 4.2539, 4.1394, 4.2843]]
128 128 16 median [70.8024, 70.8932] temp [14905872, 14908680] samples [[61.8437, 71.5466, 61.4199, 71.0259, 70.9928, 61.0944, 60.1582, 70.8280, 70.8514, 70.8836, 71.3603, 70.8912, 70.3376, 70.4350, 61.4047, 61.2599, 71.3208, 61.5237, 71.4543, 70.7767], [61.2428, 71.2247, 72.3959, 70.8712, 70.5699, 70.7826, 60.6457, 71.0820, 71.0524, 61.5830, 70.9160, 70.9219, 73.5413, 70.3157, 61.4252, 71.2325, 70.9153, 70.7390, 71.1458, 61.2416]]
64 256 42 median [128.6099, 128.0666] temp [14701840, 14704392] samples [[149.8806, 128.9031, 127.6702, 127.5935, 126.9516, 131.7304, 126.7021, 126.6369, 127.1037, 128.0069, 135.7758, 130.7143, 128.5872, 129.6483, 129.4379, 127.7326, 149.2985, 127.7122, 128.6325, 150.0089], [127.1248, 127.1305, 126.7124, 127.4696, 166.5786, 133.1554, 126.7696, 126.5264, 126.7429, 148.6300, 149.9084, 135.0546, 129.1190, 150.7218, 128.2135, 127.9197, 148.5032, 128.7959, 127.2932, 127.3743]]
128 128 1 median [68.7837, 67.5578] temp [14905864, 14863352] samples [[69.0166, 78.7391, 70.8098, 71.7610, 68.3753, 68.4724, 79.8987, 79.3317, 68.8363, 68.7310, 67.7676, 79.4324, 79.0830, 67.9110, 67.4693, 67.8485, 67.5026, 67.7589, 68.3882, 80.0130], [66.6488, 76.8762, 66.6949, 78.1082, 67.5195, 67.9136, 77.1750, 77.3272, 77.6872, 67.5962, 67.0798, 77.7191, 76.9625, 67.4031, 67.4407, 66.4602, 66.8814, 66.3446, 77.7263, 67.4902]]
```
