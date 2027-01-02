# Measurements for the Design Checks

We used the working tree based on `e570b87` on x86-64 Linux with Rust 1.100.1 in release mode, Python 3.12.12, OpenSpiel 2.0.2 and NumPy 2.5.5. The [protocol and decisions](../../docs/design-evidence.md) and [sampled search comparisons](../../docs/design/sampled.md#isolating-one-wide-decision) give the commands and limitations. We report one complete set of aggregate outputs. The Othello data below also matched a replay with affinity limited to four CPUs.

## Paired Othello Results

Each block compares all settings to its first row. The columns after the variant name are hits, hits lost, hits gained, raw two-sided sign-test probability, difference in percentage points with an approximate 95% interval, mean evaluations and mean exact regret for play, visit weights and improved weights. We added depth and generator seed to the headers. `sharp=false` means one random playout. The `m` and `affected` fields describe the proposed budget-dependent candidate cap, applied only to `Candidates`. `Matched` disables catch-up and uses 233 visits for the static evaluator or 247 for random playouts.

```text
10 empty, seed 7301 score=false sharp=true budget=16 n=1600 m=5 affected=1291
Control 1212 -0 +0 p=1.00000e0 delta=+0.00±0.00 evals=16.91 regret=0.4075/0.7565/0.4694
Candidates 1203 -15 +6 p=7.83539e-2 delta=-0.56±0.56 evals=16.84 regret=0.4181/0.6502/0.4868
Draw 1175 -76 +39 p=7.17191e-4 delta=-2.31±1.31 evals=16.92 regret=0.4487/0.7906/0.4743

10 empty, seed 7301 score=false sharp=true budget=256 n=1600 m=42 affected=0
Control 1322 -0 +0 p=1.00000e0 delta=+0.00±0.00 evals=223.67 regret=0.2875/0.6823/0.3031
NoCatch 1324 -19 +21 p=8.74629e-1 delta=+0.12±0.77 evals=246.18 regret=0.2844/0.6803/0.2974
Gumbel 1333 -64 +75 p=3.96415e-1 delta=+0.69±1.44 evals=204.31 regret=0.2737/0.6805/0.2855
Packet 1322 -29 +29 p=1.00000e0 delta=+0.00±0.93 evals=224.06 regret=0.2856/0.6824/0.3103
Extend 1305 -49 +32 p=7.47882e-2 delta=-1.06±1.10 evals=215.84 regret=0.2963/0.5041/0.3021
Restart 1311 -24 +13 p=9.88717e-2 delta=-0.69±0.74 evals=223.72 regret=0.2956/0.6859/0.2913
Draw 1327 -30 +35 p=6.20145e-1 delta=+0.31±0.99 evals=224.36 regret=0.2806/0.6880/0.3084
Puct 1303 -59 +40 p=6.99006e-2 delta=-1.19±1.22 evals=224.48 regret=0.3075/0.6816/0.3297

10 empty, seed 7301 score=false sharp=false budget=16 n=1600 m=5 affected=1291
Control 995 -0 +0 p=1.00000e0 delta=+0.00±0.00 evals=17.00 regret=0.6469/0.8855/0.7521
Candidates 956 -152 +113 p=1.94075e-2 delta=-2.44±1.99 evals=16.98 regret=0.6937/0.8848/0.8103
Draw 897 -317 +219 p=2.66121e-5 delta=-6.12±2.82 evals=17.00 regret=0.7588/0.9107/0.7888

10 empty, seed 7301 score=false sharp=false budget=256 n=1600 m=42 affected=0
Control 1316 -0 +0 p=1.00000e0 delta=+0.00±0.00 evals=243.25 regret=0.2850/0.7350/0.3166
NoCatch 1320 -59 +63 p=7.86058e-1 delta=+0.25±1.35 evals=251.69 regret=0.2831/0.7357/0.3170
Gumbel 1173 -244 +101 p=8.61391e-15 delta=-8.94±2.23 evals=191.93 regret=0.4581/0.7497/0.4925
Packet 1348 -104 +136 p=4.51624e-2 delta=+2.00±1.90 evals=245.13 regret=0.2531/0.7305/0.2935
Extend 1362 -82 +128 p=1.83246e-3 delta=+2.88±1.77 evals=238.09 regret=0.2450/0.5193/0.2635
Restart 1358 -84 +126 p=4.55053e-3 delta=+2.62±1.77 evals=244.75 regret=0.2475/0.7399/0.2874
Draw 1290 -149 +123 p=1.29406e-1 delta=-1.62±2.02 evals=243.69 regret=0.3181/0.7730/0.3230
Puct 1370 -88 +142 p=4.49469e-4 delta=+3.38±1.85 evals=245.68 regret=0.2338/0.7281/0.2823

10 empty, seed 7301 score=false sharp=true budget=256 n=1600 m=42 affected=0
Puct 1303 -0 +0 p=1.00000e0 delta=+0.00±0.00 evals=224.48 regret=0.3075/0.6816/0.3297
Conditional 1300 -19 +16 p=7.35879e-1 delta=-0.19±0.72 evals=224.84 regret=0.3100/0.6823/0.3283
Mixed 1287 -29 +13 p=1.95205e-2 delta=-1.00±0.79 evals=227.58 regret=0.3237/0.6862/0.3446
Regularized 1246 -83 +26 p=4.01212e-8 delta=-3.56±1.27 evals=235.36 regret=0.3663/0.6969/0.3792

11 empty, seed 8301 score=false sharp=true budget=256 n=1600 m=42 affected=0
Control 1332 -0 +0 p=1.00000e0 delta=+0.00±0.00 evals=226.23 regret=0.2737/0.6342/0.2974
NoCatch 1346 -11 +25 p=2.88167e-2 delta=+0.88±0.73 evals=251.64 regret=0.2569/0.6317/0.2917
Matched 1336 -17 +21 p=6.27103e-1 delta=+0.25±0.76 evals=229.92 regret=0.2656/0.6282/0.3005
Puct 1333 -45 +46 p=1.00000e0 delta=+0.06±1.17 evals=223.82 regret=0.2725/0.6335/0.2975
Regularized 1302 -80 +50 p=1.06941e-2 delta=-1.88±1.39 evals=235.95 regret=0.3088/0.6533/0.3306

11 empty, seed 8301 score=false sharp=false budget=256 n=1600 m=42 affected=0
Control 1299 -0 +0 p=1.00000e0 delta=+0.00±0.00 evals=248.22 regret=0.3075/0.7056/0.3473
NoCatch 1325 -56 +82 p=3.29475e-2 delta=+1.62±1.44 evals=255.14 regret=0.2775/0.7036/0.3342
Matched 1327 -68 +96 p=3.46807e-2 delta=+1.75±1.57 evals=246.30 regret=0.2756/0.7026/0.3308
Extend 1323 -95 +119 p=1.15684e-1 delta=+1.50±1.79 evals=245.46 regret=0.2800/0.5297/0.3051
Puct 1353 -104 +158 p=1.02118e-3 delta=+3.38±1.98 evals=248.30 regret=0.2494/0.6971/0.3165
Gumbel 1157 -254 +112 p=8.33955e-14 delta=-8.88±2.30 evals=207.92 regret=0.4806/0.7266/0.5197

11 empty, seed 8301 score=false sharp=true budget=256 n=1600 m=42 affected=0
Puct 1333 -0 +0 p=1.00000e0 delta=+0.00±0.00 evals=223.82 regret=0.2725/0.6335/0.2975
Conditional 1333 -17 +17 p=1.00000e0 delta=+0.00±0.71 evals=224.40 regret=0.2719/0.6351/0.3007
Mixed 1321 -25 +13 p=7.29514e-2 delta=-0.75±0.75 evals=227.23 regret=0.2863/0.6385/0.3098
Regularized 1302 -57 +26 p=8.77552e-4 delta=-1.94±1.11 evals=235.95 regret=0.3088/0.6533/0.3306

9 empty, seed 7302 score=true sharp=false budget=64 n=1200 m=16 affected=0
Control 726 -0 +0 p=1.00000e0 delta=+0.00±0.00 evals=64.34 regret=3.3008/8.5246/4.4721
Gumbel 639 -208 +121 p=1.86258e-6 delta=-7.25±2.94 evals=59.92 regret=4.2842/8.5659/5.1816
NoCatch 729 -21 +24 p=7.65992e-1 delta=+0.25±1.10 evals=64.98 regret=3.3042/8.5289/4.4416

9 empty, seed 7302 score=true sharp=false budget=256 n=1200 m=42 affected=0
Control 837 -0 +0 p=1.00000e0 delta=+0.00±0.00 evals=216.73 regret=1.8617/7.8575/2.2414
Gumbel 675 -284 +122 p=5.50852e-16 delta=-13.50±3.20 evals=135.17 regret=3.8075/8.1329/3.9363
NoCatch 835 -81 +79 p=9.37020e-1 delta=-0.17±2.07 evals=223.50 regret=2.0100/7.8175/2.3293
```

## One Decision with Terminal Children

```text
engine width visits generated peak_bytes
sampled 64 4 4 848
sampled 64 64 64 4308
sampled 4096 4 4 848
sampled 4096 64 64 6788
sampled 65536 4 4 848
sampled 65536 64 64 6788
widen 64 4 2 680
widen 64 64 8 1020
widen 4096 4 2 680
widen 4096 64 8 1244
widen 65536 4 2 680
widen 65536 64 8 1244
graph 64 4 128 3288
graph 64 64 128 15928
graph 4096 4 8192 87960
graph 4096 64 8192 100600
graph 65536 4 131072 1378200
graph 65536 64 131072 1390840
mctrust 64 4 64 1120
mctrust 64 64 64 13840
mctrust 4096 4 4096 17248
mctrust 4096 64 4096 29968
mctrust 65536 4 65536 263008
mctrust 65536 64 65536 275728
zxqfl 64 4 64 2304
zxqfl 64 64 64 5156
zxqfl 4096 4 4096 147456
zxqfl 4096 64 4096 147456
zxqfl 65536 4 65536 2359296
zxqfl 65536 64 65536 2359296
```

## Policy and Root Checks

Kuhn poker and the two matrices use seeds 101–228. Goofspiel uses 101–132. The C++ MCTSBot records count the children exposed at the Nim root.

```text
Kuhn uniform 0.45833333333333326
Kuhn CFR+ 1024 6.758024443898059e-05
Kuhn sampled 128 0.12658 ± 0.00131
Kuhn open_spiel 128 0.12488 ± 0.00122
sampled minus OpenSpiel 128 0.00170 ± 0.00185
Kuhn sampled 1024 0.15832 ± 0.00039
change sampled 0.03174 ± 0.00132
Kuhn open_spiel 1024 0.15835 ± 0.00019
change open_spiel 0.03347 ± 0.00111
sampled minus OpenSpiel 1024 -0.00002 ± 0.00043
matrix_rps 256 0.19025 ± 0.01374 uniform 0.0
matrix_rps 4096 0.06931 ± 0.00488 uniform 0.0
matrix_rps 16384 0.03400 ± 0.00226 uniform 0.0
matrix_brps 256 0.28021 ± 0.00798 uniform 0.33333333333333337
matrix_brps 4096 0.09758 ± 0.00253 uniform 0.33333333333333337
matrix_brps 16384 0.04983 ± 0.00142 uniform 0.33333333333333337
MCTSBot 64 4 records 64 visited 4
MCTSBot 64 64 records 64 visited 64
MCTSBot 4096 4 records 4096 visited 4
MCTSBot 4096 64 records 4096 visited 64
MCTSBot 65536 4 records 65536 visited 4
MCTSBot 65536 64 records 65536 visited 64
Goofspiel states 737 uniform gap 1.5833333333333333
Goofspiel 32 256 0.98897 ± 0.02330
Goofspiel 32 4096 0.32406 ± 0.00828
```
