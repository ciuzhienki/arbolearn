# ARM64 and HW6 follow-up measurements

These measurements cover the working tree on 19 December 2026. See the [design results](../../docs/design-evidence.md), [performance report](../../docs/performance.md#follow-up-on-arm64-and-hw6) and [commands](../../docs/verification.md#root-experiments). The ARM64 executables were cross-compiled in release mode with Rust 1.100.1. Device measurements used JAX 0.12.1, Pgx 2.6.0 and mctx 0.0.71 on [HW6](../../crates/bench/measurements/hardware.md).

## Selection and learning

The bandit counts compare paired seeds. The interior experiment uses the [original column definitions](experiments-design.md#paired-othello-results) with PUCT as the reference. The two-feature policies report the expected regret of sampling a fitted distribution. The paired errors condition on the training data and fit.

```text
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
test search::_experiments::_design::experiment_interior_targets ... empties=10 seed=9301
score=false sharp=true budget=256 n=1600 m=42 affected=0
Puct 1289 -0 +0 p=1.00000e0 delta=+0.00±0.00 evals=222.44 regret=0.3056/0.6687/0.3215
NoReduction 1284 -21 +16 p=5.11376e-1 delta=-0.31±0.75 evals=226.06 regret=0.3119/0.6726/0.3403
Control 1304 -48 +63 p=1.83657e-1 delta=+0.94±1.29 evals=221.41 regret=0.2931/0.6663/0.3032
Regularized 1247 -69 +27 p=2.14844e-5 delta=-2.62±1.19 evals=234.48 regret=0.3550/0.6855/0.3781
TrackRegularized 1276 -34 +21 p=1.04789e-1 delta=-0.81±0.91 evals=228.55 regret=0.3206/0.6720/0.3468
empties=10 seed=9301
score=false sharp=false budget=256 n=1600 m=42 affected=0
Puct 1359 -0 +0 p=1.00000e0 delta=+0.00±0.00 evals=245.36 regret=0.2362/0.7031/0.2784
NoReduction 1359 -94 +94 p=1.00000e0 delta=+0.00±1.68 evals=245.34 regret=0.2331/0.7106/0.2708
Control 1344 -107 +92 p=3.20990e-1 delta=-0.94±1.73 evals=242.60 regret=0.2550/0.7105/0.2812
Regularized 1351 -113 +105 p=6.35530e-1 delta=-0.50±1.81 evals=247.61 regret=0.2519/0.7120/0.2886
TrackRegularized 1360 -93 +94 p=1.00000e0 delta=+0.06±1.68 evals=245.78 regret=0.2313/0.7095/0.2778
empties=11 seed=9302
score=false sharp=true budget=256 n=1600 m=42 affected=0
Puct 1291 -0 +0 p=1.00000e0 delta=+0.00±0.00 evals=224.17 regret=0.3137/0.6627/0.3366
NoReduction 1285 -18 +12 p=3.61595e-1 delta=-0.38±0.67 evals=227.96 regret=0.3250/0.6662/0.3558
Control 1302 -34 +45 p=2.60426e-1 delta=+0.69±1.09 evals=227.31 regret=0.3050/0.6603/0.3288
Regularized 1254 -62 +25 p=9.06080e-5 delta=-2.31±1.14 evals=236.38 regret=0.3594/0.6757/0.3796
TrackRegularized 1279 -26 +14 p=8.06905e-2 delta=-0.75±0.77 evals=230.75 regret=0.3306/0.6660/0.3653
empties=11 seed=9302
score=false sharp=false budget=256 n=1600 m=42 affected=0
Puct 1302 -0 +0 p=1.00000e0 delta=+0.00±0.00 evals=248.59 regret=0.2988/0.7212/0.3396
NoReduction 1334 -79 +111 p=2.42583e-2 delta=+2.00±1.69 evals=248.58 regret=0.2669/0.7228/0.3250
Control 1314 -108 +120 p=4.66389e-1 delta=+0.75±1.85 evals=248.07 regret=0.2869/0.7114/0.3320
Regularized 1308 -120 +126 p=7.49961e-1 delta=+0.38±1.92 evals=249.79 regret=0.2894/0.7183/0.3460
TrackRegularized 1323 -93 +114 p=1.64342e-1 delta=+1.31±1.76 evals=248.48 regret=0.2794/0.7159/0.3368
ok
test search::_experiments::_learning::experiment_policy_distillation ... uniform regret 0.949528
16 standardized regret 0.899970
16 visits regret 0.932614 delta 0.032645 paired_se 0.001695
16 gumbel regret 0.888513 delta -0.011457 paired_se 0.000569
16 gumbel-visits regret 0.927527 delta 0.027557 paired_se 0.001393
128 standardized regret 0.818277
128 visits regret 0.914987 delta 0.096709 paired_se 0.003912
128 gumbel regret 0.845399 delta 0.027122 paired_se 0.001517
128 gumbel-visits regret 0.913047 delta 0.094769 paired_se 0.003916
ok

test result: ok. 3 passed; 0 failed; 0 ignored; 0 measured; 253 filtered out; finished in 19.79s
```

## Complete games

Each row gives games/s from one round of the [three-worker protocol](../../docs/paired-benchmarks.md#complete-games) before the UCT shortcut. The columns follow the configuration order in [trials.py](../../crates/bench/compare/python/trials.py). We saw no CPU quota throttling or memory high events during the run.

```text
round halving puct uct zxqfl mctrust halving+reuse puct+reuse uct+reuse
0 19.04 21.355 22.695 23.074 16.259 25.608 43.858 27.349
1 18.499 21.329 22.635 22.692 16.319 24.456 43.568 27.874
2 19.142 21.054 22.42 23.034 16.172 25.528 43.781 27.368
3 18.894 21.171 22.448 22.659 16.431 24.78 45.114 27.089
4 18.873 21.141 22.603 22.283 15.967 24.566 45.181 26.27
5 18.443 20.821 22.336 23.048 16.173 25.535 42.166 27.139
6 19.175 21.272 22.732 21.932 16.24 26.116 45.244 25.837
7 18.969 21.16 22.417 23.067 16.179 25.505 43.16 27.053
8 18.773 20.878 22.607 23.074 16.283 24.865 42.22 27.262
9 19.02 21.36 21.883 22.636 16.455 24.26 41.915 26.922
10 19.134 21.311 22.265 23.025 16.136 24.63 40.04 27.761
11 19.042 21.256 22.677 23.026 16.255 25.294 44.827 26.893
12 18.608 21.091 22.503 22.966 16.491 23.974 43.229 26.821
13 18.569 21.28 22.528 22.935 16.365 24.995 44.928 27.626
14 18.849 21.256 22.095 22.527 16.331 24.666 43.382 27.642
15 18.976 21.266 22.586 22.972 16.064 25.891 44.166 27.573
```

Here are the separate UCT pairs with 18 games per build, 800 visits per decision and three workers. Run `mcts-compare selfplay mcts-uct 3 18 800 --trial SEED` for each build, alternating build order. The seed starts at 2000000 and increases by 10000 per pair.

```text
pair before after ratio
0 22.46387 22.66597 1.008997
1 22.50308 22.79650 1.013039
2 22.45721 22.47795 1.000924
3 22.56210 22.96946 1.018055
4 22.68223 22.43550 0.989122
5 22.08858 22.84892 1.034422
6 21.81900 22.67628 1.039290
7 22.67088 22.81974 1.006566
8 22.63898 22.87689 1.010509
9 22.41654 22.92033 1.022474
10 22.24199 23.05114 1.036379
11 22.51961 22.87331 1.015706
```

## Device backup

Elapsed milliseconds by sample. Rotate the three policies over all six orders, discard two warmups and wait for the action array at every step. Use the first 20 Pgx midgames cyclically. Both versions of mcts_jax use the standardized transform and the same keys. The earlier version starts the deterministic backup loop with the original carry and tests the active mask before the first edge.

```text
trees visits evaluator build milliseconds
8 8 constant before 4.2427 4.1522 4.0492 4.1330 4.1155 4.1490 4.1400 4.0561 4.0354 4.1484 4.1573 4.0880 4.1562 4.1726 4.0284 4.1295 4.1071 4.1812 4.2181 4.0758
8 8 constant after 4.2511 4.0266 3.9884 3.9258 3.9079 3.9477 3.9550 3.9385 4.0742 3.9948 3.8687 3.9739 3.9284 4.0509 4.0213 3.9246 3.8886 3.9756 3.9359 4.0035
8 8 constant mctx 4.1533 4.0629 3.9878 3.9595 4.0493 4.0158 3.9693 4.0189 3.9790 4.0439 3.9874 3.9483 4.0279 4.0580 3.9817 4.0227 4.0073 3.9826 4.0722 4.0293
8 8 rollout before 127.1826 135.6068 131.6205 128.8596 127.1068 122.4418 130.5437 128.3659 127.4064 129.0982
8 8 rollout after 126.6564 119.0419 142.5369 134.1455 127.6283 127.8032 131.1223 126.7351 123.1199 139.7414
8 8 rollout mctx 132.1351 120.9470 128.4804 125.3087 122.1910 130.9066 135.0130 127.8291 117.7065 124.4346
128 128 constant before 69.1663 68.4852 72.0379 71.6188 71.0227 69.2455 71.1157 71.9428 71.9934 68.8855
128 128 constant after 67.7939 65.0890 68.1717 64.2854 67.9011 68.1850 69.2802 103.6315 66.8294 68.4085
128 128 constant mctx 84.5038 84.8674 84.3106 87.0905 87.3640 87.5820 86.8068 87.8613 87.9107 85.1162
```

## Neural search and training

See the [distillation command](../../docs/design/accelerator.md#run-on-modal). The last two lines measure the teacher. The student comparisons use the same test roots. The signed counts are gains and losses relative to the teacher for the same decision rule.

```text
NVIDIA L4 JAX 0.12.1, width=64 blocks=2, epochs=6 train=744 holdout=256, depth=default
training: 744 policies, 6643 children value labels, 139 batches, mean loss first/last 10: 3.7913/2.1221
teacher network optimal=170/256 regret=0.59375 vs_teacher=+0/-0
teacher search optimal=174/256 regret=0.53516 vs_teacher=+0/-0
training: 744 policies, 6643 children value labels, 139 batches, mean loss first/last 10: 3.7235/1.9531
standardized-improved network optimal=166/256 regret=0.59375 vs_teacher=+22/-26
standardized-improved search optimal=185/256 regret=0.47266 vs_teacher=+24/-13
training: 744 policies, 6643 children value labels, 139 batches, mean loss first/last 10: 3.7233/2.5238
standardized-visits network optimal=163/256 regret=0.60938 vs_teacher=+21/-28
standardized-visits search optimal=188/256 regret=0.42969 vs_teacher=+23/-9
training: 744 policies, 6643 children value labels, 139 batches, mean loss first/last 10: 3.7377/1.8408
gumbel-improved network optimal=157/256 regret=0.64844 vs_teacher=+20/-33
gumbel-improved search optimal=175/256 regret=0.52734 vs_teacher=+19/-18
training: 744 policies, 6643 children value labels, 139 batches, mean loss first/last 10: 3.7226/2.5163
gumbel-visits network optimal=161/256 regret=0.62891 vs_teacher=+19/-28
gumbel-visits search optimal=180/256 regret=0.48828 vs_teacher=+21/-15
mcts_jax batch=128 budget=128 samples=10 decisions/s=873.74 p50_ms=150.45 p95_ms=153.66 optimal=174/256 temp_bytes=22062912
mctx batch=128 budget=128 samples=10 decisions/s=620.13 p50_ms=203.61 p95_ms=216.95 optimal=170/256 temp_bytes=40772584
```

## Paired student initializations

The current `--distill` command repeats each target with five initial weights, reusing the compiled training step. This second run fitted a fresh teacher from the same data. The GPU compiler warned about the accuracy of a delay-kernel timer during initial training. We use this run to compare policies. The performance report cites the preceding timing run.

```text
NVIDIA L4 JAX 0.12.1, width=64 blocks=2, epochs=6 train=744 holdout=256, depth=default
teacher network optimal=168/256 regret=0.60938 vs_teacher=+0/-0
teacher search optimal=181/256 regret=0.48828 vs_teacher=+0/-0
standardized-improved seed=2026 network optimal=164/256 regret=0.60938 vs_teacher=+22/-26
standardized-improved seed=2026 search optimal=187/256 regret=0.45312 vs_teacher=+17/-11
standardized-improved seed=2027 network optimal=170/256 regret=0.57422 vs_teacher=+21/-19
standardized-improved seed=2027 search optimal=182/256 regret=0.50000 vs_teacher=+17/-16
standardized-improved seed=2028 network optimal=168/256 regret=0.58203 vs_teacher=+25/-25
standardized-improved seed=2028 search optimal=188/256 regret=0.43750 vs_teacher=+19/-12
standardized-improved seed=2029 network optimal=168/256 regret=0.58203 vs_teacher=+25/-25
standardized-improved seed=2029 search optimal=182/256 regret=0.48047 vs_teacher=+19/-18
standardized-improved seed=2030 network optimal=170/256 regret=0.57422 vs_teacher=+24/-22
standardized-improved seed=2030 search optimal=178/256 regret=0.52344 vs_teacher=+15/-18
standardized-visits seed=2026 network optimal=162/256 regret=0.61328 vs_teacher=+23/-29
standardized-visits seed=2026 search optimal=181/256 regret=0.46484 vs_teacher=+11/-11
standardized-visits seed=2027 network optimal=162/256 regret=0.60938 vs_teacher=+22/-28
standardized-visits seed=2027 search optimal=184/256 regret=0.44922 vs_teacher=+20/-17
standardized-visits seed=2028 network optimal=163/256 regret=0.60938 vs_teacher=+25/-30
standardized-visits seed=2028 search optimal=185/256 regret=0.46484 vs_teacher=+18/-14
standardized-visits seed=2029 network optimal=164/256 regret=0.60938 vs_teacher=+21/-25
standardized-visits seed=2029 search optimal=183/256 regret=0.46094 vs_teacher=+17/-15
standardized-visits seed=2030 network optimal=167/256 regret=0.57812 vs_teacher=+27/-28
standardized-visits seed=2030 search optimal=180/256 regret=0.50391 vs_teacher=+16/-17
gumbel-improved seed=2026 network optimal=163/256 regret=0.61328 vs_teacher=+21/-26
gumbel-improved seed=2026 search optimal=177/256 regret=0.51953 vs_teacher=+12/-16
gumbel-improved seed=2027 network optimal=160/256 regret=0.62891 vs_teacher=+24/-32
gumbel-improved seed=2027 search optimal=182/256 regret=0.48828 vs_teacher=+21/-20
gumbel-improved seed=2028 network optimal=160/256 regret=0.63281 vs_teacher=+25/-33
gumbel-improved seed=2028 search optimal=182/256 regret=0.47656 vs_teacher=+18/-17
gumbel-improved seed=2029 network optimal=163/256 regret=0.61719 vs_teacher=+23/-28
gumbel-improved seed=2029 search optimal=183/256 regret=0.47656 vs_teacher=+16/-14
gumbel-improved seed=2030 network optimal=160/256 regret=0.64062 vs_teacher=+23/-31
gumbel-improved seed=2030 search optimal=181/256 regret=0.50000 vs_teacher=+17/-17
gumbel-visits seed=2026 network optimal=164/256 regret=0.60547 vs_teacher=+20/-24
gumbel-visits seed=2026 search optimal=183/256 regret=0.46094 vs_teacher=+15/-13
gumbel-visits seed=2027 network optimal=159/256 regret=0.65625 vs_teacher=+21/-30
gumbel-visits seed=2027 search optimal=178/256 regret=0.49609 vs_teacher=+16/-19
gumbel-visits seed=2028 network optimal=166/256 regret=0.59375 vs_teacher=+25/-27
gumbel-visits seed=2028 search optimal=184/256 regret=0.48828 vs_teacher=+20/-17
gumbel-visits seed=2029 network optimal=162/256 regret=0.62109 vs_teacher=+25/-31
gumbel-visits seed=2029 search optimal=186/256 regret=0.44922 vs_teacher=+18/-13
gumbel-visits seed=2030 network optimal=160/256 regret=0.65234 vs_teacher=+23/-31
gumbel-visits seed=2030 search optimal=177/256 regret=0.51562 vs_teacher=+11/-15
mcts_jax batch=128 budget=128 samples=10 decisions/s=874.52 p50_ms=147.89 p95_ms=148.77 optimal=181/256 temp_bytes=22062912
mctx batch=128 budget=128 samples=10 decisions/s=603.06 p50_ms=213.21 p95_ms=215.84 optimal=175/256 temp_bytes=40772584
```

## Packet size on 1,600 positions

The [replay](../../src/search/_experiments.rs) uses the same 14-empty Othello positions for both configurations, four playouts per evaluation or a sharp static evaluator, and no driver cap. The experiment compares each packet size with one visit at a time under its own configuration. Only accuracy columns are shown. Values of 0.000 in the p column reflect rounding. The two runs share an ARM64 host with other work, so the per-visit timing is omitted.

```text
test search::_experiments::experiment_current_packet_limit ... Standardized Root
1600 fresh positions with 14 empties
Rollouts  N   64 k   1 | optimal  72.4% diff  +0.0 p 1.000
Rollouts  N   64 k   2 | optimal  71.5% diff  -0.9 p 0.371
Rollouts  N   64 k   4 | optimal  70.4% diff  -2.0 p 0.054
Rollouts  N   64 k   8 | optimal  70.4% diff  -2.0 p 0.054
Rollouts  N  256 k   1 | optimal  81.2% diff  +0.0 p 1.000
Rollouts  N  256 k   4 | optimal  81.2% diff  +0.0 p 1.000
Rollouts  N  256 k   8 | optimal  80.4% diff  -0.8 p 0.432
Rollouts  N  256 k  16 | optimal  79.6% diff  -1.6 p 0.068
Rollouts  N  256 k  32 | optimal  81.1% diff  -0.1 p 0.940
Rollouts  N 1024 k   1 | optimal  85.6% diff  +0.0 p 1.000
Rollouts  N 1024 k  16 | optimal  85.0% diff  -0.6 p 0.541
Rollouts  N 1024 k  32 | optimal  86.5% diff  +0.9 p 0.284
Rollouts  N 1024 k  64 | optimal  86.8% diff  +1.2 p 0.158
Rollouts  N 1024 k 128 | optimal  86.6% diff  +1.0 p 0.227
Heuristic N   64 k   1 | optimal  79.4% diff  +0.0 p 1.000
Heuristic N   64 k   2 | optimal  79.4% diff  +0.0 p 1.000
Heuristic N   64 k   4 | optimal  79.1% diff  -0.3 p 0.227
Heuristic N   64 k   8 | optimal  78.8% diff  -0.7 p 0.052
Heuristic N  256 k   1 | optimal  81.9% diff  +0.0 p 1.000
Heuristic N  256 k   4 | optimal  82.0% diff  +0.1 p 0.824
Heuristic N  256 k   8 | optimal  82.0% diff  +0.1 p 0.860
Heuristic N  256 k  16 | optimal  81.1% diff  -0.8 p 0.098
Heuristic N  256 k  32 | optimal  80.5% diff  -1.4 p 0.015
Heuristic N 1024 k   1 | optimal  85.3% diff  +0.0 p 1.000
Heuristic N 1024 k  16 | optimal  84.4% diff  -0.9 p 0.077
Heuristic N 1024 k  32 | optimal  84.7% diff  -0.6 p 0.295
Heuristic N 1024 k  64 | optimal  83.8% diff  -1.5 p 0.022
Heuristic N 1024 k 128 | optimal  83.2% diff  -2.1 p 0.005
ratio 1/8: fails
ratio 1/16: fails
ratio 1/32: passes
ratio 1/64: passes
divisor 32
ok
test search::_experiments::experiment_packet_limit ... Gumbel Lateral
1600 fresh positions with 14 empties
Rollouts  N   64 k   1 | optimal  69.2% diff  +0.0 p 1.000
Rollouts  N   64 k   2 | optimal  70.3% diff  +1.1 p 0.343
Rollouts  N   64 k   4 | optimal  68.9% diff  -0.4 p 0.775
Rollouts  N   64 k   8 | optimal  71.1% diff  +1.9 p 0.105
Rollouts  N  256 k   1 | optimal  76.9% diff  +0.0 p 1.000
Rollouts  N  256 k   4 | optimal  78.2% diff  +1.4 p 0.227
Rollouts  N  256 k   8 | optimal  77.5% diff  +0.6 p 0.598
Rollouts  N  256 k  16 | optimal  79.3% diff  +2.4 p 0.022
Rollouts  N  256 k  32 | optimal  82.3% diff  +5.4 p 0.000
Rollouts  N 1024 k   1 | optimal  76.7% diff  +0.0 p 1.000
Rollouts  N 1024 k  16 | optimal  83.1% diff  +6.4 p 0.000
Rollouts  N 1024 k  32 | optimal  82.9% diff  +6.2 p 0.000
Rollouts  N 1024 k  64 | optimal  86.2% diff  +9.6 p 0.000
Rollouts  N 1024 k 128 | optimal  87.2% diff +10.5 p 0.000
Heuristic N   64 k   1 | optimal  78.8% diff  +0.0 p 1.000
Heuristic N   64 k   2 | optimal  78.7% diff  -0.1 p 0.625
Heuristic N   64 k   4 | optimal  78.2% diff  -0.6 p 0.211
Heuristic N   64 k   8 | optimal  78.6% diff  -0.2 p 0.824
Heuristic N  256 k   1 | optimal  81.9% diff  +0.0 p 1.000
Heuristic N  256 k   4 | optimal  81.9% diff  -0.1 p 1.000
Heuristic N  256 k   8 | optimal  81.1% diff  -0.8 p 0.218
Heuristic N  256 k  16 | optimal  79.6% diff  -2.4 p 0.001
Heuristic N  256 k  32 | optimal  79.4% diff  -2.5 p 0.001
Heuristic N 1024 k   1 | optimal  84.2% diff  +0.0 p 1.000
Heuristic N 1024 k  16 | optimal  83.6% diff  -0.6 p 0.488
Heuristic N 1024 k  32 | optimal  82.5% diff  -1.7 p 0.040
Heuristic N 1024 k  64 | optimal  82.3% diff  -1.9 p 0.022
Heuristic N 1024 k 128 | optimal  80.8% diff  -3.4 p 0.000
ratio 1/8: fails
ratio 1/16: fails
ratio 1/32: fails
ratio 1/64: passes
divisor 64
ok
```

## Comparison probes

The [comparison tests](../../docs/verification.md#replaying-the-full-experiments) used the solved 14-empty panel, with extra positions regenerated by the stage-two replay and the widening test. `sigma_sweep` and `sharp_sweep` explicitly select the Gumbel transform. Its scale does not affect the standardized transform.

```text
running 15 tests
test adapters::tests::local_rules_play_legal_moves_with_both_evaluators ... ok
test measure::tests::only_local_measurements_carry_the_working_tree_marker ... ok
test measure::tests::only_strength_records_store_the_number_of_solved_positions ... ok
test measure::tests::the_wilson_interval_matches_a_known_value ... ok
test positions::tests::endgames_replay_and_separate_their_moves ... ok
test probe::four_playouts ... 256 Drawn four playouts: 73.3 %
256 Zero four playouts: 76.5 %
1024 Drawn four playouts: 77.2 %
1024 Zero four playouts: 77.9 %
ok
test probe::noise_and_bounds ... 256 Drawn bounds true: 63.4 %
256 Zero bounds true: 67.5 %
256 Drawn bounds false: 62.5 %
256 Zero bounds false: 68.9 %
1024 Drawn bounds true: 63.7 %
1024 Zero bounds true: 64.1 %
1024 Drawn bounds false: 61.6 %
1024 Zero bounds false: 60.7 %
ok
test probe::puct_playouts ... 256 PUCT 1 playouts: 75.8 %
256 PUCT 4 playouts: 84.2 %
1024 PUCT 1 playouts: 82.7 %
1024 PUCT 4 playouts: 87.3 %
ok
test probe::sharp::confidence_on_endgames ... mcts-puct 64, optimal out of 1000, visits 676, lower bound 687, only visits 10, only bound 21, p = 7.07555e-2
mcts-puct 256, optimal out of 1000, visits 758, lower bound 783, only visits 8, only bound 33, p = 1.12221e-4
mcts-puct 1024, optimal out of 1000, visits 827, lower bound 833, only visits 8, only bound 14, p = 2.86279e-1
mcts-uct 64, optimal out of 1000, visits 653, lower bound 610, only visits 90, only bound 47, p = 3.00182e-4
mcts-uct 256, optimal out of 1000, visits 788, lower bound 768, only visits 26, only bound 6, p = 5.35053e-4
mcts-uct 1024, optimal out of 1000, visits 832, lower bound 831, only visits 3, only bound 2, p = 1.00000e0
ok
test probe::sharp::sharp_sweep ... sharp 256: c_scale 0.1 81.3 %, 0.03 78.8 %; hit only by 0.1 63, only by 0.03 38
sharp 1024: c_scale 0.1 82.9 %, 0.03 81.0 %; hit only by 0.1 69, only by 0.03 50
ok
test probe::sharp::the_sign_test_counts_only_disagreements_in_move_quality ... ok
test probe::sharp::widening_on_endgames ... mcts rollout 64, optimal moves out of 1000 with widening off 649, on 659, only off 83, only on 93, p = 4.97629e-1
mcts-puct rollout 64, optimal moves out of 1000 with widening off 676, on 663, only off 108, only on 95, p = 3.99714e-1
full width rollout 64, only mcts 116, only mcts-puct 143, p = 1.06008e-1
mcts-uct rollout 64, optimal moves out of 1000 with widening off 653, on 676, only off 107, only on 130, p = 1.52839e-1
full width rollout 64, only mcts 119, only mcts-uct 123, p = 8.47129e-1
full width rollout 64, only mcts-puct 146, only mcts-uct 123, p = 1.79695e-1
mcts sharp 64, optimal moves out of 1000 with widening off 779, on 792, only off 5, only on 18, p = 1.06220e-2
mcts-puct sharp 64, optimal moves out of 1000 with widening off 769, on 776, only off 2, only on 9, p = 6.54297e-2
full width sharp 64, only mcts 23, only mcts-puct 13, p = 1.32498e-1
mcts-uct sharp 64, optimal moves out of 1000 with widening off 746, on 758, only off 14, only on 26, p = 8.06905e-2
full width sharp 64, only mcts 58, only mcts-uct 25, p = 3.78343e-4
full width sharp 64, only mcts-puct 43, only mcts-uct 20, p = 5.15240e-3
mcts rollout 256, optimal moves out of 1000 with widening off 752, on 758, only off 93, only on 99, p = 7.18319e-1
mcts-puct rollout 256, optimal moves out of 1000 with widening off 758, on 762, only off 96, only on 100, p = 8.30393e-1
full width rollout 256, only mcts 97, only mcts-puct 103, p = 7.23771e-1
mcts-uct rollout 256, optimal moves out of 1000 with widening off 788, on 773, only off 92, only on 77, p = 2.81478e-1
full width rollout 256, only mcts 76, only mcts-uct 112, p = 1.04988e-2
full width rollout 256, only mcts-puct 83, only mcts-uct 113, p = 3.80472e-2
mcts sharp 256, optimal moves out of 1000 with widening off 804, on 813, only off 13, only on 22, p = 1.75465e-1
mcts-puct sharp 256, optimal moves out of 1000 with widening off 797, on 803, only off 2, only on 8, p = 1.09375e-1
full width sharp 256, only mcts 31, only mcts-puct 24, p = 4.18754e-1
mcts-uct sharp 256, optimal moves out of 1000 with widening off 754, on 774, only off 13, only on 33, p = 4.53386e-3
full width sharp 256, only mcts 79, only mcts-uct 29, p = 1.59695e-6
full width sharp 256, only mcts-puct 61, only mcts-uct 18, p = 1.26970e-6
mcts rollout 1024, optimal moves out of 1000 with widening off 808, on 800, only off 97, only on 89, p = 6.07886e-1
mcts-puct rollout 1024, optimal moves out of 1000 with widening off 827, on 823, only off 66, only on 62, p = 7.91007e-1
full width rollout 1024, only mcts 74, only mcts-puct 93, p = 1.63459e-1
mcts-uct rollout 1024, optimal moves out of 1000 with widening off 832, on 826, only off 46, only on 40, p = 5.90036e-1
full width rollout 1024, only mcts 56, only mcts-uct 80, p = 4.81827e-2
full width rollout 1024, only mcts-puct 51, only mcts-uct 56, p = 6.99175e-1
mcts sharp 1024, optimal moves out of 1000 with widening off 819, on 832, only off 23, only on 36, p = 1.17477e-1
mcts-puct sharp 1024, optimal moves out of 1000 with widening off 822, on 828, only off 2, only on 8, p = 1.09375e-1
full width sharp 1024, only mcts 39, only mcts-puct 42, p = 8.24313e-1
mcts-uct sharp 1024, optimal moves out of 1000 with widening off 781, on 780, only off 11, only on 10, p = 1.00000e0
full width sharp 1024, only mcts 87, only mcts-uct 49, p = 1.41864e-3
full width sharp 1024, only mcts-puct 63, only mcts-uct 22, p = 9.81198e-6
ok
test probe::sigma_sweep ... c_scale 0.1 budget 256: 67.5 %, 10.2 plies per playout, root entropy 0.52
c_scale 0.1 budget 1024: 64.1 %, 7.6 plies per playout, root entropy 0.38
c_scale 0.1: hit only at 256 145, only at 1024 111
c_scale 0.03 budget 256: 77.0 %, 13.3 plies per playout, root entropy 1.57
c_scale 0.03 budget 1024: 82.3 %, 12.1 plies per playout, root entropy 0.48
c_scale 0.03: hit only at 256 46, only at 1024 99
c_scale 0.01 budget 256: 76.3 %, 13.5 plies per playout, root entropy 2.07
c_scale 0.01 budget 1024: 81.8 %, 12.8 plies per playout, root entropy 1.54
c_scale 0.01: hit only at 256 45, only at 1024 100
c_scale 0.003 budget 256: 74.9 %, 13.6 plies per playout, root entropy 2.14
c_scale 0.003 budget 1024: 81.7 %, 12.8 plies per playout, root entropy 2.09
c_scale 0.003: hit only at 256 33, only at 1024 101
ok
test probe::stage_two_reproduces ... stage 2 at 64: 67.2 %
stage 2 at 256: 70.8 %
stage 2 at 1024: 76.8 %
ok
test selfplay::tests::worker_scheduling_does_not_change_games ... ok

test result: ok. 15 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 145.29s
```
