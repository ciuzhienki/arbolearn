# Why the Last Packet Changed the Action

With two visits at a time, CartPole lost about 134 and 130 steps against serial search in two new panels. Limiting the packet by free node slots removed the entire difference on these starts. The [experiment](protocol.md) kept the simulator, leaf values, node ceiling, decision rule, and starting states fixed. It only changed how many visits could enter a packet.

At the ceiling a cached path can complete even when a sibling needs another node. A full allocation round can visit edges in index order. A single visit uses the scores to break count ties. The last partial round can therefore change the action without buying any additional predictions. Reducing the number of rows per evaluator call in the [preceding experiment](../README.md) left all results unchanged.

## Returns at the Ceiling

Original uses the usual packet recommendation. Fixed applies the [experimental change](capacity.patch). Both cap the tree at 32 predicted transitions. Pair requests two visits. Wide requests eight but the usual limit admits at most four for this budget. Each difference gives the mean and standard error across eight blocks, with 32 paired starts in each block. Worse counts the starts where the first policy in that difference earned less. Worst Δ refers to Fixed minus Original.

Development and Replication reuse the original starting states. The final column checks whether the difference had the same sign and exceeded two standard errors in both new panels. The screen is descriptive. It does not correct for the number of contrasts.

| Search | Panel | Original − Serial ± SE | Worse | Fixed − Serial ± SE | Worse | Fixed − Original ± SE | Worse | Worst Δ | Both New Panels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cart Pair | Development | -137.688 ± 4.614 | 224 (87.5%) | +0.000 ± 0.000 | 0 (0.0%) | +137.688 ± 4.614 | 26 (10.2%) | -80.00 | - |
| Cart Pair | Replication | -131.969 ± 6.182 | 231 (90.2%) | +0.000 ± 0.000 | 0 (0.0%) | +131.969 ± 6.182 | 22 (8.6%) | -128.00 | - |
| Cart Pair | Confirmation | -133.730 ± 12.577 | 224 (87.5%) | +0.000 ± 0.000 | 0 (0.0%) | +133.730 ± 12.577 | 28 (10.9%) | -162.00 | - |
| Cart Pair | Holdout | -129.598 ± 6.267 | 221 (86.3%) | +0.000 ± 0.000 | 0 (0.0%) | +129.598 ± 6.267 | 28 (10.9%) | -111.00 | Gain |
| Cart Wide | Development | -177.211 ± 3.445 | 246 (96.1%) | -49.059 ± 5.378 | 168 (65.6%) | +128.152 ± 6.704 | 7 (2.7%) | -49.00 | - |
| Cart Wide | Replication | -169.137 ± 7.139 | 249 (97.3%) | -46.664 ± 12.516 | 173 (67.6%) | +122.473 ± 5.953 | 20 (7.8%) | -63.00 | - |
| Cart Wide | Confirmation | -170.762 ± 11.138 | 246 (96.1%) | -62.551 ± 12.481 | 171 (66.8%) | +108.211 ± 5.331 | 22 (8.6%) | -68.00 | - |
| Cart Wide | Holdout | -165.188 ± 6.622 | 246 (96.1%) | -47.059 ± 8.073 | 164 (64.1%) | +118.129 ± 4.490 | 23 (9.0%) | -35.00 | Gain |
| Pendulum Pair | Development | +0.005 ± 0.002 | 8 (3.1%) | +0.001 ± 0.001 | 0 (0.0%) | -0.004 ± 0.002 | 16 (6.2%) | -0.27 | - |
| Pendulum Pair | Replication | +0.004 ± 0.003 | 7 (2.7%) | +0.000 ± 0.000 | 0 (0.0%) | -0.004 ± 0.003 | 13 (5.1%) | -0.30 | - |
| Pendulum Pair | Confirmation | +0.002 ± 0.003 | 9 (3.5%) | +0.000224 ± 0.000224 | 0 (0.0%) | -0.002 ± 0.002 | 13 (5.1%) | -0.29 | - |
| Pendulum Pair | Holdout | +0.006 ± 0.002 | 7 (2.7%) | +0.0001 ± 0.000341 | 3 (1.2%) | -0.006 ± 0.002 | 21 (8.2%) | -0.25 | No |
| Pendulum Wide | Development | -164.038 ± 15.209 | 229 (89.5%) | +0.047 ± 0.008 | 1 (0.4%) | +164.086 ± 15.211 | 25 (9.8%) | -69.90 | - |
| Pendulum Wide | Replication | -126.360 ± 16.708 | 221 (86.3%) | +0.035 ± 0.012 | 1 (0.4%) | +126.395 ± 16.717 | 31 (12.1%) | -73.55 | - |
| Pendulum Wide | Confirmation | -157.961 ± 26.270 | 234 (91.4%) | +0.032 ± 0.005 | 0 (0.0%) | +157.993 ± 26.274 | 21 (8.2%) | -53.75 | - |
| Pendulum Wide | Holdout | -159.593 ± 22.061 | 236 (92.2%) | +0.041 ± 0.005 | 3 (1.2%) | +159.634 ± 22.064 | 19 (7.4%) | -71.57 | Gain |

This intervention recovered much of the lost return for Wide on both tasks. On CartPole the remaining losses against serial search were 62.55 and 47.06 steps in the new panels. On Pendulum the Pair change was small and slightly unfavorable on average. Even the improved CartPole Pair policy lost to Original on 28 individual starts in each new panel.

## Work

Each pair of counts lists Original / Fixed. Steps through Stops refer to deployment on the actual states visited by that policy. Observation counts use the same 1,024 roots for both arms. Predictions count recurrent rows. Calls can include rows from many independent roots. Stops count searches interrupted by the node ceiling. Longer CartPole episodes can require more total work even as calls per step fall.

| Search | Panel | Steps | Predictions | Calls | Calls per Step | Stops | Observation Predictions | Observation Calls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cart Pair | Development | 17725 / 52973 | 499398 / 1611964 | 30521 / 78959 | 1.722 / 1.491 | 12331 / 44328 | 27506 / 27506 | 706 / 706 |
| Cart Pair | Replication | 17556 / 51340 | 493854 / 1561038 | 32869 / 76356 | 1.872 / 1.487 | 12179 / 42692 | 28540 / 28540 | 686 / 686 |
| Cart Pair | Confirmation | 17285 / 51520 | 485574 / 1565696 | 31925 / 78769 | 1.847 / 1.529 | 11892 / 42940 | 27626 / 27626 | 728 / 728 |
| Cart Pair | Holdout | 16711 / 49888 | 470156 / 1515326 | 33020 / 75538 | 1.976 / 1.514 | 11709 / 41700 | 27230 / 27230 | 734 / 734 |
| Cart Wide | Development | 7607 / 40414 | 216850 / 1245542 | 7662 / 36303 | 1.007 / 0.898 | 5894 / 35551 | 29278 / 29266 | 356 / 363 |
| Cart Wide | Replication | 8041 / 39394 | 232432 / 1214152 | 8475 / 42948 | 1.054 / 1.090 | 6410 / 34622 | 29900 / 29895 | 343 / 356 |
| Cart Wide | Confirmation | 7805 / 35507 | 224482 / 1090509 | 7389 / 33736 | 0.947 / 0.950 | 6193 / 31012 | 29404 / 29385 | 366 / 373 |
| Cart Wide | Holdout | 7600 / 37841 | 217638 / 1166474 | 7929 / 37404 | 1.043 / 0.988 | 5995 / 33385 | 29104 / 29089 | 379 / 386 |
| Pendulum Pair | Development | 51200 / 51200 | 1638400 / 1638400 | 27200 / 27200 | 0.531 / 0.531 | 51200 / 51200 | 32768 / 32768 | 544 / 544 |
| Pendulum Pair | Replication | 51200 / 51200 | 1638400 / 1638400 | 27200 / 27200 | 0.531 / 0.531 | 51200 / 51200 | 32768 / 32768 | 544 / 544 |
| Pendulum Pair | Confirmation | 51200 / 51200 | 1638400 / 1638400 | 27200 / 27200 | 0.531 / 0.531 | 51200 / 51200 | 32768 / 32768 | 544 / 544 |
| Pendulum Pair | Holdout | 51200 / 51200 | 1638400 / 1638400 | 27200 / 27200 | 0.531 / 0.531 | 51200 / 51200 | 32768 / 32768 | 544 / 544 |
| Pendulum Wide | Development | 51200 / 51200 | 1638400 / 1638400 | 14400 / 14400 | 0.281 / 0.281 | 51200 / 51200 | 32768 / 32768 | 288 / 288 |
| Pendulum Wide | Replication | 51200 / 51200 | 1638400 / 1638400 | 14400 / 14400 | 0.281 / 0.281 | 51200 / 51200 | 32768 / 32768 | 288 / 288 |
| Pendulum Wide | Confirmation | 51200 / 51200 | 1638400 / 1638400 | 14400 / 14400 | 0.281 / 0.281 | 51200 / 51200 | 32768 / 32768 | 288 / 288 |
| Pendulum Wide | Holdout | 51200 / 51200 | 1638400 / 1638400 | 14400 / 14400 | 0.281 / 0.281 | 51200 / 51200 | 32768 / 32768 | 288 / 288 |

## Reading the Same Observations

The first six quantities after the panel name cover only roots where Serial, Original, and Fixed all requested the same number of predictions. Serial Ties counts ties for highest visit count. Broken Ties counts a unique leader from that tied set. Flips on Break also requires a different recommendation. The remaining paired columns count differences from Serial in the vector of action values or the recommendation.

The last three columns include all roots. They count direct differences between Original and Fixed in Q, the search recommendation, and the action with highest Q. A cell counts affected roots even when several actions differ.

| Search | Panel | Matched | Serial Ties | Broken Ties | Flips on Break | Q vs Serial | Play vs Serial | Q Changed | Play Changed | Value Choice Changed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cart Pair | Development | 1024 | 1024 | 56 / 0 | 56 / 0 | 56 / 0 | 56 / 0 | 56 | 56 | 19 |
| Cart Pair | Replication | 1024 | 1024 | 73 / 0 | 73 / 0 | 73 / 0 | 73 / 0 | 73 | 73 | 32 |
| Cart Pair | Confirmation | 1024 | 1024 | 82 / 0 | 82 / 0 | 82 / 0 | 82 / 0 | 82 | 82 | 27 |
| Cart Pair | Holdout | 1024 | 1024 | 74 / 0 | 74 / 0 | 74 / 0 | 74 / 0 | 74 | 74 | 34 |
| Cart Wide | Development | 788 | 788 | 707 / 3 | 356 / 2 | 708 / 708 | 356 / 54 | 840 | 429 | 411 |
| Cart Wide | Replication | 845 | 845 | 775 / 3 | 410 / 1 | 777 / 777 | 411 / 77 | 879 | 438 | 427 |
| Cart Wide | Confirmation | 799 | 799 | 724 / 1 | 378 / 0 | 726 / 726 | 378 / 67 | 843 | 429 | 407 |
| Cart Wide | Holdout | 777 | 777 | 686 / 5 | 350 / 2 | 690 / 690 | 351 / 76 | 827 | 415 | 397 |
| Pendulum Pair | Development | 1024 | 1024 | 0 / 0 | 0 / 0 | 31 / 0 | 0 / 0 | 31 | 0 | 0 |
| Pendulum Pair | Replication | 1024 | 1024 | 0 / 0 | 0 / 0 | 93 / 0 | 0 / 0 | 93 | 0 | 1 |
| Pendulum Pair | Confirmation | 1024 | 1024 | 0 / 0 | 0 / 0 | 122 / 0 | 0 / 0 | 122 | 0 | 0 |
| Pendulum Pair | Holdout | 1024 | 1024 | 0 / 0 | 0 / 0 | 172 / 0 | 0 / 0 | 172 | 0 | 6 |
| Pendulum Wide | Development | 1024 | 1024 | 336 / 0 | 2 / 0 | 945 / 5 | 359 / 0 | 945 | 359 | 556 |
| Pendulum Wide | Replication | 1024 | 1024 | 350 / 0 | 0 / 0 | 943 / 26 | 321 / 0 | 939 | 321 | 407 |
| Pendulum Wide | Confirmation | 1024 | 1024 | 334 / 0 | 2 / 0 | 935 / 41 | 342 / 0 | 928 | 342 | 413 |
| Pendulum Wide | Holdout | 1024 | 1024 | 327 / 0 | 0 / 0 | 951 / 65 | 367 / 1 | 940 | 368 | 333 |

On CartPole Pair all 82 and 74 lost ties in the two new panels changed the recommendation. Fixed reproduced Serial on all 2,048 roots. For Wide, differences in Q persisted even after most of the tie breaks disappeared. On Pendulum Wide, restoring ties explains little of the effect. In the last panel, Original disagreed with Serial on 367 actions but none of these changes came from breaking a tie for the lead. The order of earlier visits also matters.

## Scope

A limit on storage does not bound every type of parallel work. A full tree can still [batch cached outcomes](../../../../../../../src/search/_route/_limit_tests.rs) and [reissue cancelled model requests](../../../../../../../src/search/model/_handles.rs). Applying this patch to all drivers would also restrict those paths. A [separate test with learned dynamics](../../../aggregation/packets/protocol.md) confines the rule to new model planners.

## Reproduction

The [reviewer](review.py) authenticates both the [original data](../README.md) and the six new panels. It rejects any change to Serial, Split, the uncapped controls, or the equivalence of Wide and Limited. Run from the repository root with Python 3.11 or later.

```sh
d=crates/bench/compare/representation/auxiliary/packets/ceiling
python3 -BS "$d/review.py" --readme
python3 -BS "$d/review.py" --pairs > paired.csv
```

For a fresh run, make two clean disposable copies of the current sources. At the root of **each** copy, reverse the [later planner change](../../../aggregation/packets/README.md) once with `patch -R -p1 < crates/bench/compare/representation/aggregation/packets/planner.patch`. Keep Original at this point. Only in Fixed, then run `patch -p1 < crates/bench/compare/representation/auxiliary/packets/ceiling/capacity.patch`.

Use the [same build settings](../README.md) with separate `CARGO_TARGET_DIR` values and confirm distinct executables. Skip the reversal in those instructions since both copies already have the original planner. The original builds with Rust 1.100.1 and 1.101.0 produced byte-identical output on all four panels. The intervention used Rust 1.101.0.

Use `--packets` and `--packets-repeat` for the two earlier panels. Use `--packets confirmation` and `--packets holdout` for the new panels. Capture standard output in `fixed-development.jsonl`, `fixed-replication.jsonl` and the four combinations of `original` or `fixed` with `-confirmation.jsonl` or `-holdout.jsonl`. Pass their directory to `review.py --raw` to compare with the archived output.
