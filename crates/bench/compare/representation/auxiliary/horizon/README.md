# Search Depth, Leaf Values, and the Last Decision

With a zero value at every leaf, CartPole averaged **9.55, 206.01, and 86.91** at 8, 32, and 128 visits. The largest budget beat the smallest on every start and lost to the middle budget on every start. On Pendulum at 128 visits, estimating the remaining reward and taking the largest root Q together improved return by 649.64. Either change alone gained at most 11.94.

These are two different failure modes. The [experiment](../../../../../burn/bench/auxiliary/horizon.rs) uses a simulator on public observations, fresh trees, a uniform prior, sequential halving, and a limit of 16 simulated transitions. Unlike the [earlier fitted model](../../../../../../docs/performance/budget.md), this experiment uses no learned dynamics or learned critic. Rounding to public observations still matters. Keep all changes experimental.

## Return by Visit Budget

The [protocol](protocol.md) and [checksum](protocol.sha256) predate data collection. Base gives live leaves zero. Plus adds one to every simulated reward. Fill estimates the reward remaining to the horizon from 1,024 separate uniform transitions. Centered expresses Fill relative to the same [potential](../../../../../../src/rl/planning/_potential.rs) at each state. The original search recommendation is the default readout. A Q suffix takes the first largest empirical estimate using [the root rule](../../../../../../src/root.rs).

Changes below compare each budget with eight visits. Values after ± are standard errors of eight paired block means. Blocks and Starts count positive and negative differences among eight blocks and 256 starts. Ties contribute to neither. Worst is the smallest individual difference. All starts within a block share the reward estimate. The primary comparison is Base at 128 versus 8.

| Task and Policy | 8 | 32 | 128 | Change at 32 | Blocks 32 | Starts 32 | Worst 32 | Change at 128 | Blocks 128 | Starts 128 | Worst 128 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cart Base | 9.55 | 206.01 | 86.91 | +196.457 ± 0.755 | 8/0 | 256/0 | 170.00 | +77.359 ± 0.240 | 8/0 | 256/0 | 71.00 |
| Cart Plus | 9.55 | 206.01 | 86.91 | +196.457 ± 0.755 | 8/0 | 256/0 | 170.00 | +77.359 ± 0.240 | 8/0 | 256/0 | 71.00 |
| Cart Fill | 9.90 | 91.38 | 138.53 | +81.477 ± 1.661 | 8/0 | 256/0 | 1.00 | +128.625 ± 0.428 | 8/0 | 256/0 | 117.00 |
| Cart Centered | 9.90 | 91.38 | 138.53 | +81.477 ± 1.661 | 8/0 | 256/0 | 1.00 | +128.625 ± 0.428 | 8/0 | 256/0 | 117.00 |
| Cart Base Q | 9.55 | 206.01 | 86.91 | +196.457 ± 0.755 | 8/0 | 256/0 | 170.00 | +77.359 ± 0.240 | 8/0 | 256/0 | 71.00 |
| Cart Fill Q | 9.90 | 91.38 | 138.53 | +81.477 ± 1.661 | 8/0 | 256/0 | 1.00 | +128.625 ± 0.428 | 8/0 | 256/0 | 117.00 |
| Pendulum Base | -1332.10 | -1260.14 | -1180.93 | +71.957 ± 9.451 | 8/0 | 201/22 | -1200.32 | +151.168 ± 12.984 | 8/0 | 210/13 | -1074.75 |
| Pendulum Plus | -1332.10 | -1255.15 | -1180.98 | +76.955 ± 10.751 | 8/0 | 201/22 | -1200.32 | +151.120 ± 12.979 | 8/0 | 210/13 | -1074.75 |
| Pendulum Fill | -1332.10 | -1254.36 | -1169.00 | +77.740 ± 10.654 | 8/0 | 201/22 | -1152.57 | +163.103 ± 13.330 | 8/0 | 210/14 | -1009.01 |
| Pendulum Centered | -1332.10 | -1254.36 | -1169.00 | +77.740 ± 10.654 | 8/0 | 201/22 | -1152.57 | +163.103 ± 13.330 | 8/0 | 210/14 | -1009.01 |
| Pendulum Base Q | -1422.04 | -1567.86 | -1208.57 | -145.819 ± 26.668 | 0/8 | 36/148 | -933.96 | +213.475 ± 52.337 | 8/0 | 90/122 | -933.96 |
| Pendulum Fill Q | -1386.12 | -990.86 | -531.29 | +395.258 ± 34.129 | 8/0 | 234/22 | -471.64 | +854.829 ± 26.909 | 8/0 | 214/42 | -471.64 |

### An Additional Comparison After Seeing the First Block

The 32 to 128 change is exploratory. The last column subtracts Base's change on the same blocks.

| Task and Policy | 128 vs 32 | Blocks | Starts | Worst | Relative to Base |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cart Base | -119.098 ± 0.989 | 0/8 | 0/256 | -147.00 | +0.000 ± 0.000 |
| Cart Plus | -119.098 ± 0.989 | 0/8 | 0/256 | -147.00 | +0.000 ± 0.000 |
| Cart Fill | +47.148 ± 1.462 | 8/0 | 256/0 | 31.00 | +166.246 ± 1.533 |
| Cart Centered | +47.148 ± 1.462 | 8/0 | 256/0 | 31.00 | +166.246 ± 1.533 |
| Cart Base Q | -119.098 ± 0.989 | 0/8 | 0/256 | -147.00 | +0.000 ± 0.000 |
| Cart Fill Q | +47.148 ± 1.462 | 8/0 | 256/0 | 31.00 | +166.246 ± 1.533 |
| Pendulum Base | +79.211 ± 4.693 | 8/0 | 196/0 | 0.00 | +0.000 ± 0.000 |
| Pendulum Plus | +74.165 ± 5.098 | 8/0 | 173/23 | -0.51 | -5.046 ± 4.861 |
| Pendulum Fill | +85.363 ± 4.319 | 8/0 | 174/25 | -2.34 | +6.152 ± 4.424 |
| Pendulum Centered | +85.363 ± 4.319 | 8/0 | 174/25 | -2.34 | +6.152 ± 4.424 |
| Pendulum Base Q | +359.293 ± 44.437 | 8/0 | 106/56 | -1715.39 | +280.082 ± 42.625 |
| Pendulum Fill Q | +459.571 ± 30.237 | 8/0 | 202/50 | -955.55 | +380.360 ± 32.181 |

CartPole lost 119.10 steps at the larger budget with Base. Fill gained 47.15 over its own 32 visits. This reversal includes a loss of 114.63 against Base at 32 visits. Even Fill at 128 visits finished well below Base at 32. Eliminating a decline by lowering the earlier score gives a poor criterion for choosing a method.

## Change from Base at the Same Budget

The following differences share each start with Base. The last column subtracts the change at 8 visits from the change at 128. A failed pair stays in the [archive](../../../../measurements/index.md#representation-auxiliary).

| Task and Policy | Change at 8 | Blocks 8 | Starts 8 | Worst 8 | Change at 32 | Blocks 32 | Starts 32 | Worst 32 | Change at 128 | Blocks 128 | Starts 128 | Worst 128 | 128 vs 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cart Plus | +0.000 ± 0.000 | 0/0 | 0/0 | 0.00 | +0.000 ± 0.000 | 0/0 | 0/0 | 0.00 | +0.000 ± 0.000 | 0/0 | 0/0 | 0.00 | +0.000 ± 0.000 |
| Cart Fill | +0.348 ± 0.030 | 8/0 | 89/0 | 0.00 | -114.633 ± 1.434 | 0/8 | 0/256 | -214.00 | +51.613 ± 0.653 | 8/0 | 256/0 | 32.00 | +51.266 ± 0.664 |
| Cart Centered | +0.348 ± 0.030 | 8/0 | 89/0 | 0.00 | -114.633 ± 1.434 | 0/8 | 0/256 | -214.00 | +51.613 ± 0.653 | 8/0 | 256/0 | 32.00 | +51.266 ± 0.664 |
| Cart Base Q | +0.000 ± 0.000 | 0/0 | 0/0 | 0.00 | +0.000 ± 0.000 | 0/0 | 0/0 | 0.00 | +0.000 ± 0.000 | 0/0 | 0/0 | 0.00 | +0.000 ± 0.000 |
| Cart Fill Q | +0.348 ± 0.030 | 8/0 | 89/0 | 0.00 | -114.633 ± 1.434 | 0/8 | 0/256 | -214.00 | +51.613 ± 0.653 | 8/0 | 256/0 | 32.00 | +51.266 ± 0.664 |
| Pendulum Plus | +0.000 ± 0.000 | 0/0 | 0/0 | 0.00 | +4.998 ± 4.855 | 8/0 | 27/0 | 0.00 | -0.048 ± 0.010 | 0/8 | 0/27 | -0.69 | -0.048 ± 0.010 |
| Pendulum Fill | +0.000 ± 0.000 | 0/0 | 0/0 | 0.00 | +5.783 ± 4.830 | 8/0 | 73/28 | -23.50 | +11.935 ± 3.080 | 8/0 | 117/38 | -6.04 | +11.935 ± 3.080 |
| Pendulum Centered | +0.000 ± 0.000 | 0/0 | 0/0 | 0.00 | +5.783 ± 4.830 | 8/0 | 73/28 | -23.50 | +11.935 ± 3.080 | 8/0 | 117/38 | -6.04 | +11.935 ± 3.080 |
| Pendulum Base Q | -89.944 ± 21.486 | 0/8 | 132/124 | -1622.81 | -307.719 ± 27.856 | 0/8 | 21/235 | -1635.95 | -27.637 ± 64.038 | 3/5 | 67/186 | -1634.56 | +62.307 ± 48.045 |
| Pendulum Fill Q | -54.020 ± 17.857 | 0/8 | 92/153 | -1229.77 | +269.281 ± 25.677 | 8/0 | 234/22 | -557.62 | +649.642 ± 23.433 | 8/0 | 187/69 | -695.29 | +703.662 ± 27.903 |

The interaction below asks how much the effect of choosing the largest Q changes with the leaf estimate. Subtract Base Q − Base from Fill Q − Fill within each block.

| Task | 8 | 32 | 128 |
| --- | ---: | ---: | ---: |
| Cart | +0.000 ± 0.000 | +0.000 ± 0.000 | +0.000 ± 0.000 |
| Pendulum | +35.924 ± 13.654 | +571.217 ± 23.039 | +665.344 ± 65.830 |

On Pendulum, Fill changes which partial paths receive credit for a missing tail of negative rewards. At 128 visits the gain from switching the readout increased by 665.34. Fill Q still lost against Base on 69 starts and lost on average at eight visits. A larger mean does not guarantee a safe switch.

## Separate Evidence, Allocation, and Play

Each row pairs 4,096 fresh states with identical root seeds. The [fixed replay](../../../../../burn/bench/auxiliary/paths.rs) backs up five columns on the same Base visits. For an action let L be its discounted length, the unit reward column minus the zero reward column. The reader checks the reconstruction against stored Q and verifies Q(r + 1) = Q(r) + L. On Pendulum every branch can continue to the horizon. Fill on the fixed tree adds m times the difference between full discounted length and L, where m is the calibration mean. An actual terminal on CartPole receives no continuation.

* Fixed compares the largest Q before and after changing backups on one tree. Fresh vs Fixed compares that changed Q ranking with a new search using the intervention. Fresh compares the two fresh trees. Counts on these three columns can overlap or cancel.
* Each pair of counts gives changes in the first maximum and the subset with gaps above 10⁻¹⁰ to the second best on both sides. Visits counts changed vectors of root visits. Play counts changed search recommendations. Base vs Q and New vs Q count disagreements between a recommendation and the first maximum of Q on the corresponding tree.

| Task and Intervention | Fixed | Fresh vs Fixed | Fresh | Visits | Play | Base vs Q | New vs Q |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cart 8 Plus | 0/0 | 0/0 | 0/0 | 0 | 0 | 0 | 0 |
| Cart 8 Fill | 119/0 | 0/0 | 119/0 | 0 | 119 | 0 | 0 |
| Cart 32 Plus | 0/0 | 0/0 | 0/0 | 0 | 0 | 0 | 0 |
| Cart 32 Fill | 469/0 | 1486/0 | 1017/0 | 0 | 1017 | 0 | 0 |
| Cart 128 Plus | 0/0 | 0/0 | 0/0 | 0 | 0 | 0 | 0 |
| Cart 128 Fill | 0/0 | 2286/363 | 2286/363 | 0 | 2286 | 0 | 0 |
| Pendulum 8 Plus | 476/476 | 0/0 | 476/476 | 0 | 0 | 4095 | 3619 |
| Pendulum 8 Fill | 2272/2272 | 0/0 | 2272/2272 | 0 | 0 | 4095 | 1823 |
| Pendulum 32 Plus | 514/514 | 44/44 | 503/503 | 32 | 32 | 3979 | 3477 |
| Pendulum 32 Fill | 2370/2370 | 187/187 | 2355/2355 | 151 | 151 | 3979 | 1623 |
| Pendulum 128 Plus | 470/470 | 169/169 | 457/457 | 131 | 131 | 3780 | 3322 |
| Pendulum 128 Fill | 2399/2399 | 867/867 | 2132/2132 | 816 | 810 | 3780 | 1404 |

On CartPole at 128 visits, Fill changed **zero** first maxima on the fixed Base trees. Running the search again changed 2,286 recommendations despite identical root visit counts. Of these, 363 had a clear gap on both trees. Allocation below the root matters. Final action selection agreed with the first maximum in every CartPole check. On Pendulum at eight visits, an extra unit of reward changed 476 maxima on frozen trees and no search recommendations on fresh trees. A switch in the Q ranking alone cannot explain the deployed policy.

### Two Controls

The first control compares Fill with Centered. The Large column counts roots where any estimate differed by more than 10⁻¹⁰ after restoring the initial potential. Same Visits restricts those discrepancies to identical root counts. Q gives the two counts defined above.

| Task and Visits | Visits | Play | Q | Large | Same Visits | Maximum Gap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cart 8 | 0 | 0 | 0/0 | 0 | 0 | 1.78e-15 |
| Cart 32 | 0 | 0 | 0/0 | 0 | 0 | 3.55e-15 |
| Cart 128 | 0 | 0 | 0/0 | 0 | 0 | 7.11e-15 |
| Pendulum 8 | 0 | 0 | 0/0 | 0 | 0 | 4.26e-14 |
| Pendulum 32 | 0 | 0 | 0/0 | 0 | 0 | 5.68e-14 |
| Pendulum 128 | 0 | 0 | 0/0 | 0 | 0 | 5.68e-14 |

The second control runs [one common continuation](../../../../../../src/rl/planning/proposals/_rollout.rs) after every first move with both reward functions. Split states according to whether all actions have the same simulated length. The same length gives the same additive change. On CartPole even the unequal lengths preserve the ranking because all live steps pay one and Plus doubles that payoff. These suffixes are controls for the arithmetic. They do not measure the value of optimal future actions.

| Task | Transitions | Equal | Equal Changes | Unequal | Unequal Changes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cart | 174272 | 1242 | 0/0 | 2854 | 0/0 |
| Pendulum | 393216 | 4096 | 0/0 | 0 | 0/0 |

## Cost

The four Check columns count simulated transitions for the diagnostic searches. The last six columns give real steps and simulated transitions in deployment. Each real step starts a fresh search. Each block also uses the 512 real steps for diagnostics. Add 1,024 real steps for each independent estimate of m. The experiment shares one estimate across both Fill policies, Centered, and all budgets. The suffix control has its own counts above.

| Task and Visits | Check Base | Check Plus | Check Fill | Check Centered | Base | Plus | Fill | Centered | Base Q | Fill Q |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cart 8 | 31230 | 31230 | 31230 | 31230 | 2446 / 17458 | 2446 / 17458 | 2535 / 18232 | 2535 / 18232 | 2446 / 17458 | 2535 / 18232 |
| Cart 32 | 105019 | 105019 | 116953 | 116953 | 52739 / 1618534 | 52739 / 1618534 | 23393 / 725819 | 23393 / 725819 | 52739 / 1618534 | 23393 / 725819 |
| Cart 128 | 138760 | 138760 | 442039 | 442039 | 22250 / 878942 | 22250 / 878942 | 35463 / 4383450 | 35463 / 4383443 | 22250 / 878942 | 35463 / 4383450 |
| Pendulum 8 | 32768 | 32768 | 32768 | 32768 | 51200 / 409600 | 51200 / 409600 | 51200 / 409600 | 51200 / 409600 | 51200 / 409600 | 51200 / 409600 |
| Pendulum 32 | 131072 | 131072 | 131072 | 131072 | 51200 / 1638400 | 51200 / 1638400 | 51200 / 1638400 | 51200 / 1638400 | 51200 / 1638400 | 51200 / 1638400 |
| Pendulum 128 | 524288 | 523672 | 520485 | 520485 | 51200 / 6553600 | 51200 / 6475735 | 51200 / 6474228 | 51200 / 6474228 | 51200 / 6553600 | 51200 / 6096300 |

At 128 visits on CartPole, Base used 39.5 simulated transitions per real step. Fill used 123.6. An additional visit can reach a boundary that already has a value. Equal visit limits give different amounts of new evidence. Even Fill and Centered differed by seven simulations in deployment at 128 visits while returning the same mean. The diagnostic agreement does not imply bitwise equivalence of every later tree.

A [confirmation with new starts](../frontier/README.md) tests the 32-to-128 decline and the interaction on Pendulum. It separates repeat visits, menu order, depth, and the effect of changing leaf predictions on allocation.

## Repeat

Run from the repository root. Omit `--raw` to inspect the checked archive without a new run. Close ties can depend on arithmetic. The simulation and search are Rust. The reader uses the Python standard library.

```sh
d=crates/bench/compare/representation/auxiliary
(cd "$d/horizon" && sha256sum -c protocol.sha256 blocks.sha256)
cargo run --release --locked --manifest-path crates/burn/Cargo.toml \
  --no-default-features --features cpu-fast,search --example auxiliary \
  -- --horizon > horizon.jsonl
python3 -BS "$d/horizon.py" --readme --raw horizon.jsonl
python3 -BS "$d/horizon.py" --pairs
```
