# Sequential halving with proof pruning

We compared the working tree immediately before the root solver changes with the updated implementation. Both versions used the same [paired experiment](../../src/search/_bounds_experiments.rs), ARM64 release compilation with `opt-level=3` and `codegen-units=256`, and the same ARM64 CPU. The baseline includes the earlier [algorithm catalogue work](experiments-algorithms.md). It predates the pruning changes in this comparison. The test code for the additional interval oracle and draw regression was added after building the baseline.

Reproduce the checks on the current revision with

```sh
cargo test --release --lib -- --include-ignored --test-threads=1 --nocapture halving_rejects_refuted a_proven_draw root_proofs_match live_halving_choices
cargo test --release --lib -- --ignored --test-threads=1 --nocapture bounds_halving_choices bounds_exit_gate throughput_of_
```

## Decisions

We generated 1,024 Othello endgames at each depth using [the exact solver](../../src/_testing/endgame.rs), with seeds 14927 and 14929 respectively. A position needs at least two legal placements with differing exact outcomes. A hit is any move maximizing win/draw/loss. We used each position four times, once for each budget and evaluator combination. Each search used its position index as seed, default halving with random Gumbel draws, the default packet limit and a declared return interval of `[-1, 1]`. The single rollout used the index XOR `0x5eed` as seed. Both evaluators followed the same rules in each revision. New lines of play consume random draws in a different order.

The left column gives empty squares, visit budget and evaluator. Losses and gains count changes in optimal play on the same position. Refuted moves are actions chosen with a known interval of `[-1, -1]` for the mover on a root the search did not solve. Every decision reported solved was checked against minimax. Counts of evaluations include the root.

| Setting | Optimal | Lost / gained | Solved | Refuted | Visits placed | Evaluations |
|---|---:|---:|---:|---:|---:|---:|
| 6-64-Rollouts | 884 → 888 | 0 / 4 | 86 → 90 | 3 → 0 | 64344 → 64321 | 61513 → 61897 |
| 6-64-Heuristic | 852 → 854 | 0 / 2 | 218 → 221 | 2 → 0 | 61976 → 61964 | 56995 → 57396 |
| 6-256-Rollouts | 1013 → 1018 | 3 / 8 | 780 → 836 | 6 → 0 | 184668 → 180423 | 142168 → 145037 |
| 6-256-Heuristic | 967 → 996 | 0 / 29 | 786 → 830 | 24 → 0 | 170929 → 168077 | 121038 → 123719 |
| 8-64-Rollouts | 743 → 743 | 0 / 0 | 2 → 2 | 0 → 0 | 65532 → 65532 | 65680 → 65692 |
| 8-64-Heuristic | 778 → 778 | 0 / 0 | 21 → 21 | 0 → 0 | 65370 → 65370 | 62892 → 62914 |
| 8-256-Rollouts | 899 → 900 | 0 / 1 | 69 → 69 | 1 → 0 | 257759 → 257742 | 232949 → 233856 |
| 8-256-Heuristic | 848 → 849 | 0 / 1 | 175 → 176 | 1 → 0 | 249454 → 249395 | 207990 → 208929 |
| sum | 6984 → 7026 | 3 / 45 | 2137 → 2245 | 37 → 0 | 1120032 → 1112824 | 951225 → 959440 |

The following lines retain the hits in position order for each setting. Every hexadecimal digit encodes four consecutive positions, most significant bit first. A one means an optimal move.

```text
Before
empties=6 visits=64 Rollouts hits=884 solved=86 refuted=3 placed=64344 evals=61513
e7ff9fdefffff62ffffbfffff7ffe77fbdfdfbffffffffe777fdeff9ff7bebf3afbbff7dfffed5fbffdff7efafbffffbffffffbef5f7ffe7c5ff5ef9ee5fdfeffffefbffffffbb7fffbfffffcffffffdb76ffbff7e2fef7f6ffffffffffffcdf977f5277ffe2ffffdff3f67fffee7fffffffefbeaffdfdfffa67df7ffbffffbf
empties=6 visits=64 Heuristic hits=852 solved=218 refuted=2 placed=61976 evals=56995
77feffdfef7fddafdbfeffbfefffff7ff7ffb7ffff8ffbe677f6ebeffbe7ff5defebbf7cebeff9ffffddffff7f193efdf36fbfef6fb7fbc77defdcfffebedffffcff7ffdfef5bff7dfbfffffbefbf7df3ff3fff7ff2fefeffdbdfbffffddf6fff7ffb2ffebf7756a7ff7fc5fff7e9fdfde7feffdf7bffddffbff5b27faf6f6b7
empties=6 visits=256 Rollouts hits=1013 solved=780 refuted=6 placed=184668 evals=142168
ffffffffffffffbfffffffffffffffffffffffffffffffffffffffffffffffffff7ffffffffffffffffffffffffffefffffffffffffffffffdfffffbffffffffffffffffffffbfffffffffffffffffffffffffffff7fffffffffffffffffffffffffdfffffffffffffffffffffffffffdfffffffbffffdffffffffffffffffff
empties=6 visits=256 Heuristic hits=967 solved=786 refuted=24 placed=170929 evals=121038
fffeffffefffffbfffffefffffffdf7ff7ffffffffffffee77ffffefffefffdbffffbffdffffffffffffffffffbffefeffffffbffffffbfffdefdffbfefdffffffff7bfdfff7bfffffffffffffffffffffefffbffffffffffffffffffffffefffffffafefbf7fffe5ffff8dffffffffffe7fffffbffffdfffbfffbf7dffffeff
empties=8 visits=64 Rollouts hits=743 solved=2 refuted=0 placed=65532 evals=65680
feefcc9abeef57af6ddd677aeb71f7fd3bb4ebb736efe6fbe7fafffe66fc7ca7e3d7fffbdff4e807557ffe5367efbdf97defb75ff366babecbfffcdbbe7ff667efef7aefc7d31bbafdff7aaff769f7375cefef9f3ffddfffcf76f3ff6c9ebfe76781a3f7d7ebfb77fbf45fbffffe7fbd976b33dafded0afec3ffb7f9f7d85f95
empties=8 visits=64 Heuristic hits=778 solved=21 refuted=0 placed=65370 evals=62892
eef6ff597bfff7b7edfb3f7af76af75f7f77faffffefdeffa7fddfbf66dd54b2c1b53ffafbaeab57dffdfffe7febfdff3f4fa7ffdd6ebffadfff3efb3f7fff7f3dffbefdd1df1bfe6dead6afffe9f73fccbfcf13a9fc9f68f9a7b6fefc9fff6e2befeddffff97fff7981cfaef2ff7fc99debfefaf5d9aef9ffefbb5bfef9ffff
empties=8 visits=256 Rollouts hits=899 solved=69 refuted=1 placed=257759 evals=232949
feffeefefbbf77f7f5ff6ffbffffffdffff5fbffffefffffeffebff77ff9fcf7cbf5bffbfffeebeff5fdfffff7effdff7fefb7ffda6fbefeefff7cff3ffffff7efffbe7fffdf5ffbbff7daffff6df7b77cffffdf7effffefff76fbfbfdbdffff7ff7affffffdff7ffff7dffffffffffb9ffb3ffaffcfcfffffffbfd7ffde7fff
empties=8 visits=256 Heuristic hits=848 solved=175 refuted=1 placed=249454 evals=207990
fff6ef5ffffff7f7ef79ff76fbfbffff7dfffaff7feaddfff7ffbfff66f5fcb3d5fdbffaffaddb4fdf7dfff9effbfdff7fdfa7ffddefbffeffff3efbb7fffd7f3d3fbbfddf5f3bfa6ffefeefefe9f7ffddffdf139ffedfecffa7b7fffcffff677fedfbdffffdfffd7beacfeef2fff7d9bfebfffbffddaef9cfefbfd9fef9fffd

After
empties=6 visits=64 Rollouts hits=888 solved=90 refuted=0 placed=64321 evals=61897
e7ff9fdefffff62ffffbfffff7ffe77fbdfdfbffffffffe777fdeff9ff7bebf3afbbfffdfffed5fbffdff7efafbffffbffffffbef5f7ffe7c5ff5ef9ee7fdfeffffefbffffffbb7fffbfffffcffffffdb76ffbff7e2fef7f6ffffffffffffedf977f5277ffeaffffdff3f67fffee7fffffffefbeaffdfdfffa67df7ffbffffbf
empties=6 visits=64 Heuristic hits=854 solved=221 refuted=0 placed=61964 evals=57396
77feffdfef7fddafdbfeffbfefffff7ff7ffb7ffff8ffbe677f6ebeffbe7ff5defebbf7cebeff9ffffddffff7f193efdf36fbfef6fb7fbc77defdcfffebedffffcff7ffdfef5bff7dfbfffffbefbf7df3ff3fff7ff2feffffdbdfbffffddf6fff7ffb2ffebf7756a7ff7fc5fff7e9fdfde7feffdf7bffddffbff5b27faf6f7b7
empties=6 visits=256 Rollouts hits=1018 solved=836 refuted=0 placed=180423 evals=145037
fffffffffffffffffffffffffffffffbffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffbfffffffffffffffffffffffffffffffffffffffffffffffffffffffffefffffffffffffffffffffffffffffffffffffdfffffffffffffffffffffffffffdffffffffffffdffffffffffffffffff
empties=6 visits=256 Heuristic hits=996 solved=830 refuted=0 placed=168077 evals=123719
fffeffffffffffffffffeffffffffffffffffffffffffffe77ffffffffffffffffffffffffffffffffffffffffbffefeffffffbffffffbfffffffffbfefffffffffffffdffffbfffffffffffffffffffffeffffffffffffffffffffffffffffffffffafffffffffedffff8dfffffffffff7ffffffffffdfffbfffbf7ffffffff
empties=8 visits=64 Rollouts hits=743 solved=2 refuted=0 placed=65532 evals=65692
feefcc9abeef57af6ddd677aeb71f7fd3bb4ebb736efe6fbe7fafffe66fc7ca7e3d7fffbdff4e807557ffe5367efbdf97defb75ff366babecbfffcdbbe7ff667efef7aefc7d31bbafdff7aaff769f7375cefef9f3ffddfffcf76f3ff6c9ebfe76781a3f7d7ebfb77fbf45fbffffe7fbd976b33dafded0afec3ffb7f9f7d85f95
empties=8 visits=64 Heuristic hits=778 solved=21 refuted=0 placed=65370 evals=62914
eef6ff597bfff7b7edfb3f7af76af75f7f77faffffefdeffa7fddfbf66dd54b2c1b53ffafbaeab57dffdfffe7febfdff3f4fa7ffdd6ebffadfff3efb3f7fff7f3dffbefdd1df1bfe6dead6afffe9f73fccbfcf13a9fc9f68f9a7b6fefc9fff6e2befeddffff97fff7981cfaef2ff7fc99debfefaf5d9aef9ffefbb5bfef9ffff
empties=8 visits=256 Rollouts hits=900 solved=69 refuted=0 placed=257742 evals=233856
feffeefefbbf77f7f5ff6ffbffffffdffff5fbffffefffffeffebff77ff9fcf7cbf5bffbfffeebeff5fdfffff7effdff7fefb7ffda6fbefeefff7cff3ffffff7efffbe7fffdf5ffbbfffdaffff6df7b77cffffdf7effffefff76fbfbfdbdffff7ff7affffffdff7ffff7dffffffffffb9ffb3ffaffcfcfffffffbfd7ffde7fff
empties=8 visits=256 Heuristic hits=849 solved=176 refuted=0 placed=249395 evals=208929
fff6ef5ffffff7f7ef79ff76fbfbffff7dfffaff7feaddfff7ffbfff66fdfcb3d5fdbffaffaddb4fdf7dfff9effbfdff7fdfa7ffddefbffeffff3efbb7fffd7f3d3fbbfddf5f3bfa6ffefeefefe9f7ffddffdf139ffedfecffa7b7fffcffff677fedfbdffffdfffd7beacfeef2fff7d9bfebfffbffddaef9cfefbfd9fef9fffd
```

## Historical solver check

The earlier [stage 4 protocol](experiments-stage-4.md) uses 1,000 positions with ten empty squares (seed 21), the Gumbel transform, lateral spill and four simulations per rollout evaluation. Rerunning the six settings with the updated implementation gave the following results. The wrong column counts interval violations and suboptimal solved moves.

```text
Rollouts N   64 | optimal  76.1% solved   0.1% evals    63.4 free   0.9% wrong 0
Rollouts N  256 | optimal  82.7% solved   0.8% evals   242.4 free   5.2% wrong 0
Rollouts N 1024 | optimal  88.0% solved   5.1% evals   867.6 free  14.2% wrong 0
Heuristic N   64 | optimal  76.7% solved   0.9% evals    60.3 free   5.7% wrong 0
Heuristic N  256 | optimal  79.6% solved   3.5% evals   226.3 free  10.7% wrong 0
Heuristic N 1024 | optimal  81.5% solved   6.8% evals   805.3 free  19.5% wrong 0
```

## Paired timings

Each group ran three release builds on the ARM64 CPU. A is the original search. B includes the changes to halving, proof scans and routing. C also skips a duplicate proof check in [the next step](../../src/search.rs) when the prior packet drained and no bounds changed. We warmed up each build once and ran all six permutations of A, B and C, one test thread at a time. Each build reproduced its per-position optimality bits and aggregate counts in every round. B and C matched on these checks.

Each endgame time covers search construction, search and checking the result against the oracle on 1,024 positions. Generating and solving the positions happens outside the timer. The `endgames` row sums the eight times within each run.

The [wide proof probe](../../src/search/_experiments/_bandits.rs) isolates frequent pruning. It times four decisions including construction and final move selection. UCT uses a coefficient of 2, packets of one visit and two more actions than the visit budget. Every explored action is a terminal loss, leaving two unknown moves at the budget. The test checks that the search uses the full budget and chooses the first remaining move. The [five throughput controls](../../src/search/_throughput.rs) run separately without proofs.

The first three numbers in each summary line are medians for A, B and C in milliseconds, except for control names with underscores, which report visits per second. The next three give median paired speedups for B over A, C over B and C over A. The last two give the smallest and largest C over A speedups. Values above one mean faster. Each following line lists the six measurements per build, separated by vertical bars in A, B, C order.

```text
6-64-Rollouts 87.7038 89.2271 88.8463 0.9791 1.0022 0.9859 0.9662 0.9934
88.04976 87.96764 87.90924 87.212717 87.498439 87.152197 | 90.184451 88.968125 89.390528 89.088886 89.365368 89.010246 | 88.638203 88.802404 88.517443 88.890245 89.167487 90.197172
6-64-Heuristic 95.3504 97.2825 96.7847 0.9809 1.0051 0.9868 0.97 0.9921
95.637998 95.320236 95.380638 95.263317 95.685799 94.358753 | 97.656608 96.906765 97.009365 96.970926 98.242532 97.555689 | 96.395842 96.696124 97.081246 96.267962 96.873205 97.273928
6-256-Rollouts 250.9506 260.9784 258.918 0.9608 1.0078 0.9717 0.9461 0.975
251.584937 252.048181 251.116376 250.730056 250.784817 250.741257 | 263.267276 260.640823 260.791705 260.960946 261.654232 260.995869 | 258.03349 259.389137 258.446814 257.959731 259.951502 265.012168
6-256-Heuristic 265.6661 277.0869 275.819 0.9566 1.0041 0.9623 0.9568 0.9761
267.417296 267.448657 265.595569 264.663286 264.836087 265.736653 | 281.035244 276.647984 276.508784 276.918746 277.25511 277.556192 | 273.954369 275.193576 277.58787 273.830691 276.444465 277.732273
8-64-Rollouts 97.1375 98.2909 97.6263 0.9868 1.0057 0.9949 0.9875 1.005
97.239206 97.468647 97.95725 96.509323 97.035806 96.809646 | 99.096055 98.241492 97.96129 98.340253 98.836175 97.610409 | 97.516968 97.735649 97.473248 97.233047 98.228652 98.033771
8-64-Heuristic 104.2473 105.811 105.4337 0.9843 1.0025 0.9911 0.9766 0.9982
104.812044 104.809284 104.235282 104.259363 103.841361 103.73936 | 106.404772 105.228966 105.144526 106.686974 105.585169 106.036852 | 105.212406 105.923249 104.990326 104.445163 106.334413 105.65497
8-256-Rollouts 390.1179 395.4612 391.6303 0.9849 1.007 0.9973 0.9859 1.002
389.981669 391.394997 391.521679 390.254074 389.783713 389.179872 | 396.541262 394.772535 393.019247 398.206394 395.715263 395.207102 | 390.481392 392.998165 390.753636 389.697391 392.506967 394.725859
8-256-Heuristic 416.1382 420.7292 418.4342 0.9864 1.004 0.9973 0.9801 1.0015
416.828883 417.616168 417.357449 415.447441 415.264641 414.222318 | 422.857233 420.364863 419.478379 422.817397 420.704828 420.75355 | 416.224321 419.601139 417.40217 415.734442 419.466221 422.647479
endgames 1707.9021 1746.0423 1734.2961 0.9755 1.0044 0.9875 0.9718 0.9914
1711.551793 1714.07381 1711.073483 1704.339577 1704.730663 1701.940056 | 1757.042901 1741.771553 1739.303824 1749.990522 1747.358677 1744.725909 | 1726.456991 1736.339443 1732.252753 1724.058672 1738.972912 1751.27762
wide128 3.2622 1.858 1.6282 1.7576 1.1417 2.0198 1.9942 2.0382
3.261416 3.261936 3.272936 3.256776 3.262416 3.321497 | 1.847849 1.834049 1.86997 1.868929 1.866849 1.84913 | 1.625768 1.635689 1.630648 1.597848 1.601688 1.634168
wide512 72.6865 27.5116 23.7502 2.6416 1.1575 3.0585 3.0475 3.072
72.908085 72.477922 72.640044 72.683965 72.730005 72.689125 | 27.598898 27.546818 27.507817 27.515418 27.461138 27.450057 | 23.732879 23.744998 23.734238 23.85012 23.755359 23.78272
wide1024 437.8746 112.1873 97.1081 3.9049 1.155 4.5129 4.4955 4.5336
438.27983 437.632269 440.404164 437.32263 437.760354 437.988757 | 112.675123 112.414842 112.225482 112.149201 111.951641 112.005282 | 96.874804 97.348807 97.142607 96.827645 97.079006 97.137247
othello_self_play 985649.0 990875.5 988154.0 1.0047 1.0001 1.0046 0.9967 1.0085
985480.0 978214.0 985818.0 988375.0 983740.0 987051.0 | 982875.0 990425.0 992115.0 991326.0 992191.0 984603.0 | 991800.0 986559.0 982532.0 995481.0 986115.0 989749.0
puct_search 694730.0 695947.5 685400.5 1.0039 0.9867 0.9866 0.9812 0.9994
695829.0 690560.0 692927.0 693631.0 701000.0 698172.0 | 701871.0 699124.0 697142.0 694753.0 684268.0 693788.0 | 685576.0 690124.0 681730.0 685225.0 694427.0 685025.0
wide_halving 2012136.0 2025194.0 2011402.0 1.0055 0.9975 1.0013 0.9779 1.019
2001229.0 2002609.0 1980753.0 2023699.0 2027674.0 2021663.0 | 2015184.0 2024279.0 2026109.0 2027777.0 1987186.0 2029844.0 | 2004429.0 2030917.0 2018375.0 2025553.0 2001614.0 1976958.0
wide_halving_with_live_reports 1059921.5 1098054.5 1088610.0 1.0376 0.9949 1.0321 1.0008 1.0444
1063926.0 1055108.0 1055917.0 1039061.0 1068082.0 1067399.0 | 1102028.0 1096771.0 1099338.0 1093932.0 1074534.0 1103056.0 | 1100068.0 1094368.0 1087935.0 1085189.0 1089285.0 1068297.0
wide_puct_with_early_stopping 3705995.5 3666080.0 3704972.0 0.9837 1.0057 0.9993 0.9638 1.0379
3730339.0 3723321.0 3572876.0 3752290.0 3677632.0 3688670.0 | 3651330.0 3680830.0 3746018.0 3642734.0 3583167.0 3720184.0 | 3716738.0 3731936.0 3708327.0 3633571.0 3701617.0 3555248.0
```

At 1,024 visits the median paired speedup was 4.51×, including 1.16× from removing the duplicate root scan. All six endgame runs took longer than A, with a median paired time increase of 1.3%. The six-square heuristic setting at 256 visits accounted for 29 of the 42 net additional hits and also showed the largest relative time increase. The proof-free PUCT control ran 1.3% slower than A by median paired throughput. The changes to the common stopping path also apply when proofs are disabled. These measurements do not isolate an instruction-level cause for the difference.

To repeat the rotation with three binaries, run each once to warm up, then use ABC, ACB, BAC, BCA, CAB and CBA. In each process select `--ignored --nocapture --test-threads=1 throughput_of_ bounds_halving_choices`. The binaries were built from successive working trees without separate commits. The current tests reproduce the workload, while the raw measurements above preserve the comparisons with earlier versions.

## Alternative backup trial

In a separate rotation we also tried reusing more cached sibling values in B. Terminal children have fixed values, and an unshared decision's backed-up value stays raw while its interval remains open. The debug build recomputed the cached values for comparison. We used the same six orders with this version in slot C.

At 1,024 visits in the wide proof probe the extra caching improved on B by a median factor of 1.041. The endgame ratio was 0.998 and the PUCT control ratio was 0.987. We dropped this change given the mixed timings and the additional checks required in the backup loop.

```text
endgames 1700.298 1748.8777 1754.0384 0.9742 0.9981 0.9711 0.9656 0.9852
1698.270469 1729.882836 1696.61726 1712.270543 1698.76467 1701.831328 | 1777.921447 1750.876346 1746.879126 1745.266437 1738.318119 1771.422533 | 1758.844109 1755.923131 1748.540331 1752.153753 1748.014331 1756.000333
wide1024 437.751 112.7787 108.0403 3.8946 1.0409 4.0563 3.9981 4.2057
437.369064 454.477474 437.891627 437.875947 437.626146 437.540305 | 113.031035 113.678759 113.612438 112.136391 112.526393 112.188951 | 109.394376 108.061129 107.885169 108.019569 107.806288 108.13585
puct_search 694283.0 689760.5 681194.5 0.9908 0.9868 0.9832 0.9719 0.9992
698378.0 682400.0 694754.0 694686.0 692865.0 693880.0 | 692988.0 672638.0 684525.0 699276.0 703246.0 686533.0 | 678757.0 681864.0 684831.0 686953.0 677629.0 680525.0
```
