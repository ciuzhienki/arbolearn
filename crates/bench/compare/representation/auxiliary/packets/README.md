# Packet Size and Search Quality

At 128 visits per decision, Pair used about half as many recurrent model calls as Serial. Pair matched the return of Serial on each of 512 CartPole starts. On Pendulum, two starts gave slightly lower returns with Pair.

With a ceiling of 32 new predictions, **Pair lost on 455 of 512 CartPole starts**. On a separate sample of 2,048 CartPole observations, both schedules used the same number of predictions at every root. They chose different actions on 129 of those roots.

## How the Search Ran

The [experiment](../../../../../burn/bench/auxiliary/order/forest/packets.rs) uses the same transition functions, random action orders, zero leaf value, discount of 0.97, and horizon of 16 decisions as the [split search study](../forest/README.md). A packet lets one tree route several visits before seeing the results of its latest requests. The allocator tracks pending requests during that interval. A model call can serve requests from several trees.

**Width correction.** The [protocol](protocol.md) lists eight visits per packet for Wide and Limited. Eight was the requested width. The [planner](../../../../../../src/search/model/_driver.rs) takes the smaller of the request and the [search limit](../../../../../../src/search.rs). For a fresh tree with 128 visits, the limit is `128 / 32 = 4`. Both arms could issue **at most four** visits per packet. Serial requests one and Pair requests two. Limited also caps the size of each model call at 32 rows.

Split runs two independently shuffled trees of 64 visits in sequence. It adds counts by physical action and weights each Q by its visit count. Its calls measure this implementation. A driver that batches across the two trees could use fewer calls.

## Returns and Work

Cart denotes CartPole. Full allows 128 visits. The 32 condition keeps the same announced schedule and allows up to 32 new transitions per decision. Split divides both limits evenly between its trees. A visit can reach a known terminal or horizon without requiring another prediction.

Each panel includes 256 starts per task. Development and Replication give mean episode returns. Work counts combine both panels. Steps count environment transitions. Initial counts root evaluations. Predictions and Calls cover only recurrent evaluation. Stops count trees interrupted by the node ceiling. A split decision can contribute two stops. Policies can reach different states and play episodes of different lengths.

The policy chooses the most visited action, then the largest Q, then the best position in a shared random ranking. Overrides count departures from the first tree's native recommendation. Readout Changes count decisions where ignoring visits and choosing by Q would give a different action on that policy's observations.

| Policy | Development | Replication | Steps | Initial | Visits | Predictions | Calls | Rows per Call | Stops | Rows per Step | Calls per Step | Overrides | Readout Changes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cart Full Serial | 271.74 | 280.73 | 141433 | 141433 | 18103424 | 7233654 | 491818 | 14.71 | 0 | 51.15 | 3.48 | 22843 | 0 |
| Cart Full Pair | 271.74 | 280.73 | 141433 | 141433 | 18103424 | 7233654 | 247626 | 29.21 | 0 | 51.15 | 1.75 | 22843 | 0 |
| Cart Full Wide | 163.25 | 163.53 | 83656 | 83656 | 10707968 | 6542938 | 190829 | 34.29 | 0 | 78.21 | 2.28 | 2947 | 0 |
| Cart Full Limited | 163.25 | 163.53 | 83656 | 83656 | 10707968 | 6542938 | 316708 | 20.66 | 0 | 78.21 | 3.79 | 2947 | 0 |
| Cart Full Split | 372.74 | 378.97 | 192438 | 384876 | 24632064 | 20761158 | 991736 | 20.93 | 0 | 107.88 | 5.15 | 50206 | 0 |
| Cart 32 Serial | 206.93 | 200.55 | 104313 | 104313 | 5127616 | 3173002 | 277775 | 11.42 | 87020 | 30.42 | 2.66 | 35644 | 0 |
| Cart 32 Pair | 69.24 | 68.58 | 35281 | 35281 | 2239707 | 993252 | 63390 | 15.67 | 24510 | 28.15 | 1.80 | 9472 | 2882 |
| Cart 32 Wide | 29.71 | 31.41 | 15648 | 15648 | 847459 | 449282 | 16137 | 27.84 | 12304 | 28.71 | 1.03 | 451 | 772 |
| Cart 32 Limited | 29.71 | 31.41 | 15648 | 15648 | 847459 | 449282 | 24229 | 18.54 | 12304 | 28.71 | 1.55 | 451 | 772 |
| Cart 32 Split | 107.16 | 101.66 | 53459 | 106918 | 2334230 | 1657768 | 166702 | 9.94 | 94735 | 31.01 | 3.12 | 21662 | 0 |
| Pendulum Full Serial | -1095.19 | -1143.39 | 102400 | 102400 | 13107200 | 13107200 | 409600 | 32.00 | 0 | 128.00 | 4.00 | 0 | 87444 |
| Pendulum Full Pair | -1095.19 | -1143.39 | 102400 | 102400 | 13107200 | 13107200 | 211200 | 62.06 | 0 | 128.00 | 2.06 | 0 | 87445 |
| Pendulum Full Wide | -1095.55 | -1143.34 | 102400 | 102400 | 13107200 | 13107200 | 112601 | 116.40 | 0 | 128.00 | 1.10 | 0 | 87472 |
| Pendulum Full Limited | -1095.55 | -1143.34 | 102400 | 102400 | 13107200 | 13107200 | 419427 | 31.25 | 0 | 128.00 | 4.10 | 0 | 87472 |
| Pendulum Full Split | -1137.53 | -1187.77 | 102400 | 204800 | 13107200 | 13107200 | 409600 | 32.00 | 0 | 128.00 | 4.00 | 111 | 87832 |
| Pendulum 32 Serial | -1151.44 | -1202.38 | 102400 | 102400 | 3276800 | 3276800 | 102400 | 32.00 | 102400 | 32.00 | 1.00 | 0 | 33271 |
| Pendulum 32 Pair | -1151.43 | -1202.37 | 102400 | 102400 | 3276800 | 3276800 | 54400 | 60.24 | 102400 | 32.00 | 0.53 | 0 | 33461 |
| Pendulum 32 Wide | -1315.48 | -1328.74 | 102400 | 102400 | 3276800 | 3276800 | 28800 | 113.78 | 102400 | 32.00 | 0.28 | 0 | 85180 |
| Pendulum 32 Limited | -1315.48 | -1328.74 | 102400 | 102400 | 3276800 | 3276800 | 104230 | 31.44 | 102400 | 32.00 | 1.02 | 0 | 85180 |
| Pendulum 32 Split | -1214.96 | -1257.93 | 102400 | 204800 | 3276800 | 3276800 | 102400 | 32.00 | 204800 | 32.00 | 1.00 | 287 | 93468 |

On Pendulum at full visits, Wide and Limited issued the same 13,107,200 predictions. Limiting each call to 32 rows raised the number of calls from 112,601 to 419,427. Across all conditions, Wide and Limited agreed on episode returns, steps, visit and prediction counts, and all recorded evidence on common roots. These counts cannot establish latency or throughput on a learned model.

## Paired Differences

Each contrast subtracts returns at the same start. The mean and standard error use eight independent block means per panel. Worse counts losses among 256 starts and Worst Δ gives the smallest individual difference. In the Both Panels column, Gain or Loss requires a mean more than two standard errors from zero in the same direction in both panels. No means the contrast missed that threshold. This descriptive check does not establish equivalence or account for testing several contrasts.

| Task and Cap | Contrast | Development ± SE | Worse | Worst Δ | Replication ± SE | Worse | Worst Δ | Both Panels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cart Full | Pair − Serial | +0.000 ± 0.000 | 0 (0.0%) | +0.00 | +0.000 ± 0.000 | 0 (0.0%) | +0.00 | No |
| Cart Full | Pair − Split | -101.000 ± 14.042 | 184 (71.9%) | -486.00 | -98.238 ± 8.298 | 181 (70.7%) | -485.00 | Loss |
| Cart Full | Wide − Serial | -108.488 ± 14.572 | 196 (76.6%) | -404.00 | -117.203 ± 7.062 | 204 (79.7%) | -404.00 | Loss |
| Cart 32 | Pair − Serial | -137.688 ± 4.614 | 224 (87.5%) | -464.00 | -131.969 ± 6.182 | 231 (90.2%) | -474.00 | Loss |
| Cart 32 | Pair − Split | -37.926 ± 4.903 | 163 (63.7%) | -422.00 | -33.082 ± 5.130 | 166 (64.8%) | -361.00 | Loss |
| Cart 32 | Wide − Serial | -177.211 ± 3.445 | 246 (96.1%) | -489.00 | -169.137 ± 7.139 | 249 (97.3%) | -478.00 | Loss |
| Pendulum Full | Pair − Serial | -0.000143 ± 9.45e-05 | 2 (0.8%) | -0.02 | +0.000 ± 0.000 | 0 (0.0%) | +0.00 | No |
| Pendulum Full | Pair − Split | +42.336 ± 2.049 | 5 (2.0%) | -0.08 | +44.379 ± 2.807 | 2 (0.8%) | -0.05 | Gain |
| Pendulum Full | Wide − Serial | -0.361 ± 0.324 | 30 (11.7%) | -84.86 | +0.050 ± 0.044 | 21 (8.2%) | -0.79 | No |
| Pendulum 32 | Pair − Serial | +0.005 ± 0.002 | 8 (3.1%) | -0.20 | +0.004 ± 0.003 | 7 (2.7%) | -0.20 | No |
| Pendulum 32 | Pair − Split | +63.529 ± 5.553 | 0 (0.0%) | +0.00 | +55.552 ± 4.761 | 0 (0.0%) | +0.00 | Gain |
| Pendulum 32 | Wide − Serial | -164.038 ± 15.209 | 229 (89.5%) | -1379.71 | -126.360 ± 16.708 | 221 (86.3%) | -1435.25 | Loss |

With full visits, Split gained about 100 steps over Pair on CartPole while spending 107.88 predictions per step against 51.15. Pendulum spent 128 predictions per step with either policy. There Pair gained 42.34 and 44.38 points over Split. Wider packets also had costs. With 32 predictions on Pendulum, Wide lost on 450 of 512 starts relative to Serial, including one loss of more than 1,435 points.

## Decisions on Common Observations

Each block contributes the first 128 observations from a sample of 512 collected by a uniform policy. The table combines 2,048 roots per task across both panels. Compare each policy with Serial at the same ceiling. Fewer and More count changes in total completed visits. Counts Changed and Q Changed compare the full vectors in physical action order. Native refers to the first tree. Visits Choice and Value Choice compare the two ways to choose an action. Readout Changes compares those choices within the same policy.

| Policy | Visits | Predictions | Calls | Rows per Call | Stops | Fewer / More Visits | Counts Changed | Q Changed | Native Changed | Visits Choice Changed | Value Choice Changed | Readout Changes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cart Full Serial | 262144 | 86130 | 3968 | 21.71 | 0 | 0 / 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Cart Full Pair | 262144 | 86130 | 1984 | 43.41 | 0 | 0 / 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Cart Full Wide | 262144 | 160496 | 1920 | 83.59 | 0 | 0 / 0 | 0 | 1861 | 611 | 584 | 584 | 0 |
| Cart Full Limited | 262144 | 160496 | 5842 | 27.47 | 0 | 0 / 0 | 0 | 1861 | 611 | 584 | 584 | 0 |
| Cart Full Split | 262144 | 172886 | 7936 | 21.79 | 0 | 0 / 0 | 0 | 1967 | 0 | 307 | 307 | 0 |
| Cart 32 Serial | 124430 | 56046 | 2416 | 23.20 | 1452 | 0 / 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Cart 32 Pair | 124559 | 56046 | 1392 | 40.26 | 1452 | 0 / 129 | 129 | 129 | 129 | 129 | 51 | 78 |
| Cart 32 Wide | 98451 | 59178 | 699 | 84.66 | 1714 | 523 / 7 | 1714 | 1861 | 273 | 905 | 878 | 29 |
| Cart 32 Limited | 98451 | 59178 | 2152 | 27.50 | 1714 | 523 / 7 | 1714 | 1861 | 273 | 905 | 878 | 29 |
| Cart 32 Split | 96342 | 60616 | 2193 | 27.64 | 3460 | 560 / 8 | 568 | 1967 | 236 | 239 | 239 | 0 |
| Pendulum Full Serial | 262144 | 262144 | 8192 | 32.00 | 0 | 0 / 0 | 0 | 0 | 0 | 0 | 0 | 1976 |
| Pendulum Full Pair | 262144 | 262144 | 4224 | 62.06 | 0 | 0 / 0 | 0 | 96 | 0 | 0 | 0 | 1976 |
| Pendulum Full Wide | 262144 | 262144 | 2251 | 116.46 | 0 | 0 / 0 | 5 | 2014 | 5 | 5 | 0 | 1976 |
| Pendulum Full Limited | 262144 | 262144 | 8344 | 31.42 | 0 | 0 / 0 | 5 | 2014 | 5 | 5 | 0 | 1976 |
| Pendulum Full Split | 262144 | 262144 | 8192 | 32.00 | 0 | 0 / 0 | 2048 | 2048 | 147 | 147 | 115 | 1995 |
| Pendulum 32 Serial | 65536 | 65536 | 2048 | 32.00 | 2048 | 0 / 0 | 0 | 0 | 0 | 0 | 0 | 553 |
| Pendulum 32 Pair | 65536 | 65536 | 1088 | 60.24 | 2048 | 0 / 0 | 124 | 124 | 0 | 0 | 1 | 554 |
| Pendulum 32 Wide | 65536 | 65536 | 576 | 113.78 | 2048 | 0 / 0 | 1707 | 1888 | 680 | 680 | 963 | 1533 |
| Pendulum 32 Limited | 65536 | 65536 | 2050 | 31.97 | 2048 | 0 / 0 | 1707 | 1888 | 680 | 680 | 963 | 1533 |
| Pendulum 32 Split | 65536 | 65536 | 2048 | 32.00 | 4096 | 0 / 0 | 2046 | 2048 | 139 | 137 | 1930 | 1981 |

At full visits, Pair changed Q on 96 Pendulum roots without changing any selected action on this sample. The two losses in actual play show why agreement on a fixed sample is insufficient. On CartPole, Wide changed Q on 1,861 roots and changed 584 actions despite preserving every visit count.

## How One Visit Can Break a Tie

This analysis follows up on the CartPole loss at the ceiling of 32 predictions. It compares Pair with Serial. Identical covers every recorded field on a fixed root. Changed without Flip counts other differences that preserve the selected action. Value Also Flipped counts changes in the choice by Q among the action flips.

The next three columns narrow the set of flips. One Extra Visit requires equal prediction counts and one additional visit to the new choice with no count change for the other action. Broke Visit Tie also requires that Serial gave both actions equal counts. Only New Q Changed further requires the original choice to keep its Q while the other Q changes.

| Panel | Identical | Changed without Flip | Flips | Value Also Flipped | One Extra Visit | Broke Visit Tie | Only New Q Changed | Depth (Cases/Value Flips) | Max Residual |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Development | 968 | 0 | 56 | 19 | 56 | 56 | 56 | 3 (1/0), 4 (3/0), 5 (5/0), 6 (10/0), 7 (18/0), 8 (19/19) | 2.31e-14 |
| Replication | 951 | 0 | 73 | 32 | 73 | 73 | 73 | 4 (2/0), 5 (6/0), 6 (8/0), 7 (25/0), 8 (32/32) | 2.31e-14 |

Pair flipped 129 actions. All 129 met every condition. In 78 cases the Q rule still preferred the original action. In the other 51 cases the Q rule also switched. The 1,919 remaining roots agreed in every recorded field.

For the newly selected action, compute the change in total return as `visits × Q` in Pair minus the same product in Serial. Compare that difference with the discounted sum of one unit per step at each depth from 1 to 16. The table gives the nearest depth, the number of cases and simultaneous Q choice flips in parentheses, and the largest absolute residual. The differences fit paths ending after three to eight steps. All 51 simultaneous flips occurred at an inferred depth of eight.

An extra visit to a known terminal could produce these changes without spending a prediction. The root means alone cannot identify the path or prove the cause of an episode loss. The [node budget test](ceiling/protocol.md) examines whether reducing concurrency near the ceiling helps. The results here leave the default unchanged.

## Reproduce

Run from the repository root to verify the archived panels and export every paired start.

```sh
d=crates/bench/compare/representation/auxiliary/packets
python3 -BS "$d/review.py" --readme
python3 -BS "$d/review.py" --pairs > pairs.csv
```

For a fresh run, start at the root of a clean disposable source copy. The current model planner includes a [later change](../../aggregation/packets/README.md). Reverse it once in this copy and give the original build its own target directory.

```sh
set -e
d=crates/bench/compare/representation/auxiliary/packets
patch -R -p1 < crates/bench/compare/representation/aggregation/packets/planner.patch
out=$(mktemp -d)
export CARGO_TARGET_DIR="$out/build-original"
export RAYON_NUM_THREADS=2 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for name in development replication
do
    flag=--packets
    if [ "$name" = replication ]
    then
        flag=--packets-repeat
    fi
    cargo run --release --locked --manifest-path crates/burn/Cargo.toml \
        --no-default-features --features cpu-fast,search,mlp-plan \
        --example auxiliary -- "$flag" > "$out/$name.jsonl"
done
python3 -BS "$d/review.py" --raw "$out" --readme
```
