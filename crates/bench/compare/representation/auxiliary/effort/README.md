# Equal Priors under a Transition Budget

At 128 visits per decision, shuffling equal priors raised CartPole return by **177.43** steps on average. The shuffled trees used 50.99 new predictions per step against 39.52 for the reference. Under the same ceiling of 32 new predictions the advantage disappeared. Shuffling still lost on 95 of 256 starts when the visit budget increased from 32 to 128. On Pendulum the gains from raising the budget were similar with both orders.

The previous [menu experiment](../order/README.md) assigned a stream to each simulated path. This experiment uses [the search option](../../../../../../src/search/_store/_policy.rs) on fresh observations. It assigns a stream to each newly allocated node. Both studies reproduced the direction of the CartPole changes. On [solved Othello positions](../../../budget/decision_order/README.md), neither budget showed a clear average gain from shuffling. Stable order remains the default.

## Real Decisions

Follow the [protocol](protocol.md) for both tasks. Short allows 32 visits. Capped allows 128 visits but at most 32 new model transitions. Long allows 128 visits. A prediction here is one recurrent row. Add one initial row per decision. A visit may reuse a previous prediction at a terminal or cutoff. Neither count measures time.

Stopped counts roots where a new prediction would exceed the cap. Uneven means different visit counts for at least two root actions. Both counts their intersection. Q Ties counts shared empirical maxima, with exact equality. Stopped Ties counts those among interrupted searches.

| Task and Policy | Return | Steps | Visits | Transitions | Visits per Step | Predictions per Step | Stopped | Uneven | Both | Q Ties | Stopped Ties |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cart Short Stable | 207.46 | 53110 | 1699520 | 1630188 | 32.00 | 30.69 | 0 | 0 | 0 | 24995 | 0 |
| Cart Short Shuffle | 206.70 | 52914 | 1693248 | 1569601 | 32.00 | 29.66 | 0 | 0 | 0 | 35863 | 0 |
| Cart Capped Stable | 207.46 | 53110 | 2286354 | 1656720 | 43.05 | 31.19 | 47479 | 0 | 0 | 24995 | 24350 |
| Cart Capped Shuffle | 206.70 | 52914 | 2595334 | 1610604 | 49.05 | 30.44 | 44223 | 0 | 0 | 35863 | 34186 |
| Cart Long Stable | 86.51 | 22147 | 2834816 | 875340 | 128.00 | 39.52 | 0 | 0 | 0 | 3061 | 0 |
| Cart Long Shuffle | 263.95 | 67570 | 8648960 | 3445550 | 128.00 | 50.99 | 0 | 0 | 0 | 21771 | 0 |
| Pendulum Short Stable | -1179.30 | 51200 | 1638400 | 1638400 | 32.00 | 32.00 | 0 | 51200 | 0 | 0 | 0 |
| Pendulum Short Shuffle | -1179.31 | 51200 | 1638400 | 1638400 | 32.00 | 32.00 | 0 | 51200 | 0 | 0 | 0 |
| Pendulum Capped Stable | -1169.77 | 51200 | 1638400 | 1638400 | 32.00 | 32.00 | 51200 | 51200 | 51200 | 0 | 0 |
| Pendulum Capped Shuffle | -1169.71 | 51200 | 1638400 | 1638400 | 32.00 | 32.00 | 51200 | 51200 | 51200 | 0 | 0 |
| Pendulum Long Stable | -1107.92 | 51200 | 6553600 | 6553600 | 128.00 | 128.00 | 0 | 51200 | 0 | 0 | 0 |
| Pendulum Long Shuffle | -1107.80 | 51200 | 6553600 | 6553600 | 128.00 | 128.00 | 0 | 51200 | 0 | 0 | 0 |

On CartPole, Capped averaged 43.05 and 49.05 visits and obtained the same **episode returns** as Short for each order. These records cannot establish that every intermediate action was identical. The higher visit budget allowed extra work on already expanded branches.

On Pendulum, Capped and Short spent exactly the same number of visits and predictions. Stable order gained 9.53 points per episode under Capped. The halving schedule uses the announced visit budget. Stopping a 128-visit schedule after 32 predictions can leave different visit counts and surviving actions than completing a 32-visit schedule.

## Paired Effects

Use the eight block differences for each standard error. Better, Same, Worse, and Worst refer to paired episode returns. The interaction compares Long minus Short under shuffling against the same change with stable order. These are descriptive comparisons on two tasks with uniform priors, zero leaf values, and deterministic planning dynamics.

| Contrast | Mean ± SE | Positive Blocks | Better | Same | Worse | Worst |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cart Short Shuffle − Stable | -0.766 ± 10.508 | 3 | 103 | 1 | 152 | -210.00 |
| Cart Capped Shuffle − Stable | -0.766 ± 10.508 | 3 | 103 | 1 | 152 | -210.00 |
| Cart Long Shuffle − Stable | +177.434 ± 10.492 | 8 | 241 | 0 | 15 | -72.00 |
| Cart Stable Capped − Short | +0.000 ± 0.000 | 0 | 0 | 256 | 0 | 0.00 |
| Cart Stable Long − Short | -120.949 ± 0.880 | 0 | 0 | 0 | 256 | -152.00 |
| Cart Shuffle Capped − Short | +0.000 ± 0.000 | 0 | 0 | 256 | 0 | 0.00 |
| Cart Shuffle Long − Short | +57.250 ± 16.048 | 6 | 159 | 2 | 95 | -443.00 |
| Cart Interaction | +178.199 ± 16.283 | 8 | 220 | 1 | 35 | -321.00 |
| Pendulum Short Shuffle − Stable | -0.007 ± 0.079 | 6 | 28 | 181 | 47 | -11.02 |
| Pendulum Capped Shuffle − Stable | +0.058 ± 0.084 | 5 | 37 | 176 | 43 | -9.30 |
| Pendulum Long Shuffle − Stable | +0.124 ± 0.143 | 6 | 85 | 104 | 67 | -12.64 |
| Pendulum Stable Capped − Short | +9.530 ± 0.345 | 8 | 159 | 60 | 37 | -5.38 |
| Pendulum Stable Long − Short | +71.379 ± 7.698 | 8 | 202 | 54 | 0 | 0.00 |
| Pendulum Shuffle Capped − Short | +9.595 ± 0.305 | 8 | 162 | 59 | 35 | -6.11 |
| Pendulum Shuffle Long − Short | +71.509 ± 7.753 | 8 | 202 | 54 | 0 | 0.00 |
| Pendulum Interaction | +0.130 ± 0.197 | 5 | 102 | 88 | 66 | -16.71 |

## Identical Predictions per Root

For each of 4,096 fixed observations per task, first run the two orders with 128 visits. Then rerun both with the smaller of their prediction counts as a common cap. The [experiment](../../../../../burn/bench/auxiliary/order/effort.rs) checks equality **at each root** and requires unchanged action, Q values, and visit vector when the cap does not bind. This comparison uses information from both runs. Its estimates describe fixed decisions without a deployment return.

Pairs in the table give Stable / Shuffle. Fewer and More count roots where Shuffle used fewer or more predictions. Visit Changes and Q Changes compare full vectors in physical action order. Strict counts changes between unique Q maxima. Play counts changes in the recommendation. Same Q Tie counts changes in the recommendation on an identical Q vector with a tied maximum. Cap Flips counts each order's changes from Full to Matched.

| Task and Stage | Predictions | Visits | Stopped | Uneven | Ties | Fewer | More | Visit Changes | Q Changes | Strict | Play | Same Q Tie | Cap Flips |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cart Full | 148692 / 169668 | 524288 / 524288 | 0 / 0 | 0 / 0 | 512 / 1339 | 1037 | 2486 | 0 | 3582 | 1149 | 1867 | 169 | -- |
| Cart Matched | 129472 / 129472 | 427245 / 295677 | 1037 / 2486 | 47 / 91 | 1156 / 2523 | 0 | 0 | 3523 | 3582 | 316 | 1654 | 169 | 572 / 643 |
| Pendulum Full | 524288 / 524288 | 524288 / 524288 | 0 / 0 | 4096 / 4096 | 0 / 0 | 0 | 0 | 19 | 4096 | 21 | 9 | 0 | -- |
| Pendulum Matched | 524288 / 524288 | 524288 / 524288 | 0 / 0 | 4096 / 4096 | 0 / 0 | 0 | 0 | 19 | 4096 | 21 | 9 | 0 | 0 / 0 |

Matching the number of transitions reduced strict reversals on CartPole from 1,149 to **316**. The two searches still completed 427,245 and 295,677 visits. On 3,523 roots the visit vectors differed under the common cap. A final tie break alone cannot account for the remaining strict reversals. These data do not isolate the causal share of transitions, repeated visits, or a particular order of expansion.

## Reproduce

The [archive](../../../../measurements/index.md#representation-auxiliary) stores every block and all 3,072 episode returns across both tasks. The [reader](../effort.py) checks the hashes, root totals, cap accounting, and matched sums. Individual fixed roots are aggregated by the Rust process. Repeat the search to check the per-root assertions.

```sh
d=crates/bench/compare/representation/auxiliary
(cd "$d/effort" && sha256sum -c protocol.sha256 blocks.sha256)
python3 -BS "$d/effort.py" --readme
python3 -BS "$d/effort.py" --pairs
cargo run --release --locked --manifest-path crates/burn/Cargo.toml \
  --no-default-features --features cpu-fast,search --example auxiliary \
  -- --effort > effort.jsonl
python3 -BS "$d/effort.py" --readme --raw effort.jsonl
```
