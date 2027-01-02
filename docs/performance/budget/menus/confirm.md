# Check a Changed Recommendation With Fresh Draws

**Asking the simulator to choose between the early and final moves improved on the early move in all three tasks. Only Contracts showed a repeatable improvement over full search.** One large loss per block drove most of the apparent gain over full search on CliffWalking. Keep this check experimental. It needs simulator access and consumes the entire search budget before asking for fresh evidence.

The [fixed protocol](confirm-protocol.md) follows the [depth experiment](tail.md#when-both-continuations-fail), where two ways to continue searching sometimes abandoned the same good move. Here the original move stays available. Save the recommendation after eight visits (prefix) and finish the same 128-visit tree (full). When the two actions differ, give each 16 fresh draws in one depth-one sampled tree. Choose full only when its reported mean is higher. A singleton needs no search.

## Compare the Two Blocks

The main tables use exact sums for the repeated initial rounds. The [rounding analysis](#equal-success-counts-on-contracts) preserves the original incremental results from the fixed protocol. We kept all fits and sample counts unchanged.

Block 0 is discovery and block 1 is replication. Each task in each block has 32 independent fits with 128 test roots each. Regret measures the shortfall from optimal value under the true continuation. Average the paired differences over all roots within each fit, then report the mean and one standard error across fits. A negative difference favors the 16-draw rule. Call an improvement repeatable when the upper endpoint at two standard errors is below zero in **both** blocks for that task and comparison. This descriptive check covers multiple comparisons.

Within a fit with `D` disagreements, suppose the rule switches from prefix to full on `K`. The random comparison chooses `K` of the `D` uniformly. Its expected regret is the prefix mean plus `K/D` times the difference between full and prefix means. With no disagreements use the prefix mean. This isolates which switches the rule accepts at a fixed switching frequency.

| Task | Block | Regret | Against Prefix | Against Full | Against Random |
| --- | --- | ---: | ---: | ---: | ---: |
| FrozenLake | 0 | 0.007060 | −0.002360 ± 0.000190 | −0.000107 ± 0.000107 | −0.000684 ± 0.000097 |
| CliffWalking | 0 | 0.022156 | −0.002165 ± 0.000343 | −0.010420 ± 0.007992 | −0.005175 ± 0.003027 |
| Contracts | 0 | 0.106717 | −0.041845 ± 0.004630 | −0.011074 ± 0.003877 | −0.026263 ± 0.003460 |
| FrozenLake | 1 | 0.006008 | −0.002585 ± 0.000208 | −0.000308 ± 0.000095 | −0.000815 ± 0.000085 |
| CliffWalking | 1 | 0.015923 | −0.001131 ± 0.000381 | −0.010659 ± 0.008211 | −0.005001 ± 0.003344 |
| Contracts | 1 | 0.112318 | −0.042568 ± 0.004127 | −0.007276 ± 0.003612 | −0.025499 ± 0.002765 |

On Contracts the replication result against full search barely clears the check. Its upper endpoint is −0.000051. The comparison with random switching clears the two-block check on FrozenLake and Contracts. On FrozenLake the improvement over full search clears it in replication alone. On CliffWalking both ranges against full search include zero.

## Keep the Largest Losses Visible

Disagreements count roots where the search changed its move. Take Full counts accepted changes among them. Each triplet counts wins, ties, and losses against the named baseline over all 4,096 roots, using tolerance `1e-9` for regret. The worst columns show the largest increase in regret and one stream/offset where it occurred.

| Task | Block | Disagree | Take Full | Against Prefix | Worst vs. Prefix | Against Full | Worst vs. Full |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FrozenLake | 0 | 516 | 379 | 345 / 3,731 / 20 | 0.101821 (17/16) | 58 / 3,971 / 67 | 0.113981 (30/61) |
| CliffWalking | 0 | 725 | 370 | 238 / 3,729 / 129 | 0.160258 (4/106) | 277 / 3,744 / 75 | 0.173170 (3/70) |
| Contracts | 0 | 581 | 275 | 206 / 3,821 / 69 | 1.694570 (9/18) | 175 / 3,790 / 131 | 2.378910 (1/66) |
| FrozenLake | 1 | 555 | 413 | 362 / 3,705 / 29 | 0.101821 (15/9) | 71 / 3,968 / 57 | 0.113981 (3/74) |
| CliffWalking | 1 | 653 | 338 | 205 / 3,759 / 132 | 0.649485 (6/101) | 256 / 3,781 / 59 | 0.278351 (21/56) |
| Contracts | 1 | 593 | 271 | 219 / 3,825 / 52 | 3.170518 (27/34) | 175 / 3,774 / 147 | 1.807594 (0/10) |

On Contracts in replication, accepting 271 changes retained 219 improvements and 52 losses. Rejecting 322 changes prevented 175 losses but discarded 147 improvements. At stream 27, offset 34, the prefix was optimal. The samples favored it by six successes to five after eight draws each. At 16 draws the counts were eight to ten. The switch to action 7 cost 3.170518 in regret. The verifier preferred the prefix.

A closer look at CliffWalking explains the large uncertainty. In discovery at `21/23`, full search abandoned optimal action 3 for action 0. The check kept action 3, saving 33 in regret. In replication at `11/93`, the check kept optimal action 0 over action 3, saving 33.153002. These single decisions account for 77.3% and 75.9% of the respective net gains over full search. Greedy agreement and the verifier would also have kept both prefix actions. At `6/101` in replication, all five sample counts favored a harmful switch. The largest observed loss against the prefix rose to 0.649485 in that block.

## Compare Other Sources of Evidence

The first three differences use full search as the baseline. Greedy plays the visited action with the highest `row.greedy` score on that tree. It may choose a third move. Greedy Agreement keeps the prefix unless greedy picks full. The verifier accepts full only when a separately fitted model rates it strictly higher than the prefix. The last column compares the verifier directly with 16 draws.

| Task | Block | Greedy | Greedy Agreement | Verifier | Verifier against 16 Draws |
| --- | --- | ---: | ---: | ---: | ---: |
| FrozenLake | 0 | +0.000518 ± 0.000166 | +0.000479 ± 0.000085 | −0.000231 ± 0.000112 | −0.000124 ± 0.000078 |
| CliffWalking | 0 | −0.009433 ± 0.008067 | −0.009271 ± 0.007997 | −0.010427 ± 0.007994 | −0.000007 ± 0.000267 |
| Contracts | 0 | +0.002344 ± 0.001283 | +0.000485 ± 0.000520 | −0.014113 ± 0.003746 | −0.003039 ± 0.002428 |
| FrozenLake | 1 | +0.000589 ± 0.000164 | +0.000505 ± 0.000143 | −0.000243 ± 0.000122 | +0.000065 ± 0.000104 |
| CliffWalking | 1 | −0.000559 ± 0.011892 | −0.009092 ± 0.008239 | −0.010144 ± 0.008196 | +0.000515 ± 0.000308 |
| Contracts | 1 | +0.001532 ± 0.000748 | +0.000948 ± 0.000534 | −0.011421 ± 0.003576 | −0.004145 ± 0.003070 |

Greedy agreement raised regret on FrozenLake in both blocks. On Contracts it rejected just seven changes in discovery and four in replication. The verifier improved on full search in both Contracts blocks. Every two-standard-error range comparing the verifier with 16 draws includes zero. Establishing equivalence would require a margin and a separate test.

## How Many Draws?

Each column gives mean regret relative to full search after the indicated number of draws per action. These are nested reads from the same sampled tree. We fixed 16 as the primary count before either block.

| Task | Block | 1 | 2 | 4 | 8 | 16 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| FrozenLake | 0 | +0.000892 | +0.000653 | +0.000535 | +0.000249 | −0.000107 |
| CliffWalking | 0 | −0.008869 | −0.009272 | −0.009451 | −0.009442 | −0.010420 |
| Contracts | 0 | +0.017852 | +0.011902 | +0.005762 | −0.004440 | −0.011074 |
| FrozenLake | 1 | +0.000965 | +0.000626 | +0.000273 | −0.000053 | −0.000308 |
| CliffWalking | 1 | −0.009470 | −0.009544 | −0.009950 | −0.009905 | −0.010659 |
| Contracts | 1 | +0.020961 | +0.015578 | +0.006670 | −0.000440 | −0.007276 |

On Contracts, one or two draws per action increased regret in both blocks. At eight draws both means favored the check, but both two-standard-error ranges included zero. On CliffWalking the change from four to eight draws raised mean regret slightly in each block. The grid draws sample fresh transitions while retaining the same critic at the successor. Additional draws can still share its error.

### Equal Success Counts on Contracts

The [original run](../../../../crates/bench/measurements/samples.md) (`confirm-incremental.csv`) used incremental means. Each Contracts success pays the same amount, about nine. Two moves with the same number of successes therefore tie. Incremental updates can split such a tie when the successes arrive in a different order. The [current tree](../../../../src/sampled/_schedule.rs) accumulates exact sums across repeated initial rounds and rounds the reported means. All equal counts now keep the prefix. The search never needs to identify a Bernoulli reward or count successes.

We replayed the fixed blocks with both calculations, keeping all seeds, budgets, and decision rules. At 16 draws, Split Means counts ties in successes that produced distinct incremental means. Changed Winners counts the subset where the old rule switched to full. The last two columns give paired differences in regret.

| Block | Success Ties | Split Means | Changed Winners | Incremental vs. Full | Exact vs. Incremental |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 90 | 28 | 15 | −0.012129 ± 0.003965 | +0.001055 ± 0.000840 |
| 1 | 105 | 38 | 27 | −0.007925 ± 0.003439 | +0.000649 ± 0.001042 |

The [42 changed decisions](../../../../crates/bench/measurements/index.md#budget-menus) include 22 improvements and 20 losses with exact accumulation. The losses cost more in total. At `8/1` in discovery both actions had nine successes, yet incremental means of `5.0625` and `5.062500000000002` favored full. Keeping the prefix cost 2.117880. The benefit of exact summation here is independence from observation order. Neither block establishes a gain in policy quality from changing the arithmetic.

Across 24,576 roots the two logs agree on all seeds, model actions, their labels, and costs. At all five checkpoints each Contracts action has the same reconstructed success count in both logs. The largest difference across all tasks is four units in the last place of a reported mean. Four draws changed 35 Contracts winners and one FrozenLake winner. Eight draws changed 49 Contracts winners and two FrozenLake winners. Every change restored a tie and kept the prefix. No other winner changed.

The historical logs retain means and counts. They cannot establish the order of individual draws. In the [replay](../../../../examples/budget/adaptation/confirm.rs), the simulator supplies one reward per request. The optional incremental calculation reads that reward before the same tree resolves the request. It cannot select a different action or seed for the next draw. A test with reordered successes compares every action, seed, and reward bit pattern across both modes. The incremental replay reproduced every historical `confirm_root` and `confirm_pair` row byte for byte.

## Count Search and Simulation Separately

Except for the conditional rows column, the table reports means over all roots. Paired entries show prefix / full. Each non-singleton needs one initial prediction. The full counts include the prefix even when the final decision returns to the earlier action.

| Task | Block | Initial | Visits | Recurrent Rows | Rows on Disagreements | Draws | Steps |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FrozenLake | 0 | 0.823 | 6.59 / 105.41 | 6.58 / 87.06 | 7.99 / 108.11 | 4.03 | 4.03 |
| CliffWalking | 0 | 0.565 | 4.52 / 72.38 | 4.52 / 72.02 | 8.00 / 127.22 | 5.66 | 5.66 |
| Contracts | 0 | 0.658 | 5.26 / 84.22 | 5.26 / 84.22 | 8.00 / 128.00 | 4.54 | 9.08 |
| FrozenLake | 1 | 0.827 | 6.61 / 105.81 | 6.60 / 86.92 | 7.99 / 108.94 | 4.34 | 4.34 |
| CliffWalking | 1 | 0.517 | 4.13 / 66.16 | 4.13 / 65.71 | 8.00 / 126.81 | 5.10 | 5.10 |
| Contracts | 1 | 0.670 | 5.36 / 85.81 | 5.36 / 85.81 | 8.00 / 128.00 | 4.63 | 9.27 |

On a disagreement, the model uses one initial prediction and 128 visits including the first eight. The check adds 32 sampled visits. These take 32 simulator steps on either grid or 64 steps and 32 Bernoulli draws on Contracts. In that task the mean Bernoulli count equals the Draws column. The verifier alternative needs two value reads per disagreement. Fitting, replay, collecting data, and elapsed time are outside these counts.

## Reproduce

The [index](../../../../crates/bench/measurements/index.md#budget-menus) retains 5,046 roots. There were 3,623 disagreements between prefix and full, plus 1,423 roots where they agreed and greedy differed. All four regrets tied on 161 indexed roots. The two signed columns give full minus prefix and the 16-draw winner minus full.

The [summary](../../../../crates/bench/measurements/samples.md) (`confirm-summary.csv`) contains all ten rules for each task and block. Each difference subtracts the named baseline. The `primary` baseline uses 16 draws. The random comparison applies only to two-action choices. The `ties` field counts exact ties in sampled means, separate from ties in regret. The [checker](confirm.py) verifies the [Rust output](../../../../examples/budget/adaptation/confirm.rs), including all sample counts, attainable Contracts success increments, and the winner at every checkpoint.

To reconstruct the old index, join [the changes](../../../../crates/bench/measurements/index.md#budget-menus) on block, task, stream, and offset. Replace `winner` and `winner_minus_full` on those rows with the corresponding `incremental_` fields. The last column gives exact minus incremental regret. With both logs the checker verifies this reconstruction and both summaries. Add `--write-index` to the paired invocation to regenerate all four CSV files.

```sh
cargo test --locked --release --example budget confirm_ -- --test-threads=1
cargo test --locked --release --example budget confirm_draw_panel -- --ignored --nocapture --test-threads=1 > target/confirm.log
python3 -BS docs/performance/budget/menus/confirm.py target/confirm.log
cargo test --locked --release --example budget replay_confirm_disagreements -- --ignored --test-threads=1
ARBOLEARN_CONFIRM_INCREMENTAL=1 cargo test --locked --release --example budget confirm_draw_panel -- --ignored --nocapture --test-threads=1 > target/confirm-incremental.log
python3 -BS docs/performance/budget/menus/confirm.py target/confirm.log --incremental target/confirm-incremental.log
```
