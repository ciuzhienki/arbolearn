# Learn a Signed Return as a Policy

A value in [−1, 1] can be the expected reward of two actions paying +1 and −1. Give them teacher probabilities `(1 + y) / 2` and `(1 − y) / 2` for each observed return `y`. The logits `w·x` and `−w·x` give a signed expectation of `tanh(w·x)`. Only the mean is identified. A forced draw and a fair gamble have the same target.

[`Linear::fit_win_loss`](../../src/learning/linear/_policy/win_loss.rs) shares the Newton solver with the policy fit. It adds a single curvature row per return. The gradient is `(tanh(w·x) − y) x` and the curvature is `(1 − tanh²(w·x)) x xᵀ`. The implementation avoids cancellation for small returns and computes the tails separately when the mean rounds to a win or loss. Tests compare with the explicit two-action policy. The learner takes fixed-length features and has no game dependency.

## Guard Draw Predictions

[`--fit-win-loss`](../../crates/burn/examples/othello/calibration.rs) uses the same 23 board inputs and legal move update as [`--fit-moves`](calibration.md#fit-features-of-the-board-and-moves). Root and child value models are fitted separately. Each has a ridge penalty of 0.25.

Passing an RMSE ratio `r` requests a second fit. Start with the original network value `v` and the signed mean `m` from the new model. Keep the 23 inputs and append `m`, `m |v|`, `v |m|` and `m³`. Fit the correction to `y − r v` by guarded least squares on the same calibration data, then add `r v`. At prediction time clip the result to [−1, 1]. The guard bounds the sum of squared errors on calibration draws. On new positions it can still increase draw error.

Use the six Rust [selection runs](calibration.md#fit-features-of-the-board-and-moves). Each uses 4,096 positions for value errors and 1,024 decisions for play. A pilot using a smaller set of features in the second fit gave root and child errors of 0.40795 and 0.42114 at 0.9. Restoring the board inputs gave the following tradeoff.

| Guard | Root MSE | Child MSE | Draw MSE | Child Draw MSE | One Ply | 8 | 32 | 128 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| None | 0.32441 | 0.32491 | 0.31270 | 0.32710 | 878.00 | 872.50 | 902.33 | 918.83 |
| 0.95 | 0.35109 | 0.36318 | 0.13481 | 0.12371 | 878.33 | 873.83 | 904.17 | 918.00 |
| 0.90 | 0.35815 | 0.37137 | 0.12105 | 0.11080 | 878.83 | 873.67 | 905.50 | 918.67 |
| 0.80 | 0.37530 | 0.39076 | 0.09587 | 0.08719 | 880.00 | 872.67 | 904.50 | 920.67 |

### Compare Networks under One Absolute Limit

A relative bound lets models with larger original draw errors spend more of the error budget. To apply one limit to every network, pass `--fit-replies --draw-rms 0.4` or `--fit-win-loss --draw-rms 0.4`. The [signed model](../../crates/burn/examples/othello/calibration/signed.rs) keeps the same second-stage features and fits the full signed target with a ridge penalty on its coefficients. It constrains the RMS of predictions on calibration draws. Each head reports its draw count, original RMS, limit, and fitted RMS before clipping. A training set without draws leaves the fit unconstrained. Test errors can exceed the training limit.

[`Linear::fit_rms_limited`](../../src/learning/linear/_guarded.rs) handles vector targets too. For a limit `L` and `m` marked scalar predictions it enforces `sum(prediction²) ≤ m L²`. It accumulates this allowance with the same exact products used in root expectations. The original labels still contribute to the loss. A zero allowance requires a fit in the null space of the marked features. The solver checks independent constraints against the original rows so a tiny rounding residual from repeated examples cannot remove a free direction. For positive allowances it searches over the relative scaling of two triangular factors and checks feasibility on the original rows.

See the [mixed value experiment](training/mixed.md#compare-the-same-calibration) for the effect of applying a relative guard to networks with different draw errors.

## Compare on Fresh Positions

Freeze ratios 0.9 and 0.8 and compare both with `--fit-moves 0.9`. Use [schedule S](smoothing.md#compare-two-training-schedules) and the [combined HW5 run](smoothing.md#keep-fitted-weights-on-the-gpu). R is the Rust trainer. J and D are the default and deterministic JAX trainers using the last export from the device timer. All three use the same Rust calibration and search routines. These measurements precede the change to blocked QR. Last-bit differences in fits can affect close choices.

```sh
"$compare" value-roots 8192 731923 > out/calibration.json
for seed in 4413883 7116571; do
  "$compare" value-roots 8192 "$seed" > "out/values-$seed.json"
done
for seed in 3259931 9322391; do
  "$compare" positions "out/moves-$seed" 1024 "$seed"
done
jq -s add out/values-{4413883,7116571}.json > out/values.json
jq -s add out/moves-{3259931,9322391}/endgames-14.json > out/moves.json
sweep_outcomes() {
  "$runner" --sweep-training "$record" out/s-rust.json \
    --calibrate out/calibration.json --positions out/values.json "$@" --value-errors
  "$runner" --sweep-training "$record" out/s-rust.json \
    --calibrate out/calibration.json --positions out/moves.json "$@" \
    --readouts --value-errors --budgets 8,32,128
}
sweep_outcomes --fit-moves 0.9
sweep_outcomes --fit-win-loss 0.9
sweep_outcomes --fit-win-loss 0.8
```

The commands use `jq` only to combine JSON arrays. Substitute the other weight files or pass all three after `--checkpoints`. Pool 16,384 roots, including 458 draws, and 135,330 continuing children. Average the results across twelve training runs. The move heads are unchanged within a trainer. Mean policy cross entropy on the 7,281 informative roots is 1.93048 for R, 1.93049 for J and 1.93098 for D.

| Trainer | Value Fit | Root MSE | Child MSE | Draw MSE | Child Draw MSE | Win MSE | Loss MSE |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| R | Moves | 0.37606 | 0.38032 | 0.13975 | 0.11621 | 0.32896 | 0.46002 |
| J | Moves | 0.37601 | 0.38019 | 0.14012 | 0.11690 | 0.32886 | 0.46001 |
| D | Moves | 0.37579 | 0.38026 | 0.14011 | 0.11620 | 0.32843 | 0.46009 |
| R | 0.9 | 0.36028 | 0.36832 | 0.14937 | 0.11807 | 0.31546 | 0.43921 |
| J | 0.9 | 0.36117 | 0.36789 | 0.14762 | 0.11876 | 0.31652 | 0.44003 |
| D | 0.9 | 0.36013 | 0.36832 | 0.14964 | 0.11794 | 0.31520 | 0.43916 |
| R | 0.8 | 0.37756 | 0.38737 | 0.12139 | 0.09368 | 0.33475 | 0.45677 |
| J | 0.8 | 0.37860 | 0.38691 | 0.12003 | 0.09420 | 0.33601 | 0.45765 |
| D | 0.8 | 0.37737 | 0.38742 | 0.12174 | 0.09353 | 0.33452 | 0.45658 |

Count optimal moves out of 2,048 decisions. Sum regret at 128 visits. Count recoveries and drops from 32 to 128 visits.

| Trainer | Value Fit | One Ply | 8 | 32 | 128 | Regret | Recovered | Dropped |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| R | Moves | 1767.08 | 1765.25 | 1821.83 | 1853.50 | 286.58 | 74.83 | 43.17 |
| J | Moves | 1768.75 | 1764.83 | 1818.33 | 1852.75 | 287.58 | 75.58 | 41.17 |
| D | Moves | 1769.08 | 1767.17 | 1820.92 | 1851.50 | 291.33 | 72.00 | 41.42 |
| R | 0.9 | 1784.58 | 1771.58 | 1831.08 | 1853.92 | 285.42 | 66.58 | 43.75 |
| J | 0.9 | 1787.58 | 1770.00 | 1830.33 | 1855.00 | 283.50 | 69.25 | 44.58 |
| D | 0.9 | 1787.50 | 1772.50 | 1827.92 | 1858.25 | 280.67 | 71.50 | 41.17 |
| R | 0.8 | 1783.83 | 1769.75 | 1830.17 | 1854.42 | 286.17 | 68.42 | 44.17 |
| J | 0.8 | 1786.58 | 1766.67 | 1830.08 | 1855.75 | 282.83 | 69.67 | 44.00 |
| D | 0.8 | 1786.33 | 1769.08 | 1828.33 | 1859.33 | 278.92 | 73.08 | 42.08 |

For R, 0.9 lowers aggregate error and improves one-ply play by 17.50 decisions. It also raises draw error. At 0.8 the two draw errors fall below the Moves baseline and aggregate error rises. Neither setting dominates.

With ratio 0.9, R minus J is +1.58 ± 1.03, +0.75 ± 2.21 and −1.08 ± 3.13 moves across budgets. There are 216.92 and 217.67 mistakes to repair at 32 visits. R recovers 2.67 ± 0.48 fewer positions while dropping 0.83 ± 1.60 fewer correct positions. The differences use one paired standard error over six training sets, averaging both initializations on each set. These samples share the same test positions. No comparison here proves equal strength on other draws of positions.

The `switches` line from [`--readouts`](../../crates/burn/examples/othello/decisions/explain/changes.rs) breaks down misses, drops, and recoveries. For a recovery, inspect the earlier tree. For a drop, inspect the later tree. `unseen` means no optimal move had a completed visit. For a visited optimum, compare the highest Q among all visited optimal moves with the Q of the selected move, using the player to move. `below` means even the best such estimate was lower, `equal` is an exact tie and `above` means the search chose a move despite a better estimate for an optimal alternative. The counters measure what the retained tree contains. They cannot by themselves separate a poor prediction from a poor allocation of visits.

## Which Estimates Change the Move?

Replay the 12 R and 12 J checkpoints above with `--features cpu-fast` on AArch64, `--fit-win-loss 0.9` and the same 2,048 roots. The mean hit counts, regret, recoveries and drops agree with the GPU evaluation to the precision reported above. Each cell below counts positions per checkpoint. The two columns for a given event use the estimates in the tree that made the mistake.

| Trainer | Miss at 128, Below | Miss at 128, Above | Drop, Below | Drop, Above | Recovery, Below | Recovery, Above |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| R | 143.08 | 51.00 | 32.08 | 11.67 | 35.42 | 31.17 |
| J | 142.25 | 50.75 | 33.50 | 11.08 | 37.67 | 31.58 |

At 8 visits an optimal move was completely unseen in 2.50 R and 2.58 J mistakes. At both 32 and 128 visits every missed root had a completed visit to an optimal move. There were no exact ties with the chosen action. In about three quarters of the R regressions, **all** visited optimal moves had lower Q than the selected move. Maximizing Q on the same tree cannot recover these choices. Even in the other quarter, an additional suboptimal move can outrank the optimum.

To compare the two branches in each mistake, use the [attribution report](../../crates/burn/examples/othello/decisions/explain/attribute.rs).

```sh
"$runner" --sweep-training "$record" out/s-rust.json \
  --calibrate out/calibration.json --positions out/moves.json \
  --fit-win-loss 0.9 --attribute --budgets 32,128
```

After the search, choose the highest-Q visited optimal alternative, preferring more visits on ties. Subtract its [value breakdown](../../src/search/_outcome/_breakdown.rs) from the selected move's. The reported sums satisfy `q = solved + prediction + own + opponent`. The solver checks both action labels and the direction of each player's decision errors. An opponent mistake on the selected branch increases `opponent`. The same mistake on the alternative decreases it. The report separates alternatives with fewer visits from those missing from the last halving shortlist.

Each `flip` count asks whether subtracting just that term would give the optimal move strictly higher Q in a pair it previously lost or tied. These counts can overlap. They describe two branches at fixed visits. A new search with corrected predictions can allocate visits differently.

### Measure the Gap between the Two Branches

These are the 32 to 128 regressions on the same twelve pairs of checkpoints. Each entry averages a **sum over roots** per checkpoint. For the first two columns count positions. The other columns measure returns in units of the win payoff. Each solved gap is negative because the chosen move has a lower game-theoretic payoff than the alternative.

| Trainer | Optimal Q | Cases | Eliminated | Q Gap | Solved | Prediction | Own | Opponent |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| R | Below | 32.08 | 11.58 | 2.906 | −47.917 | 10.047 | 10.690 | 30.085 |
| R | Above | 11.67 | 8.50 | −0.814 | −17.333 | 5.775 | −0.364 | 11.108 |
| J | Below | 33.50 | 11.67 | 2.941 | −49.333 | 9.570 | 10.196 | 32.508 |
| J | Above | 11.08 | 9.00 | −0.978 | −16.750 | 5.097 | −1.017 | 11.691 |

The count with fewer visits equals the eliminated count in each group. When the alternative already has higher Q, the final shortlist excludes it in 73% of the R regressions and 81% of the J regressions. Reconsidering eliminated moves can address this part of the problem.

When the alternative has lower Q, the largest contribution that masks the solved disadvantage comes from the opponent. Subtracting just the opponent term reverses the comparison in 28.75 of 32.08 cases for R and 30.17 of 33.50 for J. The corresponding counts are 22.17 and 22.33 for leaf prediction and 20.67 and 20.42 for the root player's own later mistakes. An apparent advantage can come from letting an opponent play poorly inside the tree. [Different decision rules for each side](../design/profiles.md#give-other-players-a-different-rule) can test this explanation without consulting the solver at decision time. The solver decomposition itself needs exact labels and is only a diagnostic.

## Use Reply Information in the Root Prior

[`--fit-replies`](../../crates/burn/examples/othello/calibration/board/replies.rs) keeps the two signed value fits and the draw constraint. It adds fourteen board inputs to each value fit. These include mobility, parity of side-connected empty regions, and a lower bound on stable discs. A disc enters the bound only when all four axes are protected. A full line or an edge can protect an axis, as can an adjacent stable disc of the same color. Repeat until the set stops growing.

At the root, start from the network prior and fit a [linear policy adjustment](../../src/learning/linear/_policy.rs) on 25 inputs. Twelve of them describe the placement and the board it leaves. For example, the number of legal replies distinguishes a forced pass from a move exposing a corner. This requires simulating each legal action once with the game rules. It consumes no extra neural calls. The interior policy stays unchanged. The game supplies the features. Both fits use the same policy learners as other tasks.

Use the same [calibration and evaluation files](#compare-on-fresh-positions). These panels have already been examined. Treat the result as a diagnostic comparison. Use both exports from each of the twelve [combined fits](smoothing.md#keep-fitted-weights-on-the-gpu). The two checkpoints come from the same initial weights and sample sequence. All searches below run in Rust.

```sh
"$runner" --sweep-training "$record" --checkpoints out/s-rust.json out/s-jax.json \
  --calibrate out/calibration.json --positions out/values.json \
  --fit-replies 0.85 --value-errors
"$runner" --sweep-training "$record" --checkpoints out/s-rust.json out/s-jax.json \
  --calibrate out/calibration.json --positions out/moves.json \
  --fit-replies 0.85 --readouts --value-errors --budgets 8,32,128
```

The value panel covers 16,384 roots. Compute policy cross entropy and one-ply choices on the 7,281 roots with different action outcomes. Each entry is a mean over twelve fits.

| Trainer | Policy CE | Root MSE | Child MSE | Draw MSE | Child Draw MSE | Win MSE | Loss MSE | One Ply |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| R | 1.82816 | 0.35706 | 0.36217 | 0.13002 | 0.10529 | 0.31759 | 0.42944 | 6326.25 |
| J | 1.82807 | 0.35800 | 0.36169 | 0.12884 | 0.10591 | 0.31835 | 0.43080 | 6331.92 |

On the separate decision panel, count optimal choices out of 2,048, total regret at 128 visits, and reversals between 32 and 128. A drop takes a previously optimal decision to a worse outcome. Recoveries go the other way.

| Trainer | One Ply | 8 | 32 | 128 | Regret | Recovered | Dropped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| R | 1783.42 | 1811.83 | 1849.75 | 1876.33 | 250.83 | 67.83 | 41.25 |
| J | 1783.67 | 1814.92 | 1849.83 | 1875.00 | 252.42 | 67.00 | 41.83 |

### Would Greedy Selection Repair the Regressions?

Use the [root audit](../design/root.md#audit-a-recommendation) on the same completed visits. Inspect the 128-visit tree for each drop from 32 visits. In this table the unit is a root and checkpoint pair. Sum the counts over all twelve fits for each trainer. Each trainer has 24,576 decisions on the same 2,048 positions.

| Trainer | Drops | Optimal Q Lower | Optimal Q Higher | Drops Fixed | All Errors Fixed | New Errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| R | 495 | 370 | 125 | 86 | 287 | 1,407 |
| J | 502 | 389 | 113 | 75 | 281 | 1,459 |

Every drop had a visited optimal action. Compare the highest Q of any optimal action to the Q of the chosen action. None tied. In 39 of the 125 R cases with higher optimal Q, a third action still ranked above the optimum. `dropped_first` counts the drops where the first maximum would have been correct. `missed_first` includes all errors at 128 visits, even positions already wrong at 32. `lose_first` counts correct decisions lost by the same change. At all three budgets `possible` and `certain` agreed for hits and misses, so the greedy tie break did not affect the total.

Across all 128-visit R trees, always taking the first maximum would lose 1,120 hits on balance. At eight visits the loss would be 137. Changing the final comparison alone cannot repair a low estimate of the best action. The [asymmetric backup experiment](ranking.md#use-different-backups-for-each-side) checks how much can be recovered by rereading the children.

### Isolate the Effect of the Reply Features

Run the same two commands with `--fit-win-loss 0.85`. Preserve the draw penalty, calibration data, training records, checkpoints, and evaluation panels. The change to `--fit-replies` alters both the move and value features. The [crossover](#swap-policy-and-value-independently) below changes individual predictions between trainers instead.

These counts are the change from the control to the reply fit. A positive change in optimal moves is favorable. A negative change in regret or drops is favorable. Average the two initializations on each training set before computing the paired standard error over six sets.

| Trainer | One Ply | 8 | 32 | 128 | Regret at 128 | Recovered | Dropped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| R | −1.67 ± 2.38 | +41.33 ± 2.83 | +18.33 ± 3.71 | +21.25 ± 1.28 | −33.58 ± 3.70 | +1.00 ± 2.91 | −1.92 ± 2.71 |
| J | −3.67 ± 2.27 | +46.50 ± 3.40 | +20.08 ± 2.05 | +20.25 ± 2.48 | −32.00 ± 4.16 | −3.25 ± 1.55 | −3.42 ± 2.41 |

All six groups made more optimal decisions at all three search budgets under both trainers. The one-ply count fell slightly on 2,048 decisions but rose by 29.92 under each trainer on the 7,281 informative roots of the separate value panel. This difference between panels matters when evaluating a policy without search.

| Trainer | Policy CE | Root MSE | Child MSE | Draw MSE | Child Draw MSE | Win MSE | Loss MSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| R control | 1.93048 | 0.36841 | 0.37732 | 0.13506 | 0.10554 | 0.32455 | 0.44752 |
| R change | −0.10232 | −0.01135 | −0.01515 | −0.00505 | −0.00024 | −0.00696 | −0.01808 |
| J control | 1.93049 | 0.36937 | 0.37687 | 0.13350 | 0.10613 | 0.32572 | 0.44838 |
| J change | −0.10242 | −0.01137 | −0.01518 | −0.00466 | −0.00022 | −0.00737 | −0.01758 |

Compute changes before rounding. The smallest mean reduction, for drawn children, was 0.00024 ± 0.00013 for R and 0.00022 ± 0.00010 for J. Neither all-group gains nor these standard errors establish a guarantee for a different game, evaluator, or distribution of positions.

### Swap Policy and Value Independently

The difference at eight visits favors J in all six training groups. To locate it, [combine the two predictors](../../crates/burn/examples/othello/decisions/crossover.rs) through `ActorCritic`. Start a fresh search at every substitution. Keep the board rules, visit budget, absence of noise, and final decision rule fixed. Each set bit in `cross` selects a prediction from J. The bits in order from least significant are root policy, root value, interior policy, and interior value. Omit the flag when running without a second checkpoint.

```sh
"$runner" --sweep-training "$record" --checkpoints out/s-rust.json out/s-jax.json \
  --calibrate out/calibration.json --positions out/moves.json \
  --fit-replies 0.85 --cross-heads --budgets 8
```

All twelve pairs reproduced the original optimal counts and regret at both endpoints. Switching all four predictions changed 88.92 moves on average. Of these, 16.75 improved in outcome and 13.50 worsened. The net change in optimal count can differ from the difference of these two counts since a loss can become a draw while a win was possible.

Average the effect of each substitution across all 24 orders to divide interactions among predictions. The four effects add to the difference J minus R. Pair by run, average the two initializations per training set, then report the mean and standard error across six training sets. The shared positions and shared calibration panel stay fixed.

| Prediction from J | Change in Optimal Count | Change in Regret |
| --- | ---: | ---: |
| Root policy | +1.58 ± 0.79 | −1.97 ± 1.43 |
| Root value | +0.26 ± 0.27 | −0.22 ± 0.54 |
| Interior policy | +0.72 ± 0.24 | −1.31 ± 0.68 |
| Interior value | +0.53 ± 1.13 | −0.59 ± 1.82 |
| All four | +3.08 ± 0.60 | −4.08 ± 2.03 |

The largest mean contribution comes from the root policy. The interior policy effect on optimal count has the same sign in all six groups. This experiment isolates predictions that change decisions. It cannot identify which training operation changed the predictions. The end-to-end difference shrinks to +0.08 ± 3.00 optimal moves at 32 visits and reverses to −1.33 ± 2.26 at 128.

## Transfer the Prior below the Root

The calibration set has a solved return for each child. It does not tell us which reply the next player should choose there. Train the policy adjustment on labelled roots and reuse it below the root. Keep the separate value fit on children. If `--root-views` changes the number of orientations, fit the transferred adjustment with the number of views used in the interior.

With reference prior `p` and fitted logit correction `d`, `--interior-prior t` uses probabilities proportional to `p exp(t d)`. For a temperature fit, interpolate the inverse temperature from one to the fitted value. The range is zero to one. The default zero skips the interior adjustment and its feature extraction. A positive scale with reply features adds board operations at every expanded decision.

```sh
"$runner" --sweep-training "$record" \
  --checkpoints out/s-rust.json out/s-jax.json out/s-deterministic.json \
  --calibrate out/calibration.json --positions out/moves.json \
  --fit-replies 0.85 --interior-prior 1 --fit-readout --value-errors \
  --budgets 8,32,128
```

On the two selection panels with alternating initializations, the R checkpoint with scale one selected 884.83, 917.17 and 938.17 optimal moves per 1,024 roots. The control with zero gave 884.17, 911.33 and 933.17. Total regret at 128 visits fell from 136.33 to 126.33. Use both endpoints on the existing 2,048 decision roots. As in the [ranking comparison](ranking.md#use-different-backups-for-each-side), R is the Rust trainer, J is the default JAX replay and D uses deterministic XLA. The same Rust planner reads all three. These are diagnostics on previously examined panels.

| Trainer | Scale | 8 | 32 | 128 | Regret at 128 | Recovered | Dropped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| R | 0 | 1811.83 | 1849.75 | 1876.33 | 250.83 | 67.83 | 41.25 |
| R | 1 | 1812.00 | 1869.83 | 1889.17 | 227.00 | 58.00 | 38.67 |
| J | 0 | 1814.92 | 1849.83 | 1875.00 | 252.42 | 67.00 | 41.83 |
| J | 1 | 1814.17 | 1872.00 | 1893.42 | 219.67 | 60.00 | 38.58 |
| D | 0 | 1814.25 | 1851.83 | 1876.75 | 251.00 | 65.25 | 40.33 |
| D | 1 | 1812.75 | 1871.17 | 1892.75 | 219.83 | 58.00 | 36.42 |

At 32 and 128 visits all six training sets gained with each trainer. For R, the paired improvements were 20.08 ± 3.40 and 12.83 ± 1.90 optimal moves. Average the two initializations of a training set before estimating the standard error. At eight visits the change was +0.17 ± 0.94. More moves were already optimal by 32 visits, leaving fewer opportunities for recovery. The 38.67 remaining drops show that the larger budget can still hurt individual positions.

With scale one at 128 visits, R had 4.25 ± 0.56 fewer hits than J, and 7.33 ± 1.55 more total regret. All six training sets favored J. The corresponding differences against D were −3.58 ± 1.73 hits and +7.17 ± 3.52 regret. Holding only the root adjustment fixed would miss this difference.

### Attribute the Remaining Gap at 128 Visits

Repeat the same twelve pairs at scale one with `--cross-heads --budgets 128` in place of `--fit-readout --value-errors --budgets 8,32,128`. Supply **two** checkpoints, R followed by J. Each fit uses its own calibrated predictors. The [crossover](../../crates/burn/examples/othello/decisions/crossover.rs) reads all 16 combinations on the same positions. The bits, from low to high, choose the source of root policy, root value, interior policy, and interior value. A set bit takes J. All 24 endpoints reproduced their corresponding original hit and regret totals exactly.

For each component, take its change in hits and total regret at the point of substitution, averaged across all 24 replacement orders. This shares interactions between the components. Sum the signed contributions to recover the complete J minus R difference. The standard errors again use the six groups of paired initializations.

| Replace R with J | Optimal Moves | Total Regret |
| --- | ---: | ---: |
| Root policy | +1.26 ± 0.55 | −2.31 ± 0.75 |
| Root value | +0.35 ± 0.23 | −0.89 ± 0.44 |
| Interior policy | +1.15 ± 1.22 | −2.22 ± 2.65 |
| Interior value | +1.49 ± 1.18 | −1.92 ± 1.58 |
| All four | +4.25 ± 0.56 | −7.33 ± 1.55 |

Of the four components, the root policy alone reduced regret in all six group averages across orders. Replacing only the interior value in an otherwise R search added 2.75 ± 1.88 hits. Replacing both interior heads together added 1.67 ± 0.83. The interaction and uncertainty preclude assigning the deficit to a single head. The result concerns these fits on a panel already used for diagnosis. A new training recipe needs fresh decision roots.
