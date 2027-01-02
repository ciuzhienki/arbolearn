# A Controlled Search Reversal

At 10 visits UCT picked the winning move in all 1,000 generated positions. At 1,000 visits it picked 854. Each leaf evaluation gave the **exact minimax value**. No root had a tie for the most visits at either budget.

## Construct the Test

[Nguyen and Ramanujan](https://arxiv.org/abs/2212.05208) study lookahead pathology in win-loss trees. Their theorem gives a sufficient exploration level for a particular family of trees. Here we test this library's UCT implementation and several ways of reading the same tree. Our exploration levels and observation model differ from their theorem and experiments.

In [the example](../../../examples/critical_tree.rs), two players alternate for 50 moves. Each node has four actions. The player who can force a win starts the game. When that player moves, exactly one uniformly chosen action preserves the win. At a losing position all four moves lose against perfect opposition. These rules fix the minimax winner by induction. Generating a subtree from its path keeps the same positions across runs.

The search uses equal priors, one request at a time, no root noise, no proof certificates and UCT with `c = sqrt(2)`. It sees the score only when evaluating the position. Two groups of 500 trees use seeds 0 through 499 and 500 through 999.

```sh
cargo run --release --example critical_tree
cargo run --release --example critical_tree -- 500
```

## Separate Allocation from Backup

Each row counts correct recommendations out of 500. No readout makes another model call.

- **Played** uses the most visited action.
- **Q** takes the first maximum of the original backed-up scores.
- **Greedy** chooses the best visited move at each decision for the player to move. It ignores initial predictions at expanded decisions.
- **Kept** adds `TreeRule::keep_prediction`. At an incomplete decision the actor can keep a better original prediction.
- **Evidence** uses the probability model below.
- **Gap** is the mean original Q of the winning action minus the best losing Q.

| Seeds | Visits | Played | Q | Greedy | Kept | Evidence | Gap |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0--499 | 10 | 500 | 500 | 227 | 500 | 500 | +1.586 |
| | 100 | 499 | 499 | 153 | 500 | 500 | +0.326 |
| | 500 | 464 | 430 | 214 | 500 | 500 | +0.047 |
| | 1,000 | 426 | 437 | 135 | 500 | 500 | +0.054 |
| 500--999 | 10 | 500 | 500 | 256 | 500 | 500 | +1.600 |
| | 1,000 | 428 | 436 | 159 | 500 | 500 | +0.057 |

An exploratory move below a winning node often hands the win back to the opponent. Averaging the results of those decisions estimates play under exploration. The forced win can disappear from that average. Merely ranking by Q leaves most of the loss. Choosing the best visited action everywhere also fails when the one winning reply lies outside the explored subset.

Here **Kept** has a simple guarantee. If descendant scores are exact, the best visited child can be no better for the actor than the true value of the decision. At an incomplete decision taking the better of that child and the exact prediction recovers the true value. At a complete decision the best child already gives it. Induct from the leaves. All root actions must be present. An inaccurate prediction breaks this argument.

## Corrupt the Predictions

Independently reverse the sign with probability 0.2 on each new position and report a magnitude of 0.6. Freeze each observation across visits. The likelihood calculation uses the specified error rate.

| Seeds | Visits | Played | Q | Greedy | Kept | Evidence | Gap |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0--499 | 10 | 281 | 323 | 120 | 226 | 352 | +0.146 |
| | 100 | 285 | 284 | 138 | 100 | 390 | +0.025 |
| | 500 | 220 | 216 | 126 | 121 | 395 | −0.008 |
| | 1,000 | 207 | 202 | 143 | 88 | 395 | −0.011 |
| 500--999 | 10 | 287 | 309 | 128 | 233 | 327 | +0.135 |
| | 1,000 | 195 | 187 | 151 | 106 | 401 | −0.013 |

This time the prediction can be too optimistic. **Kept** can preserve a false win. The example also tries `c = 4` and `c = 16`. The latter gives visit ties on every tree with ten visits. A different allocation can change both the evidence and the usefulness of the visit count.

## Find the Depth That Reverses the Choice

Freeze the tree after 50 visits. Condition the uniform prior on the visited actions at each decision. Stop the backup at a chosen depth and use the original prediction there. Shallower leaves also keep their predictions. The example computes all six cutoffs in one traversal. The root always chooses the highest score. The table counts only strict wins, excluding ties.

| Seeds | Depth | Mean Q of Winning Move | Mean Best Q Among Losing Moves | Strict Wins in 500 Trials |
|---|---:|---:|---:|---:|
| 0--499 | 1 | +1.000 | −1.000 | 500 |
| | 2 | +1.000 | +0.500 | 500 |
| | 3 | −0.228 | +0.500 | 0 |
| | 4 | −0.228 | +0.506 | 0 |
| 500--999 | 2 | +1.000 | +0.500 | 500 |
| | 3 | −0.235 | +0.500 | 0 |

Every tree strictly reverses between depths two and three. The winning action gets 23.50 and 23.54 visits on average in the two groups. At depth two every reply to it still wins for the root player. At depth three that player must find the only winning continuation. Uniform play over four fully explored actions would average `(1 − 3) / 4 = −0.5`. Meanwhile a losing move can look good if the opponent chooses uniformly among three mistakes and one refutation. It takes fewer visits to evaluate that opponent than to expose the next layer of mistakes for the root player. The order of expansion and the policy assumed during backup both matter.

Compare interior rules on these same 1,000 trees. **Prior** uses uniform play on visited actions. **Limited** applies `PriorUpdate::new(1.).with_max_kl(0.05)` at each decision. **Soft** uses the same update and [transfers the KL cost](../../design/equivalence.md#stabilize-the-value-backup) from the actor to the opponent. **Anchored** uses Limited with `with_trace_decay(0.4)`. **Soft Blend** applies the same decay to Soft. Each rule uses `Argmax` at the root.

| Sign Error | Visits | Played | Prior | Limited | Soft | Anchored | Soft Blend | Evidence |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 10 | 1,000 | 1,000 | 1,000 | 1,000 | 1,000 | 1,000 | 1,000 |
| 0 | 50 | 1,000 | 0 | 0 | 0 | 1,000 | 1,000 | 1,000 |
| 0 | 100 | 999 | 0 | 2 | 0 | 1,000 | 1,000 | 1,000 |
| 0 | 500 | 931 | 840 | 734 | 763 | 1,000 | 1,000 | 1,000 |
| 0 | 1,000 | 854 | 136 | 184 | 153 | 1,000 | 1,000 | 1,000 |
| 0.2 | 10 | 568 | 336 | 336 | 336 | 679 | 679 | 679 |
| 0.2 | 50 | 587 | 138 | 263 | 220 | 734 | 729 | 769 |
| 0.2 | 100 | 554 | 289 | 355 | 337 | 744 | 744 | 784 |
| 0.2 | 500 | 440 | 226 | 224 | 235 | 752 | 752 | 793 |
| 0.2 | 1,000 | 402 | 158 | 190 | 174 | 752 | 752 | 796 |

Each run reuses the same traversal for all readouts. A separate replay checked whether rounding explains the reversals. With sign error 0.2, exploration constant √2 and 10, 50 or 1,000 visits, we compared five readouts on 1,000 seeds before and after changing the arithmetic of the weighted mean. Visit counts matched in every run. The chosen move changed in 41 of 15,000 comparisons, all with a gap at most `2.27e-15` between the top two scores. Last-place rounding can change a few counts here. It cannot explain the strict reversals between depths two and three.

The cost changes which continuation values reach earlier decisions. It leaves the reversal intact at 50 visits. With noisy observations and 1,000 visits, adding decay to Soft raises the score from 174 to 752. Anchored reaches the same score. The strong effect here comes from retaining the shallow estimate.

For exact binary predictions and no intermediate rewards, convex backups stay in `[−1, 1]`. Mixing a weight `λ < 1/2` of any such backup into the first prediction preserves its sign. The minimum gap between a winning and losing root action is then `2 (1 − 2λ)`. At `λ = 0.4` this gives a margin of 0.4. This guarantee requires coverage of the winning action and a correct first evaluation. Under sign noise the count for seeds 0 through 499 drops from 374 to 373 between 500 and 1,000 visits. Pooling both groups hides that loss. A local KL cap alone gives no protection against an inaccurate policy or a missing action.

### Does Visiting More Actions Justify More Weight?

The [example](../../../examples/critical_tree.rs) compares two alternatives to the fixed 0.4 weight in the same traversal with `tree_targets_many`. For each interior decision, let `p` be the prior mass of the visited actions. Here each action has prior 0.25, so `p = children.len() / 4`. The last two columns use [`with_prior_coverage()`](../../design/profiles.md#weight-the-evidence-on-a-partial-decision) on the limited prior update. **Covered** gives the update weight `p`. **Scaled** also calls `with_trace_decay(0.4)`, giving weight `0.4 p`. A leaf keeps its estimate. Use the largest resulting action value at the root.

| Sign Error | Visits | Fixed 0.4 | Visited Mass | 0.4 × Visited Mass |
|---|---:|---:|---:|---:|
| 0 | 50 | 1,000 | 0 | 1,000 |
| 0 | 1,000 | 1,000 | 276 | 1,000 |
| 0.2 | 10 | 679 | 674 | 681 |
| 0.2 | 50 | 734 | 267 | 728 |
| 0.2 | 100 | 744 | 293 | 738 |
| 0.2 | 500 | 752 | 286 | 752 |
| 0.2 | 1,000 | 752 | 174 | 751 |

At a fully expanded decision, weighting by visited mass alone discards the prediction. Complete local coverage can coexist with a bad estimate of the replies below that node. The scaled variant keeps the sign guarantee but fails to improve consistently on the fixed weight. We retained the fixed rule.

## Use Each Observation Once

[Bayesian tree search](https://proceedings.mlr.press/r8/tesauro10a.html) provides context for propagating uncertainty. The following recursion derives from this particular generator.

Let `p[j]` be the evidence for child `j` losing divided by the sum of its loss and win likelihoods. At a missing child either outcome has unit likelihood. Let `A` denote the likelihood that every observed child wins for the next player. Let `B` sum the likelihoods with exactly one observed child losing. Start at `A = 1` and `B = 0`. For every observed child update both together.

```text
A', B' = A (1 − p), B (1 − p) + A p
```

If the current actor loses, all children win. Otherwise exactly one of the four children loses. With `m` missing moves there are `m` ways for the exception to be missing. The signed estimate `h` in the actor's coordinates supplies the relative observation likelihoods.

```text
loss = (1 − h) A
win  = (1 + h) (B + m A) / 4
p    = loss / (loss + win)
```

Rank root moves by the resulting child loss probabilities. The root is known to be winning. Its own observation has the same likelihood for every possible winning move and cancels in the ranking. The tree has no shared positions. Each score contributes once even if many visits passed through the node. The tests compare the recursion with direct enumeration for every subset size and binary observation pattern.

The library supplies a [tree traversal](../../design/estimation.md#try-a-custom-backup). The likelihood calculation stays in this example. It assumes one winning reply, independent observation errors, and a known error rate. A trained network may make correlated errors. For those models, test a different readout on [fresh episodes](../validation.md) before adopting it.

## Learn from Other Searches

A second experiment with 20% observation errors learns a decision from solved training games. It needs no assumption about the number of winning replies. At every budget [fit a separate conditional logit model](../../../examples/critical_tree/fit.rs) on 1,000 games per group with ridge penalty 0.25. Each candidate has seven [features](../../../src/learning/linear/tree.rs) including the original Q value, three estimates from the same tree and the original choice. Score the actions with the resulting linear model and prefer the original move among equal maxima. Grade the selected move only after reading the entire tree.

```sh
cargo build --release --example critical_tree
for start in 51000 57000 63000 69000 75000 81000 87000 93000; do
  target/release/examples/critical_tree --fit "$start" 1000
done
```

The test seeds start at the given integer. Training starts at that integer plus 2³². Use the same seed ranges at every budget. Average the counts over the eight groups. The gain compares the trained choice with UCT at the same budget. Recovered and dropped compare successive trained choices, including the effect of refitting. The last column gives the mean negative log probability of the winning move. Each ± gives one standard error across the eight paired differences.

| Visits | UCT | Trained | Posterior | Gain | Recovered | Dropped | Log Loss |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 587.25 | 680.50 | 682.88 | 93.25 ± 5.19 | n/a | n/a | 0.7753 |
| 50 | 575.38 | 746.88 | 757.50 | 171.50 ± 4.98 | 116.00 | 49.63 | 0.6645 |
| 100 | 534.88 | 751.75 | 770.00 | 216.88 ± 4.02 | 41.88 | 37.00 | 0.6571 |
| 500 | 429.38 | 750.25 | 777.13 | 320.88 ± 5.73 | 43.25 | 44.75 | 0.6543 |
| 1,000 | 372.25 | 748.63 | 778.13 | 376.38 ± 4.32 | 31.63 | 33.25 | 0.6654 |

At 1,000 visits the trained choice fixes 436.38 UCT mistakes and spoils 60.00 correct moves. It still trails the posterior that knows the generator by 29.50 ± 4.02. The changes from 100 to 500 and from 500 to 1,000 visits are −1.50 ± 2.76 and −1.63 ± 2.54. Inspect the losses at individual roots even when the mean levels out. A model trained at one visit budget may also need a new fit when the allocation rule or the evaluator changes.

### Learn the Observation Model Once

Use [`--evidence`](../../../examples/critical_tree/evidence.rs) to learn both sign error rates and the distribution of the number of winning replies. The single game has one winning action whenever the mover can force a win. The mixed game draws one, two, or three with equal probabilities. Conditional on that count, every subset of that size is equally likely. The losing player still has zero winning moves.

Use the same eight groups, training offset, and 20% error rate as above. Train one model per group and game on the four positions just below each solved training root. Estimate the chance of each sign given a win or loss, adding a half count to each sign. Use the observed frequencies of winning reply counts among solved wins. At decision time the model sees the sign, the visited replies, and any observed terminal payoffs. Extend the same search with `Statistics::Extend` at each budget. The test checks the nested search against independent runs, including root statistics and the messages from the tree.

```sh
cargo build --release --no-default-features --features search --example critical_tree
for start in 51000 57000 63000 69000 75000 81000 87000 93000; do
  target/release/examples/critical_tree --evidence "$start" 1000 0.2
done
```

For each child let `L` and `W` denote its loss and win likelihoods. The recursion tracks the mean likelihood `M(j,k)` over subsets of `k` winning moves among the first `j` moves. Unseen children have `L = W = 1`. Set `M(0,0) = 1` and use zero for impossible counts.

```text
M(j,k) = (1 − k/j) W M(j−1,k) + (k/j) L M(j−1,k−1)
```

A loss uses `k = 0`. A win mixes the positive counts with their fitted frequencies. Multiply each likelihood by the corresponding chance of the observed sign. Use logarithms and subtract a common shift before passing the pair to the parent. Each decision needs quadratic time and linear scratch space in its branching factor.

At the winning root compare two moves. The assignments where both preserve the win or both lose cancel. The remaining likelihoods have the same factor for the other children. Ranking by child loss divided by child win therefore maximizes the posterior probability of preserving the win. This argument requires exchangeable moves. It can fail for a network with correlated errors or informative action priors.

| Visits | Single UCT | Learned | Known | Mixed UCT | Learned | Known |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 587.25 | 683.63 | 682.88 | 825.63 | 877.13 | 878.25 |
| 50 | 575.38 | 757.88 | 757.50 | 915.25 | 949.75 | 949.88 |
| 100 | 534.88 | 770.13 | 770.13 | 928.63 | 965.50 | 965.38 |
| 500 | 429.38 | 776.38 | 777.13 | 922.25 | 983.63 | 983.38 |
| 1,000 | 372.25 | 778.13 | 778.13 | 916.38 | 984.88 | 985.13 |

Known uses the generator parameters in the same recursion. At 100 visits the single game differs by one decision in 8,000 from the earlier direct product calculation. Floating-point ties can break differently in log space. At 1,000 visits the learned single-game rule fixes 462.13 UCT errors per thousand and spoils 56.25 correct moves. Its paired difference from the specified model is 0.00 ± 0.63 per thousand.

### Account for Each Change of Move

The [forecast](../../../examples/critical_tree/evidence/forecast.rs) uses the new evidence to score **both** the old and the proposed move. In a game with `n` moves and `k` winners the probability of a particular ordered win-loss pair before observation is `(k/n) (n−k)/(n−1)`. Apply the same recursion to the other moves and normalize by the likelihood of the evidence at the winning root. Exchanging the two moves gives the probability of spoiling a correct choice. This accounts for changes between two winning moves that have no effect on the score.

Each `forecast` line prints the game, cumulative visits, estimator, number of switches, expected correct choices, recoveries, and losses, then the three realized counts. Use 48 groups of 2,000 independent test seeds at each higher error rate. Each model trains on its own corresponding shifted group. Report per thousand test games. The ± shows one standard error across paired groups.

```sh
for rate in 0.35 0.45; do
  for i in $(seq 0 47); do
    target/release/examples/critical_tree --evidence "$((180000 + 5000 * i))" 2000 "$rate"
  done
done
```

| Game | Error | Learned Switches, 500 to 1,000 | Expected Recoveries | Expected Losses | Net Expected | Net Observed | Net Observed with Known Model |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Single | 20% | 32.00 | 14.755 | 12.190 | +2.565 | +1.750 ± 1.998 | +1.000 ± 2.486 |
| Single | 35% | 32.66 | 11.567 | 11.108 | +0.459 | +0.323 ± 0.583 | +0.604 ± 0.547 |
| Single | 45% | 24.24 | 6.940 | 6.882 | +0.058 | −0.333 ± 0.367 | −0.250 ± 0.384 |
| Mixed | 20% | 106.88 | 6.699 | 3.016 | +3.683 | +1.250 ± 1.191 | +1.750 ± 1.250 |
| Mixed | 35% | 156.44 | 40.619 | 27.205 | +13.414 | +13.813 ± 0.880 | +14.135 ± 0.838 |
| Mixed | 45% | 182.44 | 52.662 | 46.256 | +6.406 | +5.354 ± 1.002 | +5.667 ± 1.015 |

Under a correct probability model and nested evidence the old action remains available. Maximizing conditional win probability therefore gives a nonnegative expected improvement over that action. The argument concerns expectation under the model. A learned model can be wrong and a finite group can lose games. At 45% error the single game has almost equal expected recoveries and losses even when the parameters are known. The observed decline is smaller than one standard error. This is a different effect from the much larger, reproducible UCT reversal with exact predictions.

## Choose a Reader and a Budget Together

A reader that changes an average result by a few points may need thousands of calibration positions. Hold training and testing fixed and vary only the amount of calibration data. The [screen experiment](../../../examples/critical_tree/evidence/selection.rs) trains the observation model on 8,000 positions, calibrates on prefixes of another stream and tests every frozen choice on the same 8,000 fresh roots. Training and calibration add `1 << 32` and `2 << 32` to the starting seed respectively.

```sh
cargo build --release --locked -p arbolearn --example critical_tree
for noise in 0.45 0.2 0.5; do
  target/release/examples/critical_tree --screen 30500000 8000 "$noise" 500,2000,8000,24000
done
```

At 10, 50, 100, 500 and 1,000 visits, read the played action, Keep, Covered and the learned posterior from the same growing tree. Score each move by whether it preserves the win. Each position contributes one row to a [paired screen](../validation.md#calibrate-readouts-from-fixed-rows). The example reports three separate experiments.

- `first` protects the ten-visit played action against 19 alternatives. At each ceiling, choose the highest calibration mean among the admitted readers available at that cost or below and the fallback.
- `cap` protects the played action **at each ceiling**. It compares 3, 7, 11, 15 and 19 alternatives against those five references. Each comparison gets the same share of the risk across all 55 challenges per game. Ties favor the reference, then the cheapest admitted option in reader order.
- [`previous`](../validation.md#guard-each-increase-in-budget) protects the controller selected at the preceding ceiling. At 10 visits it protects the played action. All later readers face one incumbent. The 3 initial challenges and 16, 32, 48 and 64 possible cross-budget comparisons account for 163 tests per game.

Each experiment assigns 0.025 risk to each game at a fixed noise level. Choose the reference convention before inspecting results. The guarantee concerns improvements in expectation over that reference under the assumptions of the paired test. There is no joint 5% guarantee for choosing between experiments or noise levels after the fact.

Here are the `cap` choices at 1,000 visits. Hits, gains, and losses count test positions. A range of calibration sizes denotes identical choices at all reported prefixes in that range.

| Flip | Game | Calibration Rows | Reader | Visits | Hits | Played Hits | Gains | Losses |
| ---: | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0.20 | Single | 500--24,000 | Learned | 1,000 | 6,223 | 3,050 | 3,647 | 474 |
| 0.20 | Mixed | 500--24,000 | Learned | 1,000 | 7,891 | 7,312 | 613 | 34 |
| 0.45 | Single | 500--2,000 | Played | 1,000 | 2,115 | 2,115 | 0 | 0 |
| 0.45 | Single | 8,000--24,000 | Learned | 500 | 2,502 | 2,115 | 1,637 | 1,250 |
| 0.45 | Mixed | 500--2,000 | Played | 1,000 | 4,699 | 4,699 | 0 | 0 |
| 0.45 | Mixed | 8,000--24,000 | Learned | 1,000 | 4,945 | 4,699 | 966 | 720 |
| 0.50 | Single | 500--24,000 | Played | 1,000 | 2,100 | 2,100 | 0 | 0 |
| 0.50 | Mixed | 500--24,000 | Played | 1,000 | 4,005 | 4,005 | 0 | 0 |

At 45% noise the raw single-game scores fluctuate from 2,210 to 2,268, 2,255, 2,076 and 2,115 as visits increase. With 8,000 calibration rows the protected choices score 2,339, 2,497, 2,489, 2,502 and 2,502. The small drop at 100 visits remains. Each ceiling protects its own baseline, so a previous winner can still be better on the test set. The test rows are shared across all prefixes. Counting them as independent replications would understate uncertainty.

### Test the Next Change against the Last Choice

Freeze `previous` at 24,000 calibration rows. Each cell gives the number of visits actually used and hits on the 8,000 test positions. Every selected reader here is the learned posterior except at 50% noise, where both games retain the original played action.

| Flip | Game | 10 | 50 | 100 | 500 | 1,000 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0.20 | Single | 10 / 5,483 | 50 / 5,997 | 100 / 6,091 | 500 / 6,206 | 500 / 6,206 |
| 0.20 | Mixed | 10 / 6,968 | 50 / 7,546 | 100 / 7,660 | 500 / 7,838 | 1,000 / 7,891 |
| 0.45 | Single | 10 / 2,383 | 10 / 2,383 | 10 / 2,383 | 10 / 2,383 | 10 / 2,383 |
| 0.45 | Mixed | 10 / 4,451 | 50 / 4,635 | 50 / 4,635 | 500 / 4,896 | 500 / 4,896 |
| 0.50 | Single | 10 / 2,100 | 10 / 2,100 | 10 / 2,100 | 10 / 2,100 | 10 / 2,100 |
| 0.50 | Mixed | 10 / 4,005 | 10 / 4,005 | 10 / 4,005 | 10 / 4,005 | 10 / 4,005 |

At 45% noise in the mixed game, going from 50 visits to 500 recovered 909 test moves and lost 648. The last three fields of `--screen` give the previous choice's hits and these paired counts. At a ceiling of 1,000 the comparison did not justify another change. Using `cap` would have gained 49 more hits. In the single game `previous` gave up 119 hits relative to `cap` at that ceiling. Controlling the risk of a harmful switch can miss small gains. Even with the same observations there is a cost to changing the reference.

## Separate Shared States from Reused Visits

A second reversal occurs with deterministic transitions and no prediction noise. The [take-away example](../../../crates/device/examples/take_away/explain.rs) starts with 8, 10, 11, 13, or 14 stones. Remove one or two. The correct move leaves a multiple of three. No labels enter selection. With `ARBOLEARN_DEVICE_WEIGHTS` unset, use equal priors and zero evaluations except at terminals.

```sh
cargo run --release --manifest-path crates/device/Cargo.toml --example take_away -- --explain
cargo run --release --manifest-path crates/device/Cargo.toml --features cuda --example take_away -- --explain
```

The first report reads the original recommendation and three new backups on each retained tree. The CUDA run checks every coordinate against the CPU for all 60 roots. With 128 visits four choices are correct. With 192 visits only two are correct. Both actions have 96 visits. At 11 stones the scores are 0.03125 and 0.02083, incorrectly favoring one stone. At 13 they are 0 and 0.01042, incorrectly favoring two. At 14 both are zero. A greedy backup leaves both actions tied at zero in all three cases and preserves the original choice. At 256 visits all five choices are correct. At 512 the choice at 13 fails again. At 768 a difference below 10⁻¹⁸ favors the wrong move at 14.

The next reports use the [same table as a game](../../design/graph.md#use-a-finite-table-as-a-game), with fresh searches, halving, no noise, and one request at a time. The table below counts correct moves out of five. The last three columns keep sharing and proofs enabled. For each visit limit we start again from empty trees.

| Visits per Root | Tree | Shared | Tree with Proofs | Shared with Proofs | Cap 4 | Cap 1 | Cap 0 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 2 | 2 | 2 | 2 | 2 | 3 | 5 |
| 64 | 2 | 2 | 2 | 2 | 3 | 5 | 5 |
| 128 | 4 | 4 | 4 | 4 | 5 | 5 | 5 |
| 192 | 2 | 3 | 3 | 3 | 5 | 5 | 5 |
| 256 | 5 | 5 | 5 | 5 | 5 | 5 | 5 |
| 384 | 5 | 5 | 5 | 5 | 5 | 5 | 5 |
| 512 | 4 | 5 | 3 | 5 | 5 | 5 | 5 |
| 768 | 4 | 5 | 4 | 5 | 5 | 5 | 5 |

With full [catch-up](../../design/details/routing.md#catch-up), an edge can spend visits on the value of a shared child already searched from elsewhere. Counts rise without reaching a new position. With both sharing and proofs, three decisions are certified at 256 visits and all five at 384. The five proofs use 884 visits and 112 nodes in total. Setting `catch_up_limit = Some(0)` certifies all five by 32 visits per root, with a total of 131 visits and the same 112 nodes. This explains the delay in the shared search. The original reversal in the unshared tree also occurs with no transpositions. There, limited depth, wrong orderings, and unresolved ties remain.

### Measure the Price of Descending

Use [schedule S](../smoothing.md#compare-two-training-schedules) with initializations 6500 and 6505, one view, and [draw calibration](../calibration.md) at 0.9. Pair them respectively with the 1,024-position decision panels from seeds 161803 and 974873. Run the list in reverse order on the second panel. The terminal convention and proof rules stay fixed. The tree control disables keys.

```sh
"$compare" positions out/decisions 1024 161803
"$runner" --sweep-training "$record" out/s-rust.json \
  --calibrate out/calibration.json --positions out/decisions/endgames-14.json \
  --guard-draws 0.9 --sharing tree,full,4,1,0 --budgets 32,128,384 --repeat 1
```

Each entry gives optimal moves out of 2,048 and total network rows including root calls. Regret adds the loss in solved score at 384 visits. Dropped counts decisions that were optimal at 128 and became suboptimal at 384.

| Reuse | 32 | 128 | 384 | Regret | Dropped |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tree | 1,673 / 67,584 | 1,727 / 264,192 | 1,751 / 788,360 | 459 | 61 |
| Full | 1,672 / 66,914 | 1,728 / 251,720 | 1,753 / 712,060 | 449 | 55 |
| Cap 4 | 1,672 / 66,917 | 1,727 / 254,656 | 1,752 / 743,510 | 454 | 59 |
| Cap 1 | 1,671 / 67,012 | 1,731 / 257,793 | 1,756 / 761,130 | 447 | 61 |
| Cap 0 | 1,675 / 67,584 | 1,732 / 264,192 | 1,756 / 788,282 | 453 | 62 |

At 384 visits cap zero gains four optimal moves in the first panel and loses one in the second. It spends 10.7% more network rows overall than full reuse. No proof finished on either panel. One measured pass per configuration checks repeatability after warmup. It gives too little information about latency to use for choosing a default. The full reuse rule remains the default.
