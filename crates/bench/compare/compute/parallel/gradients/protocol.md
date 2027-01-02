# Can Exact Draws Also Supply a Useful Training Step?

## Decision and Scope

The client already needs four independent actions and their scores from the [integer posterior](../drawset/draw.py). Reuse the very same paid rows for a signed logit gradient and the posterior expectation of the raw mover score. Keep the action distribution, paid union, integer winners, and scores unchanged. A changed winner, an unpaid read or a failed reference check invalidates the mechanism. A pass permits further research on this client alone. No change to tree search, full labels, loss defaults, or play follows.

The original [board](../boards/README.md) and [label cost](../costfloor/README.md) results remain development evidence. A renewal correction centered at the root missed its policy and payoff screens. A development sweep tried 21 variants of the control, including constant and updated centers, reversal, and order integration. Select the distinct-action center with all permutations integrated. Do not use these data to evaluate the selection.

## Frozen Estimator

Use β = 1, K = 4 and the original integer lower and upper multipliers l and h. The prior p is normalized on legal actions. Write x = m/h and s = l/h. For each held list form H from the distinct actions of the other three. Use M = x and T = Q on H. Else use the unweighted mean c of x on H and the x-weighted mean d of Q on H. Let b normalize pM and let v = b·T. Start at (b,v).

For each occurrence j of label i in the held list, including the terminal occurrence, add the following vector multiplied by `A_j`. Use the complete list without a length cutoff.

```text
R_i = (x_i − M_i)(e_i − b)
S_i = x_i(Q_i − v) − M_i(T_i − v)
f_i = (1 − x_i)/(1 − s)
A_j = integral from 0 to 1 of product over t != j of (1 − u + u f_{i_t}) du
```

Average the four results. Keep signs. The student consumes the difference between its probabilities and the signed estimate. The backup estimates π·Q for π proportional to `px`. Exclude entropy bonuses, value clipping and recursive use as a new bounded score.

## Fresh Panels

Freeze the protocol, [estimator](gradient.py), collection code, board dependencies and digests of five independent 32-byte keys before collecting. Reveal keys for replay. Use one validation panel of 16 games and two blind panels of 32 games each, in order. Each batch of 16 has its own key. Use the same fixed network, 19×19 rules, continuations, move parity, three phases, and rounding rules as the [board study](../boards/protocol.md). These are new sampled histories in the same task. Check duplicates. Do not describe new keys as new dynamics or new tasks.

Serve both the ordinary sparse job and the full reference for each position. Regenerate histories, check legal moves, exact draws, common prior, and agreement of all queried scores. Bill all calls and preflight separately. The full scores supply evaluation truth and allow replay of additional independent query sets. Only the original requests run on hardware. Distinguish the diagnostic expense from expected deployment requests. A replay with saved menus tests the math even if a future network service differs.

## Matched Comparisons

Use 4,096 additional packets per root, in 64 contiguous blocks of 64. For each key use SHA-256 of ASCII `gradient-packets-v1` followed by the key as a new [ticket stream](../boards/plans.py) key. Run one stream per game and turn. For each packet call `plan` then `evaluate` in that order. No second attempts, pilot reuse across packets, or stopping on results. Check the first replay packet of every root independently. Freeze the scoring implementation before opening either blind panel. Changes after opening require disclosure.

Measure the sum of squared logit gradient errors over legal actions and squared payoff error. Measure the decrease in dense teacher cross-entropy after one step on the logits of p. For an estimate Y, this is `π·z − log(sum p_i exp(z_i))`, with z = η(Y − p). Report the unit step and tune η separately for each method on validation only. Select the highest mean decrease over `0, 1/16, 1/4, 1, 2` with ties going to the smaller step. Freeze all choices before either blind panel. This test measures a local update without shared parameters.

Compare the proposed estimator against all of the following.

- Four winners and their average score, the integrated [ticket](../drawset/draw.py) law and its score, and the same signed correction with the original ticket order. Each uses exactly the same calls.
- A biased fill using H equal to the entire paid union and no correction. This uses the same calls and can still return the exact draws.
- A biased prefix. Interpolate the **losses** at the two adjacent widths around the exact expected union cost. Preserve prior tail mass and redistribute the head by its posterior. Estimate payoff by the conditional posterior within the head. This uses the same expected successor count for training alone. It cannot also supply four exact scored actions at that price.
- The prior and initial mover value at no successor cost, and the exact full-menu teacher at its actual price.
- The [nonnegative unbiased lower bounds](../costfloor/lower.md), separately by root and pooled at the same mean expected cost. Use upward-rounded budgets and verified downward bounds. The comparison requires independently variable scores with attainable lower endpoints. It excludes signed or biased methods and structural information about hidden scores.

Report mean and worst errors, negative coordinates, out-of-range values, long lists, successor counts, and decision costs. Summarize individual games and phases. Include worse outcomes against biased alternatives even on a pass. Keep analytical bounds separate from Monte Carlo estimates.

## Inference

Use all roots equally. For each blind panel test three predetermined differences. Require mean signed policy error below the pooled lower bound, mean payoff error below the integrated ticket error, and positive mean cross-entropy decrease at the validation step. Each favorable difference must exceed **2.5** standard errors of its paired block mean. Blocks average the same 64 replicate indices across all fixed roots. This is an approximate one-sided Student comparison with Bonferroni protection for six contrasts at family level 0.05. The whole packet is the sampling unit. The four folds share information.

Also report paired descriptive 95% intervals across 32 game means, averaging the three turns within each game. The pooled threshold depends on all roots. For game intervals use the separate bound and other fixed per-root controls. No population inference from the pooled threshold, extra endpoints, measured tails, or device timings. The [device study](device/protocol.md) has its own engineering tests. Neither study measures training convergence or playing strength.
