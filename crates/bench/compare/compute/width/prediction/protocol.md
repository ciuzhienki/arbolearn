# When to Retire the Initial Value

## Question

Does a network or simulation need one permanent vote after its node has been expanded? Challenge that convention directly. [Mctx](https://github.com/google-deepmind/mctx/blob/main/mctx/_src/search.py#L247-L310) counts the first prediction before later backups. Arbolearn recomputes the mean from the current children. On an ordinary tree the two rules give the same weights. The [previous comparison](../agreement/protocol.md) kept this vote when varying how much repeated choices matter. Here keep the visit weights and change the vote.

At an internal decision with a prediction u, N positive completed visits, edge counts n and current edge scores q, use

~~~text
V = (a u + sum n_i q_i) / (a + N)
~~~

Before the first visit use u. Keep the actual visit counts, noise samples, edge rewards, exact proofs, and root summary unchanged. A change in V may change later decisions and hence their inputs. Never change the value of a terminal or the probability of an outcome.

- T uses the current one vote (a = 1).
- W withdraws the initial prediction (a = 0). It is the primary challenger.
- M gives the prediction four votes (a = 4). It is an opposite-direction diagnostic. Use the same multiplier even with four continuations. No interpolation or state-dependent routing.

On a forced chain, the one-vote rule averages all returns truncated at successive depths. W uses only the deepest. With a fixed zero reward and independent centered errors of common variance, averaging n such forecasts divides the variance by n. Replacing the older forecasts loses that gain. With a persistent bias toward an obsolete value until a known terminal, W instead removes the entire bias at completion. The first effect favors T and the second favors W. For more general trees the returns are dependent. No statistical independence between visits is assumed in the test. See [this study](https://proceedings.mlr.press/v48/khandelwal16.html) for an analysis of other backup rules.

## Locked Comparison

Reuse the [paired harness](../divisor/protocol.md) with [new commitments](../../../../measurements/samples.md) (`commitments.json`). This is a fresh draw from the same three tasks. It does not test new dynamics or task transfer. Here W and M label changes in prediction weight. The shared tables call the secondary rows `mode` and `mode_tuned`. Both use **four votes** in this study. No divisor rule runs here. Keep the same move generators, score units, legal supports, solver checks, prior, continuation counts, accounting, and order as in that protocol. Reject repeats within or across our stages. Check overlaps with the earlier panel separately, without dropping an instance after collection.

Each board or job instance supplies eight conditions and 13 policies. Use two priors, one or four continuations, and 64 or 256 visits. Compare each weight under caps 16 and 4. Retain G16, R16, U16, V16, P16 and Q16 as fixed challengers and Z for the direct policy. Run each decision on a fresh tree in one process. Use [one private build](build.py) selected at search construction. Before measurement check the original rule against the previous worker on inputs outside the study. Check the defining means on a small tree as well.

Use 32 units per task for selection. Choose a cap for each weight and a fixed rule per task by mean regret. Break ties in [listed order](../divisor/design.py). Report each independent T16 regret H and stop on any zero H. Use 128 further units per task to screen. Average paired changes across conditions per unit, divide by H, then average the three tasks with equal weights. A block joins the three independent units with the same index. Positive changes favor W. Report raw changes, comparison with equally tuned T and the stronger fixed search, and approximate paired Student intervals conditional on the selection data. Correct at family level 0.05 over W16 versus T16 on the three tasks and the pooled mean. The other contrasts and the sensitivity checks are descriptive.

## When to Stop

Apply the same [cost and decision criteria](../divisor/protocol.md#screening-criteria) without modification. In particular, the W16 quality route needs 3% of H recovered on average, more than one paired standard error, two positive families, and nonnegative mean change at both budgets. Do not mask severe losses with equally large gains. Include every timed pair. Also report the sensitivity to decisions taking over five milliseconds, removing a pair together if either time exceeds that limit. Omitting these times is never grounds for advancing. Count headroom and fixed-control failures separately from time failures.

Open 192 units per task for validation only when one of the registered routes clears screening. Require the same route to pass twice for further investment. Leave both independent confirmation salts sealed. A diagnostic gain for M may motivate a different experiment. It cannot qualify W or substitute for validation. The practical criterion for a follow-up on M is a point improvement above one paired standard error on at least two tasks with no task losing more than 10% of H. Record any violation of the same risk limits.

A failed collection can be repeated only for an infrastructure failure on a whole shard. A failed model or scoring invariant invalidates inference. A timing claim would also require repeated paired measurements on another machine.
