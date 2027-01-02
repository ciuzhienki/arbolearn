# Chance and Hidden Information in Recursive Search

**An action may share work. Its visit count does not count independent observations.** With a rare loss of probability 1/64, a single cached terminal picked the worse action 98.44% of the time even at 512 credits for that action. In the hidden bit game, optimizing separately in secret states valued a choice at 0.802 when a player could achieve at most 0.5.

These are counterexamples to two proposed shortcuts. [Recursive Monte Carlo Tree Search](https://proceedings.mlr.press/v306/howard26a.html) describes one recursive call per visited action in Algorithm 1. The [CPU reference](../recursive/README.md) applies that rule to deterministic transitions. This check asks what would happen if a transition silently returned a single random outcome. It does not measure a device, parallel speedup, or the results of [particle selection](../particles/protocol.md) or [twice-sequential search](https://proceedings.mlr.press/v306/oren26a.html).

## What the Credits Buy

Use equal priors without added noise. The root prediction takes one of the 2n + 1 credits. Each action gets n. Among two visited actions the larger Q has the larger regularized posterior probability. Play the more probable action. Break ties toward a guaranteed score. The [protocol](protocol.md) keeps the score in one player's coordinates and specifies independent deployment.

Safe pays zero. Go pays g except on a loss, when it pays g − 1. Its expectation is g − p for loss probability p. A single draw repeated n times has **zero marginal bias** but still has variance p(1 − p). If p exceeds g, the wrong choice occurs with probability 1 − p, the deployment loss with probability p(1 − p), and the expected regret is (p − g)(1 − p). A real high-value branch with p below g can be missed too.

[All risk cases](../../../../measurements/samples.md) (`risks.tsv`) include both sides of the decision and the boundary. Here g = 1/128 and p = 1/64. Entries are probabilities of the wrong choice in percent. Rates below one percent have extra digits.

| Credits for Go | Cache | Redraw | Covered | Complete | Stale |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 98.44 | 88.16 | 88.16 | 0 | 100 |
| 32 | 98.44 | 60.41 | 60.41 | 0 | 100 |
| 128 | 98.44 | 13.32 | 13.32 | 0 | 100 |
| 512 | 98.44 | 4.13 | 0.03149 | 0 | 100 |

Cache and Redraw have only a generative transition. Redraw buys n independent outcomes and deploys Go when fewer than n × g losses appeared. Its variance shrinks by a factor n. The decision error need not decrease at every budget. At p = 1/256, Go is better. For the four budgets above Redraw wrongly stayed Safe in 3.08%, 11.77%, 39.41%, and 14.25% of cases. At 128 one loss already forces a tie. At 512 it takes four.

The other columns require an **additional explicit model interface**. The planner sees its public outcome weights. The deployment law is available solely to the evaluator. Complete requests each positive terminal and uses the full weighted mean. With calibrated weights its action value is exact. Stale uses the same operation with a public loss forecast g/2. Its value error is p − g/2. More credits cannot repair a wrong model.

Covered samples n times from the calibrated model and normalizes its weights over outcomes seen. Its bias is `p(1 − p)^n − (1 − p)p^n`. The first term comes from all ordinary outcomes and the second from all losses. At 512 only an entirely clean batch selects Go in the displayed case. This isolates partial coverage. The [Arbolearn chance node](../../../../../../src/search/_chance.rs) also [weights covered outcomes](../../../../../../docs/design/estimation.md#chance-nodes), but tracks probability deficits and can incorporate proofs or an afterstate prediction. Covered does not simulate that scheduler.

All rows use one root prediction and 2n terminal credits. At n = 512 Cache performs two terminal calls, one per action. Redraw and Covered perform 513, including the one Safe call. Complete and Stale use three when both Go outcomes have positive model mass. Each public method also needs a model table read. These counts compare interfaces under the same logical budget. Cache and Redraw coincide at one actual Go draw. The gain from fresh draws costs transitions. Every selected action uses one more real transition.

## A Limit for Generative Models

Suppose only p = 0 or p = 2g is possible. Let any planner see at most m independent Go draws with no other information about the world. It may randomize or stop early. Let α be its chance of playing Go in the zero-loss world. It errs there with probability 1 − α. In the other world all m potential draws are clean with probability `w = (1 − 2g)^m`. On that event every transcript, even a stopped one, has the same distribution as in the first world. Its error is at least wα.

The larger error is therefore at least `w / (1 + w)` and the larger expected regret is at least g times that number. Pair attains both bounds by always choosing Safe on a loss and playing Go with probability `1 / (1 + w)` on clean evidence. It pays one extra randomization draw and uses the two-world promise. It estimates no Q. This is a minimax witness for that pair only.

The [bounds](../../../../measurements/samples.md) (`bounds.tsv`) imply that with g = 1/128, one independent draw leaves at least 49.61% worst-case error. Eight leave at least 46.85%. A limit of 5% requires `w ≤ 1/19`, or at least 187 independent Go draws. At g = 1/16 the corresponding minimum is 23. If the planner must choose Go at least 95% of the time in the zero-loss world, its deployed loss probability in the other world is at least `2g × 0.95 × w`. At g = 1/128 and m = 8 this is 1.31%. A planner can always avoid deployment losses here by always taking Safe and sacrificing the favorable world.

## Group Before Choosing a Continuation

Bank pays 3/4. Inspect reveals a public signal S about a fair hidden bit H. The signal is accurate with probability r from 1/2 to 1. Guessing the bit correctly pays one. For a calibrated model, conditioning on either signal gives success probabilities r and 1 − r for the two guesses. Any mixture has success at most r. Copying the signal achieves r. Optimizing separately for each H gives an impossible value of one. This is the strategy fusion problem in [information set search](https://eprints.whiterose.ac.uk/id/eprint/75048/).

The legal order is to average each guess over hidden states **conditional on the observation**, improve the policy once per observation, then average over observations. With probability a of inspecting, any legal deployment misses with probability at least a(1 − r). If r is below 3/4 its regret is at least a(3/4 − r). At r = 1/2 even an unlimited search cannot beat these bounds. The [sampled interface](../../../../../../docs/design/sampled.md#what-a-game-supplies) requires keys based on what the acting player knows.

### Finite Credits

The [signal table](../../../../measurements/samples.md) (`signals.tsv`) compares Legal with the invalid Private calculation. Both deploy only the public signal after entry. The zero budget label denotes a separate exact greedy calculation with no prior votes. Positive n divides the Inspect credits evenly over supported groups, including the extra groups in Private. Each group gets k credits. Reserve one for a prior value of 1/2, leaving d = k − 1 for the guesses. Their values sum to one with absolute difference Δ. Use a regularization constant of one.

At equal priors, differentiating the two-action objective gives posterior preference `2P(best) − 1 = Δ / (√(Δ² + 1/d) + 1/√d)`. Averaging the guesses under this posterior and adding the prior vote gives

```text
V = 1/2 + d/(2k) × (√(Δ² + 1/d) − 1/√d).
```

Every group has the same Δ by symmetry, so V also equals its mean under the public weights. With y = k/(2d), Inspect wins precisely when `x = Δ² − y²` is positive and `d x² > 4 y²`. All decisions use this rational comparison. Only the displayed V needs square roots.

At r = 1/2 the legal estimate stays at 0.5 whenever coverage permits. Private rises from 0.71651 at n = 16 to 0.80235 at 32 and 0.95402 at 512. It then selects Inspect at both larger budgets, yielding 0.5 and losing 0.25 relative to Bank. At r = 5/8 it loses 0.125. At r = 3/4, entering has no expected regret and still has a 25% chance of missing.

Enforcing legality alone cannot remove all finite-budget error. When r = 7/8, Legal gives 0.70208 at 16 and chooses Bank, losing 0.125. At 32 it gives 0.75078 and chooses Inspect. If the same model predicts 7/8 but actual accuracy is 1/2, that decision loses 0.25.

With both hidden alternatives possible per signal, the model has four positive pairs. Legal at n = 32 uses three predictions and 62 terminal credits. Private uses five and 60. Both read one probability table and look up nine terminal scores, including Bank. At n = 8 the legal node has three credits left to cover two guesses with two outcomes each. Private has only one credit for two guesses in each group. Both refuse after reading the support, with NA for missing decisions. A perfect signal leaves only two pairs, so both can run at eight. The estimate is then 0.71651 and both choose Bank, losing 0.25 to the perfect signal.

## Reproduction

Use Python 3.11 or newer. The [tests](test_chance.py) compare both sibling CPU traversals on deterministic terminals, check the finite-credit formula against their posterior solver, and enumerate small ordered histories and all public guess policies. The algebraic [checker](review.py) verifies the [local inputs](inputs.sha256) and all three tables. The sibling reference is used only in the tests. No training, random panels, or external records are needed.

```sh
p=crates/bench/compare/compute/parallel/chance
python3 -BS "$p/test_chance.py"
python3 -BS "$p/review.py"
mkdir -p archives/lab
python3 -BS "$p/review.py" --export "$(mktemp -d archives/lab/chance.XXXXXXXX)"
```

The tables give probabilities as fractions. Positive counts refer to the stated interface calls, independent of the arithmetic used to integrate them. The hidden bit and rare loss are separate games. Their results do not estimate how often these failures arise in other tasks.
