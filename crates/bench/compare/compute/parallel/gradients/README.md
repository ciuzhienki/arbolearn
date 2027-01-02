# Four Exact Draws, a Gradient, and One Bounded Backup

A client already needs four independent scored actions from a fixed one-step policy. It can use the **same successor replies** for a signed logit gradient and a bounded estimate of the expected mover score. It needs no extra successor predictions. It still has to process the tickets and, for the gradient, produce a dense vector.

Use this [Rust reference](bounded/packet.rs) to study the draws and the [bounded backup](bounded/README.md). Keep the current search and learning defaults. Drawing from a posterior and recommending a move are [different objectives](../move/README.md). The [shared student](student/README.md) missed its primary test. The [device implementation](device/README.md) needs a particular data layout to realize its timing gains.

## Choose the Output First

Let p denote the normalized prior and m the fixed positive integer multipliers. The desired probability of action i is proportional to `p_i m_i`. The client knows strict common bounds `0 < l < h` with `l ≤ m_i ≤ h`. Prior weights must be positive integers. Scores and multipliers must stay fixed throughout the request.

| Output | What Holds | What Can Fail |
| --- | --- | --- |
| [Scored actions](../drawset/proof.md) | Independent integer draws have the specified law under independent uniform random words. | A ticket cap or copied list changes the law. Rounding to the integer model changes the target. |
| [Policy derivative](gradient.py) | For a fixed student, subtract the signed estimate from its probabilities. The mean is the exact cross-entropy gradient in real arithmetic. | Almost half the packets had negative entries. Never supply them to a probability interface. |
| [Bounded payoff](bounded/proof.md) | A convex combination of queried scores estimates the raw posterior mean without bias in real arithmetic. | It need not equal that mean in one realization. A nonlinear next step can introduce bias. |
| [Paired device update](bounded/shared.md) | A block can share the pilot calculation and quadrature points between the two estimates. | Preparation, transfers, overflow, and the learner can dominate the cost. |

The estimates share observations. Their product need not be unbiased. Keep the original order and independent acceptance heights for the actions. Integrate over ticket permutations only when computing the estimates. The polynomial recurrences avoid enumerating permutations.

## Why a Signed Derivative Matters

The [label lower bound](../costfloor/lower.md) applies to nonnegative estimators that are unbiased for every independently variable score in the declared box. The [proof and rational certificate](proof.md) give a strict separation for 256 uniform actions with an expected budget of 27.6412 distinct queries. On menus whose scores lie within ±0.02, the signed squared risk is below 0.003180. The nonnegative risk is at least 0.009381. Both must remain unbiased on the full box. Giving the learner the narrower box would change the comparison.

On the balanced two-score subfamily even a fixed step of 0.1 has greater expected one-step improvement than any fixed positive step on an unbiased probability label in this class, starting from equal logits. The guaranteed difference is tiny. See [the independent identities and counterexamples](identities.md). Biased estimates, adaptive learning rates, training on shared parameters, and information from related states all require separate comparisons.

## One Update per Action Score

After development and [validation](../../../../measurements/samples.md) (`settings.tsv`), two [blind panels](protocol.md) each contained 32 new games with three positions per game. All used the same 19×19 Go rules and network. On hardware, the sparse paths requested 1,790 successor scores across these 192 positions. Full evaluation requested 50,151. The [service ledger](../../../../measurements/samples.md) (`tables/service.tsv`) also charges setup and both root requests. The extra 4,096 packets per position were replays of saved scores. They did not run the network again.

The table gives mean squared vector errors and decreases in teacher cross-entropy from the prior, in natural units. Select one step per method on validation. Each cell under A or B averages 393,216 complete packets or the corresponding deterministic control. The [full matrix](../../../../measurements/samples.md) (`tables/matrix.tsv`) includes the unit steps, phases, worst errors, and raw payoff failures.

| Method | Error A | Error B | Decrease A | Decrease B |
| --- | ---: | ---: | ---: | ---: |
| Four winners | 0.162405 | 0.177225 | 0.0000475 | 0.0000537 |
| Integrate acceptance heights | 0.098819 | 0.110125 | 0.0000648 | 0.0000714 |
| Impute from the paid union | 0.0000573 | 0.0000610 | 0.0020418 | 0.0022333 |
| Prior prefix at equal expected cost | 0.0000453 | 0.0000806 | 0.0020127 | 0.0021373 |
| Signed, original order | 0.0002141 | 0.0002471 | 0.0021829 | 0.0023962 |
| Signed, integrate orders | 0.0001432 | 0.0001463 | 0.0021889 | 0.0024063 |
| Full teacher | 0 | 0 | 0.0022099 | 0.0024279 |

The signed step achieved 99.05% and 99.11% of the full teacher's **mean one-step decrease**. Both biased controls had smaller vector errors. Only imputation also retained the original draws at that price. The [expected costs](../../../../measurements/samples.md) (`tables/panels.tsv`) were 8.955 and 9.587 distinct successors. At those costs the pooled lower bounds for the nonnegative unbiased class were 0.0001751 and 0.0002663. They concern the vector alone.

All [six primary contrasts](../../../../measurements/samples.md) (`tables/checks.tsv`) cleared 2.5 paired standard errors. They were one-sided with approximate Bonferroni protection at family level 0.05. The 64 blocks measure sampling variation **conditional on the fixed menus**. [Intervals over game means](../../../../measurements/samples.md) (`tables/games.tsv`) provide a separate descriptive comparison. Neither analysis samples new models or rules.

## What Changed with More Information?

A [separate experiment](../conditioning/README.md) averaged over hidden discovery times and list boundaries. On two further panels of new games it reduced mean squared payoff error by 17.0% and 28.6% against the bounded anchor. Its worst observed errors grew. Use it for experimental single-step readouts only.

## Where to Stop

- The original signed payoff escaped [−1, 1] on 21 of 393,216 packets on B, reaching −1.00712. The [bounded alternative](bounded/README.md) addresses this failure without clipping. Its evidence uses reopened panels.
- [Sharing parameters](student/README.md) changed the ordering of the methods. The eight-seed learner passed only one of four required comparisons. Every fitted model preserved the action ranking.
- [Fresh device deliveries](device/delivery/README.md) lost to four host threads on median time. Caching an unchanged target helped. Neither measurement includes a search or a full network training step.

See [reproduction](reproduce.md) for ordinary tests, the offline archive review, and separate collection and fitting commands.
