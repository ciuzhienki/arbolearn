# How much of the error comes from 16 draws?

Freeze both panels and all contrasts before collecting results. The [previous check](../confirm.md) tried one sequence of simulator draws per changed recommendation. Here the same algorithm plays once. After play, integrate over the distribution of every possible 16-draw mean conditional on this particular fit, search and pair of proposals. Access to the generating probabilities makes this a diagnostic for finite tasks. The online search gets no extra information.

## Freeze the search and the sample

Use the [original search and simulator](../confirm-protocol.md) with exact repeated-round sums. Keep the same menu, prior fit and 128-visit schedule. P is the recommendation at visit eight and F is the recommendation at the end of that tree. A singleton needs no tree. Draw16 retains P when P and F agree. Otherwise use the existing sampled tree and choose F only if its reported mean after 16 independent draws per action strictly exceeds P's. Never use the fitted verifier, true probabilities or regret to decide between proposals.

Use two new blocks 0 and 1. Number FrozenLake, CliffWalking and Contracts from 0 through 2. Set the base to `0x6472_6177_0000_0000 + block * 10000000 + task * 1000000 + stream * 4096` for streams 0 through 31. Fit the prior at offsets 0 through 63 and the menu at 256 through 382. Test offsets 1024 through 1151. Set bit 63 of the test seed to get the simulator seed. Keep all 24,576 roots. The second block repeats the first protocol unchanged.

Record search visits and recurrent rows separately. A non-singleton needs one initial inference. A disagreement costs 32 additional sampled visits and 32 simulator steps on a grid or 64 steps plus 32 Bernoulli draws on Contracts. Distribution extraction, the known solution and all calculations below are offline.

## Compare the same two actions

Use regret R under the task's optimal continuation after the chosen action. When P and F agree all references play that action. Otherwise evaluate the following references on this fixed pair.

* **O** picks the action with lower true regret. Its regret measures the cost of limiting the choice to the pair.
* **C** ranks expected simulator returns. On a grid each outcome pays its reward plus the discounted frozen critic at the successor, with zero continuation at terminals. Contracts pays zero or `gamma / (1 - gamma)` according to the true contract rate, exactly as in the simulator. There is no critic in this second comparison.
* **M** uses the same returns and replaces the task probabilities with those of the fitted transition model. On Contracts use the fitted payment rate from the second step. Both models agree on the deterministic commitment step.
* **E16** is expected regret of Draw16 over independent simulator draws. Keep the actual seeded Draw16 result alongside it. For an action with at most three possible returns, at most 153 count vectors describe all 16 draws. Weight each vector by its multinomial probability, merge equal reported means and compare the sorted distributions. Keep P on ties for every reference. Also report the change in expected regret from giving exact sample ties to F.

Use the exported binary64 payoffs and probabilities as exact rational inputs. Normalize the probabilities of each law by their sum. For a Bernoulli law use the exact complement of the exported success probability. Compare exact expected returns for M and C. For Draw16 round the exact sum divided by 16 once to binary64, as in the sampled tree. This integrates the stated independent categorical laws. It does not enumerate or assign probabilities to pseudorandom seeds.

## Predeclared test

The primary hypothesis is that the finite sample costs more in expectation than ranking with the imperfect continuation. Compute the following contrasts per root.

```text
sampling      = R(E16) - R(C)
continuation  = R(C)   - R(O)
primary       = sampling - continuation
model         = R(M)   - R(C)
```

Sampling can help when C ranks the worse action higher. The model contrast isolates changing the probabilities in this comparison only. Search proposals still depend on the original model. Check that the sum of the pair restriction, continuation and sampling equals R(E16). On Contracts, continuation must vanish within `1e-9`. Compare E16 with P and F as well. Separately report the difference between seeded and expected regret, strict switches, ties, positive and negative contributions, and the largest root increases. Keep the index of every P/F disagreement, including ties in regret.

Average over all 128 roots in each fit before computing means and standard errors across the 32 fits in each task and block. Require a lower endpoint at two standard errors above zero in **both** blocks of **every** task to describe the primary advantage as consistent. This is a descriptive replication criterion. Keep each task's scale and both blocks separate. Report the range of primary means after leaving out each fit in turn for sensitivity. Keep all fits in the main estimates. No choice of budget, rule or default follows from this diagnostic.

## Reproduce

Run from the repository root. Use `--write-index` on the last command only to regenerate the tables from a complete verified log.

```sh
cargo test --locked --release --example budget draw_distribution_ -- --test-threads=1
python3 -BS docs/performance/budget/menus/draws/test_check.py
cargo test --locked --release --example budget draw_distribution_panel -- --ignored --nocapture --test-threads=1 > target/draws.log
python3 -BS docs/performance/budget/menus/draws/check.py target/draws.log
```
