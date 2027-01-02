# Which Action Changes Affect the Return?

**Keeping more short-search actions had different consequences across tasks.** On Lake, restoring them reduced the mean return in both panels. Other decisions offset that loss. On Cliff a single change in the route around a hazard can dominate the mean. On Contracts all the changes on the second panel restored a short-search decision.

## Replace Groups of Actions

This [follow-up](../../../../../crates/bench/compare/budget/return_plan/effects.md) uses the same 1,536 fits as the [original experiment](../README.md). Both long policies use 128 visits. Starting with ordinary search (A), substitute the learned return plan's actions (MS) in selected states.

- **Restore** returns to the action that ordinary search chose after eight visits.
- **Add** changes an action that ordinary search kept from eight to 128 visits.
- **Replace** chooses a third action, distinct from both ordinary recommendations.

Keep all agreements in place. Evaluate every subset from reset for 512 transitions at discount 0.9. Average each group's marginal effect over all six orders of substitution. Each order can change which later decisions the policy reaches. The three effects sum to the difference in expected return, including interactions. Each cell gives the mean and paired standard error across 256 independent fits, including fits with no change.

| Task and Panel | Restore | Add | Replace | MS − A |
|---|---:|---:|---:|---:|
| [Lake, first](../../../../../crates/bench/measurements/index.md#returns-search-plan) | −0.000804 ± 0.000416 | +0.000900 ± 0.000193 | +0.000170 ± 0.000141 | +0.000266 ± 0.000478 |
| [Lake, second](../../../../../crates/bench/measurements/index.md#returns-search-plan) | −0.001185 ± 0.000378 | +0.001322 ± 0.000294 | +0.000094 ± 0.000071 | +0.000230 ± 0.000480 |
| [Cliff, first](../../../../../crates/bench/measurements/index.md#returns-search-plan) | +0.03208 ± 0.03072 | +0.01109 ± 0.01006 | +0.00006 ± 0.00005 | +0.04323 ± 0.04076 |
| [Cliff, second](../../../../../crates/bench/measurements/index.md#returns-search-plan) | −0.00498 ± 0.00733 | +0.00067 ± 0.00012 | +0.00015 ± 0.00005 | −0.00416 ± 0.00735 |
| [Contracts, first](../../../../../crates/bench/measurements/index.md#returns-search-plan) | +0.03164 ± 0.01692 | −0.00378 ± 0.00417 | +0.00642 ± 0.00642 | +0.03428 ± 0.01856 |
| [Contracts, second](../../../../../crates/bench/measurements/index.md#returns-search-plan) | −0.04502 ± 0.02329 | 0 ± 0 | 0 ± 0 | −0.04502 ± 0.02329 |

## Inspect the Largest Changes

Cliff **31835145** improved under both rules between eight and 128 visits. At 128 visits the fitted plan lost 1.87612 relative to ordinary search. Model A predicted a gain of 0.03050. Pooling A with the samples used for calibration predicted a loss of 0.67145. The true loss from restoring actions averaged 1.87155 across the orders above. On **31834008**, MS gained 10.43584 over A. Both fits remain in the means.

A second calculation uses [state contributions](../../../../../src/rl/mdp/_policy/_comparison.rs). It credits each visit under MS with its change in action value, assuming ordinary search supplies all later actions. On 31835145 state 17 received 0.13498 discounted visits and contributed −1.48906. At that state MS restored right in place of up. Attempting to go right can send the agent down to state 29. Both long policies take left there, which can slip down the cliff. Replacing just one action for every visit would also change how often that state recurs. That intervention has a different meaning from the contribution of the state.

A [regression test](../../../../../crates/bench/compare/budget/return_plan/dynamics.rs) replays 31835145. The true probability of a fall from state 29 going left is one third. A saw zero falls in 16 draws. C saw four in 16. The models disagreed about the effect of an action that both policies kept. Comparing the same policies across models assigns −1.89072 of the −1.90662 error correction to state 29. [Compare this diagnosis across all fits](../dynamics/README.md).

These are retrospective comparisons of frozen policies. The backup also changes which paths receive more visits during search. Neither model offers an independent check of MS because it uses data from both streams.

## Recheck the Archive

`short` and `base` hold the eight- and 128-visit ordinary policies. `other_short` and `other` give the corresponding MS policies. Only two short policies differed, both on the first Contracts panel. Classify all changes against `short`. For each changed state `effects` stores the state index, discounted visits, and state contribution. In each set of eight scores, bits 1, 2 and 4 include restore, add, and replace respectively. `true` uses the task dynamics, `a` the search model and `ac` the pooled model.

```sh
study=crates/bench/compare/budget/return_plan
root=docs/performance/returns/search-plan
python3 -BS "$study/effects.py" "$root" "$root/changes"
```

This verifies legal actions, endpoints, visit bounds, and both sums. To check every individual value, [replay the two Rust panels](../../../../../crates/bench/compare/budget/return_plan/README.md) and append `--replay "$out"` to the final command.
