# Sampling an Improvement with a Hard Limit on Predictions

**Stage.** Mechanism, with analytic instances. Freeze the claims and controls here before computing the table. No positions, learned values, random panels, or tuning enter this check. It cannot select a default or support an estimate of speed.

## Question

At a decision with a prior sampler, can a single batch of independent bounded rollouts produce a useful training target without listing actions, normalizing scores across the whole support, or committing to a search tree? The comparator is the forward relative entropy policy on the **mean** return of each action. It uses the returns of a fixed continuation. It can differ from an improvement applied recursively below the root.

Use returns in [0, 1]. Let p be the proposal and q its vector of conditional means. The target weights are proportional to `p(a) exp(λ q(a))`. In the actual sampler use only proposals, independent exploratory randomness, and observed returns. The exact control may read all the means.

## Frozen Claims

1. Generate actions from p and independent Poisson lengths of mean λ. Each attempt uses one action and as many independent continuations as its length. Retain it if a fresh uniform ticket passes for each return. A zero length succeeds. Without a cap, the first retained action has the target law.
2. In one batch, pack whole attempts in generation order up to B continuations. Stop before the first attempt that does not fit, or at the first zero length. Return the first success or an independent action from p. The total variation distance to the unlimited output is at most the chance of falling back. The observation order and precommitted order can differ.
3. For every upper set of action means, the output mass never decreases as B grows. It lies between the prior and the unlimited target. Stopping each rejection on its first failed ticket can only improve this ordering at a fixed cap, provided the scheduler uses the freed capacity for later attempts in order. This sequential comparison has different dependencies.
4. Applying an exponential weight to a single sampled return can favor a lower mean. Using the product of conditional ticket probabilities, followed by an ordered reduction, produces the same mean target as accepting tickets. Check both claims independently.

## Calculations

Use λ in {2, 8, 16} and B in {0, 2, 8, 32, 128}. In each two-action example the first slot is worse. D means a deterministic return, B means a Bernoulli return with that mean. Equal means are a separate check for spurious preferences.

| Case | Prior on Second | First | Second |
| --- | ---: | ---: | ---: |
| Even | 1/2 | B 1/4 | B 3/4 |
| Rare | 1/64 | B 3/8 | B 7/8 |
| Low | 1/2 | B 1/16 | B 3/16 |
| Noise | 1/2 | B 3/8 | D 1/2 |
| Tied | 1/2 | B 1/2 | D 1/2 |

Compare no search, the target, a fixed split of B/2 estimates per action, a direct exponential race on one return per proposal, one batch of products, and sequential rejection. The fixed split knows the entire action set. At zero budget it uses the prior. Also check the exact label expectation with three or more actions, action duplication, and arbitrary finite length laws on small rational examples. Use a uniform continuous action with mean equal to its coordinate as a check outside finite support.

Report expected return, regret to the best action, best-action probability, total variation of the **mean** policy to the reference, and severe losses (gap at least 1/2). Separate charged capacity, useful calls, and fallback probability. A policy that puts more mass on the best move than the reference can have better return and worse target fidelity. Estimator variance, realized training quality, kernel efficiency, and wall time need additional measurements.

## Criteria and Corrections

Retain the mechanism if all analytic claims survive independent small examples and at least one noisy case improves both expected return and policy fidelity over the one-return race. Treat a larger fixed-split gain as a reason to test the sampler only where enumerating actions is expensive. Report failures at all inverse temperatures. An arithmetic mismatch allows one corrected calculation on these public cases. A failed claim needs a new statement with its counterexample retained. No blind data are consumed.
