# What Two Prior Draws Teach a Policy

**Keep the current defaults.** The effect of using duplicate draws depends on the fitting penalty. With a unit penalty, giving duplicates half weight raises mean utility from **0.276689 to 0.334714**. With no penalty, the same change lowers it from **0.263344 to 0.258576**. We selected the best fixed setting on the same 36 cells used to evaluate it. Its optimistic advantage and the exact equivalence of the pure difference fit to regression with a free intercept per context meet the [stopping rule](protocol.md).

## Question and Scope

This is one on-policy step of [REBEL, Algorithm 1](https://proceedings.neurips.cc/paper_files/paper/2024/file/5df1d92b478716877f774b82943477b3-Paper-Conference.pdf#page=3). Each new context supplies just two independent action draws from a known prior p and one fresh noisy reward per draw. Regress the difference of two model corrections against λ times the reward difference. No normalized noisy policy label is needed. At deployment multiply p by the exponential of the correction and normalize. The [derivation](proof.md) gives the exact support condition and counterexamples for limited model capacity, noisy labels, and greedy choice.

The [affine example](../affine/README.md) observes all actions and restricts the predicted policies. The [target regression study](../retarget/margin.rs) considers temporal difference labels, Huber penalties, and a term for absolute value. Here a shared slope t must transfer across contexts that never repeat. The true slope θ is +1 or −1 for the whole history. Rewards have the form B + θ x + noise. The unknown offset B is ±b and common to a pair. The two actions have opposite features of magnitude one during fitting. Evaluation uses fresh contexts at magnitude h of one or two, with the same linear law.

## Which Information Helps?

Each of the 36 cells combines one of two priors, three offset sizes, three history lengths, and two test magnitudes. All cells receive equal weight. Utility is expected reward from sampling the policy minus KL(policy || prior) / ln 2. Hit is the probability that the policy mode selects the higher reward in expectation. Ties count half. The [summary](../../../../measurements/samples.md) (`summary.tsv`) also gives the mean squared slope error. All figures come from summing finite probability distributions.

| Rule | Utility | Reward | Hit |
| --- | ---: | ---: | ---: |
| Prior | 0.000000 | 0.000000 | 0.500000 |
| Pair | 0.263344 | 0.596526 | 0.732396 |
| Direct | 0.238117 | 0.777266 | 0.792396 |
| Half weight without penalty | 0.258576 | 0.792223 | 0.797587 |
| Pair with unit penalty | 0.276689 | 0.469953 | 0.696154 |
| Direct with unit penalty | 0.298145 | 0.677545 | 0.764043 |
| Half weight with unit penalty, best fixed | 0.334714 | 0.648716 | 0.757673 |
| Best fixed rule per cell | 0.378562 | 0.698647 | 0.764160 |
| Posterior with known law | 0.453073 | 0.825290 | 0.805546 |
| Known slope | 0.559992 | 1.016866 | 0.875000 |

The [matrix](../../../../measurements/samples.md) (`matrix.tsv`) encodes fixed settings as `ρ+c`. The multiplier ρ weights duplicate pairs relative to distinct pairs and c adds a penalty to the denominator. Pair is `0+0`, Direct is `1+0`, and the best single setting is `1/2+1`. The choices maximize utility over eight fixed settings with full knowledge of the evaluation distributions. These are optimistic comparisons. No extra observations determine the setting during an individual fit. The posterior bound is specific to utility and uses a known discrete likelihood.

Pair beats Direct in utility in **15 of 36** cells, but in sampled reward in only **4 of 36**. With no offset, Direct scores 0.41131 in utility and Pair scores 0.26334. At b = 3, Direct falls to −0.03504 and the best single fixed rule falls to 0.20743. Pair remains at 0.26334. At that offset and the same unit penalty, half weight wins only one of 12 cells against zero weight, which averages 0.27669. At p = 7/8 the chance of seeing no distinct pair after eight contexts is (25/32)⁸, about 13.88%.

The single fixed rule loses utility relative to the prior in two cells and Direct in seven. Pair stays above the prior in every cell mean. At p = 7/8, b = 3, one pair, and h = 2 the respective utilities are −0.188614, −0.921255, and +0.058506. Even here the single fixed rule returns 0.429848 against 0.227598 for Pair. Charging for policy divergence reverses that comparison. These averages do not bound individual losses. When the two states require different slopes, the [two-state example](proof.md#counterexamples) lowers the expected reward itself from 3.5 to about 1.39 with exact targets.

## Work and Independent Checks

Every fitted rule receives 2n reward observations from n contexts. Pair accumulates a count of distinct pairs and a sum of contrasts. Direct needs a sum and the sample count. The fixed combinations can share those counts and two sums. Each deploys one slope. The posterior control also retains one number but needs the conditional likelihoods of complete pairs. Known slope uses privileged information and Prior consumes no labels.

Only the two sampled corrections enter the training loss. A model that already scores both needs no further forward pass for this loss. A model that emits full logits must also know the corresponding prior odds. Sampling actions from the updated policy still requires a normalization or a sampling procedure. This scalar example measures no neural training times or multi-step control performance.

Run from this directory with standard-library Python 3.11 or later.

```sh
python3 -BS test_contrast.py
python3 -BS report.py
```

The [first calculation](contrast.py) conditions on the count of distinct pairs and uses binomial weights. It multiplies likelihood ratios and evaluates utility via the log partition. The [independent calculation](verify.py) enumerates raw actions, signs, and noise for both true slopes. It propagates integer frequencies and updates the posterior mean directly. It computes the KL penalty from normalized probabilities. The report checks exact counts and score agreement within 1e−10 before checking the stored tables. Passing `--write` regenerates them. There are no external records, validation calls, or hidden tests.

## When the Offset Enters the Slope

The difference fit cancels B exactly and gains no slope information from duplicate draws. Using their average reward requires the product of B and the duplicate feature to have mean zero. In the protocol, the first feature has a fresh fair sign s and the other has sign −s. Even a constant B = 3 independent of s gives zero mean product.

For a counterexample outside the protocol, keep s fair but take B = 3s, p = 7/8, and θ = −1. The marginal offset still averages zero. Conditional on a duplicate and on s, the mean feature is (49 − 1)s / 50. A fit to duplicates alone therefore approaches −1 + 3 × 48/50 = 47/25. With distinct and duplicate probabilities 7/32 and 25/32, half weight approaches (−7 + 25 × (47/25) / 2) / (7 + 25/2) = **11/13**. This has the wrong sign even with arbitrarily long histories and a fixed fitting penalty. The same bias arises with a fixed first feature +1 and constant B = 3. Pure differences recover −1 in both examples.

Opposing features also matter when estimating offset variation. For two distinct features 2 and 0, the half sum of the rewards contains θ as well as B and noise. The [three-action study](../components/README.md) instead centers features under the action prior and uses the reward product. Its short deployment check failed. Even its [limiting advantage](../components/identity.md#what-longer-histories-could-buy) over a common fixed weight decays as 1/n under the specified stationary laws.
