# How Much of a Reward Level Should a Learner Keep?

**The mechanism passes its development check. The short policy fails.** After 16 past pairs, the estimated weight removes 75.2% of the possible reduction in the next update's local variance on Source and 64.0% on Shift. Yet after training on just three pairs the policy loses mean regularized utility to a strong fixed rule in both populations. Even keeping the cold weight unchanged beats adaptation in all four three-pair cells. Keep the current defaults.

These are exact finite probability sums under the [development protocol](protocol.md). No protected panel, neural fit, or external records enter the calculation.

## The Rule

The [two-action counterexample](../contrast/README.md#when-the-offset-enters-the-slope) shows how a correlation between the offset and the feature orientation can reverse the fitted slope. Each state here supplies two independent draws from a three-action prior and one reward per draw. Features have mean zero under the prior. Within a history, states share a slope. An unknown state offset moves both rewards together. Fit a single slope using the difference of the observations and a weighted term for their average level. Unlike the [binary example](../contrast/README.md), different actions can contribute to both terms.

History starts two accumulators V and T at 1/2. Before seeing the next pair it gives the average term weight V / (V + max(0, T)). After using the pair it adds the product of its rewards to T. If the same action occurred twice, it adds the squared half difference of the rewards divided by the sampled action probability to V. Earlier pairs keep their weights.

The [identities and counterexamples](identity.md) explain how these terms measure noise and common variation. The state feature mean and sampled probabilities must be available. For these priors the means follow from the three known features and masses. Computing a mean from scratch would require one pass over the available actions per state. Correlated rewards or unknown feature means change the interpretation.

## Deployed Policy

Each fit uses 2n reward observations across n distinct states. At a fresh state, multiply each prior mass by two raised to the fitted slope times its feature, then normalize. Utility is expected sampled reward less KL(policy || prior) divided by ln 2. Hit is the probability the mode selects the best action with uniform tie resolution. Average over the two possible true slopes, both feature orientations, and the two offset sizes in each population.

Use the same [source settings](../../../../measurements/samples.md) (`selected.tsv`) on Shift. The slope is fitted again from Shift observations. The feature vector, prior, noise size, and offset alternatives change together. Transfer concerns the procedure and tuning. These laws cannot establish that a fitted model can transfer its predictions to a different reward function.

| Three Pairs | Source Utility | Shift Utility | Source Reward | Shift Reward |
| --- | ---: | ---: | ---: | ---: |
| History | 0.389738 | 0.521925 | 0.747845 | 1.045863 |
| Source choice | 0.399105 | 0.550514 | 0.722558 | 1.043793 |
| Best fixed within population | 0.399105 | 0.555983 | 0.722558 | 1.006220 |
| Posterior with known law | 0.477366 | 0.752256 | 0.895518 | 1.322307 |
| Known slope | 0.488640 | 0.752658 | 0.916667 | 1.323013 |

History improves mean sampled reward by 0.02529 on Source and 0.00207 on Shift. Charging for divergence reverses both gains. On Shift even the exact Gibbs optimum has hit rate 0.5. Its mode often prefers a high-prior action. The posterior control knows the discrete likelihood, so a few observations can sometimes rule out one slope exactly. It bounds expected utility under this law.

The [matrix](../../../../measurements/samples.md) (`matrix.tsv`) encodes fixed rules as `ρ+c` for weight and penalty. Each row aggregates an entire distribution of histories. The source choice maximizes mean utility among 28 fixed settings. It is `1/5+1/2` at every length. The flags mark that choice, the best common choice within the population and length, and the best choice at a specific offset and length. These last two comparisons use the corresponding evaluation laws directly.

| Three Pairs | Pair Only | Direct | Cold Weight | History | Source Choice | Best per Cell |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Source, b = 0 | 0.32653 | 0.44157 | 0.43468 | 0.43310 | 0.41650 | 0.44157 |
| Source, b = 2 | 0.32653 | 0.26607 | 0.34701 | 0.34638 | 0.38171 | 0.38522 |
| Shift, b = 0 | 0.40054 | 0.63030 | 0.62057 | 0.61182 | 0.58531 | 0.63052 |
| Shift, b = 3 | 0.40054 | 0.37627 | 0.47495 | 0.43203 | 0.51572 | 0.52312 |

These entries are mean utilities. Pair Only and Direct use zero penalty. Cold Weight keeps the initial `1/2+1/2` throughout. The worst changes against the source choice are −0.03534 and −0.08369. Both cross the preset loss threshold of 0.025. These are losses in cell means. They say nothing about the frequency of severe individual losses.

## A Local Improvement With a Limited Payoff

The [local diagnostic](../../../../measurements/samples.md) (`local.tsv`) measures the variance of a fresh estimating equation at the true slope divided by its squared expected derivative. Lower values are better. Knowing the offset size gives a different optimal constant in each regime. The reduction available is the gap from the best single constant over both sizes to this regime-specific control.

| Population | History after 2 | History after 16 | Best Single Constant | Known Offset Size |
| --- | ---: | ---: | ---: | ---: |
| Source | 0.584438 | 0.488730 | 0.555556 | 0.466667 |
| Shift | 1.351745 | 1.129722 | 1.223529 | 1.076923 |

Both [mechanism checks](../../../../measurements/samples.md) (`decision.tsv`) exceed the 25% threshold at 16. At two past pairs both local comparisons still favor a fixed setting. A weight learned late leaves the influence of early pairs intact. We did not evaluate the deployed policy at 16.

The [subsequent derivation](identity.md#what-longer-histories-could-buy) assumes the bounded stationary laws above, independent states conditional on the slope and offset size, features centered under the prior, and a constant positive fitting penalty. Compare History with the best single constant weight for the limiting criterion within each population. Averaging equally over its two offset sizes, n times the expected utility gain tends to 0.030501 on Source and 0.054033 on Shift. The [exact checks](test_identity.py) verify the curvature and variance factors in these limits. They do not locate a finite crossing time or establish an advantage in each regime. The [varying-scale example](identity.md#extension-after-the-development-calculation) shows why states with different feature variances need additional information.

**Stop at this screen.** The short policy failed, and the eventual mean advantage in these populations decays as 1/n. This evidence gives little reason to extend training on the same laws.

## Reproduction and Cost

History stores two extra scalars beyond the two regression sums. It adds one division per weight and an inverse probability correction on duplicate draws. All fitted policies use the same three scores and one normalization per decision. No validation reward or extra model call is needed. The source selection evaluates 28 controls at three lengths and two offset sizes, sharing observations. History has no selected setting. These are counts for a scalar mathematical example. There are no production latency claims.

From this directory use standard-library Python 3.11 or later.

```sh
sha256sum -c source.sha256
python3 -BS test_components.py
python3 -BS test_identity.py
python3 -BS report.py
```

[The primary calculation](components.py) groups unordered pairs by symmetry and propagates integer counts and exact rational slopes. [The second calculation](audit.py) reconstructs the actions and both signed reward laws. It checks sign symmetry, fits the same rule by combining direct and centered regressions, updates the posterior mean, and computes KL from probabilities. For the longer diagnostic it encodes the two moments in one integer and independently measures both squared noise and curvature from individual draws. The checks require exact discrete counts and score agreement within 1e−10.

The report verifies the protocol and [frozen source choices](selected.sha256) before calculating Shift. To reproduce the original order, run `python3 -BS report.py --source`, verify `sha256sum -c selected.sha256`, and run `python3 -BS report.py --write`. The [identity tests](test_identity.py) accompany the later derivation and are separate from the initial source lock.
