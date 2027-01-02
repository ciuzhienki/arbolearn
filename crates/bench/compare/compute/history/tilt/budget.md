# What Another State Buys

## Variance at Equal Return Counts

Write μ₊ and μ₋ for the two action means at a state. Define d = μ₊ − μ₋, b = (μ₊ + μ₋)/2, V = Var(d), and S = E[σ₊² + σ₋²], where each σ² is the conditional variance of one return. Within a task the states are independent. Returns are conditionally independent given the state and actions. Changing their coupling changes this analysis.

For N calls compare three unbiased estimates of the average gap. They all use one evidence sum and a count. Use A equal to +1 or −1 with probability 1/2 each. The number on the left in the following table is N times the variance of the estimated average gap.

| Estimate | Scaled Variance | Draws per State |
| --- | ---: | ---: |
| One, `2A(R − 1/2)` | V + 4E[(b − 1/2)²] + 2S | 1 |
| Balanced difference of action means | 2mV + 2S | 2m |
| Independent, `(A − A′)(R − R′)` | 2V + 2E[d²] + 4S | 2 |

For One, the difference from d is `2A(b − 1/2) + 2A(R − μ_A)`. The second term has zero mean conditional on state and action. A known state-specific baseline b would remove the first term, but it generally requires extra information. Balanced m uses a conditional variance of `(σ₊² + σ₋²)/m` at N/(2m) independent states. Repeating each action more than once cannot improve this variance comparison. For Independent draw both actions independently at the same state and let each outcome be the baseline of the other. The difference of signs vanishes with probability 1/2. Otherwise the conditional second moment given opposite actions equals `4(d² + σ₊² + σ₋²)`. The law of total variance gives the third row.

Pair is Balanced with m = 1. Its variance is lower than One's exactly when `V < 4E[(b − 1/2)²]`. Independent cannot have smaller variance than Pair here. These comparisons concern an **unbiased gap estimate** under independent returns. They do not assert a universal ranking of finite-sample classification errors. If reaching each state consumes c additional return-equivalent calls, a continuous approximation to the budget-adjusted variance of Balanced is `(c + 2m)(V + S/m)`. For c, V, and S positive the unconstrained minimizing m is `sqrt(cS/(2V))`. A costly reset can therefore justify replication.

## A Decision Bound

Condition on one orientation θ drawn fairly for the whole problem. No score uses θ, a hidden state type, or a simulated observation from the new deployment state. Revealing the signal from a training action can be useful even though no full state reappears.

In Contrast, one return and its action identify the hidden sign of d at the sampled state. All other outcomes there are determined. Even an adaptive procedure with N calls, arbitrary internal memory, and knowledge of the two task laws can obtain at most N independent signs. Given N such signs one can simulate that procedure by consuming a fresh sign only at its first visit to a state. Therefore access to N signs upper bounds its attainable accuracy. If k are positive, the likelihood ratio of θ = +1 to θ = −1 is `3^(2k − N)`. Majority with a fair tie is optimal under the stated prior. One achieves that bound. Its conditional accuracy when θ = +1 is

```text
P[Binomial(N, 3/4) > N/2] + P[Binomial(N, 3/4) = N/2]/2.
```

In Offset, one observation of each action on a common state reveals d = θ/4 exactly. Pair therefore attains accuracy one with two calls. This is an upper bound on the performance of any decision rule. It makes no claim that those two calls are necessary if the rule also knows the exact possible reward values. One itself succeeds when the number of favorable action and offset combinations exceeds N/4, splitting ties. That count is binomial with probability 1/2 for θ = +1.

For both tasks the best common action has expected return 5/8 and the other 3/8. Averaging over the prior, greedy regret relative to the best common action equals one quarter of the decision error rate. In Contrast, an oracle told the new state's sign could do better. That information is unavailable to every learner here.

## Accounting

All rules in the [budget table](../../../../measurements/samples.md) (`decisions.tsv`) use one additive statistic. For evidence D in [−1, 1], the target `((1 + D)/2, (1 − D)/2)` gives the same pooled greedy decision as its sum. Independent can reach magnitude two. Divide its evidence by two before using that formula. For product weights the equivalent statistic is the difference between the two weights. No per-state normalizer is required. The arithmetic applies whether one fits the exact common head or takes one positive gradient step from its uniform logits. Inference reads one stored decision. No observation is reused as a new stochastic return.

Independent fresh states cost N resets for One and N/(2m) resets for Balanced. The stated decision comparison charges only outcome queries. There is no trainable encoder, separate value model, validation sweep, or rollout beyond that single outcome. If a full neural head had to be evaluated once per sampled state, One could need 2m times as many evaluations. A real implementation must account for those calls before preferring wider state coverage.
