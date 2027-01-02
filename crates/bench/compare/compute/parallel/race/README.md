# One Batch for a Policy Update

**Continue the separation of proposal generation and policy improvement. Defer this sampler for concentrated policies.** A prior sampler and bounded independent returns suffice to generate a sparse target. No action list or explicit tree is needed. Strong concentration can make nearly every packet fall back to the prior. When both actions can be evaluated directly, splitting the budget between them usually gives a closer mean policy.

## What the Batch Computes

[Generate](batch.py) a sequence of proposals, each with a random number of continuations. Assign the rows before running a model. Multiply the returns of each proposal and use a prefix product to compute the probability it would be the first success. The leftover mass belongs to the prior. Repeated proposals use fresh observations. Keep proposal order even if predictions arrive out of order.

The [derivation](law.md) connects this calculation to the exponential Bernoulli race. With independent returns in [0, 1] and no cap it samples a policy with weights proportional to the prior times exp(λq), where q is the mean return. For a finite cap the law changes. For every threshold, the chance of choosing an action above that mean can only rise with the cap and cannot exceed its uncapped value. This result concerns sampling from the target. It does not apply to selecting the largest entry of an individual packet.

[Reverse KL](../reciprocal/README.md) requires a different sampler. [Choosing parents](../resampling/README.md) for several slots also raises a separate question of dependence. The [finite graph solver](../factor/README.md) can list every score on its support and compute the policy directly.

## Results

These are [analytic examples](protocol.md). Mean probability of choosing the second action at B = 32 is shown below. It is better in every example except Tied, where only target fidelity matters. Each comparison has 32 return slots. Split uses 16 per action and applies the exact update to the two sample means. Single makes one exponential test per proposal with the observed return. Short stops each attempt on the first failed ticket and can spend the saved rows on new proposals. It may need sequential access.

| Case | Rate | Target | Split | Single | Batch | Short | Batch Fallback |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Even | 2 | 0.73106 | 0.72697 | 0.69040 | 0.73063 | 0.73106 | 0.16% |
| Even | 8 | 0.98201 | 0.96480 | 0.74983 | 0.61400 | 0.79001 | 76.25% |
| Rare | 8 | 0.46428 | 0.47444 | 0.03570 | 0.03594 | 0.09898 | 95.14% |
| Rare | 16 | 0.97930 | 0.90304 | 0.03571 | 0.01917 | 0.04013 | 99.63% |
| Low | 8 | 0.73106 | 0.70057 | 0.74589 | 0.50103 | 0.50635 | 99.54% |
| Noise | 2 | 0.56218 | 0.56134 | 0.44459 | 0.56165 | 0.56217 | 0.73% |
| Noise | 8 | 0.73106 | 0.69889 | 0.04695 | 0.51143 | 0.54362 | 94.93% |
| Tied | 8 | 0.50000 | 0.50000 | 0.03536 | 0.50000 | 0.50000 | 92.73% |

- **Noise.** At λ = 2 the expected return rises from about 0.431 with Single to 0.445 with Batch. It exceeds the prior value 0.4375. The mean probability error falls from about 0.118 to 0.00052. This passes the mechanism criterion.
- **Rare.** With λ = 16 the better action has prior 1/64. Even 128 rows leave a 98.35% fallback probability. Since the gap is 1/2, the severe loss rate is about 96.85% with Batch and 3.75% with Split. This rules out a practical replacement in this small action set.
- **All positive budgets.** Among the 60 cases, Batch has smaller total variation than Single in 35 and larger in 25. On the 48 cases with different means these counts become 23 and 25. The other 12 cases test a preference for noisy returns at a tie. Against Split the counts across all 60 are 8 and 40, with 12 ties. Batch has higher expected return than Single in 20 of the 48 and lower in 28. Against Split it wins 5 and loses 43. Use a tolerance of 10⁻¹⁰ for these descriptive counts. The same inputs at different budgets are dependent.
- **Continuum.** Propose x uniformly on [0, 1] with mean return x. At B = 32 and λ = 2, the target, Batch, and Short have means 0.65652, 0.65631, and 0.65652. At λ = 16 these become 0.93750, 0.54306, and 0.66840. Batch reserves 32 rows and uses 23.71 on average in the latter case. Short consumes 27.88 on average. Early rejection can make room for many more attempts while spending more rows than a partially filled packet.

## Training Labels and Paid Work

The [second calculation](dispersion.md) measures the error of one packet. The target is the probability of action two. These root mean square errors include a fresh sample whenever a residual prior must be represented. Each packet has 32 prediction slots.

| Case | Rate | Split | Single | Batch | Short | Batch with Known Prior |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Noise | 2 | 0.0589 | 0.3436 | 0.4084 | 0.4961 | 0.4076 |
| Noise | 8 | 0.1830 | 0.6865 | 0.5318 | 0.5322 | 0.2302 |
| Rare | 8 | 0.2322 | 0.4670 | 0.4670 | 0.4718 | 0.4511 |
| Tied | 8 | 0.2091 | 0.4666 | 0.4844 | 0.5000 | 0.1011 |

On Noise at rate 2 the mean probability misses by only 0.00052. The standard deviation across packets is 0.408. An accurate mean can hide very noisy labels. With a sampled residual, Batch reduces this error relative to Single in only 13 of 60 cases, and to Split in one. Allowing all methods the exact residual changes the counts to 41 and 16. [Fixed proposals](../proposals/README.md) compare against methods without access to the complete action set. [Repeating continuations](../replicas/README.md) exposes a different tradeoff with coverage.

**A reserved row may be unused.** In Even at rate 2 and B = 32, generation issues 12.579 predictions on average. Only 4.810 belong to the prefix through the first successful group or exhaustion. The other 7.768 are speculative. Physical padding could still consume all 32 slots. Split always issues 32. The [action matrix](compare.py) records both counts plus length and proposal draws.

**Label cost can differ from action cost.** Let F be the product of the rejection probabilities. Drawing one action needs a fresh proposal with probability E[F]. A sparse training target with a sampled prior needs it whenever F is positive. On Noise at rate 2 these probabilities are 0.00725 and 0.04060. The [label matrix](dispersion.py) records this difference. Short delivers one label with variance q(1−q) when sampling the prior and choosing the second action with marginal probability q. Batch and Single integrate acceptance tickets. Differences in label error mix scheduling with this choice of estimator. These errors say nothing about fitted policies or actual hardware cost.

## Reproduce

Use Python 3.11 or newer. The matrices print to standard output. No recorded data are needed.

```sh
d=crates/bench/compare/compute/parallel/race
python3 -BS -m unittest discover -s "$d"
python3 -BS "$d/compare.py"
python3 -BS "$d/compare.py" --continuous
python3 -BS "$d/dispersion.py"
```

The [tests](test_race.py) enumerate both schedulers on finite length laws with rational masses. The first development version calculated the fallback from successes on the first attempt only. For lengths with masses (1/2, 1/3, 1/6), one return and the three-action fixture, this gave 1/3 in place of 1/4. The [corrected calculation](law.py) includes every reachable successful attempt. The correction preceded the table. The original protocol digest was `e3d3a9ce291ef14a3ec74eb9616a1def077e3bd837be623d87c587e6410ce886`. To recover those bytes, replace `never decreases as B grows` by `is nondecreasing in B` in the third claim and `Applying an exponential weight to` by `Exponentiating` in the fourth. These two wording changes followed enumeration.

The [second plan](dispersion.md) had digest `ed1b2b38d0be21a021eee3bedd489b2e5c3058ece19008a95e1fa312612256b8`. Its one copy edit replaced `For Short, tickets determine the schedule and the sampler outputs one label.` with `Short uses the tickets to choose the schedule. It outputs one label.` The extra count of positive residuals followed independent review.
