# Two Samples per Context

**Finite mechanism check.** Freeze these choices before computing the tables. There are no fitted neural models, random seeds, hidden panels, or external measurements. The question is what information a squared score difference keeps or discards. No result selects a production default.

## Model and Observations

Choose the unknown shared slope θ uniformly from −1 and +1 once per history. At every new context the first action has feature x = +1 or −1 with equal probabilities. The second has the opposite feature. The prior puts mass p on the first action and 1 − p on the second. Draw two actions independently with replacement. For each draw observe a fresh reward

```text
R = B + θ x + ε.
```

A context contributes a single pair and never repeats. Its action-independent offset B equals +b or −b with equal probability. The two noises ε are independent sums of two independent fair signs. All choices, contexts, offsets, and noise draws are independent except for the shared θ, features, and B within their indicated groups. Only the two sampled features and their rewards enter regression. A duplicate action consumes both draws.

Use all combinations of p in {1/2, 7/8}, b in {0, 1, 3}, and n in {1, 4, 8} contexts. At evaluation use a new context with new independent orientation and offset. Test the training magnitude with x = ±1 and a new magnitude with x = ±2. Assume the same true linear law for both. This tests transfer of a specified slope to a new input scale. It does not test discovery of that law.

## One Policy Update

Fix λ = ln 2. Deploy the prior multiplied by exp(λ t x) and normalized on its support, where t is the fitted slope. The primary quantity is expected reward minus KL(policy || prior) / λ. Also report expected reward, probability the policy mode hits the best action, and slope mean squared error. Count ties in mode choice at one half after averaging orientations. Do not select settings separately for the secondary quantities.

For each pair let D = (x₁ − x₂) / 2, M = (x₁ + x₂) / 2, Z = (R₁ − R₂) / 2, and W = (R₁ + R₂) / 2. Keep K = sum D², A = sum DZ, and C = sum MW. Use these controls on the same history.

- **Prior** uses t = 0.
- **Pair** regresses differences using t = A / K. Use t = 0 when K is zero. This includes the algebraically equivalent fit with one free intercept for each context.
- **Direct** uses ordinary regression through the origin with t = (A + C) / n.
- **Fixed mixtures** use t = (A + ρ C) / (K + ρ (n − K) + c) with the same zero convention. Cross ρ in {0, 1/10, 1/2, 1} with c in {0, 1}. This includes Pair and Direct. The ρ grid includes the minimum variance linear weight for each offset law. Compare the best single fixed setting across equally weighted cells, chosen by mean primary utility, and the best fixed setting per law, budget, and test magnitude. These use known distributions, so they are optimistic benchmarks. Break ties by smaller ρ and then smaller c.
- **Posterior** knows the entire observation law and the two possible slopes. Update the odds from each complete pair. Deploy with the posterior mean slope. This bounds the expected regularized objective for any rule with the same observations and this prior on θ.
- **Known slope** uses t = θ and sees unavailable information.

## Verification and Decision

Integrate the finite histories using integer binomial counts. Independently enumerate raw paired observations for both slope signs and propagate their probabilities through the history. Check the distribution of sufficient statistics, the single-pair likelihoods, and all policy metrics. Use direct normalized likelihoods and the log-partition identity as separate calculations. Require exact equality of the discrete counts and agreement within 1e−10 on real-valued scores. Use a small direct history enumeration and tests for degeneracy, projection error, and support. No sampling uncertainty is involved.

Stop at this calculation if the pure contrast is equal to free-intercept regression or if a same-information fixed rule dominates it on the aggregate objective. A benefit against regression through the origin alone would justify investigating nuisance offsets. It cannot establish that the policy objective supplies new information. A new experiment would need observable structure outside this exact fixture, an independent development choice of fixed controls, and a reason to expect improvement beyond retaining both channels.
