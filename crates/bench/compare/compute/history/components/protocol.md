# Learning a Weight from Past Pairs

**Development only.** Freeze this design before computing any result. This is a deterministic continuation of the [two-draw study](../contrast/README.md). There are no random seeds, validation rewards, protected panels, or claims of independent confirmation.

## Question

Can two moments of previously purchased observations estimate how much information to keep in the absolute levels of the next two rewards? Compare a single rule with strong fixed weights on two asymmetric three-action laws. Separate its effect on an actual deployed policy from its effect on a single estimating equation at the true slope.

## Information and Populations

For one history choose a fixed unknown slope θ uniformly from −1 and +1. Each fresh state independently flips the sign of all three listed features with probability one half. The action prior stays fixed. Sample two actions independently with replacement and observe

```text
Rᵢ = B + θ xᵢ + εᵢ.
```

The state offset B is +b or −b with equal probability. Each noise ε is +s or −s with equal probability. Each state has a new B and two fresh independent noises. All signs, states, and action draws are independent except for the shared state and history terms. A history uses a single b. The policy sees action identities, features centered under the prior, probabilities of the sampled actions, and both rewards. Every control has the same access to the prior and features. The learner sees neither the offset nor the true slope.

| Population | Features | Prior | Noise | Offset |
| --- | --- | --- | ---: | --- |
| Source | −1, 0, 2 | 1/2, 1/4, 1/4 | 1 | 0 or 2 |
| Shift | −2, 1, 2 | 3/8, 1/2, 1/8 | 2 | 0 or 3 |

Use each offset equally within each population. The two feature lists center exactly without additional labels. Every fit uses new states under its own population. Transfer the procedure and any selected fixed settings to Shift, refitting the slope on that population. This stresses a joint change in features, prior, noise, and offsets. It cannot isolate those effects.

## Rules and Costs

Set D = (x₁ − x₂)/2, M = (x₁ + x₂)/2, Z = (R₁ − R₂)/2, and W = (R₁ + R₂)/2. Start a numerator L and a denominator H at zero. For each pair use its predetermined weight ρ to add DZ + ρ MW to L and D² + ρ M² to H. Deploy t = L / (H + c), or zero for denominator zero. Deploy the policy proportional to the prior times exp(λ t x) with λ = ln 2 on a new state.

- **History** starts V = T = 1/2 and c = 1/2. Before drawing each pair set ρ = V / (V + max(0, T)). Only after updating L and H, add Z² / p(a₁) to V if the actions match and add R₁ R₂ to T on every pair. Keep T signed. Leave the original weight of each earlier observation unchanged.
- **Fixed** crosses ρ in {0, 1/9, 2/11, 1/5, 4/13, 1/2, 1} with c in {0, 1/2, 1, 2}. The grid includes pure differences, direct regression, the matched cold start, and the variance weights for both known and mixed offset laws. Use the best source average separately at each training length. Also record the best setting over all source lengths, the best common setting per population and length, and the best fixed setting per individual cell. Select only by primary utility, with ties going to smaller ρ and then smaller c. The development calculations give fixed controls extra information. History has no fitted settings.
- **Posterior** knows the complete observation law including b and both possible slopes. Use both sampled rewards and features to compute the posterior mean of θ. This bounds expected regularized utility for any learner using those observations under that law.
- **Known** takes the true θ. **Prior** uses t = 0. Both need no fitted slope.

All ordinary fits receive 2n rewards. History stores two more scalars than a fixed rule. Charge the sampled probabilities and any work to center features. All rules emit a policy over three actions.

## Exact Checks and Stopping Conditions

Use n in {1, 2, 3} states. Integrate the complete ordered histories. Score mean reward minus KL(policy || prior) / λ as the primary quantity. Also report sampled reward, hit rate of the policy mode with uniform resolution of ties, and slope mean squared error. Average over new states, both true signs, and history probabilities. Record each offset and length separately. Freeze the source settings before scoring Shift.

As a separate mechanism diagnostic, integrate the distribution of the two past moments after m in {0, 1, 2, 4, 8, 16} states. For a fresh pair at the true slope, calculate the conditional variance of its estimating equation divided by its squared expected derivative. Compare History with its cold start, the analytically best single constant over the two offset sizes in each population, and the best constant with the true offset size supplied. Report both offset laws and their mean. This is a local variance criterion. It does not estimate the mean squared error or utility of an actual fit after 16 states.

Check integer probability masses exactly. Use a second calculation of the history rule from raw draws, the posterior, and the moment distributions. Check real-valued metrics within 1e−10. There is no sampling uncertainty.

The mechanism merits a longer test if at m = 16 the diagnostic improves on the best single constant for each population by at least one quarter of the available reduction from knowing b. The short-policy comparison supports deployment research only if History also improves average utility over the source choice at n = 3 in both populations with no individual n = 3 loss greater than 0.025 against that choice. These are development thresholds. Report both gates separately. Failure gives no authority to tune or run new panels.
