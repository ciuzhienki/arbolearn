# Losing Ancestry in a Particle Planner

**Stop this variant.** Replacing particles by weighted copies lost mean return against every fixed control at all three simulation budgets. Keeping a separate population for each first action prevented extinction. It still lost to keeping the original paths. The distinction matters because keeping an action alive does not remove bias in its value.

## Relation to the Paper

We test a part of [Algorithm 2 of Oren et al.](https://raw.githubusercontent.com/mlresearch/v306/main/assets/oren26a/oren26a.pdf#page=18) in [Twice Sequential Monte Carlo for Tree Search](https://proceedings.mlr.press/v306/oren26a.html). The authors' code [draws parents](https://github.com/joeryjoery/tsmcts/blob/da129a713a02f20cd9f423f54ad202ba3aed1cb4/smz/smc.py#L247-L252), [copies their branch identifiers](https://github.com/joeryjoery/tsmcts/blob/da129a713a02f20cd9f423f54ad202ba3aed1cb4/smz/smc.py#L403-L444), and [resets weights after selection](https://github.com/joeryjoery/tsmcts/blob/da129a713a02f20cd9f423f54ad202ba3aed1cb4/smz/smc.py#L487-L509). Their [outer search](https://github.com/joeryjoery/tsmcts/blob/da129a713a02f20cd9f423f54ad202ba3aed1cb4/smz/sh_smcts.py#L270-L314) runs separate searches from selected successors and halves the active set. Their [policy implementation](https://github.com/joeryjoery/tsmcts/blob/da129a713a02f20cd9f423f54ad202ba3aed1cb4/experiment/offline/impl/smc.py#L274-L304) also uses a different value calculation.

Here initial coverage is fixed, particles share a label within each initial action, and the target continuation is public. The paper assigns a distinct initial identifier to each particle. Global copies parents across these labels. Its loss of a first action occurs inside this simplified search. The result cannot assess the complete algorithm, learned priors, or parallel hardware. The related [open question](../../../../../../docs/open-questions.md#batches-sampled-jointly) cites a separate paper about joint batches. This experiment changes ancestry during the simulation. [Packet routing](../../../../../../src/search/_route/_packet.rs) allocates visits in an existing graph. [Shared tails](../../width/coupling/README.md) reuse a continuation after paths meet.

## Complete Returns

The [prior plan](protocol.md) fixes the tasks and thresholds. Each simulation chooses a contract, takes a route, and draws a settlement. Standard earns five on average. Express earns six on Routing and Weather and four on Strain. The deployed policy independently draws the Express route with probabilities 3/4 and 1/4. If the planner picks Express with probability x and the deployed success rate is p, the mean return is `5(1−x) + 8px`. Failure probability is `x(1−p)`. The settlement used to select the contract never pays the agent.

Each method spends 6n transitions, with n initial paths per contract. Global and Local also draw 2n parent indices. Keep weights the original proposals. Direct simulates the public target. Stratified assigns fixed counts to the two routes and combines their means using the target probabilities. The table gives exact expected return averaged equally over tasks, rounded for display. Each actual deployment adds three transitions.

| Transitions | Global | Local | Keep | Direct | Stratified | Global Loses a Contract |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 12 | 5.27232 | 5.27604 | 5.31250 | 5.30208 | 5.37500 | 15.377% |
| 24 | 5.33826 | 5.34476 | 5.35386 | 5.38232 | 5.47742 | 1.224% |
| 48 | 5.39997 | 5.40056 | 5.42705 | 5.43654 | 5.52482 | .00772% |

The best possible mean is 17/3, leaving at least .1418 of headroom over Stratified. The required .01 gain was attainable in principle. Both candidates missed the mean and single task return checks at every budget. At 24 transitions Global also raised failure on Strain by 1.29 percentage points over Stratified, beyond the one point limit. At 12, Local scored 4.721 against 4.443 on Strain but only 5.555 against 5.875 on Routing. Choosing per task after seeing outcomes would conceal that tradeoff. Local also fixes the number of trials per contract, so its difference from Global mixes extinction and changes in allocation. Matching transition counts leaves runtime open.

## What the Exact Calculation Separates

Let k be the number of H routes among n uniform Express proposals. Scaled weights for H, L, and Standard are 3, 1, and 2. Set D = n + 2k. Global draws its number of Express children from a binomial law with 2n trials and probability D/(2n + D). Among Express children the probability of inheriting H is 3k/D. Each draws a new settlement. Local fixes the number of Express children at n.

- **Missing contracts.** The first two estimates are both h. A surviving contract ends with average `(2h + z)/3` for terminal estimate z. An extinct contract stays at h. Thus the greedy comparison uses h in place of a missing z. At 12 transitions on Strain, adding −10, zero, or +10 to every settlement while holding h at four gave returns of 4.634, 4.680, and 4.654 after removing that shift. Translating h as well restored every choice probability. The first test changes the quality of the early estimates.
- **Bias without extinction.** The H fraction `3k/(n+2k)` is strictly concave in k. At n = 2 its expectation is 5/8, below the target 3/4. Local and Keep therefore underestimate Express settlement by one on Routing and by .5 on Weather even though deployment has the same law on both. The terminal estimates converge to the true means as n grows. The stored averages retain two early estimates, so this convergence concerns the terminal scale and the greedy ranking under a common h.
- **Lost diversity.** At n = 8 Global retains only 62.09% of distinct parents on average despite almost always covering both contracts. A parent with normalized weight w survives m draws with probability `1−(1−w)^m`.

### A Variance Check after Enumeration

Local and Keep have the same conditional mean given k. Let H and L have conditional settlement variances vH and vL and mean difference d. Expanding the variance of a fresh mixture draw and subtracting the variance of the weighted independent payments gives

```text
Var(Local | k) − Var(Keep | k) = k(n−k) (3d² − 6vH + 2vL) / (n D²).
```

For interior counts, Local can reduce variance only if `6vH > 3d² + 2vL`. The bracket equals 192 on Routing, 36 on Weather, and −28 on Strain. At n = 2 the exact changes in mean squared error of the estimated contract gap were +3, +.5625, and −.4375. Giving extra trials to a variable H route can help. This diagnostic alone cannot establish an advantage in deployed return.

## Reproduction

Run from the repository root using standard library Python 3.11 or later. No archive, network, training, or random seeds are needed. The [tests](test_particles.py) enumerate four named parents, each possible child assignment, every subsequent settlement, and fresh deployment. They also check the plan digest and the variance identity. The [screen](screen.py) reports every task and budget using exact rational probabilities.

```sh
d=crates/bench/compare/compute/transfer/particles
python3 -BS "$d/test_particles.py"
python3 -BS "$d/screen.py"
```
