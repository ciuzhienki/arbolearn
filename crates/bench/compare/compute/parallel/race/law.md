# A Bounded Batch for a Relative Entropy Update

Let the prior p be any probability law. A proposal a has an unknown mean q(a) in [0, 1]. Each continuation at a has that mean and lies in [0, 1]. Use independent draws conditional on the proposed actions. Return scaling must use valid bounds fixed before generating the batch. The goal is the forward KL policy of the **expected** return. For rate λ > 0 its density relative to p is proportional to exp(λq). The entropy penalty is 1/λ. At λ = 0 the policy is p.

## From a Race to a Batch

The [basic exponential Bernoulli race, Algorithm 2](https://arxiv.org/pdf/1703.04143#page=6) supplies the starting point. Use p in place of a uniform proposal. One attempt draws a and an independent K with probabilities uₖ. Each of its K independent returns R passes a fresh uniform ticket with probability R. Accept a when all K tickets pass. This includes K = 0. Given a, acceptance has probability

```text
G(q(a)) = Σₖ uₖ q(a)ᵏ.
```

For Poisson K with mean λ this is exp(λ(q(a) − 1)). The first success among independent attempts has the requested law. Its mean number of attempts is 1/Z where Z = Eₚ G(q). The mean number of returns when evaluating complete attempts is λ/Z. This can be enormous. Other length laws give other updates. The faster construction in the same paper uses additional operations and has a different cost analysis.

Do not replace this by a single test with probability exp(λ(R − 1)). Its expectation depends on more than q. For λ = 8 and equal priors, a Bernoulli return with mean 3/8 competes with a constant 1/2. The former passes with probability greater than 3/8. The latter passes with probability exp(−4), so the update favors the worse action.

**Generation.** Draw attempts in advance, reserving contiguous groups of K rows. Stop before an overrun or immediately after a zero. The zero always succeeds. At most B + 1 lengths suffice with B rows, including a possible zero when no row remains. Read only the needed prefix. B + 1 parallel lengths, a prefix sum, and a reduction for the earliest stopping index also work. Charge wasted draws. Each nonempty group evaluates independent continuations of one action. No observation influences the next proposal.

**Improvement.** Given all the returns, let wⱼ be the product within group j. The conditional weight of group j in the output is

```text
wⱼ ∏ᵢ<ⱼ (1 − wᵢ).
```

The residual product multiplies p. These weights sum to one by telescoping. A segmented product and an exclusive prefix product suffice. A training loss linear in the target can use these weights directly. Add the prior component analytically or with a new prior sample. A nonlinear loss of the averaged target can differ. A single draw using [the sparse weights](batch.py) has the ticket sampler's law. Repeated labels need no lookup table unless the consumer requests their aggregate. One model batch here presumes a batched rollout service. A rollout can itself require many sequential transitions and predictions.

## Effect of a Hard Limit

Couple the capped and unlimited procedures with the same ordered attempts, including tickets. Let T be the number of returns through the first success. When T ≤ B, the outputs agree. Otherwise the capped implementation uses a fresh draw from p. Thus total variation of the two output laws is at most P(T > B). This is a bound on the mean policy. It does not certify an individual sparse target. A single conditional fallback coefficient has expectation P(T > B).

To compute the law, let mₖ = Eₚ qᵏ, including m₀ = 1. Let fₖ be the probability that one attempt fails at cost k. Complete evaluation and stopping at the first failed ticket give different probabilities.

```text
complete     fₖ = uₖ (1 − mₖ)
first fail   fₖ = P(K ≥ k) (mₖ₋₁ − mₖ)         for k ≥ 1
```

Each failure costs at least one return. The probability of reaching an attempt after exactly n returns of failures is h₀ = 1 and hₙ = Σₖ₌₁...ₙ fₖ hₙ₋ₖ for n > 0. Set H(b) = Σₙ₌₀...ᵇ hₙ, zero for negative b. The first success of length k must begin within B − k returns. Consequently the output density and fallback probability are

```text
g_B(q) = δ_B + Σₖ₌₀...ᴮ uₖ H(B − k) qᵏ
δ_B    = 1 − Σₖ₌₀...ᴮ uₖ H(B − k) mₖ.
```

The [offline recurrence](law.py) uses q only for verification. In the eager batch T counts complete attempts through the first success, including the successful group. Actual generated work also includes later speculative groups that fit. To compute its expectation, replace fₖ with uₖ for k > 0 in the recurrence for H. Multiply each resulting coefficient by k and sum. First-failure execution spends min(T, B). Sum its survival probabilities over limits 0 through B − 1. Both procedures may reserve the full B. The action comparison counts proposal generation separately. Time depends on the implementation.

For the batch, the planning version of H at B counts length draws, including the zero or overrun. Each fitting length, including zero, costs a proposal. Draw one more with probability equal to the fallback mass. For the sequential rule use H(B) for length draws. An attempt starting at exactly B costs no proposal if its length is positive. Subtract `(H(B) − H(B−1))(1 − u₀)` from the length count and add the fallback mass. Here H(−1) = 0. These costs correspond to drawing one final action. For a [conditional label](dispersion.md), allocating any positive weight to the prior may itself require a fresh proposal.

## Ordering and Limits

For any bounded function v that never falls as q increases the change from the prior expectation is

```text
Σₖ₌₀...ᴮ uₖ H(B − k) Covₚ(v(q), qᵏ).
```

Each covariance is nonnegative. Twice the covariance equals the mean product of differences on two independent draws, whose signs agree. No coefficient decreases as B grows. For the same infinite sequence of attempted actions, lengths, returns, and tickets, stopping at the first failed ticket reaches each subsequent attempt at no greater cost. Its H is therefore at least as large. If Z > 0, both limits give the same unlimited update. This proves the ordering for expected return and for the mass of every upper interval of action means. The ordering says nothing about a policy chosen by taking the largest weight in one packet.

The law has an additional restriction. For a fixed bound B on the **total** number of Bernoulli observations, every output event has probability polynomial of degree at most B in the unknown means. Condition on the auxiliary randomness, complete unused positions by summing both outcomes, and sum over observation transcripts. The coefficients can then be averaged over the auxiliary randomness. With two positive priors, one fixed mean and λ > 0, the target probability is a logistic function of the other mean. Its power series has infinitely many nonzero terms. A universally exact capped sampler is therefore impossible under that access model.

The proof needs an ordered limit. For example, drawing two attempts of lengths zero or one with equal chances and keeping the shortest one before evaluation reduces the probability of length one from 1/2 to 1/4. An unbounded race of these winners has weight 3/4 + q/4 in place of 1/2 + q/2. Completion order can also correlate directly with outcomes. Do not let the fastest action win.

For deeper improvement each sampled continuation must have the appropriate conditional mean. With independent recursive calls, an uncapped inner sampler can supply that mean for a finite horizon. Costs multiply, and the correct return range changes with depth. Reusing one continuation for K slots changes qᵏ to E[Rᵏ]. For a shared binary return, acceptance becomes exp(−λ) + (1 − exp(−λ))q, exactly the Single formula. A common environment seed can couple slots even with separate calls. Capping or biasing an inner calculation can even reverse two true action rankings. None of the single-step guarantees covers such a change.
