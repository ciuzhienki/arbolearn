# Conditions and Counterexamples

All projections below use detached labels and squared regression. A common small rescaling puts any bounded finite sequence of these examples inside the quadratic part of unit Huber. This argument requires the initialization, targets, and compared scores to scale together. It does not imply that a general Huber or Adam trajectory obeys the same formulas.

## Rows without Shared Parameters

Set gₐ = max q − qₐ and Gₐ = max Y − Yₐ. The new label Yₐ − min(gₐ, Gₐ) has maximum max Y, the same maximizing actions, and gaps between Gₐ and 2 Gₐ. If every next label depends on the current scores only through their state maxima, full row replacement from equal maxima produces equal maxima at all subsequent iterations. In a discounted exact optimal Bellman iteration with convergent state values, the gaps converge to twice the limiting raw gaps. Indeed, the gap at each step is at least the fresh gap and at most twice that gap. The lower bound for the next step then approaches the upper one because it also contains the lesser of the current and fresh gaps.

For fixed label distributions, write μₐ = E Yₐ and M = max μ. Define Fₐ(q) = μₐ − E min(gₐ, Gₐ). A fixed point with winning action j satisfies

```text
qⱼ = μⱼ
μⱼ − μₐ = gₐ − E min(gₐ, Gₐ) = E[(gₐ − Gₐ)₊] ≥ 0.
```

Thus every winner is optimal in mean. An optimal action can still lose a tie. For example Y is equally likely to be (1/2, 1, 0) or (1/2, 0, 1). All three means tie, but (1/4, 1/2, 1/2) is a fixed point.

For a constant 0 < η ≤ 1 let qₖ₊₁ = (1 − η) qₖ + η F(qₖ). Set Vₖ = max qₖ. Because F ≤ μ, the positive part of Vₖ − M decays at least geometrically with factor 1 − η. The value of any mean-optimal action increases by at least η(M − Vₖ) each step. Its value is bounded above, and the negative part of this lower bound is summable. Summing now shows that the positive parts of M − Vₖ have finite sum too. Hence Vₖ tends to M. Eventually no strictly suboptimal action can be greedy since each action has limiting upper value at most its own mean. This reasoning requires freshly computed old gaps and the exact conditional mean update. Fixed stale gaps, noisy finite steps, changing bootstrap targets, and function approximation require separate treatment.

## Two Actions

Write e = q₁ − q₂ and d = Y₁ − Y₂. The adjusted target difference is

```text
d′ = d + clip(e, min(0, d), max(0, d))
   = d + sign(e) c / 2 + sign(d) c / 2,      c = min(|e|, |d|).
```

Call d plus the first correction Unsigned because it only needs the new magnitude. Call d plus the second Scale because it is a positive multiple of d, including zero when d is zero. For the full correction the detached update residual e − d′ is the derivative of the convex scalar loss

```text
dist(e, [min(0,d), max(0,d)])² / 2 − d e.
```

For a stale e ≤ −1 and d = ±1 with positive probability 3/5, the target is +1 or −2, with mean −1/5. Reusing that e for all corrections converges to the wrong sign under exact soft mean updates. With refreshed e, the expected map is a contraction with constant 3/5 here. Its unique fixed point is +1/2.

## The Shared Linear Projection

Three equally weighted states have feature directions at 0, 120, and 60 degrees. Each row of X is a unit vector and XᵀX = 3I/2. The predicted differences satisfy e₃ = e₁ + e₂. Use a free intercept for each state and a single shared linear difference head. The common score cancels from the gap update. A full least-squares step is orthogonal projection of the three expected target differences. Writing n = (1, 1, −1), the projection is P v = v − n (nᵀv) / 3.

For ordinary mean differences δ, a fixed positive target scaling yields a positive multiple of Pδ. Subtracting a fixed fraction α of the old gap from each action label amounts to adding α e to the target differences. At its exact fixed point, with 0 ≤ α < 1, e = Pδ / (1 − α). Isotropic ridge in these coordinates also changes only the scale. From zero, full expectation updates with a scalar step in (0, 1] toward these projections stay on the same ray. Every convex time average follows that ray as well. These statements exclude unequal state weights, arbitrary nonlinear optimizers, and finite random trajectories.

## When the Unsigned Control Dominates

Suppose dᵢ belongs to {−1, 0, 1} at each state and |δᵢ| ≤ 1/4. Let pᵢ be the probability that dᵢ is nonzero and wᵢ = 1 − pᵢ / 2. For |eᵢ| < 1 the expected target differences under Unsigned and Full are

```text
Uᵢ(eᵢ) = δᵢ + pᵢ eᵢ / 2
Fᵢ(eᵢ) = Uᵢ(eᵢ) + δᵢ |eᵢ| / 2.
```

Outside that range the added terms saturate. These maps followed by P are contractions with constants at most 1/2 and 5/8. Their fixed points minimize strictly convex projected losses because each residual eᵢ minus its expected target has strictly positive slope.

To determine the sign of the first fitted gap, constrain e₁ = 0. Then e₂ = e₃ = t. The derivative along this line is zero when the two residuals sum to zero. For Unsigned this gives t = (δ₂ + δ₃) / (w₂ + w₃). For Full, replace the denominator by w₂ + w₃ − |δ₂ + δ₃| / 2. Both resulting magnitudes are at most 2/3, which justifies using the interior formulas. The derivative for increasing e₁, allowing e₃ to rise accordingly, has sign equal to the sign of τ − δ₁, where

```text
τ_unsigned = (w₃ δ₂ − w₂ δ₃) / (w₂ + w₃)
τ_full     = (w₃ δ₂ − w₂ δ₃) / (w₂ + w₃ − |δ₂ + δ₃| / 2).
```

Strict convexity makes the unconstrained first gap positive exactly when δ₁ > τ. Full increases the absolute threshold without changing its sign. If Unsigned misses the correct nonzero sign, Full cannot repair it. Equalities with random tie resolution obey the same weak ordering. Swapping states or flipping their action labels transforms each remaining coordinate to the same problem. Therefore the fixed-point greedy decision under Unsigned weakly dominates Full in every state on this class.

For independent binary rewards in states two and three with success probabilities (1/5, 0) and (3/5, 1/2), the ordinary threshold is 1/20, the unsigned threshold 2/55, and the full threshold 1/25. At δ₁ = 9/200 both corrections help. At δ₁ = 3/80 only Unsigned helps. Changing those success probabilities to (3/5, 2/5) and (1/10, 0) keeps the same mean gaps and gives a Full threshold of 29/385. At δ₁ = 11/200 the ordinary control succeeds and Full fails.

## Three Magnitudes Expose a Different Mechanism

Use deterministic zero for the second action and a draw d for the first. Define

```text
magnitudes r = (1/8, 1/2, 1)
probabilities w = (1/4, 1/2, 1/4)
ω = (0, 0, 1/10)
β = (1/10, −1/4, 3/20)
β_mirror = (−1/10, 1/10, 0).
```

Choose a world z = ±1 with equal probability. At the three states respectively, the probabilities of each positive magnitude are the vectors (w + zβ)/2, (w + ω + zβ)/2, and (w + ω − zβ)/2. Negative magnitudes have the remaining masses in w. All six probabilities per state are nonnegative and sum to one. The mirror changes only β. For both specifications the three expected gaps are

```text
δ = (z Δ, 1/10 + z Δ, 1/10 − z Δ),      Δ = 3/80.
```

Every row-independent transformation of the label pair produces an expected target difference vector whose change between worlds is proportional to n. Projection removes this difference. Thus its population prediction at the disputed first state cannot distinguish the two worlds after projection. A rule that sees only this projected signal must lose at least Δ/6 = 1/160 averaged equally over states and worlds. Data-dependent nonlinear losses can escape the argument. With advance knowledge of the conflicted row, doubling only its weight in ordinary squared regression gives the correct sign in both worlds. At the boundary the derivative for the first direction then has sign −z. This is a privileged diagnostic.

From a zero start, Unsigned stays at e₁ = 0 because all states have the same magnitude distribution. Even replacing its coefficient 1/2 by any constant in [0, 1] does not change that identity. Scale alone with coefficient α in [0, 1] stays at e₁ = 0 and has tₖ₊₁ = (1 + α tₖ) / 10 on the remaining coordinates. Thus t ≤ 1/9, less than the smallest magnitude. Thus raw regression, Unsigned, Scale, and any convex average over the iterates of each of these controls leave the first decision tied on this population trajectory.

Full gives first (0, 1/10, 1/10), then (0, 31/200, 31/200). At the third step e₁ = z/1000 for the first specification and −z/1000 for its mirror. For the fixed-point decision with e₁ constrained to zero, the two other coordinates solve

```text
2t = 1/5 + 1/32 + (17/20)t,
t = 37/184.
```

At this t the mean projected update numerator 2F₁(0) − F₂(t) + F₃(t) is z × 7/920 in the first case and its negative in the mirror. The maps are contractions because the maximum probability of either strict sign in any row is at most 0.55. For the first law at z = +1 the actual fixed point is approximately (0.004844, 0.198875, 0.203720). The script solves the linear region equations over rationals and checks the solution by direct substitution. The mirror at the same z interchanges the last two components and negates the first. Both the probabilities of winning and the marginal distribution of magnitudes agree between the two examples. The signed dependence on magnitude drives the reversal.

## Finite Direction Check

Grant the fixed current score (0, 37/184, 37/184), which depends on the population law. Draw one independent full row at each state. Record the numerator 2d′₁ − d′₂ + d′₃. A positive sum favors action one on the first state. Compare the raw numerator and the direct sum of d₁ on the same draws. The [program](witness.py) enumerates the 216 possible triples and convolves their exact integer masses for each group count. Under z = −1, reversal of the first sign and interchange of the last two states give the same accuracy. This is a known-boundary local calculation. To count directions without storing all final sums, divide the groups into two independent blocks. For each first sum x, a second sum below −x gives a loss and a sum equal to −x counts as half a loss. The [tests](test_witness.py) check this calculation by direct enumeration. The direction check excludes transient parameter noise, hidden state interpolation, and a target network.
