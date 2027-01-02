# Multiple shooting for two-state policy improvement

[Shooting](shooting.rs) divides a fixed model into contiguous time blocks. Each block solves its own decisions backward given one guess for the difference in values at its right boundary. A scan updates all boundary guesses. The reference executes the independent operations on one CPU core. It measures neither parallel latency nor throughput.

## Local problem

Use the [chain input and decision types](../chains/serial.rs). Each of H decisions has two states and two actions, with unit discount. In a row, p is the prior mass of action one, λ is the penalty in reward units, and Pᵢ is the probability of reaching state one under action i. Require finite rewards and terminal payoffs, Pᵢ in [0, 1], 0 < p < 1 and finite λ > 0. Priors, prices, rewards and transitions may differ by time and state. They stay fixed as scores change. Masking actions, changing support and adapting λ to the guesses are outside this calculation.

With next values (c, c+x), remove c and form Qᵢ = rᵢ + Pᵢx and g = Q₁−Q₀. The policy maximizes expected score minus λ times KL(prior || policy). Write π for its mass on action one. The propagated quantity F is its raw expected score. The [derivative of this raw value](../duality/reference.md) uses a different action weight μ.

```text
gπ(1−π) + λ(p−π) = 0
F(x) = Q₀ + gπ
μ = (π²/p) / (π²/p + (1−π)²/(1−p))
F′(x) = (1−μ)P₀ + μP₁
D(x) = F_state1(x) − F_state0(x)
```

At g = 0 the solver uses π = μ = p. Greedy selects action one exactly when g > 0. For p = 1/5, λ = 1 and g = 5/6, π = 2/5 and μ = 16/25. The score-greedy action can therefore differ from the most probable one.

## Block updates

For stride L in [1, H] there are M = ceil(H/L) blocks. The final block can be short. Index blocks from zero. The input uⱼ to block j estimates the difference at time min((j+1)L, H). Always set the last input to the true terminal difference. Initialize earlier inputs to zero (`Zero`), the terminal difference (`Terminal`), or the result of evaluating the fixed prior (`Prior`). The latter computes each state's reward and transition under p, subtracts state zero from state one, composes these affine maps within each block and scans their suffixes. It uses no improved decisions.

In a round, apply D backward inside each block from its old uⱼ. Call the resulting block-start difference yⱼ. Newton takes the product bⱼ of the local derivatives D′ along that trajectory, keeping negative signs. Posterior replaces μ by π in the slope only. Midpoint uses 1/2 in the slope only. Both retain the same local solutions for F.

Use increments to avoid cancellation in the intercept yⱼ−bⱼuⱼ. For blocks j > 0 the affine equation and boundary condition are

```text
δ_{j−1} = (yⱼ − u_{j−1}) + bⱼ δⱼ
δ_{M−1} = 0
u_new = u + δ
```

Store one pair (a, b) per map. Compose an earlier pair with a later (c, d) as (a + bc, bd). An exclusive suffix scan supplies the increments. An odd final child passes through unchanged. All residuals use the old inputs. Jacobi instead sets the new u_{j−1} directly to yⱼ from the old inputs, moving information one block per round.

With L = 1 this gives the [per-time updates](../temporal/math.md) in real arithmetic. With L = H one readout already solves the chain. In exact arithmetic a correct suffix stays correct and each round adds at least one correct boundary. Thus M−1 rounds suffice for every rule. A short fixed schedule can still fail. In a nine-step example state zero pays zero and stays there. In state one, exit to zero for free or stay for −0.01. With a uniform prior, penalty 2⁻²⁶ and terminal payoffs (0, 1), the reference stays at the first step. At L = 2 Newton from zero exits through three updates and first agrees at four. Starting from the terminal difference suffices in one update.

## Readout and execution

After k rounds each block repeats its local reverse pass with common offset zero. A second suffix scan sums the later blocks' state-zero values with the terminal state-zero payoff. Add the resulting offset to both state values at each time. `Output.input` holds the M final guesses. `decisions[t][s]` contains π, the resulting value V̂, g and the greedy action. `difference[t]` holds the raw local state difference before adding the common offset. At a junction t = jL with j > 0, `residual[t]` is the signed error ρₜ = u_{j−1} − difference[t]. All other entries are zero. Define ρ_H = 0.

Readout values and execution returns can differ. For any policy σ giving action-one probabilities, use the same initial distribution and let J(σ) include terminal reward. Then

```text
E[V̂₀] − J(σ) = Σ_t E_σ[(π(t,Sₜ)−σ(t,Sₜ)) g(t,Sₜ)]
             + Σ_{t=1}^{H−1} Pr_σ(Sₜ=1) ρₜ.
```

The local action scores differ from those formed with the delivered next values by the signed amount Pᵢρ_{t+1}. Changing the current policy from σ to π contributes (π−σ)g. Summing along trajectories under σ cancels intermediate values. Executing π removes the first sum. The second still matters.

## Error checks

The raw value is 1-Lipschitz in the maximum norm of action scores. In real arithmetic the maximum value error against backward induction is at most Σₜ max_{s,i} P_{t,s,i} |ρ_{t+1}|. This follows by adding the one-step value residuals. To bound the input errors, start at e_H = 0 and use

```text
Kₜ = max_{i,j} |P_{t,1,i} − P_{t,0,j}|
eₜ = |ρₜ| + Kₜ e_{t+1}
w = |P₁−P₀| e_{t+1}
```

Kₜ bounds the magnitude of D′ because each state slope is a convex combination of transitions. The gap error in the row is at most w. A nonstructural choice with |g| ≤ w may be ambiguous. The probability error is at most min(1,w/λ) by differentiating the first-order condition. An additional check uses d = √((g+λ(2p−1))²+4λ²p(1−p)). Subtract the two first-order conditions for gaps g and g′ to obtain

```text
(π′−π)[d′ + d − (g′−g)(1−2π)] = 2(g′−g)π(1−π).
```

The reverse triangle inequality gives |d′−d| ≤ w. When w < d this yields an additional upper bound wπ(1−π)/(d−w).

These are real-arithmetic bounds. Binary64 requires representable intermediate differences, products and sums. The implementation scales the quadratic, computes the smaller payoff correction relative to the heavier action, and compensates additions and products when propagating differences and offsets. Invalid domains, shapes and detected overflow cause a panic. Rounding, underflow, saturated probabilities and strict ties still need independent checks.

A three-block counterexample has D₂ = 1, D₁(x) = x + 2⁻⁶⁰ − 1 and first gap g = x. With terminal difference one, a direct intercept rounds to −1 and can hide the strict first decision indefinitely. The increment form from `Terminal` still loses the small difference in round one. In round two it adds 2⁻⁶⁰ to zero, restoring the correct sign. When all delivered junctions already equal their guesses, all increments are exactly zero.

## Accounting and checks

Every schedule pays (k+1)H paired state solves, including readout. A scan of M entries makes max(M−2, 0) compositions and M−1 applications. With independent operations at each level, the scan has at most 2 ceil(log₂ M)−1 levels for M ≥ 2 and none for one block. Each reverse pass has up to L successive local steps per block.

| Operation | Additional work |
| --- | --- |
| Prior start | 2H prior rows, H−M within-block compositions, one affine scan |
| Each affine round | 2H slope rows, H−M slope products, M block pairs, one affine scan and M−1 subtraction/addition pairs |
| Newton only | 2H raw derivative weights per update |
| Each Jacobi round | M−1 boundary copies |
| Common offsets | One additive scan and 2H additions to output values |

`Output.work` counts these logical operations. `corrections` counts pairs of operations. `compositions` and `applications` include the prior scan, with offset counts separate. The affine maps use two doubles each. Temporary scan vectors take O(M) storage. Decisions, local low parts, differences and residuals take O(H). Memory traffic, allocation, compensated arithmetic and checks cost additional work. This numerical reference gives no hardware speed estimate.

Run the [artificial checks](test_shooting.rs) from the repository root with the Rust standard library. They include the [serial baseline](../chains/README.md), signed execution identities for three policies, shape errors, short blocks, negative slopes, different initializations, both counterexamples and the work ledger.

```sh
out=$(mktemp -d)
rustc --edition=2024 -Dwarnings -Copt-level=3 -Ccodegen-units=1 \
  --test crates/bench/compare/compute/parallel/horizons/test_shooting.rs -o "$out/test-shooting"
"$out/test-shooting" --test-threads=1
```
