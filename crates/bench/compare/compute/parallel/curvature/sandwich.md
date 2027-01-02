# Computing Both Ends of the Interval

The [rate bound](proof.md) needs a starting error. These two linear recursions need only an arbitrary current value V and one evaluation of the fixed graph. Their coefficients come from local action scores. All claims use real arithmetic.

## Two Independent Recursions

Use the notation of the proof. Let `e = V*−V`, `d = T(V)−V` and `A = μP`. For any common positive C at least as large as each row constant, compute

```text
l = d + A l′                        l_terminal = 0
Z = exp(Cd) (A Z′)                  Z_terminal = 1
V + l ≤ V* ≤ V + log(Z)/C.
```

Primes indicate successor entries. Products with state vectors outside parentheses act component by component. Terminal payoffs are known and already in V. The lower inequality follows by applying the tangent at V. The upper one follows by applying the exponential function to the [finite change bound](proof.md#one-row), using Jensen's inequality for each stochastic transition and evaluating from the terminals. Neither inequality needs a sign for d. If every row is affine just evaluate the first recursion.

Equivalently, follow the Markov chain with transition A from any starting state and sum d along each path up to termination. The two corrections are the mean of this sum and the logarithm of its exponential moment divided by C. They agree if and only if the sum is constant almost surely. This explains a major source of slack. With one action leading equally to two terminals through states with residuals −1 and 1, the lower bound is exact and the upper correction is `log(cosh C)/C`. A fluctuating sum can come entirely from uncontrollable transitions.

[Linearly solvable control](https://proceedings.neurips.cc/paper_files/paper/2006/hash/d806ca13ca3449af72a1ea5aedbed26a-Abstract.html) also uses an exponential change of variables. Here it supplies an upper comparison for a different objective. Replacing the true raw objective by the exponential moment can change both the value and the decision.

## Local Constants and a Center

Take any known vector a, zero on the boundary. For row i and action b let `cᵢ` be the local constant. Compute

```text
Sᵢ = Σ_b μᵢᵦ exp(cᵢ Pᵢᵦ a′)
νᵢᵦ = μᵢᵦ exp(cᵢ Pᵢᵦ a′) / Sᵢ
kᵢ = dᵢ − aᵢ + log(Sᵢ) / cᵢ
Wᵢ = exp(Ckᵢ) Σ_b νᵢᵦ Pᵢᵦ W′          W_terminal = 1
V* ≤ V + a + log(W)/C.
```

At zero curvature take ν = μ and `k = d−a+A a′`. To prove the claim, split `e′ = a′ + (e′−a′)` inside the **local** exponential mean over actions. The first part gives S and changes the weights to ν. On the remaining term increase the scale from `cᵢ` to C, then apply Jensen within each action and induct on the positive recursion. The increase follows from convexity of the log moment as a function of scale and its value zero at scale zero.

- With `a = 0` this recovers Z. With `a = d` it needs no result from the lower scan. Neither choice must win every row. Taking the smaller upper bound remains valid.
- With `a = l` the upper scan depends on the lower one. Here k is the excess of a logarithmic moment over its mean. At small l its quadratic term is `cᵢ Var_μ(Pᵢᵦ l′)/2`. Only variation between actions enters this term.
- With `a = log(Z)/C`, each k is zero or negative by construction, so W is at most one. The new upper bound is at least the result of the local upper recursion applied to that bound. Indeed, if `b = a + log(W)/C`, applying the local upper operator to b gives at most b by the same splitting argument. This permits another pass with b in place of a. Each pass fixes at least one more layer of the **local upper recursion**.

For example take two actions with equal prior, λ = 1 and tied scores at a zero guess. Each reaches its own child. Both actions at one child pay t and both at the other pay −t before termination. A tiny prior mass at a child can make the common C arbitrarily large. For positive t, the correction from Z tends to t as C grows. The center d gives `log(cosh(2t))/2 ≤ t²`. The exact value is `(√(1+4t²)−1)/2`. The ratio of the two upper corrections is unbounded along `t → 0` with `Ct → ∞`.

Simply putting a different exponent at each row of Z fails. Give the parent and child constants 4 and 2. Every parent action goes to that child at zero reward. Every child action pays one. At V zero the proposed correction at the parent is `log(exp(2))/4 = 1/2`, below the exact one. To change scale from the child to the parent one would need a square, which has no affine upper bound over the positive half line.

Centering on d can also lose. Give the same root children local residuals t and −t and their sole successors residuals −t and t. Equal scores and zero estimates suffice. Each path sum is zero, so Z gives exact correction zero. If the root constant is c below C, the correction from centering on d is `(1/c−1/C) log(cosh(ct)) + log(cosh((C−c)t))/C`, strictly positive for positive t.

## Recompute the Tangent

With one more local evaluation, apply the original upper construction at `V+a`, using the new derivative. This gives an upper bound even when the approximation is poor. In positive coordinates the mapping

```text
z ↦ exp(C [T(V′ + log(z)/C) − V])
```

is concave. At every positive z the finite change inequality gives a global upper tangent. The tangent is linear because each transition has total mass one, including any boundary coordinates. Start from an upper solution, meaning a point above or equal to its image under the map. Solving the upper tangents from the terminals yields another upper solution between the starting point and the truth. To see this, the tangent agrees at the old point. Its coefficients are nonnegative. Backward induction gives a new point no larger than the old one. The tangent dominates the exact map there. The first upper bound `V + log(Z)/C` supplies such a starting point, since the old upper tangent dominates the exact recursion. At least one more layer becomes exact per pass. This use of fresh derivatives targets the true recursion.

## Changing Players

Fix the perspective of a single player. At each state let one side maximize via R or the other minimize via `−R(−q)`. Both derivatives are probability vectors, the second evaluated at −q. The one-sided tangent argument for the lower endpoint is lost. Instead solve the exponential recursions with `+C` and `−C` in parallel. The lower endpoint is `V−log(Z_minus)/C` and the upper endpoint is `V+log(Z_plus)/C`. For a maximizing row, the tangent dominates the negative exponential mean by Jensen. For a minimizing row reverse signs and use the same two inequalities. Nonnegative transitions then preserve both conclusions.

In a moving player perspective, a negative continuation exchanges which child channel is used. For a multiplier of magnitude at most one, use its magnitude as a transition weight and put the remaining mass on the zero error terminal. For a player change the two child channels swap. The Newton error argument requires a lower support at each state. This two-sided reduction says nothing about simultaneous moves, hidden information, or selection of a game equilibrium.

## Cost and Use

Each time block carries an affine map for l and a positive matrix for Z. Compose these in time order, using a constant coordinate for the affine map. On H layers of n states, dense matrix products take order `H n³` work, `H n²` storage and order `log H` product stages in a balanced scan. Serial evaluation needs order `H n²` work after forming the rows. Compressing the affine two-state solve to one difference is cheaper. It does not remove the cost of the upper scan.

For an action choice, propagate the two value endpoints through each action's rewards and transitions. Disjoint score intervals can certify a greedy action. A policy mode with an unequal prior is a separate question. Cost the interval construction and any fallback. A fast implementation must control the exponent range, zeros and rounding, for instance with logarithmic coordinates and verified outward error bounds. Equal real bounds can become unequal in floating point. No practical speed or stopping claim follows from these recursions alone.
