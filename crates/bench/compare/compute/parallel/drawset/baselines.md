# What Can the Same Successor Budget Buy?

The [query bound](proof.md) concerns K independent **scored** samples. Playing a move or training a student can permit cheaper, biased targets. Here all n actions have unknown deterministic scores. Count distinct successors at unit price. Fix the budget B from the prior and bounds before any replies. Also charge root inference, batch overhead, physical padding, and delivery in a timing comparison.

Use positive integer prior weights P and model weights w. Normalize them to p and π. If w is the rounded value of `P exp(βq) 2²⁴`, the identities below use the **effective** score `v = log(w / (P 2²⁴)) / β` at positive β. Rounding changes the original objective. Define `J(r) = Eᵣ v − KL(r || p) / β`. Then `β(J(π) − J(r)) = KL(r || π)`.

## Reserve the Tail

Take a prefix H of h actions by decreasing P, breaking ties by index. Draw K independent fallbacks from p. Query the union of H and these draws in one batch. Keep every fallback outside H. Replace each fallback inside H with a fresh draw from π conditioned on H. This gives independent scored actions from r, with r equal to p outside H and `rᵢ = p(H) πᵢ / π(H)` inside. An empty H leaves p unchanged. For just the dense label r, only h scores are needed. For K scored actions choose the largest h satisfying

```text
h + Σᵢ outside H [1 − (1 − pᵢ)ᴷ] ≤ B.
```

The marginal cost of including i is `(1 − pᵢ)ᴷ`. Thus this ordering buys the most entries at a given budget. With pᴴ and πᴴ the two conditional laws, subtract the log weights within H to obtain

```text
β(Eᵣ v − Eₚ v) = p(H) [KL(πᴴ || pᴴ) + KL(pᴴ || πᴴ)]
β(J(r) − J(p)) = p(H) KL(pᴴ || πᴴ).
```

Both improvements are nonnegative. The second is maximal among policies that leave every outside probability unchanged. For a different control, normalize the weights on **any** nonempty paid set S. On that support π conditioned on S maximizes J, since its KL to π is the minimum `−log π(S)`. It also attains the minimum total variation `1 − π(S)`. These are per-set statements. Averaging the conditional law over random sets generally introduces bias.

## A Variance Floor for Sparse Labels

Measure a label Y by `E‖Y − π‖²`, the squared error of the detached cross-entropy gradient in a fixed student's logits. This need not predict parameter error, progress after retraining, or game strength. If Y is unbiased and zero outside the paid set, let aᵢ be the inclusion probability of i. Cauchy-Schwarz applied to Yᵢ and its inclusion indicator gives

```text
V = E‖Y − π‖² ≥ Σᵢ πᵢ² (1/aᵢ − 1).
```

With only `Σ aᵢ = B` known, minimize this bound using `aᵢ = min(1, c πᵢ)`. Convexity and equal derivatives on unsaturated entries give the formula. Choose c to meet the sum. This relaxation can use the full reference π for analysis.

For the [conditional ticket label](proof.md), write `dᵢ = Uᵢ − Lᵢ > 0`, `hᵢ = (wᵢ − Lᵢ)/dᵢ`, and `L = Σ Lᵢ`. A first lower ticket contributes the unit vector eᵢ. An upper-only ticket gives `hᵢ eᵢ + (1 − hᵢ) Y′` with an independent continuation of mean π. Centering at π cancels the cross term. Solve the resulting recursion and average K independent lists to get

```text
V = Σᵢ (Lᵢ + dᵢ hᵢ²) ‖eᵢ − π‖² / [K (L + Σᵢ dᵢ hᵢ (2 − hᵢ))].
```

## Train on Fewer Fully Scored Roots

Let Z be an independent Bernoulli draw with rate `ρ = B/n`. Evaluate all successors if Z is one and none otherwise. Write `D = ‖π − p‖²`. A probability label `p + Z(π − p)` has mean squared error `(1 − ρ)D`. The corrected label

```text
Y* = p + Z(π − p)/ρ
```

is unbiased with error `(1/ρ − 1)D`. It sums to one and can have negative entries. Its dense branch is nonnegative exactly when `minᵢ πᵢ/pᵢ ≥ 1 − ρ`. A sufficient certificate before any call replaces πᵢ with `Lᵢ/(Lᵢ + Σⱼ≠ᵢ Uⱼ)`. A signed gradient requires a compatible learner. Neither control supplies scored actions at skipped roots. Record the burst of zero or n rows and its latency.

For uniform p and equal inclusion rates aᵢ = ρ, the sparse floor exceeds the corrected error by **1/B − 1/n**, since `D = ‖π‖² − 1/n`. If ρ ≤ 1/2, even the untouched prior has lower error than every such unbiased sparse label. Averaging fresh packets divides unbiased variance by the packet count. A fixed prior keeps its error.

A student already at p gets no update from p. For a direct step of size η in its logits, write g = Y − p. The expected cross-entropy drop against π is at least `η (π − p) · E g − (η²/4) E‖g‖²`. The Hessian is a categorical covariance matrix whose absolute row sums are at most 1/2. Taylor's bound gives the result. With the same Z, the mixed label at step η and the corrected one at step ρη actually give identical updates.

## Reproduce the Comparison

Run `python3 -BS test_baselines.py -v` here. The [tests](test_baselines.py) use 362 equal prior weights of one and round the weights and bounds at scale 2²⁴. Flat scores are zero. In the last-action example only the last score is +1 and all others are −1. Entries below are rounded.

| Beta | K | B | Prefix | Flat Teacher MSE | Last Teacher MSE | Last Prior MSE | Last Corrected MSE |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 7.261 | 6 | 0.36686 | 0.99694 | 0.000300 | 0.014655 |
| 1 | 4 | 28.181 | 24 | 0.09172 | 0.24923 | 0.000300 | 0.003553 |
| 4 | 1 | 322.897 | 322 | 0.01827 | 0.20434 | 0.792898 | 0.096021 |
| 4 | 4 | 361.951 | 361 | 0.00457 | 0.05109 | 0.792898 | 0.000108 |

At β = 4 and K = 4 the corrected label is nonnegative throughout this box. The skipped fraction is below 0.000137 and the lower to upper weight ratio exceeds 0.000335. Yet even h = 361 leaves the prefix policy at the original prior in the last-action example. The full update gains about 1.778 effective score units over p. Returning a large prefix alone cannot certify decision quality.

The [module](baselines.py) accepts positive integer vectors and K ≥ 1. `cost(prior, k, h)` and `head(prior, k, budget)` implement the prefix rule. The expected query count and prefix costs are rational. Pass the fraction directly to the comparison. A floating point budget gets its exact binary value and cannot recover a rounded deficit. Under a sharply concentrated prior, an external budget may fall short even of the K independent prior draws. In that case the control rejects it. The code reports gains, mass, and variance in double precision. Use bounded inputs as in this study. An extreme scale can overflow the reported moments, and tiny errors can round to zero. `moments(lo, hi, scores, k)` reports expected `queries`, expected `tickets`, the actual `inclusion_floor`, and `teacher_mse`. Pass the expected row count to `estimates(prior, scores, k, queries)` with the complete reference scores.

- `h`, `head_cost`, `head_mass`, and `target_mass` give h, its cost, p(H), and π(H).
- `prior_mse`, `sample_mse`, and `head_mse` compare p, the mean of K independent target indicators, and the prefix policy r to π. `support_floor` uses the budget alone.
- `dense_rate`, `mixed_mse`, `corrected_mse`, and `simplex_slack` give ρ, both complete-evaluation errors, and the observed minimum probability ratio minus the skipped fraction.
- `head_lift` and `target_lift` use the β-scaled raw improvement over p.
  `head_objective` and `target_objective` use the β-scaled change in J.
