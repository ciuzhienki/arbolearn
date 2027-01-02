# Integrate the Single List in Quadratic Time

Condition the [one-list estimator](../one.md) on **first discovery order** `i₁,…,i_d`. Keep each observed score. Integrate over all acceptance coins, the list length, the number of repeats between discoveries, and the repeated indices. Reversing the full list before discovering labels gives another valid estimate. Average the two for a weakly lower mean squared error in expectation. Reversing a deduplicated order does not implement this operation.

## The Law of One Gap

Use the prefix S through discovery k. Write

```text
B = Σ_S p_i,    G = 1−v B,    b_i = (x_i−s)/v,
D_x = 1−Σ_S v p_i (1−b_i),   D_m = 1−Σ_S v p_i (1−m_i).
```

Let τ be the probability that this discovery continues. This is one before the last discovery and `v B` at the last. Indeed the probability of stopping before another discovery is `s/G`, including the immediate stop of mass s. After continuation, each extra continuing repeat at i has mass `v p_i`. The end of this gap has probability G and is either the next discovery or a final repeat from the conditional prior on S. Conditioning on the identity of the next discovery leaves this repeat law unchanged. These are the [same geometric sums](orders.md) as for a pilot list.

### Run the Two Roles in Opposite Directions

First compute the probability of reaching discovery k while still looking for a proxy draw. Start at one. Multiply by τ to get `α_k`, the mass on which the current discovery can be accepted by the proxy. Multiplication by `(1−m_k) G/D_m` then gives the probability of reaching the next discovery without accepting. Here the subscript k on a score denotes action `i_k`.

The teacher draw starting at the current discovery has distribution T. The teacher draw starting at the gap after this discovery has distribution R. Compute both from the end toward the start. Initialize U to the conditional prior on the last prefix. At each step use

```text
R_k = (G U + Σ_{i∈S} v p_i b_i e_i)/D_x
T_k = [1−τ(1−b_k)] e_{i_k} + τ(1−b_k) R_k
U   ← T_k.
```

If the first proxy success is at discovery k, the teacher uses `R_k`. If it occurs at a continuing repeat i of the same gap, it also uses `R_k` by memorylessness. Thus the conditional probability of a successful pair `(i_k,j)` is

```text
m_k [ α_k R_k(j) + p_{i_k} Σ_{l≥k} α_l (1−m_l) v R_l(j) / D_{m,l} ].
```

The second term accounts for all later chances to see that proxy on a repeat. Maintain this suffix sum in a single vector. Each pair sends one signed correction to its two coordinates. Missing mass adds nothing. After preparing the dense proxy, [one.py](../one.py) needs O(d²) operations and O(d) extra space. Scores outside the order are unnecessary.

### Independent Check

[one_check.py](../one_check.py) absorbs self-loops directly in the process whose state contains the discovered prefix and the two optional accepted labels. It does not use either gap recursion to compute this law. The test compares every conditional edge probability with exact fractions, including silent same-label pairs. It also checks the mean, total mass, second moments, rescaled identical distributions, and binary optimality. The KL comparisons alone use rounded logarithms (65 decimal digits). Run `python3 -BS ../one_check.py` in this directory for the full grid.

### A Strict Gap That Survives Integration

On the [binary lower example](../one.md#a-necessary-constant), let ε tend to zero first, then δ tend to zero and t decrease to s. Given both labels, the two orders (1,2) and (2,1) have limiting probabilities `s/(1+s)` and `1/(1+s)`. The first has conditional probability one of producing a nonzero pair. For the second, the initial number of common proposals before reaching the rare one has limiting law Geom(s) on the positive integers. The chance of accepting a common proxy first tends to `1/(2−s)`. After this, the teacher takes the rare label in the limit. Otherwise the rare label needs a successor in order to be the proxy. This has probability v. The second order's conditional probability therefore tends to `ρ=(1+v²)/(1+v)`.

Both directions of a nonzero pair give the same increment. Relative to conditioning on the set alone the limiting ratio of risks is the second moment divided by squared mean of these two conditional probabilities. The common squared bias subtraction is of smaller order.

```text
1 + s (1−ρ)²/(s+ρ)² = 1 + s³(1−s)²/4.
```

At `s=1/2` this is 129/128. This counterexample rules out extending the sharp binary guarantee to order integration alone. The [grid and rare-limit checks](../one_check.py) include 8,100 finite cases with rational probabilities and four near-limit examples. The grid shows a strict risk reduction in 7,620 comparisons, with median risk ratio 0.726 among those. Its largest ratio to the binary minimax constant is below one. At the near-limit example with `s=1/2` that ratio exceeds 1.0078. A finite parameter grid alone would have missed the failure.
