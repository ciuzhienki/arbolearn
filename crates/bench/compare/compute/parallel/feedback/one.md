# One List Is Sufficient

Consider the [same label problem](pairs.md) with **one** list. Draw `N ≥ 1` with `Pr(N=n)=s(1−s)^(n−1)` independently of iid action proposals from a known strictly positive prior p. Observe the queried scores `s ≤ x_i ≤ 1` at proposals in this list only. The finite menu, the floor `0 < s < 1`, and the pre-query proxy `s ≤ m_i ≤ 1` are known. Use

```text
M = Σ p_i m_i,      u_i = p_i m_i/M,     v = 1−s,
Z = Σ p_i x_i,      π_i = p_i x_i/Z.
```

All results use real arithmetic. The target is an unbiased signed vector Y of mass one. The risk is `E ‖Y−π‖²₂`. A KL projection as in [pairs.md](pairs.md#choosing-a-feasible-student) allows replacing `KL(π ‖ u)` on the right of any upper bound with `KL(π ‖ r)` for a positive student r. The lower examples set r equal to u.

## Divide at a Stopping Time

Scan the **nonterminal** proposals. At each i independently accept with probability `m_i`. On failure to accept any, return u. On first acceptance keep i. In the unused suffix take the usual teacher draw j. Accept a nonterminal j with probability `(x_j−s)/v` and always accept the last proposal. Set

```text
q = vM/(s+vM)
a = (x_i m_j−x_j m_i)/(x_i m_j+x_j m_i)
Y = u + (a/q)(e_i−e_j).
```

The proxy succeeds at i with per-step mass `v p_i m_i` against termination mass s. Summing over failures gives total probability q and conditional law u. After success the suffix is a fresh independent list, so the pair has conditional law `u ⊗ π`. This construction can use the entire precommitted list in one batch. Taking two arbitrary positions of a realized list would not in general give these laws.

The [unordered-pair identity](pairs.md#two-draws) shows that the correction averages to `π−u`. Noise vanishes identically on the whole ray `π=u`. The total negative mass is at most `(1−s²)/(q(1+s²))`. Treat the output as a detached label. It may have negative entries.

### A Bound for Every Finite Menu

Let `L=π_i/u_i` under u, `d(t)=(t−1)²/(1+t)`, `H(t)=t log(t)−t+1` and `D=E d(L)`. Conditional on success, the [distance argument](pairs.md#risk) gives `E a² ≤ D`. Thus

```text
E ‖Y−π‖² = 2 E[a² | success]/q − ‖π−u‖²
          ≤ 2 c(s) (2−s)/(1−s) KL(π ‖ u)
c(s) = min(9/8, 2/(1+s²)).
```

Indeed `M≥s`, `L≥s²`, and the scalar 9/8 bound holds on the positive line. For `s²≤t<1`, use `H(t)≥(1−t)²/2`. For `t≥1`, use `H(t)≥d(t)` by comparing second derivatives. For features in a Hilbert ball of radius R the same proof gives twice the displayed upper bound times R², using the diameter. Conditioning on the [discovery order](integration/one_order.md) saves variance with no extra score. The binary construction below can improve it further.

### A Necessary Constant

Fix p and m on two actions. An estimator sees only the random list, the scores it purchased, and independent randomness. It must be unbiased for every permitted x and obey a finite uniform KL risk bound. At any matching teacher it must therefore return u almost surely.

Take `p=(ε,1−ε)`, `m=(1,t)`, `x=(1−δ,t)` with `s<t<1`, `δ>0` and `t(1−δ)≥s`. Observing action one alone agrees with the matching teacher `(1−δ)m`. Observing only action two agrees with m. Hence a nonzero correction requires observing **both** labels. For `b=ε(1−ε)` this happens with probability

```text
P = 1 − s ε/(1−v ε) − s (1−ε)/(1−v(1−ε))
  = (1−s²)b/(s+v² b).
```

By conditional Jensen the risk is at least `(1/P−1) ‖π−u‖²`. As ε tends to zero, `P/ε → (1−s²)/s`, `(u₁−π₁)/ε → δ/t` and `KL(π ‖ u)/ε → H(1−δ)/t`. Let δ tend to zero and then t decrease to s. Any uniform constant must be at least **4/(1−s²)**. This also proves the necessity of divergence near one. With one ticket almost surely, observing a contrast becomes impossible.

The lower bound holds at **every** fixed menu size of at least two. Split an arbitrarily small positive mass from the second action among additional actions with the same multipliers t. Observing only the first action or missing it still forces a zero correction. Observing it together with any other label still has probability P. KL is unchanged under the split, and squared separation converges to the original as the mass assigned to the additional labels tends to zero.

For the single accepted pair before conditioning, the [exact worst-case analysis](integration/raw.md) tightens the uniform ratio to below 1.25517 and shows that it exceeds one at every fixed floor. It also rules out a length weighting that works on the rare local example.

The simpler upper bound divided by the lower bound is at most `(9/16)(2−s)(1+s) ≤ 81/64` and tends to one as s increases to one. These are fixed-floor bounds. The constant for larger menus remains open.

### Attaining the Bound on Two Actions

Use u on single-label outcomes, and `u+(π−u)/P` on both. This is implementable because both observed scores determine π. It is unbiased for every teacher with risk exactly `(1/P−1) ‖π−u‖²`.

For any feasible first probability z, `z(1−z) ≤ b/s`, since the two unnormalized multipliers differ by a factor at most `1/s`. All intermediate probabilities from u to π are feasible by continuity. The second derivative of Bernoulli KL in its first argument is `1/[z(1−z)]`. It follows that

```text
KL(π ‖ u) ≥ s (π₁−u₁)²/(2b)
1/P − 1 = s (1−2vb)/((1−s²)b)
risk ≤ 4 (1−2vb)/(1−s²) KL(π ‖ u).
```

Together with the lower example this identifies the optimal **uniform** two-action constant. Opposite scalar features attain twice that constant times R² for the feature error. The statement does not bound bias from finite precision, replayed data or a student chosen after seeing the list.
