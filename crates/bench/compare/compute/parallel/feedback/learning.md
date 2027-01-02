# What the Error Bound Buys a Learner

Consider independent contexts with student probabilities proportional to `p_i exp(φ_iᵀ θ)`. The context determines the menu, teacher, and features. Center all features by the same context-dependent vector if useful. Suppose their Euclidean norms are then at most `R > 0`. Draw a fresh ticket packet after fixing the context and current parameters. Differentiate the cross-entropy with respect to the logits, holding the [entire label](proof.md) fixed.

## Constant-Step Updates

For one context let `f(θ) = KL(π ‖ r_θ)` in natural units. The gradient estimate `G = Σ φ_i (r_i − Y_i)` is conditionally unbiased. The same proof with the probability simplex's diameter two in the one-norm gives `E ‖Y − π‖₁² ≤ 880 f(θ)`. Specifically, the path bound replaces `√2` by two and the absolute ceiling replaces eight by sixteen. Using `‖Σ φ_i u_i‖₂ ≤ R ‖u‖₁`, Pinsker's inequality and the zero conditional mean of the error gives

```text
E ‖G‖²₂ = ‖∇f‖²₂ + E ‖Σ φ_i (Y_i − π_i)‖²₂ ≤ 882 R² f(θ).
```

Use `θ_next = θ − η G` with a fixed positive step. Let `F` denote population mean loss. For any finite comparator `θ*`, convexity and expansion of the squared distance imply

```text
E ‖θ_next − θ*‖²₂
 ≤ ‖θ − θ*‖²₂ − η(2 − 882 η R²) F(θ) + 2 η F(θ*).
```

For `η < 1/(441 R²)`, the average of the first `T` expected losses is at most

```text
[‖θ_initial − θ*‖²₂ / (η T) + 2 F(θ*)] / (2 − 882 η R²).
```

In the realizable case `F(θ*)=0` this is an inverse-time guarantee for both the average loss and the loss of the averaged iterate. The series of expected losses is finite, so the sum of the nonnegative losses is finite almost surely. No strong convexity or unique parameter is required. A positive comparator loss leaves slack. The result makes no rate claim for larger steps, adaptive optimizers, stale samples, nonconvex networks, action regret or the last iterate in a finite run.

### The Earlier 256-Action Separation

With `r=p`, calibration gives a common multiplier `m` in the range of observed pilot scores. The common imputation initially equals `m`. At a negative correction it moves a fraction `(m − s)/(1 − s)` of the way to the revealed score. It therefore stays inside the true multiplier range. All hypotheses of the [earlier signed upper bound](../centering/oracle/proof.md#a-finite-risk-separation) hold in its 256-action box. In that regime the initial label has risk below 0.000613748, versus a floor above 0.0093814339 for nonnegative labels unbiased over the entire allowed box at the same expected cost. Agreement later gives exactly zero risk for the signed control. This argument does not extend the initial numerical upper bound to an arbitrary inaccurate student.

### A Cheaper Unbiased Alternative

Drop both clips in the reciprocal estimator. For one accepted label `J ~ π`, the mean of `r_J / (p_J x_J)` is exactly `1/Z`. Average this statistic, or its conditional mean, over pilot lists to obtain `a`. A label appears on an independent last list with probability `p_i/(s + v p_i)`. With `D` the distinct labels on that list, return

```text
Y = r + Σ_{i ∈ D} (s + v p_i) (a x_i − r_i/p_i) (e_i − r).
```

Taking the last-list expectation and then the pilot expectation gives `π`. This estimator also has zero noise at agreement. Its risk can be arbitrarily large away from agreement.

For two lists, take `p = (ε,1 − ε)`, `r = (1/2,1/2)`, `x = (s,1)` at fixed `0 < s < 1`. Consider a pilot containing only the second label and a last list containing only the first. This event has probability at least `s² ε(1 − ε)` from two immediate stops. Its first coordinate is

```text
1/2 + (s + v ε) (s/(2(1 − ε)) − 1/(2 ε)) / 2.
```

The leading term is `−s/(4 ε)`. Swapping the lists gives a leading term `−1/(4 s ε)`. Averaging the orientations still gives squared error of order `1/ε²` on this event. Overall risk grows at least as `1/ε` although the forward divergence stays below `log 2`. This example uses exact arithmetic.
