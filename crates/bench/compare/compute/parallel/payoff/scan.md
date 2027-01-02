# A Signed Scan for the Execution Error

This calculation assumes exact local evaluations, including the common offset and posterior. Even B = 0 cannot certify rounded outputs. Use a separate [inverse check](inverse.md) for a stored policy.

Use two states with successor state one probabilities P(s,a) at each time t. Scores include the immediate reward plus the next common offset and P times a predicted continuation difference x. Let the reported difference be D. It may disagree with x at the boundaries of independently solved blocks. With `r[t] = x[t] − D[t]`, `r[H] = 0`, the error reward at t is `e(s,a) = P(s,a) r[t+1]`. The [sum of ranges](README.md#the-guarantee) is

```text
Σ_t R[t] |r[t+1]|                 R = max P − min P.
```

In particular it cannot exceed the [brackets bound on readout error](../brackets/README.md#why-the-bounds-hold). Each time needs the lowest and highest transition probability. No reference solution is involved. This test can be loose on persistent chains. If actions have no effect on transitions, the actual return is unaffected by this error even though the bound can be positive.

## Remove a Common Transition

Let l and u be the row minimum and maximum of P. Use subscripts 0 and 1 for current state. Form

```text
k = median(0, l₁−l₀, u₁−u₀)
w = max(u₀−l₀, u₁−l₁).
```

Translating the second interval by −k places the narrower inside the wider. Indeed the shifts achieving containment lie between the two endpoint differences. The closest such shift to zero is k. Hence `w + |k| = R ≤ 1`, including a negative k when transitions tend to swap states.

Starting from `h[H] = 0` compute

```text
z[t] = r[t+1] + h[t+1]
h[t] = k[t] z[t]
B = Σ_t w[t] |z[t]|.
```

Apply the potential `s h[t]`. The new error is `(P(s,a) − s k[t]) z[t]`. Its range is precisely `w[t] |z[t]|`. Thus B bounds the absolute return difference at every state. The same scan can handle any number of actions per state.

### It Cannot Worsen the Sum of Ranges

Expand z and apply the triangle inequality. The coefficient of `|r[j+1]|` in the resulting sum is `a[j] = w[j] + |k[j]| a[j−1]` with `a[−1] = 0`. By induction `a[j] ≤ R[j] ≤ 1`. A simpler bound with the same guarantee uses the weighted sum of absolute residuals with these coefficients. For a fixed transition model the coefficients can be prepared before seeing any guesses. At runtime the signed scan can gain by cancellation.

When the widths agree within every layer, the translated intervals coincide. Whichever state is occupied, some action realizes the largest shaped error at that layer. Another realizes the smallest. Taking these choices at every layer attains both ends, so B equals the exact width of cumulative error **expectations over all policies** from either initial state. The two policies in the return comparison can occupy a much narrower interval.

With unequal widths B can be loose. Give state zero only transitions to itself. In state one the actions choose the next state. Use two layers, with the only nonzero residual one at the second layer. Starting in state zero, every error sum is zero but B is one. This is a bound for all starting states.

## Accounting

H layers require one suffix scan of scalar affine maps and a sum reduction. Each affine combine costs a multiply and an addition for the intercept and another multiply for the slope. This needs linear work and logarithmic depth with a balanced implementation. The [reference](ranges.py) also implements the fixed coefficient version and exact serial controls. A serial control takes two small dynamic programs. For a block solver, the residual is zero inside each block in exact arithmetic. Preparation and the final reduction still count. The test says nothing about a greedy action obtained by discarding the probabilities or an absolute value offset.
