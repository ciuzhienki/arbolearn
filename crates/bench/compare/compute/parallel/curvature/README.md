# Bounds for Recursive Policy Improvement

The [proposal](protocol.md) asks how an approximation affects decisions on a **fixed** model. There are three different guarantees.

| What to Check | Sufficient Information | What Can Fail |
| --- | --- | --- |
| [A change in probabilities](policy.md) | Error range across scores, price, two smallest positive prior masses | A change in which actions compete, or a changing prior or price |
| [The next tangent solve](proof.md) | A lower solution and an upper bound on its maximum error | Starting below the answer can still make the error grow |
| [An interval for the raw value](sandwich.md) | A guess and coefficients from applying the local operator to it | Chance alone can make the interval loose |

[Executing a proposed policy](../payoff/README.md) is a fourth question. The propagated value is the payoff under a local reverse KL posterior. Its derivative uses a second set of action weights. In general the two distributions differ.

## Two Constants for Different Purposes

With penalty λ and two smallest prior masses a and b, use `1/[λ(∛a+∛b)³]` for the ratio of total variation to score span. Use `1/[λ√(ab)]` to compare second derivatives with variance under the gradient. Both constants are sharp over unrestricted scores. For equal binary masses they are `1/(4λ)` and `2/λ`. The rows giving equality in the derivative need not coincide. See also the [support boundary](support.md).

In a common payoff problem the curvature estimate survives a whole block of time by the law of total variance. It gives a horizon-independent formula for improving an existing error bound. If the current error grows with the horizon, the formula can still be weak. A nearly deterministic transition does not itself imply fast convergence.

## What to Try in an Implementation

- Precompute the probability coefficient when the prior and penalty stay fixed. The [second scan comparison](../brackets/README.md) also tightens the readout bound. Both changes matter on Switch.
- Keep the policy for action selection and the slope for tangent solutions. A full solve gives a lower solution in the common maximizing case. Reconstructing a nonlinear offset can lose that guarantee.
- For arbitrary guesses, an extra exponential scan can bound the optimum. Consider its cost against a [signed residual scan](../payoff/scan.md) if actual policy payoff is the goal. Neither one demonstrates a runtime gain.

## Check the Claims

[The reference](reference.py) uses the Python standard library. It solves a scalar normalization equation at each row and evaluates the linear recursions in log coordinates when needed. It allows different numbers of states, actions, and penalties at different times. For a fixed price per row it handles alternating maximizing and minimizing rows. All transitions use one common payoff orientation. It does not implement simultaneous moves or infer missing information.

[High precision tests](test_reference.py) use 74 decimal digits, including unequal priors, three actions, translation, sign changes, and both directions of the centering comparison. [Exact rational tests](test_limits.py) check finite instances of the [limiting construction](limits.md). The scripts provide numerical witnesses alongside the proofs. No training or archived data is needed.

```sh
python3 -BS -m unittest discover -s crates/bench/compare/compute/parallel/curvature
```
