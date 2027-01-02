# Backward Induction for Two-State Chains

[serial.rs](serial.rs) solves a finite chain in one backward recurrence. Every row has its own action prior, penalty, rewards, and transition probabilities. The model is fixed for the full horizon. The algorithm is exact in real arithmetic. This implementation uses binary64 and reports the arithmetic path. It has no timing or training data.

## Inputs and Outputs

Call `Chain::new(&rows)` once for an immutable model. Supply H pairs of rows in chronological order, starting at time zero. H can be any positive integer. In each pair the first row describes state zero.

- `Row.p` gives the prior probability of action one. Both actions require positive prior mass. `Row.penalty` is positive and measured in reward units.
- `Row.reward[a]` is the immediate reward for action a. `Row.next[a]` is the probability of moving to state one, including the endpoints zero and one. Discount is one.
- `chain.solve([v0, v1], &mut out)` accepts terminal payoffs and writes H pairs of decisions in input order. Each decision holds the probability of action one, raw value, signed gap Q₁−Q₀ and greedy action. Greedy chooses one only for a strictly positive gap. The most probable action can differ.

Invalid shapes, nonfinite inputs and out-of-domain probabilities or penalties produce errors. The solver can also fail if it cannot represent an intermediate difference or payoff. Discard the destination after any error.

## Recurrence

At a row choose π to maximize the expected action score minus λ KL(prior || π). Pass the [raw expectation](../duality/reference.md) back to the preceding time. Write the next values as c and c+x. Let a₀ and a₁ denote the two probabilities of reaching state one.

```text
Qᵢ  = c + rᵢ + aᵢ x
g   = (r₁ − r₀) + (a₁ − a₀) x
d   = √((g + λ(2p − 1))² + 4λ²p(1 − p))
h   = (g − λ + d) / 2
F   = Q₀ + h
π₁  = 2λp / (d + λ − g)      for g ≤ λ
π₁  = h / g                   for g > λ
```

For g = 0 set π₁ = p and h = 0 exactly. Otherwise h = gπ₁. The formula for h lets the recurrence advance independently of the division used for the probability. For Δ denoting state one minus state zero, update x as `Δr₀ + Δa₀ x + Δh`. This keeps the difference available even when both rounded absolute values coincide. Each state uses its own λ in h.

## Arithmetic and Cost

| Path | Trigger and Computation | Paired State Solves |
| --- | --- | ---: |
| Prepared | Precompute row coefficients. Use one square root per state. | H |
| Scaled | Outside the preparation range. Normalize the discriminant by max(λ, abs(g)), compensate differences and products, and evaluate the smaller correction relative to the heavier action. | H |
| RepeatedScaled | The prepared pass flags cancellation or a probability outside [0, 1]. Repeat the entire solve with scaled arithmetic. | 2H |

Preparation requires both prior masses ≥ 2⁻²⁰, λ in [2⁻²⁴, 256], reward magnitudes and the initial common offset ≤ 2²⁴, and the initial absolute difference plus the sum of the within-layer reward ranges ≤ 2²⁴. A relative threshold of 2⁻³⁶ flags possible loss in the gap, shift, state difference, or absolute values. These checks are conservative dispatch rules. They give no rounding guarantee near ties. At extreme scales a returned probability can round to zero or one while the corresponding payoff correction remains nonzero. Such outputs cannot serve directly as new full-support priors.

On a 64-bit target with 8-byte double alignment, each layer uses 96 bytes for input, 128 more for prepared coefficients when allocated and 64 for output including padding. At H = 2,048 these are 192, 256, and 128 KiB respectively. Each solve needs constant extra working space. The implementation writes both states at every decision.

A fresh query pays for input construction, validation, coefficient layout, output allocation, all solves including retries, and full delivery. Charge device transfers, launch, synchronization, and any packing or format conversion on device paths. For repeated queries separate setup and reuse, count distinct inputs and compare against reading a cached answer for identical requests. A root-only consumer has a different output cost.

## Reproduce the Checks

Use Python 3.11 or newer and a Rust compiler supporting edition 2024. Both programs use only their standard libraries. Run from the repository root.

```sh
python3 -BS crates/bench/compare/compute/parallel/chains/check.py
```

The script builds [unit tests](tests.rs) and a [text driver](driver.rs) in a temporary directory. The driver runs the selected path and forced scaled arithmetic separately for every case. Its duplicate solves, parsing, and printing belong to verification.

The [independent check](check.py) forms both absolute scores directly and bisects `gπ₁(1−π₁) + λ(p−π₁) = 0` with decimal arithmetic. It recomputes the raw expectation from the resulting policy. Ordinary cases use 86 digits and up to 140 bisections. Extreme cases use 760 digits and up to 2,200 bisections. Both paths must match every greedy action. Ordinary absolute errors must stay within 5×10⁻¹⁰. Extreme tolerances use the larger of eight units in the last place and 4×10⁻¹⁴ times the reference magnitude.

The 13,734 synthetic state rows include horizons from 1 to 2,048, strongly persistent or alternating transitions, and cancellation. For example, terminal payoffs (0, 1), rewards (1, 2⁻⁶⁰) and next-state probabilities (0, 1) give a positive gap of 2⁻⁶⁰. Simply rounding the immediate reward difference to −1 would incorrectly choose action zero. These cases check correctness. They supply no evidence of throughput or generalization.
