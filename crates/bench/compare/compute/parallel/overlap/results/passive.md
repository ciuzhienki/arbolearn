# A Ceiling on the Passive Gain

On the specified grid **I All gains at most 0.003986 over I T in expected net return**. This falls short of 1/200 before accounting for any statistical uncertainty. The comparison uses the same four independent rollouts for both rules. It bounds one candidate against one fixed control. It says nothing about new tasks or other budgets.

Run the [integer calculation](passive.rs) here with Rust and an empty temporary directory. It requires no samples or keys.

```sh
work=$(mktemp -d)
rustc --edition 2021 -O -C overflow-checks=yes passive.rs -o "$work/passive"
"$work/passive"
```

## Bound the Positive Part

The paired gain is positive only if All chooses correctly and T chooses incorrectly. In that event its size is the absolute true net margin. Following [the box argument](../boxes.md), partition the displacement bins and allow each payoff to vary independently over its interval. Include the entire group of four intervals whenever both choices are possible, even at **different** points of this larger box. Allow either choice on ties. Dropping negative gains and enlarging the favorable event both give upper bounds.

Use 32 equal intervals and split each interval below −1/4 in two, where the 24 path terms all vary with distance. Cut at the gate boundaries. This includes every bin. The active proof needed to handle strata. Here each draw has its full action law. The same counting rule for unordered groups applies. Independent shocks are exchangeable under the same reordering. For each group keep all 16 patterns, with integer weight `7^(4−k)` for k impulses. Add weight `8^4` for the noiseless half. The common shift drops out of both scores.

The threshold tests for both rules are affine in each variable separately after clearing positive denominators. At each of the 16 displacement corners, use the signs of the payoff coefficients to bound each score. For All use the six subset weights. For T let R = 4Q, dᵢ = lqᵢ, V = 24Q, and yᵢ = VYᵢ. Substitution into the centered contrast gives

```text
T = 3R Σᵢ (4dᵢ − Σⱼ dⱼ) yᵢ / (2V (9R² + l²(Q² − 1))).
```

The five bits of each mask correspond to prices in ascending order. Union over corners separately for each rule. Intersect the two masks for each fixed impulse pattern. Reflection of displacements with exchanged actions and negated price covers the other direction because both tie choices are allowed.

## Exact Accounting

Each interval mass in units of 1/D is divisible by `(Q/64)²`. The program checks this and cancels the factor, leaving a denominator of 16,384 per draw. The four draws and noise weights give a denominator of 2⁶⁹ for every reported price mass. The total group mass is checked for each geometry. Multiply each favorable mass by its absolute net margin and average over five prices and four geometries. These bounds round upward.

| Gate | Tilt 2 | Tilt 3 |
|---|---:|---:|
| Central | 0.003395 | 0.003917 |
| Edge | 0.004891 | 0.003741 |

The exact overall upper bound is `77603058885923878605550802773553 / 19471113219505603606989361234575360`. The program prints the equivalent unreduced fraction. Its denominator is `15 × 2^124`, already 15/16 of 2¹²⁸. Keep checked arithmetic and reassess the integer width before enlarging the grid. This calculation does not bound the absolute disagreement in the development screen.
