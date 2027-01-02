# Fit and Limit a Prior Update

Use the fitted coefficient when a collection of labeled roots is available. A divergence cap can then restrict each individual decision. Both operations use the [root distribution](../design/root.md#fit-an-update-to-held-out-roots) shared by search and reinforcement learning.

```rust
use arbolearn::root::{PriorExample, PriorUpdate};

let examples = [
    PriorExample { scores: &[0., 1.], prior: &[1., 1.], target: &[3., 9.] },
    PriorExample { scores: &[2., 3., 9.], prior: &[1., 1., 0.], target: &[1., 1., 0.] },
];
let fit = PriorUpdate::fit_temperature(&examples, 8.)?;
let mut policy = [0.; 2];
let value = fit.write_targets(&[0., 1.], &[1., 1.], &mut policy)?;
assert!((value - 0.625).abs() < 1e-12);
let limited = fit.with_max_kl(0.01);
let value = limited.write_targets(&[0., 1.], &[1., 1.], &mut policy)?;
assert!((0.5..0.625).contains(&value));
# Ok::<(), arbolearn::root::Error>(())
```

The fit averages two target probabilities for the better action, 3/4 and 1/2. Scaling the counts of either root leaves its influence unchanged. The coefficient is `ln(5/3)`. Both roots have a score difference of one within their support. The [implementation](../../src/root/_prior/fit.rs) centers each score at the best supported score and rescales the differences by a common factor. It uses the sign of the gradient to maintain a bracket and tries Newton steps within that bracket. Constant scores give a coefficient of zero.

## Solve a Constrained Update

At inverse temperature `beta`, both supported penalty directions give a divergence that can only increase or stay constant as `beta` rises. The requested coefficient is tried first. A zero limit keeps the prior. An active positive limit requires the largest feasible coefficient up to the requested value. A soft value uses the requested coefficient to price the resulting change.

- With `KL(policy || prior)` each probability is proportional to `prior × exp(beta × Q)`.
- With `KL(prior || policy)` each probability is proportional to `prior / (z + beta × (best − Q))` on positive prior support. Choose `z` so that the weights sum to one.

The [outer solve](../../src/root/_prior/limit.rs) takes secant steps on the square root of the divergence, which grows approximately linearly near zero when the scores differ on the support. It retains a feasible endpoint and falls back to bisection of ordered floating-point bits. This handles useful coefficients hundreds of powers of two away from the requested one. The [device loop](../../crates/device/src/kernel/revalue/prior.rs) allows 16 interpolations and 63 bisections plus the initial and final evaluations.

In the [inner solve](../../src/root/_prior/reverse.rs), let `M(z)` be the sum of the reciprocal weights. The reciprocal `1/M` is increasing and concave. Start from the prior mass of the winners and use its tangent to find the next offset. The [device implementation](../../crates/device/src/kernel/revalue/prior/reverse.rs) includes a test against bisection down to adjacent floating-point numbers on 4,096 sparse reports. The logarithmic path handles priors whose normalized weights would round to zero.

## Measure the Complete Read

On one Arm core, compare the old outer bisection and the new bounded secants with identical reciprocal solvers. Each cell gives median nanoseconds per call to `write_targets` over 15 alternating pairs. Use `Q[i] = (i − 3) / actions` and weights `1 + (37 × i mod 101)`, a coefficient of 3, and a limit of 0.04. For each timing, read the same root `2 + floor(1900 / actions)` times and reuse the output.

| Actions | Exponential Before | Exponential After | Reciprocal Before | Reciprocal After |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 134 | 132 | 234 | 234 |
| 5 | 7,527 | 1,461 | 17,219 | 3,184 |
| 8 | 11,396 | 2,122 | 24,078 | 4,448 |
| 32 | 43,898 | 7,719 | 87,603 | 15,559 |
| 64 | 85,727 | 14,986 | 217,346 | 33,567 |
| 256 | 326,691 | 58,405 | 746,222 | 137,747 |

At two actions the limit is inactive. An additional comparison of 6,000 random cases found a maximum change of 7.0 × 10⁻¹¹ in an action probability. The [regression test](../../src/root/_prior/limit.rs) checks feasibility and compares each slot with an independent bisection for both directions.

Run the [CUDA timing test](../../crates/device/tests/forest/prior/profile.rs) on a quiet GPU. It keeps the same one-ply tree, visits every action once and compares each policy and soft value against the host before timing. The batch cycles the prior pattern through the flat input array. Each timed call includes the prior upload and the policy and value download.

```sh
cargo test --release --locked --manifest-path crates/device/Cargo.toml --features cuda \
  --test forest -- prior::profile --ignored --nocapture --test-threads=1
```

On [HW5](../../crates/bench/measurements/hardware.md), each entry shows median / 95th percentile milliseconds for 31 reads with a soft value. The baseline uses bisection for both the cap and the reciprocal normalization. The two releases ran in separate processes on the same device.

| Roots × Actions | Forward Cap Before | Forward Cap After | Reverse Cap Before | Reverse Cap After |
| --- | ---: | ---: | ---: | ---: |
| 8,192 × 8 | 6.97 / 7.69 | 2.49 / 2.92 | 65.28 / 65.52 | 9.56 / 9.62 |
| 4,096 × 32 | 9.86 / 10.01 | 2.50 / 5.35 | 145.93 / 146.16 | 11.09 / 11.24 |
| 1,024 × 64 | 14.13 / 14.19 | 2.98 / 3.13 | 255.36 / 255.86 | 24.38 / 25.49 |

The uncapped reciprocal median also fell from 4.28 to 3.26, 4.09 to 3.43 and 6.19 to 4.76 ms respectively. The uncapped exponential skips both solvers. Its medians went from 0.74 to 0.88, 1.03 to 1.06 and 0.88 to 0.87 ms. These measurements support a speedup specifically for constrained decisions and reciprocal updates.

## Retain Accuracy for Nearly Equal Policies

A relative entropy contribution can be much smaller than either of its terms. For example, let `p = 1 + 3 × 2⁻⁵²` and `q = 1`. Subtracting the linear term after multiplying `p` by `log1p(p − 1)` gave about 11% relative error in a binary64 check. This is a single contribution before summing a row.

[The root loss](../../src/root/_loss.rs) and the device calculation use `d = p − q` and `t = d / (p + q)` when `|d| ≤ q / 8` and `p > 0`. Expand `log(p/q) = 2 atanh(t)` and combine the linear terms first. This leaves

`t × (d + 2p × (t²/3 + t⁴/5 + … + t¹²/13))`.

Here `|t| ≤ 1/15`. The tests compare the two sides of the cutoff with 100-digit calculations rounded to binary64. They also check gaps of a few representable steps in both directions. When two successive square roots of KL are within machine epsilon of the target, rounding can make the secant slope zero or negative. For a small target, probe the other side at a scale of epsilon divided by the target. Once this narrow interval contains the bracket, use ordered bisection. The feasibility check and termination tolerance stay in force.

### Reuse the Final Penalty

An active cap needs the same normalized weights at every probe. Retain those alongside the raw priors, since a positive raw entry can round to zero after normalization. The exponential solve uses one extra row. The reciprocal solve shares one buffer between two rows, one for normalized weights, and one for gaps. Up to 128 doubles fit on the stack. A soft or transfer value can reuse the divergence of the last **feasible** point even when the final probe overshoots. The original coefficient still sets the price. With just the implicit lower endpoint at zero, recompute the cost of the actual output.

Compare two Rust builds on one AArch64 core with 41 pairs of timings after two warmups. Alternate the order of the builds. Use thread CPU time and report medians in nanoseconds per complete read. For the plain columns, change only the normalization cache. For the charged columns, compare that cached version with a shared scratch allocation and reuse of the final penalty. All compared policies matched exactly within each experiment.

| Actions | Cap | Direction | Plain Before | Plain After | Charged Before | Charged After |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 2 | 0.04 | Forward | 143 | 146 | 227 | 156 |
| 8 | 0.04 | Forward | 2057 | 1890 | 2118 | 1913 |
| 64 | 0.04 | Forward | 14120 | 12850 | 14315 | 12865 |
| 64 | 0.04 | Reverse | 27623 | 25791 | 27359 | 25857 |
| 256 | 0.04 | Forward | 54564 | 49547 | 55262 | 49733 |
| 256 | 0.04 | Reverse | 129760 | 121111 | 126964 | 121680 |
| 8 | 1e-15 | Reverse | 7700 | 6872 | 7088 | 6890 |
| 64 | 1e-15 | Forward | 22450 | 19185 | 20396 | 19347 |

The cap is inactive for the two-action case. To measure an individual checkout with the same inputs, the [portable timing test](../../src/root/_prior/profile.rs) uses wall time. Run on an idle CPU.

```sh
cargo test --release --locked -p arbolearn --lib -- profile_constrained_read \
  --ignored --test-threads=1 --nocapture
```
