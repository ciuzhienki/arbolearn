# Does Earlier Stopping Recover the Cost of Search?

An upper bound on the value of a better decision can justify stopping when the next block costs more. [The original study](calibration.md#check-correlation-and-stopping-cost) used **all** the regret that the verifier estimated was available to recover. The realized gain at 128 visits was much smaller. A cheaper estimated visit kept the search running longer. It did little for errors already judged certain at the first read.

## Price the Same Visits Three Ways

The 127 calibration roots supply complete traces and an independent verifier `v`. Let `a` be the prefix recommendation at eight visits and `b` the ordinary final action at 128. These are reads of one search. Average over roots before clipping. A fresh short search might choose a different set of actions.

| Price per Visit | Rule |
|---|---|
| Ceiling | `mean(max(v) − v[a]) / 120` |
| Paired | `max(0, mean(v[b] − v[a]) / 120)` |
| Zero | Continue until the incumbent's remaining gain bound is zero or visits run out. |

The paired estimator keeps signed losses. Its raw estimate cannot exceed the ceiling because `v[b] ≤ max(v)` on every root. The difference is the mean residual regret of ordinary full search according to the verifier, divided by 120. No further model calls or labels are needed for this estimate. Both prices summarize the past value of search. A caller who knows the actual cost of time or evaluation can supply it in return units instead. The experiments count visits and model rows separately.

| Task | Ceiling | Paired | Ratio | Truth Radius | Proxy Radius |
|---|---:|---:|---:|---:|---:|
| FrozenLake | 0.00024282 | 0.00012263 | 1.98 | 0.28787 | 0.35216 |
| CliffWalking | 0.00048613 | 0.00013518 | 3.60 | 1.20129 | 1.23823 |
| Contracts | 0.00350640 | 0.00125492 | 2.79 | 2.15265 | 3.37500 |

## Recheck on New Roots

Freeze the search, calibrations, and prices. Use 256 new roots per task at seeds 610000--610255 (61) and another 256 at 620000--620255 (62). **Truth** uses exact offline labels. **Proxy** uses the independently fitted verifier. The price always uses the verifier. The six controllers share one online tree. Each starts with fresh evidence, processes checkpoints in order, and pays for the prefix through its own first stop. Extend the tree only when a controller needs a later checkpoint. Check every stop against an independent full search, whose diagnostic work is outside the cost of deploying one controller. Unresolved roots play the ordinary full recommendation.

Triples give **ceiling / paired / zero**. Rows count mean recurrent model evaluations. A breach occurs if the true gain still available exceeds the reported bound. Here count only breaches at early stops. A stop hurts if its action has more regret than full play by over `1e-9`.

| Panel | Task | Labels | Full Rows | Stopped Rows | Early Stops | Early Breaches | Hurt |
|---|---|---|---:|---:|---:|---:|---:|
| 61 | FrozenLake | proxy | 105.0 | 104.1 / 104.1 / 104.1 | 3 / 3 / 3 | 2 / 2 / 2 | 0 / 0 / 0 |
| 61 | FrozenLake | truth | 105.0 | 103.0 / 103.2 / 103.2 | 7 / 6 / 6 | 4 / 4 / 4 | 0 / 0 / 0 |
| 61 | CliffWalking | proxy | 127.0 | 91.3 / 91.3 / 91.7 | 78 / 78 / 77 | 3 / 3 / 3 | 0 / 0 / 0 |
| 61 | CliffWalking | truth | 127.0 | 91.3 / 91.3 / 91.3 | 78 / 78 / 78 | 3 / 3 / 3 | 0 / 0 / 0 |
| 61 | Contracts | proxy | 128.0 | 118.5 / 119.3 / 122.0 | 23 / 20 / 14 | 1 / 1 / 0 | 1 / 1 / 0 |
| 61 | Contracts | truth | 128.0 | 104.4 / 105.1 / 105.6 | 53 / 51 / 49 | 4 / 4 / 4 | 2 / 2 / 2 |
| 62 | FrozenLake | proxy | 102.9 | 102.0 / 102.1 / 102.3 | 3 / 3 / 2 | 3 / 3 / 2 | 0 / 0 / 0 |
| 62 | FrozenLake | truth | 102.9 | 99.9 / 100.2 / 101.0 | 10 / 9 / 6 | 7 / 6 / 4 | 1 / 0 / 0 |
| 62 | CliffWalking | proxy | 127.0 | 83.7 / 83.7 / 83.7 | 95 / 95 / 95 | 6 / 6 / 6 | 2 / 2 / 2 |
| 62 | CliffWalking | truth | 127.0 | 83.4 / 83.4 / 83.7 | 96 / 96 / 95 | 7 / 7 / 6 | 2 / 2 / 2 |
| 62 | Contracts | proxy | 128.0 | 123.7 / 124.0 / 124.8 | 11 / 10 / 8 | 0 / 0 / 0 | 0 / 0 / 0 |
| 62 | Contracts | truth | 128.0 | 110.0 / 110.6 / 111.4 | 43 / 41 / 38 | 1 / 1 / 1 | 1 / 1 / 1 |

At FrozenLake seed 620180 the truth-calibrated review kept action 2 at visit 64. Its bound of 0.01139 fit the ceiling allowance of 0.01554. The true gain from switching to action 0 was 0.07425. The paired allowance of 0.00785 let the search continue and the ordinary final action was correct. One such change is weak evidence for a general price rule. Both cheaper prices still hurt on CliffWalking and Contracts.

At Contracts seed 610211 an eight-visit prediction preferred action 1. The ordinary final action 0 gained 1.60186. The proxy bound after outward rounding was `2.22e-15` with separate multiplication and addition and `4.88e-15` with the [fused Bellman update](calibration.md#a-boundary-case-in-contracts). Both values were positive, so the zero-price proxy continued. The smaller truth radius allowed the same harmful early action at all three prices.

## Measure Risk on the Roots That Stop

The table uses **paired** pricing. A miss checks simultaneous coverage of the complete trace against the named label source. For each root compare the bound with the gain over the incumbent according to (1) that label and (2) true optimal Q. Count only the first stop or exhaustion, before fallback. The early subset excludes exhaustion. The two risk columns give separate 95% intervals in percent for a true breach and for harm conditional on an early stop. Better and worse compare to ordinary full play.

| Panel | Task | Labels | Misses | Label / True Breaches | Early Label / True Breaches | Stops | Breach Risk (%) | Worse / Better | Harm Risk (%) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 61 | FrozenLake | proxy | 18 | 7 / 2 | 3 / 2 | 3 | 6.3--99.6 | 0 / 0 | 0.0--70.8 |
| 61 | FrozenLake | truth | 15 | 7 / 7 | 4 / 4 | 6 | 16.8--97.5 | 0 / 0 | 0.0--45.9 |
| 61 | CliffWalking | proxy | 26 | 6 / 4 | 4 / 3 | 78 | 0.5--12.7 | 0 / 0 | 0.0--4.6 |
| 61 | CliffWalking | truth | 24 | 4 / 4 | 3 / 3 | 78 | 0.5--12.7 | 0 / 0 | 0.0--4.6 |
| 61 | Contracts | proxy | 28 | 9 / 3 | 2 / 1 | 20 | 0.0--28.6 | 1 / 0 | 0.0--28.6 |
| 61 | Contracts | truth | 21 | 12 / 12 | 4 / 4 | 51 | 1.4--21.9 | 2 / 1 | 0.2--15.8 |
| 62 | FrozenLake | proxy | 25 | 8 / 4 | 3 / 3 | 3 | 29.2--100.0 | 0 / 0 | 0.0--70.8 |
| 62 | FrozenLake | truth | 26 | 13 / 13 | 6 / 6 | 9 | 23.9--95.2 | 0 / 0 | 0.0--33.6 |
| 62 | CliffWalking | proxy | 22 | 9 / 7 | 5 / 6 | 95 | 1.7--15.3 | 2 / 0 | 0.1--8.8 |
| 62 | CliffWalking | truth | 25 | 7 / 7 | 7 / 7 | 96 | 2.2--16.6 | 2 / 0 | 0.1--8.7 |
| 62 | Contracts | proxy | 26 | 11 / 1 | 0 / 0 | 10 | 0.0--30.9 | 0 / 0 | 0.0--30.9 |
| 62 | Contracts | truth | 21 | 10 / 10 | 1 / 1 | 41 | 0.0--15.0 | 1 / 2 | 0.0--15.0 |

The [intervals](../../../crates/validation/src/mean.rs) invert the fixed-sample Bernoulli KL bound with 0.025 in each tail. They assume a frozen controller and independent, identically distributed test roots. Conditional on the number of early stops, the outcomes there sample the distribution given a stop. No stops gives the whole interval. Each interval applies to one controller on one task. Reusing roots across controllers makes their counts dependent.

The calibration guarantee averages over calibration data and the next exchangeable root. It does not condition on an early stop. The 13 true breaches among 256 FrozenLake roots on panel 62 include six of the nine early stops under truth calibration. None of those six did worse than full play. A full search can share the error. On the earlier panel at seed 540167 the proxy and the full search both chose action 2. The proxy supported a zero bound, yet the true advantage of action 1 was 0.02410. Labels supplied by a proxy certify only its scores.

[Independent validation with full searches](agreement.md) checks a narrower deployment question. How often can stopping early hurt compared with continuing the same search? That check requires only the two recommended actions.

## Replay

```sh
cargo run --locked --release --example budget -- --pricing
target/release/examples/budget --pricing-failures
target/release/examples/budget --explain Lake 620180
cargo test --locked --release --example budget replay_price_failures -- --ignored
```

The [experiment](../../../examples/budget/pricing.rs) prints both risk intervals, changes in mean true regret and paired standard errors for all six controllers on all four panels. The [failure file](../../../crates/bench/measurements/index.md#budget-regressions) contains 363 distinct task and seed pairs, some already in the original study. Each `-miss` records a failed simultaneous coverage check. Each `@` gives a stop visit followed by `L` for a label breach, `T` for a true breach and `H` for harm, then `full action > incumbent`. At 128 visits the incumbent is recorded before fallback. A replay compares every record, including the set of affected roots.
