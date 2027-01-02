# What the Derivative Needs after Scoring

For a first-occurrence list of moves, keep just the ordered IDs, their counts, the answers of both models, the total count, bounds, and K. [Order](order.md) integrates the hidden stops and the assignments of the two models. The exact real gradient remains unbiased for the supplied discrete scores. This gives the scorer a smaller interface for a **signed derivative**. A caller that also wants to sample moves must still keep the original plan.

**Continue the mathematical work. Keep this implementation out of training defaults.** On the 112 reused games it gave lower squared error for identical queries. At a budget of three backward rows most of that advantage disappeared. The complete measured work with compression took 2.82--4.15 times as long as Mean on the two CPUs. No fresh-game policy or neural training claim follows.

## Numerical Contract

[Exact enumeration](checks.md) tested the [reduction](protocol.md) on 1,086 menus. Order gave a strict reduction on all 889 menus with nonzero Mean risk, including under ideal shared compression. The [two-list counterexample](checks.md#the-two-conditional-means-differ) distinguishes the iterated conditioning in Order from conditioning the original raw cross directly. [Complete acquisition](set.md) on one branch cannot justify switching just that branch to the dense gradient.

The [Rust evaluation](engine.rs) handles K from 2 to 8 and uses integer contrasts and positive recurrences. The [development check](numeric.md) included 128 generated cases. The audit compared 5,947 exact orders and 320 new cases against high-precision fractions. Across 13,929 audited coordinates the maximum absolute discrepancy from the rounded reference was 4.45 × 10⁻¹⁶ or less. Maximum vector ℓ₁ error was below 9.90 × 10⁻¹⁶. Another 125 cases per check exercised widths through 512 without rational answers. All 2,980 proportional cases in the audit gave zero. Maximum reversal error was below 1.12 × 10⁻¹⁶ and mass closure error below 2.89 × 10⁻¹⁵. The binary outputs agreed on HW1 and HW4. These checks concern this implementation and grid. The exact conditional argument is separate.

## Error for the Same Paid Slots

Use the [registered metrics](metrics.md) with a constant initial student and the fixed 19×19 [teacher](../coupled/learn/games/panels.md). Reconstruct the planning stream for every one of 86,016 jobs. The [independent decoder](audit.py) starts from bytes and checks the sampled support against the possible integer quantiles. Both calculations agree on the paired ratios and decisions. Each β uses 336 positions × 128 replicated requests from 112 games, with three phases per game. At β=1 the 400,859 evaluations had a median of 8 and a maximum of 44 per request. At β=2 the 1,080,952 evaluations had a median of 23 and a maximum of 106 per request. Dense acquisition would use 11,227,648 evaluations per β.

Divide squared Euclidean error by the full legal width, average within each position then each game, then take Order / Mean. Brackets give ranks 43 and 70. The two-sided binomial bound is 0.010410 per interval under independent stable games, at most 0.04164 over the four raw and conditional comparisons. The games are reused and come from one teacher. Realized compression and individual positions are diagnostics. Aggregate divides the two sample means.

| `β` | Output | Median [Interval] | Aggregate | Games Worse | Worst Game | Median Using Squared Norm |
|---|---|---:|---:|---:|---:|---:|
| 1 | Raw | 0.8106 [0.7864, 0.8305] | 0.7670 | 0 | 0.9822 | 0.8067 |
| 1 | Conditional three-slot | 0.9273 [0.9031, 0.9447] | 0.9067 | 2 | 1.0165 | 0.9279 |
| 1 | Realized three-slot | 0.9287 [0.9020, 0.9460] | 0.9004 | 3 | 1.0117 | 0.9260 |
| 2 | Raw | 0.7027 [0.6646, 0.7272] | 0.6783 | 0 | 0.9475 | 0.6998 |
| 2 | Conditional three-slot | 0.9683 [0.9536, 0.9781] | 0.9690 | 7 | 1.0256 | 0.9696 |
| 2 | Realized three-slot | 0.9641 [0.9523, 0.9787] | 0.9664 | 15 | 1.0435 | 0.9656 |

All four registered upper endpoints fell below 0.98. No game ratio exceeded 1.10. Individual positions did cross it. At position 194 the empirical raw ratio was 2.126 for β=1. The compression lottery preserves the computed mean under independent uniform words. Its largest upper bound on the added squared norm from rounding was below 2.32 × 10⁻³³. At β=2 the raw mean KL change from one unit logit step was slightly worse for Order by 3.18 × 10⁻⁷. A lower gradient error alone is insufficient evidence of a better policy. See the [full error and time tables](results.md).

## Resources and Decision

A compact 64-bit record stores 32D bytes for paid IDs, counts, and both score vectors plus 16 for the total and 16 for bounds. Order needs another 8 for K. Mean can infer K from the length of its stop list and needs 8 for the initial prefix and 16K for stops. At K=4 this saves 64 bytes of payload. If the transport sends K explicitly in both records, the saving is 72 bytes. These counts exclude framing, allocator overhead, and scratch space. The current benchmark still creates the shared plan for every method. Order constructs a quadratic work matrix and does more arithmetic. It cannot reduce the number of teacher queries here.

The following ratios include the **same** planning and table gather in each complete column. Times per position come from 12 forward and reverse block pairs. Each entry gives the median and second largest paired ratio. The 137 zero-duration readings on Arm all concerned compression. They remain in the block sums. The two warm-ups per machine are excluded. Cross-CPU checks include the selected IDs and all five methods' derivative bytes, compression results, and precision flags.

| CPU | `β` | Gradient | Plan through Gradient | Including Compression | Mean Extra Time per Position |
|---|---:|---:|---:|---:|---:|
| HW1 | 1 | 6.645 / 6.729 | 3.153 / 3.222 | 2.987 / 3.054 | 12.92 µs |
| HW1 | 2 | 5.911 / 5.968 | 4.329 / 4.371 | 4.147 / 4.190 | 57.59 µs |
| HW4 | 1 | 5.742 / 7.299 | 2.976 / 3.703 | 2.817 / 3.214 | 20.97 µs |
| HW4 | 2 | 5.175 / 5.700 | 3.926 / 4.136 | 3.745 / 3.956 | 88.67 µs |

The timing criterion required both statistics below 0.95 on both CPUs. Every full pair was slower. Common service time can only dilute the slowdown. A new implementation would need to remove the incremental work or identify a separate cost large enough to offset it. The [learning comparison](../coupled/learn/README.md) uses Mean and its compressed variants. Its Ordered comparator denotes the older linear algorithm, distinct from Order here. The most informative follow-up would test an implementation that reduces the prefix computation, then measure matched training time on a separate family.

[Build, verification, and costs](reproduce.md) include the input commitments, exact case checks, raw file digests, and limits of the timing records.
