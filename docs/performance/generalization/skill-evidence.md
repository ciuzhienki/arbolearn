# Repeated Paths in Skill Discovery

[Skill discovery](../../design/options.md#train-and-reuse-skills) can scan the same commands many times when fitting a policy and tracing successful routes. The **control** shared scores only across multiple destinations. The **candidate** also [groups trials for a single destination](../../../src/rl/options/_skills/_evidence.rs) when storing the extra rows would cost more space than an exact accumulator.

Only identical recorded state and action histories qualify. Each attempt still counts, including losses and ties. A successful route requires at least one actual arrival with positive gain. The fit merges counts and exact sums before dividing. Separate integer totals for positive and negative gains can hold partial sums beyond the range of a double. The [regression tests](../../../tests/skill_evidence_limits.rs) check both cancellation and the weight of each missed goal.

## Reproduce the Comparison

Use the same [probe](../../../crates/bench/examples/skill_evidence.rs) on both revisions. Build with `cargo build --release -p arbolearn-bench --example skill_evidence`. Save the earlier binary as `control` and the new binary as `candidate`. Run one at a time. Start with the candidate in pairs 1, 2, 5, and 6 and the control in the others.

Each process constructs deterministic paths and checks each fit against a reference fit computed before timing. Time only `Skills::discover` with eight free IDs. Discard three warmups and record the 11th and 20th of 21 ordered times in microseconds. Across builds, counts and fingerprints of retained keys, commands, and goals agreed in every pair. The fingerprint alone cannot prove numerical equivalence.

Each case has 1,024 eight-step paths except `long`, with 512 paths of 47 steps. Distinct histories in `distinct` share one goal. In `slips` one attempt in four misses and scores −1. Other attempts score +1. In `multi` each history has two alternating destinations.

## Results

For each of the [128 paired observations](../../../crates/bench/measurements/index.md#general-skill-evidence), divide control time by candidate time. **A ratio above one means the candidate was faster.** Each cell lists the median result first and the P95 result second. Each reported ratio is the median of eight paired ratios. Wins count pairs in which the candidate was faster.

| Case | Repetitions | AArch64 Ratio | AArch64 Wins | `x86-64` Ratio | `x86-64` Wins |
| --- | ---: | ---: | ---: | ---: | ---: |
| distinct | 1 | 1.001 / 0.996 | 4 / 2 | 0.963 / 1.029 | 4 / 7 |
| pairs | 2 | 1.005 / 1.004 | 7 / 6 | 0.826 / 1.010 | 3 / 4 |
| small | 8 | 1.004 / 1.005 | 7 / 7 | 1.044 / 0.999 | 5 / 4 |
| medium | 32 | 1.583 / 1.574 | 8 / 8 | 1.753 / 1.665 | 8 / 8 |
| repeated | 1,024 | 1.979 / 1.943 | 8 / 8 | 2.055 / 2.033 | 8 / 8 |
| slips | 128 | 1.870 / 1.845 | 8 / 8 | 1.991 / 1.991 | 8 / 8 |
| multi | 128 | 1.011 / 1.009 | 8 / 8 | 0.990 / 0.963 | 1 / 3 |
| long | 512 | 2.009 / 1.999 | 8 / 8 | 2.135 / 2.078 | 8 / 8 |

The candidate improved both timings in every pair on both machines for `medium`, `repeated`, `slips`, and `long`. These four cases used the new grouping.

On x86-64, the candidate was slower at the median for two repetitions. The ratio was 0.680 when it ran first and 1.017 when it ran second. It also lost seven of eight median comparisons in `multi`. The ten-second CPU pressure average on x86-64 was 28% at the start and 21% at the end. On AArch64 both readings were below 1%. The cause of the slowdowns remains unresolved.

These timings cover synthetic fits. They do not measure changes in policy quality, memory use, or interaction speed.
