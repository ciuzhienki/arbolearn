# Reserving Work for Fixed Options

**A known program length can make a batch affordable before its first simulation.** In this test the earliest affordable budget with 64 primitive steps left fell from 782 credits to 54. Both versions executed the same trajectories. The change affects admission and can change which jobs a scheduler chooses. It gives no timing or policy improvement guarantee.

## Controlled Menus

The [test](../../../tests/option_reservations.rs) uses the real batched executor, two combined sequence controllers, and the existing [costed UCT root](../../../src/sampled/_work.rs). Each batch requests all four primitives and six programs in order. The first controller offers slots 4 to 7 as `[0]`, `[0,1]`, `[5,2]` and `[6,5]`. The second supplies 8 and 9 as `[0,2]` and `[8,8]`. Expansion yields lengths 1, 2, 3, 5, 2, and 4. The test shares a reset and initial RNG state across all requests. Discount is 0.97 per physical step.

Price each decision, primitive request, and controller query at one credit. The previous upper bound was 14 + 12H for H remaining steps. A program of length L can request at most `min(H,L)` primitive steps and `min(H,L+1)` controller queries. An extra query can finish a program without advancing the environment. Sum row counts and take the maximum number of rounds in each phase. This uses no transition probabilities. The scheduler checks every integer budget through the old bound and refunds unused credit.

The [table](../../../crates/bench/measurements/samples.md) (`option-reservations.csv`) keeps both 32-start panels for each deadline and task. They use seeds 71,301,000 to 71,301,031 and 71,302,000 to 71,302,031 on dry and slippery four-by-four FrozenLake, slippery eight-by-eight FrozenLake and dry and slippery CliffWalking. Deterministic resets and common randomness across deadlines give paired checks. Counts are descriptive.

| Remaining H | Old Bound | New Bound | Mean Paid, First | Mean Paid, Second |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 26 | 26 | 26 | 26 |
| 2 | 38 | 37 | 37 | 37 |
| 3 | 50 | 45 | 44.819 | 44.788 |
| 4 | 62 | 50 | 48.981 | 48.869 |
| 5 | 74 | 53 | 51.344 | 51.206 |
| 6 | 86 | 54 | 52.025 | 51.888 |
| 8 | 110 | 54 | 52.025 | 51.888 |
| 16 | 206 | 54 | 52.025 | 51.888 |
| 64 | 782 | 54 | 52.025 | 51.888 |

Across 2,880 batches, total reserved credits fell from 458,880 to 136,640. Actual work cost 133,065 credits. The tighter quote was exact in 2,170 batches. Early termination accounted for the rest. The `admitted` column counts additional feasible integer budgets. A direct comparison on Rust 1.100.1 matched both versions across all 52,539 primitive transitions and 28,800 collapsed outcomes. [Additional checks](../../../tests/option_duration_quote.rs) cover externally interrupted calls, a stop before any movement, unknown programs, clipped invocations, and lengths near the integer limit.

## Why the Slots Remain Distinct

All six options begin with primitive 0. Uniform slot weights would assign that command 7/10 of the initial mass, compared with 1/4 for primitives alone. The [earlier search study](option-aliases/) shows how duplicating slots can also change elimination order.

With one physical step left, all six produced the same transition and stop reason as primitive 0. Controller queries still differed. A one-step replanning limit can also change the stop reason. With two or more physical steps left, the equal-length options `[0,1]` and `[0,2]` produced different transitions on 2,440 of 2,560 batches. The test includes two small worlds with opposite preferences for these options. Matching the first action cannot certify interchangeable commitments.

The `physical` column counts option outcomes differing from primitive 0 in the step or duration. `metadata` counts differences including the stop reason and undiscounted reward. `pair` compares the equal-length programs. A separate test shows how a learned policy with two commands can stay at one key for the full 64 steps. The generic reservation remains necessary for controllers without a hard bound.

## Reproduce

```sh
set -eu
reports=target/option-reservations
mkdir -p "$reports"
cargo test --locked -p arbolearn --test option_duration_quote --test option_reservations
for part in smoke first second; do
  cargo test --locked -p arbolearn --test option_reservations "$part" \
    -- --ignored --exact --nocapture --test-threads=1 > "$reports/$part.log"
  grep -E '^(task,seed|dry-|slippery-)' "$reports/$part.log" > "$reports/$part.csv"
done
python3 -BS crates/bench/compare/options/reservations.py "$reports" > "$reports/summary.csv"
cmp "$reports/summary.csv" docs/performance/generalization/option-reservations.csv
```
