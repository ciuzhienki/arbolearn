# Four More Search Panels

In 1,792 comparisons at 32 versus 1 visit, the larger budget won 1,003 times, tied 636, and lost 153. These are counts across 14 tasks. Score scales differ by task. The [table](../../../../crates/bench/measurements/samples.md) (`summary.tsv`) gives separate paired means, standard errors, counts, and model work. Each task contributes 128 pairs.

We repeated the [alpha experiment](../../../alpha/generalization.md) on four blocks of 32 seeds. Each fitted lake uses the training seed 32 below its evaluation seed. Both budgets see the same fitted model. The control ceiling remains 64 primitive steps and the search horizon remains 24. The skill library still comes from source seeds 0 through 15.

| First Seed | Wins | Ties | Losses | Observations | Information Checks |
|---:|---:|---:|---:|---|---|
| 1873000 | 242 | 162 | 44 | [896 rows](../../../../crates/bench/measurements/index.md#general-budget-panels) | [384 rows](../../../../crates/bench/measurements/index.md#general-budget-panels) |
| 1874000 | 273 | 143 | 32 | [896 rows](../../../../crates/bench/measurements/index.md#general-budget-panels) | [384 rows](../../../../crates/bench/measurements/index.md#general-budget-panels) |
| 1875000 | 242 | 167 | 39 | [896 rows](../../../../crates/bench/measurements/index.md#general-budget-panels) | [384 rows](../../../../crates/bench/measurements/index.md#general-budget-panels) |
| 1876000 | 246 | 164 | 38 | [896 rows](../../../../crates/bench/measurements/index.md#general-budget-panels) | [384 rows](../../../../crates/bench/measurements/index.md#general-budget-panels) |

## Where the Larger Search Lost

| Task | Mean Change ± Paired SE | Wins | Ties | Losses |
|---|---:|---:|---:|---:|
| Blind cue | 0.0000 ± 0.0587 | 28 | 72 | 28 |
| CliffWalking with transfer | +325.24 ± 24.82 | 116 | 4 | 8 |
| Take-away | +0.3359 ± 0.0524 | 51 | 69 | 8 |
| Public guesser | +0.0048 ± 0.0372 | 66 | 0 | 62 |
| Private reporter | +0.1462 ± 0.0290 | 81 | 0 | 47 |

Averaging the two possible signals gives the blind cue policy exactly 0.5 for either budget on all seeds. Remembering the cue raises expected success from 0.5 to 1 on every seed. In the simultaneous game the two players adapt together. The [allocation experiment](allocation/README.md) separates the effect of the reporter, the guesser's own visits and the public belief.

The [transfer replay](../transfer-budget/README.md) recovers all eight losses including a fall and a timeout. With primitives alone, 32 visits beat one on 124 seeds and tied on four. At 32 visits, primitive search used 5,087,586 model steps across all runs, compared with 486,386 for the transferred menu. Episode length and the number of decisions differ. The follow-up fixes work separately at each state.

## Four Losses That Live Scores Missed

Mean integrated success on slippery FrozenLake increased from 0.01361 to 0.03224 with the true model and to 0.03179 with fitted dynamics. Both budgets scored zero in the sampled episode on each seed below. Integrating each fixed policy under the true transition probabilities reveals strict losses.

| Seed | Model | 1 Visit | 32 Visits |
|---:|---|---:|---:|
| 1873004 | Fitted | 0.012582 | 0.011514 |
| 1873019 | Fitted | 0.022774 | 0.021315 |
| 1875003 | Fitted | 0.020606 | 0.020342 |
| 1875005 | Known | 0.024286 | 0.021167 |

The [lake test](../../../../examples/generalization/lakes.rs) rebuilds these policies. The four diagnostics stay separate from the 153 observed score losses.

## Reproduce

The [HW3](../../../../crates/bench/measurements/hardware.md) run recovered the original alpha observations and belief file byte for byte. All eight additional files matched a local x86-64 release build. The four observation files also matched the SHA-256 digests computed independently with Rust 1.91. The [reviewer](review.py) checks pairing, work bounds, integrated scores, hidden-state bounds and crossed-policy accounting offline.

```sh
d=docs/performance/generalization/replication
python3 -BS "$d/review.py" | diff -u "$d/summary.tsv" -
cargo build --locked --release --example generalization
for seed in 1873000 1874000 1875000 1876000
do
  target/release/examples/generalization --first-seed "$seed" --csv --exact | cmp "$d/panel-$seed.csv" -
  target/release/examples/generalization --first-seed "$seed" --csv --beliefs | cmp "$d/beliefs-$seed.csv" -
done
cargo test --release --locked --example generalization -- --include-ignored
```
