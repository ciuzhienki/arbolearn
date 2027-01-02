# Does the Order of Tied Moves Matter?

The [example](../../examples/decision_order.rs) compares a stable evaluator order with the optional [permutation of equal priors](../../../../../src/search/_settings.rs). The [protocol](protocol.md) fixes the positions, seeds, budgets, and comparisons.

## Decision Quality

Neither mean regret difference crossed the two-standard-error screen. Of 1,333 random lines, 11 ended early or lacked a choice, 810 gave every move the same exact value, and none repeated a position. Of the 512 retained boards, 333 had several optimal moves. All 8,192 searches completed.

| Visits | Stable Regret | Shuffled Regret | Difference ± Paired SE | Stable Hits | Shuffled Hits | Better | Worse |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 0.535156 | 0.536621 | +0.001465 ± 0.021666 | 1,410 | 1,405 | 237 | 244 |
| 128 | 0.296875 | 0.288574 | −0.008301 ± 0.014683 | 1,685 | 1,689 | 141 | 138 |

Each row covers 2,048 paired decisions. Better and worse count lower and higher exact regret after shuffling. Averaging the four repeats first gives 139 better and 140 worse boards at 32 visits, then 81 better and 83 worse at 128. Increasing the budget itself raised regret on 106 stable and 96 shuffled decisions.

The permutation changed the stored root order in 2,032 pairs at each budget. It changed the recommendation in 1,057 and 663 pairs respectively. Interior ties matter too. On line 219, repeat 0, both searches stored the same root order at 32 visits. The stable search chose a win and the shuffled search a loss. On line 714, repeat 2, the reverse happened at 128 visits.

## Search Work

| Budget | Order | Completed Visits | Evaluations | Rollout Moves | Graph Nodes |
| ---: | --- | ---: | ---: | ---: | ---: |
| 32 | Stable | 65,536 | 67,385 | 690,260 | 67,385 |
| 32 | Shuffled | 65,536 | 67,495 | 691,140 | 67,495 |
| 128 | Stable | 262,144 | 259,506 | 2,347,313 | 259,612 |
| 128 | Shuffled | 262,117 | 259,770 | 2,351,152 | 259,896 |

Two shuffled searches on line 38 stopped with proofs after 124 and 105 visits. The shuffled runs used slightly more leaf evaluations and rollout moves at both budgets. These counts measure work only.

## Reproduce

From the repository root, compare a fresh run with the [paired records](../../../measurements/index.md#budget-decision-order) and the [summary](../../../measurements/samples.md) (`summary.csv`). The solver reports filtering counts on standard error.

```sh
cargo test --locked --manifest-path crates/bench/compare/Cargo.toml --example decision_order
cargo run --locked --release --manifest-path crates/bench/compare/Cargo.toml --example decision_order > decision-order.jsonl
d=crates/bench/compare/budget/decision_order
gzip -dc "$d/cases.jsonl.gz" | cmp - decision-order.jsonl
python3 "$d/report.py" < decision-order.jsonl | diff -u "$d/summary.csv" -
```

Each of 4,096 lines retains both decisions for one position, repeat, and budget. Use `line` with the [generator](../../src/positions.rs) to replay the starting board. The row gives its graph key, exact move values for the mover, and both seeds. Each decision records the stored order and actual work. Evaluations include the root. Rollout moves include passes. Graph nodes include terminals. Early proofs can reduce visits.

The [report](report.py) checks the complete panel before reporting any mean. For 32 and 128 the left and right columns give stable and shuffled results. For the final two rows they give 32 and 128 visits within each method. Differences always subtract left from right. Higher regret counts a regression, while a higher hit rate favors the right column. The first three counts describe paired repeats. The last three count positions after averaging the four differences. Only positions contribute independent observations to the standard errors.
