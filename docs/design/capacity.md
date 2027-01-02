# Choose How Many Action Values to Store

The [capacity example](../../crates/validation/examples/capacity.rs) turns a table resolution into a training action for the [shared tuner](../../crates/validation/src/tuning.rs). A caller supplies a task, a maximum parameter count per model, and an evaluation budget. Resolution follows from these constraints and the observed returns. There is no penalty coefficient for the size of the model.

```sh
cargo test --release -p arbolearn-validation --features tuning --example capacity
cargo run --release -p arbolearn-validation --features tuning --example capacity -- --held-out > capacity.csv
cargo run --release -p arbolearn-validation --features tuning --example capacity -- --held-out --limit=64 > small.csv
cargo run --release -p arbolearn-validation --features tuning --example capacity -- --held-out --pairs=1024 > long.csv
```

## Separate Training, Selection, and Testing

1. Fit a common teacher by value iteration for at most 100 sweeps with discount 0.97. Draw 128 or 4,096 legal state and action pairs uniformly with replacement from states with multiple choices. Use one sampled edge and the teacher's successor value to form each target. This experiment measures compression with access to a known model. It cannot predict the cost of learning the dynamics.
2. Group contiguous state indices in buckets. Start with one bucket as the incumbent, halve the stride down to one, and exclude any choice whose bucket count times action count exceeds the limit. The bound includes unseen pairs. Fit each remaining [Q table](../../src/rl/control/_table.rs) on the same targets using branch means. Unseen values start at zero.
3. Spend 256 episodes on successive halving at one sampled search root. Its winner challenges the incumbent on up to 256 fresh pairs. With risk 0.05 the tuner allocates 0.025 to this first comparison. Only a promotion changes the approved policy. With no challenger, skip validation.
4. Check whether a smaller fitted table makes the same greedy choice for **every legal decision state**, including states missing from training. Select the smallest match. Nested buckets can only split existing entries. This preserves the frozen deterministic policy for this finite environment. It gives no guarantee for values, exploration, further training, or states outside the enumeration.
5. Only now generate 256 fresh starts from a separate seed domain and run every model on them. Each episode lasts at most 100 steps. The CSV columns `winner`, `approved` and `selected` distinguish screening, confirmation, and exact compression. The final comparisons never feed back into these stages.

## Test Success and Model Size

Development seeds run from 0 through 15. These measurements use 64 held-out seeds from 10,000 through 10,063 and the default limit of 256 parameters. Each row averages over seeds. The standard error uses paired differences in success between the selected and widest feasible models. Counts are learned scalar entries. Sparse training can leave many entries unset.

| Task | Rows | Incumbent | Widest | Selected | Paired SE | Widest Entries | Selected Entries |
|---|---:|---:|---:|---:|---:|---:|---:|
| Constant | 128 | .754 | .713 | .754 | .0023 | 100.7 | 2.0 |
| Coarse | 128 | .503 | .555 | .748 | .0049 | 100.7 | 6.5 |
| Alternating | 128 | .501 | .552 | .506 | .0044 | 100.7 | 9.7 |
| Dry lake | 128 | .000 | .766 | .766 | .0000 | 41.5 | 32.8 |
| Icy lake | 128 | .027 | .140 | .145 | .0063 | 41.5 | 22.6 |
| Cliff | 128 | .000 | .000 | .000 | .0000 | 84.7 | 4.0 |
| Slippery cliff | 128 | .026 | .029 | .089 | .0148 | 85.5 | 29.6 |
| Constant | 4,096 | .754 | .753 | .754 | .0004 | 256 | 2.0 |
| Coarse | 4,096 | .498 | .753 | .754 | .0003 | 256 | 7.9 |
| Alternating | 4,096 | .500 | .753 | .753 | .0000 | 256 | 256 |
| Dry lake | 4,096 | .000 | 1.000 | 1.000 | .0000 | 44 | 44 |
| Icy lake | 4,096 | .043 | .718 | .718 | .0000 | 44 | 44 |
| Cliff | 4,096 | .000 | 1.000 | 1.000 | .0000 | 148 | 148 |
| Slippery cliff | 4,096 | .000 | .818 | .818 | .0000 | 148 | 148 |

In the first three tasks, a uniform draw selects one of 128 contexts. Two actions pay one with probabilities 0.75 and 0.25. The better action stays constant, switches at the midpoint, or alternates every context. With 4,096 rows on the coarse task, exact action matching reduced the approved table in 59 of 64 trials. Mean size fell from 96.38 to 7.94 entries. Across all three runs the selected and approved policies had identical test success, reward, and step counts in all 3,456 decisions.

## Why a Useful Model Can Lose

- **Representation.** With a limit of 64, every bucket mixes both parities on the alternating task. All feasible greedy policies have true success 0.5. With 4,096 rows, measured success fell to 0.500 and neither cliff task reached the goal. Both lake tasks still fit.
- **Screening.** With 128 rows on alternating contexts, the widest model won screening only 23 times. The screening winner scored .522 on the final test and only five winners passed confirmation. Raising the cap to 1,024 pairs increased promotions to 16 and success to .514. Extra confirmation cannot bring back eliminated models.
- **Objective.** With 128 rows no deterministic cliff policy in the experiment reached the goal. Selection by success retained the incumbent at mean reward -4,586. Switching the objective to total reward improved the result to -1,647. On the slippery cliff it improved reward from -596 to -250 while success fell from .089 to .009.
- **Reward range.** With 4,096 rows the deterministic cliff winner improved every episode from -100 to -13. Each step can cost 100, so the declared total range is [-10,000, 0]. Every [evidence factor](../../crates/validation/src/evidence.rs) is at most `1 + 87 / 10000`. Even 256 identical gains give log evidence below 2.22, short of `ln(40)`. The gate retained the incumbent for every seed. With 1,024 pairs both cliff variants promoted the widest table on every seed. The deterministic task needed 726 pairs each. Keep valid bounds even when the observed range is much narrower.

## Cost of the Decision

These release measurements give median and P95 microseconds across the 64 seeds on one AArch64 core. Fit includes the incumbent and every challenger. Validation includes environment construction, rollouts, ranking, and confirmation. Test covers 256 episodes for the selected controller alone.

| Task | Rows | Teacher and Data | Fit All | Widest Fit | Validation | Action Check | Test |
|---|---:|---:|---:|---:|---:|---:|---:|
| Coarse | 128 | 33 / 34 | 144 / 162 | 39 / 41 | 158 / 189 | 38 / 63 | 101 / 110 |
| Coarse | 4,096 | 156 / 162 | 1394 / 1420 | 366 / 383 | 156 / 179 | 38 / 45 | 101 / 108 |
| Icy lake | 4,096 | 305 / 320 | 653 / 666 | 172 / 182 | 2427 / 3083 | 9 / 9 | 2164 / 2309 |
| Slippery cliff | 4,096 | 558 / 576 | 1042 / 1058 | 270 / 279 | 4584 / 4954 | 39 / 40 | 3653 / 3997 |

The parameter limit applies per candidate. Retaining all snapshots for diagnostics used up to 510 fitted entries across the context tables, plus map storage and the training data. A tight deployment limit can still require substantial training memory and evaluation time. For each task, seed, and row count, sum `fit_ns` and `test_ns` across candidates to account for all diagnostics. Count each shared collection, validation, and compression measurement once.
