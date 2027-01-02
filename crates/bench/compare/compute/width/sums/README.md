# When Can a Constant Total Prove the Wrong Move?

**The repair removed every observed false proof.** A total that holds exactly at every terminal can fail after rounding chance returns. Even in a deterministic chain, adding lower endpoints can round up and exclude a better reply. The repair in `src/search/_bounds.rs` uses outward subtraction under strict enclosure and forgoes this inference for ordinary nonzero totals. It leaves the search policy unchanged.

The [fixed diagnostic](protocol.md) compares two builds on 888 cases. It expands two known failures and checks a small integer game. Counts describe the constructed cases. They do not estimate incidence in other games.

## Synthetic Cases

Every search reached `Solved`. Both visit caps gave the same results. These are counts **per cap** with a declared total and ordinary bounds. Arrows run from the baseline to the repair.

| Family | Cases | False Proofs | Visits | Evaluator Calls |
| --- | ---: | ---: | ---: | ---: |
| Decision chains | 144 | 24 to 0 | 1,344 to 1,416 | 432 to 432 |
| Lotteries | 672 | 168 to 0 | 4,368 to 4,704 | 1,344 to 1,344 |

In chain 0 the middle player should continue for an extra `2^-55`. The baseline instead capped that reply at 1/8 and certified a root payoff of 5/8. Continuing actually gives the root player `3/8 - 2^-54`. The repaired search takes the sure 1/2 after ten visits instead of seven. The failure occurred only with the smallest gap and the original legal order, at both scales and every rotation.

In lottery 160 the last outcome pays player zero one unit with probability `1/16 + 2^-54`. Player one's return rounds to 15/16. Subtraction from one loses the advantage over a sure 1/16. The baseline chose the sure action, and the repair chose the lottery. All 168 positive gaps of this size before scaling exposed this error. Ties, negative gaps, and the larger positive control passed.

The [oracle](cases.py) checks every root coordinate after each step and resolution through the intersection of the reported bounds. In the repaired ordinary mode, the same 168 lottery boxes still miss a real-valued opponent payoff per cap. They contain its specified binary64 result. Use `ENCLOSE_RETURNS` when the target is the mathematical expectation. Both builds passed the strict checks. Removing the declaration gave identical records across builds on all 3,552 searches per build.

## Dots and Boxes

For each cap the search visited all root actions on all 72 boards. The [results](../../../../measurements/samples.md) (`results.tsv`) separate player counts. With the declaration enabled, the aggregate work was as follows.

| Cap | Bounds | Solved | Visits | Evaluator Calls |
| ---: | --- | ---: | ---: | ---: |
| 32 | Ordinary | 9 to 9 | 2,285 to 2,285 | 1,660 to 1,658 |
| 32 | Strict | 9 to 9 | 2,283 to 2,285 | 1,658 to 1,660 |
| 128 | Ordinary | 36 to 36 | 6,288 to 6,482 | 3,307 to 3,307 |
| 128 | Strict | 28 to 36 | 6,988 to 6,288 | 3,307 to 3,307 |

Every certified action passed the guarantee over all replies. The strict mode gained eight proofs at 128 visits, all on two-player boards. At the same cap, ordinary mode needed 194 more visits across all player counts. A visit can reuse a state without another prediction. These counts leave the cost of interval arithmetic and extra scans unpriced.

The repair still chose an unsupported action on 32 boards at the lower cap and 24 at the higher one, all at budget exhaustion. Each cap also had two ambiguous choices. All four settings had these same counts. In the two baseline runs ending in `Stuck`, one per cap under strict bounds with a declaration, a lack of further visits did not establish a proof. As a descriptive check, eight action labels changed across the four declared settings. Seven kept the same exact mover score. On case 826 at 32 visits with strict bounds, one box became two against an optimum of three. To check these changes, pair rows by case, cap, and both flags. For each changed board, compare the mover coordinates in `replies(start(case.n, case.prefix))[action]` from [cases.py](cases.py).

## Reading the Evidence

In the table, S, L, and D denote chains, lotteries, and boards. Each row gives totals. `false_proof` and `unconfirmed_proof` count solved choices outside the possible set and inside it without a guarantee, respectively. `unsupported` and `ambiguous` apply those checks to all choices. Independent downstream ties give an outer set on a shared graph. The tests demand coverage of that whole set. `missed` counts any excluded vector and `all_out` counts exclusion of every vector. `real_miss` always uses exact expectations. `visited` sums distinct tried root actions, and `covered` counts searches that tried a possible optimum. Calls equal evaluation rows. Nodes count stored states.

Run the small tests from the repository root with Python 3.11 or later. The second command requires the two archived records.

~~~sh
d=crates/bench/compare/compute/width/sums
python3 -BS -m unittest discover -s "$d"
python3 -BS "$d/review.py" --records "$d/records"
~~~

For a fresh run, use the [measured source](inputs.sha256) or a `compute-sums` export. This needs Git for local patch application and Rust 1.101.0. The [collector](collect.py) reconstructs the [baseline](before.sha256) by reversing the two compiled source changes only in a temporary copy. It checks both sets of source hashes. The original run used Python 3.15.3 on Linux x86-64, one CPU, and no Cargo. Review with Python 3.11.18 matched the [uncompressed rows](rows.sha256) and summary.

~~~sh
mkdir -p archives/lab
out=$(mktemp -d "$PWD/archives/lab/sums.XXXXXXXX")
python3 -BS "$d/collect.py" --source . --out "$out"
python3 -BS "$d/review.py" --source . --records "$out"
~~~
