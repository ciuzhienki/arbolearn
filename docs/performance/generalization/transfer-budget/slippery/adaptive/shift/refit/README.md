# Learning a Skill from Mixed Outcomes

The [earlier study](../README.md) recovered one skill from 512 successful demonstrations. Here only **155 of 768 episodes** reached the goal. The other 613 timed out. In 48 of the 96 histories the learner produced no usable skill. We kept those histories and compared the same three menus on seven motion laws and two budgets.

## Which Episodes Should Count?

Each eight-episode history used either 15% intended motion with eight visits or one third with two. These two factors vary together. Each one-slot skill could use successful episodes only or all eight episodes, where a timeout carries zero gain relative to the source baseline. The [protocol](protocol.md) also includes the menu of primitives alone. The two fitted menus were identical in 73 of 96 histories. At most one skill was available. The graph matcher is restricted to commands that use one action throughout.

The table compares paired 64-step outcomes from uniformly distributed live starts. All menus use the spending rule below. There are 16,128 pairs per row. Intervals written with ± give one standard error across the 96 history means. Changes in goal and fall probability are percentage points.

| Menu Comparison | Return Change | Goal Change | Any Fall Change | Wins / Ties / Losses |
|---|---:|---:|---:|---:|
| All episodes vs. successes | +0.393 ± 0.095 | +0.644 | −0.053 | 2,188 / 12,397 / 1,543 |
| All episodes vs. primitives | +0.598 ± 0.102 | +1.219 | −0.038 | 4,403 / 8,643 / 3,082 |
| Successes vs. primitives | +0.206 ± 0.083 | +0.574 | +0.015 | 3,912 / 8,947 / 3,269 |

Across all three menus, more evidence for the source skill helped the average starting state. From reset the change for all episodes versus primitives was −0.012 ± 0.011. The benefit depends on the start distribution.

## When to Buy Extra Probes

Every menu pays 1,184 setup draws, eight per primitive at each live state. Count observations that differ from the most frequent outcome for that state and action. A fall and an ordinary arrival at reset are distinct. Gate chooses Whole at 37 or fewer disagreements. Whole uses all calls for UCT and vetoes a command with an observed fall during its first execution. Above 37 disagreements, Gate chooses Adaptive, which spends part of the same budget on separate probes. The rule uses only setup observations known before search.

| Calls per State | Gate vs. Adaptive | Reset Change | Goal Change in Points | Any Fall Change in Points |
|---|---:|---:|---:|---:|
| 96 | +0.748 ± 0.244 | −9.99 ± 3.01 | +2.142 | −0.152 |
| 768 | −0.194 ± 0.023 | −1.29 ± 0.17 | +0.029 | +0.173 |

The small-budget mean concealed losses from reset. The larger budget reversed the mean advantage. These exploratory findings motivated a [new test](confirm/README.md) that tightened the threshold and varied it by budget.

## Reproduce

The [archive](../../../../../../../../crates/bench/measurements/index.md#general-transfer-shift) holds 115,008 lines. Repeated libraries reference their identical counterpart on the same seed. A separate two-core x86-64 run reproduced the AArch64 archive byte for byte. The [reviewer](review.py) rebuilds the [table](../../../../../../../../crates/bench/measurements/samples.md) (`summary.tsv`). Law indices 0 through 6 mean 100%, 99%, 97%, 95%, 90%, 70%, and one third. A search comparison averages over 37 states. Histories serve as the units for uncertainty estimates.

Use the [parent instructions](../README.md) to build the generalization test executable and set `binary`. Run from the repository root.

```sh
set -e -o pipefail
d=docs/performance/generalization/transfer-budget/slippery/adaptive/shift/refit
(cd "$d" && sha256sum -c protocol.sha256 records.sha256)
python3 -BS "$d/../check_sources.py"
python3 -BS "$d/test_review.py"
python3 -BS "$d/review.py" | diff -u "$d/summary.tsv" -
out=$(mktemp -d)
python3 -BS "$d/gather.py" "$binary" "$out/outcomes.csv.xz" --jobs 4
cmp <(xz -dc "$out/outcomes.csv.xz") <(xz -dc "$d/outcomes.csv.xz")
```
