# How Action Order Affects Waiting

**The trap reduction depends on which tied action comes first.** Reversing only ties between identical observed waits erased the advantage of Anchor over Menu in both [Wait](../wait/README.md) panels. The return advantage of Both over Anchor survived. Most of that advantage disappeared when the planner lost evidence that a wait could end.

This post hoc check reuses the two archived panels. Each contains 512 blocks of five known bands and a separate Shift task. No samples, panels, or registered decisions were added. The comparisons describe how the recorded decisions respond to a change in the final fit. They leave the original provisional policy, call order, and budget fixed.

## Tied Waits

On Bridge, action 0 advances with probability one third and otherwise waits. Action 2 always waits. Two observed waits for action 0 occur with probability four ninths. If both actions have shown only waits, Anchor prices each at 7.1875. At an exact tie the [planner](../paths/model.rs) chooses the smaller action number. If that choice survives route repair, it can yield progress that the observations never showed.

The replay changes only a deployed action with no observed fall and no observed destination except its own state. A substitute must meet those same conditions at that state, have the same price, and tie the final action score exactly. It receives the same transition probability of one on that state, so the substitution preserves every observed route. The reverse rule picks the largest eligible action number. This tests a specific tie in the released policy. A full renumbering could also change calibration or repair.

| Extra | Order | Menu Traps | Anchor Traps | Difference by Panel | Return Change | Success Change | Any Fall Change |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Quarter | Original | 178 | 69 | −59, −50 | +0.871 | +1.502 | +0.168 |
| Quarter | Reverse | 186 | 189 | +2, +1 | +0.243 | −0.080 | −0.091 |
| Half | Original | 165 | 71 | −52, −42 | +1.729 | +1.437 | +0.107 |
| Half | Reverse | 182 | 183 | +1, 0 | +1.423 | +0.039 | −0.065 |

Changes compare Anchor with Menu across 5,120 known tasks. The last two columns use percentage points. Requiring equal numbers of observations as well gave the same pooled trap counts. On delayed Bridge the differences of −97 and −87 became +5 and zero. On Shift, −77 and −76 became +4 and zero. Replacing exact score equality with equality of the empirical wait distribution and price gave the same policies for the low and high choices. Floating-point rounding did not explain these results.

The initial policy B also depended on action order. The three known Bridge bands went from zero traps to 121, with ten in Middle and 111 in Delayed. Across the two Cliff bands the count fell from 131 to 96. The two effects run in opposite directions. The separate [Paths](../paths/README.md) experiment uses different banks.

When the tie rule changed, Both and Anchor each gained 120 traps at a quarter round and 112 at a half round. Their mean return differences remained +2.203 and +1.089. A stable difference can coexist with substantial changes to both policies.

## Departure Evidence and Price

A clean action has no observed fall. Suppose the first five outcomes were waits and the sixth a clean departure. The anchored price drops from 7.1875 to 2.546875. To separate the effect of that discount from the value of observing a departure, the replay refits each schedule using four rules. The schedule names in the [summary](../../../../measurements/samples.md) (`summary.tsv`) are Menu and Check. With the published anchored price they give Anchor and Both.

* Anchor retains the initial price on clean waits. For a clean action with any departure, the ordinary price after `n` samples is `1 + 99 / (n + 2)²`.
* Late retains 7.1875 on every final clean action whose first two observations were waits, even after a departure. All observed transitions remain available.
* Mask uses the Late price and replaces subsequent departures of those actions with waits. It rebuilds the empirical graph and route repair. Evidence from every other action stays available.
* Flat charges 7.1875 for every final clean action, even one that left in its first two draws. As with all four rules, a row with any fall keeps its ordinary observations and price.

| Extra | Price | Check Minus Menu Return | Success Change | Any Fall Change | Check Traps | Menu Traps |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Quarter | Anchor | +2.203 | +0.321 | −0.920 | 69 | 69 |
| Quarter | Late | +2.078 | +0.353 | −0.874 | 127 | 128 |
| Quarter | Mask | −0.247 | +0.001 | +0.011 | 66 | 67 |
| Quarter | Flat | +2.152 | +0.353 | −0.896 | 94 | 94 |
| Half | Anchor | +1.089 | +0.092 | −0.451 | 71 | 71 |
| Half | Late | +1.007 | +0.142 | −0.405 | 137 | 137 |
| Half | Mask | −0.027 | −0.006 | +0.011 | 70 | 70 |
| Half | Flat | +0.966 | +0.143 | −0.398 | 86 | 86 |

The [paired differences](../../../../measurements/samples.md) (`coverage.tsv`) compare the return gains in this table within each block. The discount on late departures contributed +0.126 [0.013, 0.238] at a quarter round and +0.081 [0.026, 0.137] at a half round. Keeping those departures visible at a fixed price contributed +2.325 [1.647, 3.003] and +1.034 [0.691, 1.378]. Extending the fixed price to early departures changed the Late gain by +0.074 [−0.448, 0.596] and −0.042 [−0.109, 0.026]. These contrasts apply to all qualifying actions in each schedule. Checks displace other draws, so the differences include changes to the rest of the paid evidence. They cannot isolate the value of a single probe.

## Reading the Tables

Cap 0 is B, cap 4 adds a quarter round, and cap 2 adds a half round. The summary gives original order, reversed exact ties with equal sample counts (`EqualCount`), and reversed exact ties allowing unequal sample counts (`Exact`). When the methods differ the order applies to both. When their names match the right side always uses original order. Differences use left minus right. Counts of new and saved severe outcomes use the Wait cutoffs below −1,000 for Cliff and −200 for Bridge. All rates in the files are fractions. The numbered columns give the two panel results. Intervals use 2.242 paired standard errors over 1,024 independent blocks, averaging the five known tasks within a block for pooled estimates. These exploratory intervals carry no new decision rule.

Coverage counts priority draws under Check and reports how many tasks had at least one. An exit is a departure without a fall on a priority draw. A clean exit also requires no later fall on that action. Policy changes compare Both with Anchor, and changed returns differ by more than 1e−9 in magnitude. The exit and clean subsets of changed returns use the corresponding task flags. The final three return contrasts are Anchor minus Late, Late minus Mask, and Flat minus Late, each applied to the difference between schedules.

## Verification

From the repository root, run the small checks with Python 3.11 or later and a Rust 2024 compiler. They require no measurements.

```sh
p=crates/bench/compare/compute/risk/ordercheck
python3 -BS "$p/test_review.py"
```

For the full replay set `records` to the restored `compute-wait` directory containing `blind1.txt.xz` and `blind2.txt.xz`. The reader checks the original source inventory and both compressed digests. It exposes the last Bellman scores only in a temporary copy. It verifies the published policies, traps, and six deployment scores for B, Menu, Anchor, Check, and Both. For each distinct policy on each task it also checks all eleven scores with both original evaluators. A single logical CPU took about 37 seconds including compilation and comparison of both tables.

```sh
python3 -BS "$p/review.py" --records "$records"
```
