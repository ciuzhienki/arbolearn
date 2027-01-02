# Does the Final Action Rule Preserve the Short Search's Improvement?

## Retrospective design fixed before reading the leaders

The [first comparison](README.md) exposed both actual play and the highest visited Q. It also showed that centering helped short searches more. Keep the same 1536 fits, both budgets, models, priors, schedules, and scoring. This follow-up explains those data. It cannot establish generalization to new samples.

On each original and centered tree compare three decisions after all visits have completed.

1. **Q** selects the highest Q over all visited root edges.
2. **Leaders** restricts that comparison to the edges tied for most completed visits.
3. **Play** uses the [actual recommendation](../../../../src/search/_root/_play.rs). In these fresh halving searches it first compares completed visit counts and then uses the search score, including the prior and transformed Q.

The two Q comparisons choose the lowest index within 1e−9 of their own maximum. Require every actual recommendation to be a leader. A change from Q to Leaders can reflect the removal of the Q choice or a shifted tie band after removing a slightly higher peak. Count the two separately. The difference between Leaders and Play includes tie handling as well as the score. No visit, estimate, or search cost changes within one tree. Changing the reward transformation or visit budget still requires a separate search.

Reproduce each row of the original experiment, including work and every policy, as the prefix of the new row. Check its two-budget checksum against the [original fit index](../../../../crates/bench/measurements/index.md#budget-chance-cross) **before** scoring any contrast. The original recommendations and their returns are already known. Score each new frozen policy on the true task by the same 512-step evaluation. On Contracts, centering must also preserve the Leaders policy.

## Share one measure of the opportunity

At eight visits define S as the return of original Play and C as the return of centered Play. Let P = max(0, C − S). Keep these same three numbers across all comparisons. At 128 visits let U and V be the returns for one readout on the original and centered trees respectively.

| Quantity | Per-fit calculation | Interpretation |
|---|---|---|
| Short score | Return at eight visits for each model and readout | Check for changes to the starting comparison |
| Long score | U and V | Absolute quality |
| Gain | V − C | Value of spending more visits after centered Play |
| Downside | max(0, C − V) | Loss against centered Play at eight visits |
| Retained | min(P, max(0, V − S)) | Amount of the original short gain still present at 128 |
| Matched | min(P, max(0, V − U)) | Amount still attributable to a positive centering difference at 128 for the same long readout |

Retained can be positive when the unmodified long search catches up. Matched can be positive even if both long policies fall below the original short score. Always report absolute quality alongside these two comparisons. Divide the sum of each credit by the sum of P within a task and panel for descriptive percentages. Leave these undefined on Contracts where P is identically zero.

Include **every** fit in every mean and difference. Compute changes from Q to Leaders and Leaders to Play after applying the per-fit formulas. Report sample standard errors across 256 paired fits separately per task and panel. Preserve the worst downside and its seed, frequencies above 1e−9, and both new long and short scores by fit. No rule is fitted or selected here.

## Reproduce

```sh
cargo test --locked --release -p mcts --example budget pooled::chance_cross -- --test-threads=1
cargo run --locked --release -p mcts --example budget -- --chance-leaders > chance-leaders.csv
python3 -BS crates/bench/compare/budget/test_chance_cross.py
python3 -BS crates/bench/compare/budget/chance_cross.py chance-leaders.csv --leaders
```

The last command compares the archived tables. Add `--write` to regenerate only the follow-up tables. The original [commands](protocol.md#work-and-reproduction) still reproduce the first experiment.
