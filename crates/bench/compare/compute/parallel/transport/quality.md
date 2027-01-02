# Decision Quality and Work

Call [`quality.tables(expected, labels)`](quality.py) after the [worker checks](interface.md). Use the audit replies and the [exact labels](exact.md) for all 128 roots in [file order](positions.md). The scorer checks coverage of the request grid, output columns, visit order, and work totals. The reader separately checks each recorded transition against the board.

## Count Positions Once

Keep each service size, visit budget, mode, and number of empty squares separate. Each group of 64 boards starts at index 0 or 64. Individual service uses every fourth index, giving 16 roots. Batch service uses all 64 roots in two requests. These sets overlap. Never pool them or add samples for repeated timings, CPU allowances, or the second execution in each audit. The 432 audits give 48 rows in `quality`.

Each move has an exact outcome for the mover under optimal continuation. A win gives 1, a draw 0, and a loss −1. Average the chosen outcomes for `return_mean`. Subtract each outcome from the best legal outcome on that board for regret. Report its mean, its maximum in `worst`, and the counts of zero regret in `optimal` and two units in `severe`. A forced loss counts as an optimal choice. Only turning a possible win into a loss is severe.

A root counts toward `covered` when at least one optimal move received a visit. Divide by `roots` for `coverage`. Sum the improved policy mass over **all** tied optimal moves before averaging over roots for `target_mass`. For `weighted_return`, use the same reported weights on all legal moves, multiply by their exact outcomes, and average the sums without rescaling. This evaluates the policy under exact continuation. The worker's `policy_value` combines search estimates in fixed player order.

## Count Executed Rows

As in the [resident summary](../resident/decisions.py), report the work of one search per audited request. Each request makes `budget + 1` calls, including the root. Sum calls in `waves` and charge `n` rows per call in `physical`. Count each active event in `expansions` and add the roots for `logical`. New terminal children count in `terminal`. The remaining logical rows use model estimates and count in `estimated`. All other physical rows are `padding`. Both terminal and padding rows incur inference cost.

Divide logical and estimated rows by calls for `effective_batch` and `estimated_batch`. For example, a batch of 32 roots with 32 visits costs 1,056 physical rows even when few expansions remain. Its audit runs twice, costing 2,112 rows. The trace describes the repeat. Charge warm and timed calls separately when accounting for the full run.

## Compare the Same Board

The 88 rows of `agreement` cover 11 directed pairs per cell, including both directions of the queue and capture comparison in the [timing screen](criteria.md). Swapping the direction uses the same evidence. Report three separate checks.

| Field | Requirement on Every Paired Root |
| --- | --- |
| `equal_return` | The chosen moves have equal exact outcomes. A change between tied moves qualifies. |
| `discrete_identical` | Actions, visit vectors, active events, and row and terminal counts agree. |
| `binary_identical` | The discrete check passes and every returned real value agrees, including the sign of zero. |

Expect binary agreement among the three GPU schedules and between `bridge` and `replay`. The ordinary host path uses a different input layout. CPU and GPU tree arithmetic can also differ. Equal decisions alone cannot isolate a timing effect. Transfers, stream placement, and waits can change together. If the paths diverge, their times can include different search work even at fixed physical batch size.

- **Paired loss.** Subtract the left outcome from the right on every root. Negative values favor the left. Count improvements, regressions, and two-unit regressions in `better`, `worse`, and `severe`. Report the signed mean in `mean_loss` and the largest positive loss in `worst_loss`, or zero when none occurs. Equal means can conceal severe regressions.
- **Changed roots.** Count differences in final actions, visits, traces, expansion counts, and terminal counts in `actions`, `visits`, `traces`, `rows`, and `terminal`. Count each root with any real difference once in `real_roots`. Each real column also has a maximum absolute difference over all components and roots. A change of zero sign gives a gap of zero.
- **Changed events.** Match active events by root and visit. Count unmatched events in `only_left` and `only_right`. Count a common visit with a changed parent, action, or terminal flag in `changed_events`. Count visits with a new terminal on just one side in `terminal_events`, including missing events.

To reproduce a discrepancy, use the lowest board index with any difference in `first_difference`, the first maximum regression in `worst_root`, or `first_trace_root` and its first differing visit in `first_visit`. Missing locations appear as `NA`. For zero-based board index `i`, read both audits at the stated budget and size, start `i - i % n`, lane `i % n`. Match by the visit stored in each event. Reused leaves can skip visit numbers. Parent states can coincide at distinct nodes. The audit cannot establish hidden predictions, node identity, or the path of a timed call without a trace.

Run `python3 -BS test_quality.py` here for [synthetic checks](test_quality.py).
