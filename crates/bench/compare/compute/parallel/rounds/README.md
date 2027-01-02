# When Can Halving Batch Visits to One Root?

**Batch the first predictions in serial order on a fresh tree.** A complete round fixes how many visits each survivor gets. It can still leave both the visit order and the choice inside a subtree dependent on earlier returns. The [executable examples](order.rs) change the recommended move by delaying just one reply. They concern the CPU search and make no timing claim.

## Reproduce

Use the repository root and a Rust toolchain that supports the project. The commands build the core once with the search feature. To reuse a compatible local library, skip the first `rustc` command and point `--extern` at that library. No GPU or records are required.

```sh
mkdir -p archives/lab
w=$(mktemp -d archives/lab/rounds.XXXXXXXX)
p=crates/bench/compare/compute/parallel/rounds
rustc --edition=2024 --crate-name=arbolearn --crate-type=rlib \
  --cfg 'feature="search"' src/lib.rs -o "$w/libarbolearn.rlib"
rustc --edition=2024 --test -Dwarnings --extern arbolearn="$w/libarbolearn.rlib" \
  "$p/order.rs" -o "$w/order"
"$w/order" --test-threads=1 --nocapture
```

## First Pass

[`Search::step(k)`](../../../../../../src/search.rs) places **up to** `k` visits and appends requests. It can complete visits immediately. The initial root evaluation costs a request and zero visits. The serial control resolves each request before routing another visit. [Batch delivery](../../../../../../src/search/_backup.rs) applies validated replies in slice order.

For a newly evaluated decision root, use the [original shortlist](../../../../../../src/search/_root.rs) with its masks, stored priors, and any Gumbel draws. The CPU default draws once per edge, including excluded edges. On a fresh tree, untouched candidates share one finite completion. The standardized comparison uses the original draw plus log prior and the original tie order. The [opening shortcut](../../width/opening/README.md) already exploits this property. Keep only the prefix that fits the budget.

The first test sets all 16 priors equal and uses seed zero. The root predicts zero. Action zero predicts one and the rest predict `2^-27`. Compare three routes.

- Resolve each `step(1)` before the next. Action zero comes seventh.
- Issue 16 calls to `step(1)` before evaluation. Use one `resolve_batch` in request order. This reproduces the serial request order, root statistics, and scale.
- Issue one `step(16)` and deliver its rows in request order. The [packet allocator](../../../../../../src/search/_root/_quota.rs) sorts by edge. Action zero comes first. Every edge gets the same count and Q as before, but the squared errors accumulate in a different order. The bits of `standardized_scale(1)` change from `4016a09e667f3bcb` to `4016a09e667f3bcc`.

## A Second Pass Can Change Order

Use a budget of 12, three root weights of 16, 2, and 1, and zero noise. The first three visits return 0, 0, and 1 in units of 1/1,024. The [root ranking](../../../../../../src/search/_root/_ranking.rs) uses log prior plus scaled Q. The scale per tick is now `sqrt(6)`, between `ln(2)` and `ln(16)`. The order by score is 0, 2, 1.

Visit four under action 0 returns 10 ticks. The scale falls to `sqrt(16/101)`, below `ln(2)`. The remaining two actions swap places. The second test gets 0, 1, 2 on this pass with serial delivery and 0, 2, 1 when delaying only the fourth reply until after routing visit five. All three children still take their first interior action. This example isolates root order.

## A Pair Changes the Move

The third test uses one player and the same units. It reports Q in ticks. Actions 0 and 1 have equal root weights. In the wider tree the other 14 weights are 1/1,024 of either. Every interior decision has weights 3 and 2. Run both with zero noise and with the default draws at seed one.

Just before the pair, each leading action has two visits and Q of half a tick. Under action 1, the visited move has Q of one tick and the other gets a completion of half a tick. With scale `s` per tick the probability of the visited move is `3 / (3 + 2 exp(-s/2))`. [Tracking](../../../../../../src/alloc/_gumbel.rs) compares deficits `2p - 1` and `2(1 - p)`. The first wins above 0.75. The next observation under action 0 differs from its parent by −10 ticks. It raises the [shared sum of squares](../../../../../../src/alloc/_noise.rs) from 2 to 102, pushing the probability below 0.75.

The paired versions call either `step(2)` once or `step(1)` twice before delivering the replies. Immediately after the pair the two leading root edges each have three visits in all runs. The two moves below action 1 have counts (1, 1) with serial delivery and (2, 0) with either paired route. Resume single visits to the original budget.

| Candidates | Budget | Paired Visits | Final Serial Q for Actions 0 and 1 | Final Paired Q for Actions 0 and 1 |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 6 | 5 and 6 | −8/3, −29/3 | −8/3, 2/3 |
| 16 | 32 | 25 and 26 | −2, −243.75 | −2, 12.25 |
| 16 | 128 | 33 and 34 | −4/15, −154.5 | −4/15, 673/30 |

Every serial run plays 0. Every paired run plays 1. The smallest example has no terminals. In the wide cases both competing paths under action 1 reach terminals. The short examples deliberately exceed the recommended `packet_limit()` of one. At 128 visits the pair fits the recommendation of four and still changes the move. The driver chooses whether to enforce the limit.

## Conditions for Exact Work

- Require predictions that are identical for a given input across batch sizes and orders. Preserve draws, action ties, and node allocation order. A shared cache can reuse a pure prediction. Shared statistics, a cycle, or previous visits can change which edges need work. Respect proofs, chance paths, stops, cancellations, and resource limits. Fall back to serial routing when independence is unclear.
- Drain earlier work before a [phase boundary](../../../../../../src/alloc/_halving.rs). Apply the cut before selecting another action. With equal counts, fixed survivors, no saturation, and enough budget, one full round gives each survivor a visit. A partial round or delayed admission needs the live selection rule. Even inside a full round, the order can change with the score scale.
- If every surviving child has just its own prediction and a fresh decision menu, its first outgoing choice depends only on its prior and tie order. Precompute one prediction per such survivor and replay the serial root choices, attaching answers only when selected. Later visits need a proof that each internal choice is independent of pending replies. A speculative implementation must recheck the selected path and state before committing, discard stale work, and charge every prediction. Freezing the scale for a batch defines a separate policy.

The [device plan](../../../../../device/src/plan/start.rs) already orders first visits. The [kernel](../../../../../device/src/kernel/steps.rs) follows that order and skips complete fixed rounds at depth one. The [model search](../../../../../../src/search/model.rs) also recognizes fixed rounds. The same-root opportunity is strongest for expensive independent predictions. Static table reads offer less work to overlap. Independent roots and [quota-based recursive search](../segments/README.md) have different dependencies.
