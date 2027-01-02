# What Is the Maximum Saving?

## One Hidden Layer

Use I inputs, W hidden units, A actions, and biases. Set C = (I + 1)W for the representation and H = (W + 1)A for one head. The online model has P = C + H parameters. For a reference with Adam, count weights and both moments at one scalar per entry. A complete frozen target adds P. A learner using K online heads and one saved head needs 3(C + KH) + H entries if it stores moments only for trainable parameters. With moments on every packed column it needs 3(C + (K + 1)H).

The separate saved head beats 4P when C > (3K − 3)H. The packed version needs C > (3K − 1)H. Counting weights alone gives the weaker condition C > (K − 1)H. These formulas exclude temporary gradients, activations, clocks, replay, checkpoint copies, and allocator behavior. They describe logical arrays, independent of whether unchanged tensors alias one another.

For [the small network](../minimum/protocol.md), I = 3, W = 32, A = 3, C = 128 and H = 99. Take 30 current rows and 20 live successors. Each multiply and add pair counts as one product below, conventionally two floating-point operations. The [calculator](heads.py) charges two input projections and three output projections per differentiated current row, including the backward pass. One live forward costs W(I + A). Shared variants compute just the required head columns. The authors' packed implementation may perform extra work. No cost for the optimizer, copies, masks, biases, or activations enters this table.

| Path | Scalars with Separate Saved Weights | Scalars with Packed Heads | Products per Update |
| --- | ---: | ---: | ---: |
| Complete target, max | 908 | n/a | 18,240 |
| Complete target, Double | 908 | n/a | 22,080 |
| Immediate | 681 | n/a | 18,240 |
| Shared Double, K = 1 | 780 | 978 | 20,160 |
| Shared max, K = 1 | 780 | 978 | 18,240 |
| Shared max, K = 2 | 1,077 | 1,275 | 28,800 |
| Shared max, K = 9 | 3,156 | 3,354 | 102,720 |
| Closed Double, scores only | 741 | n/a | 14,400 |

Sharing features saves a successor encoder pass in Double when the scores differ. Ordinary max already needs only one. The [single-device grouped path](../../../../../burn/src/dqn/_prepared.rs) can already share identical scores immediately after a copy inside its transaction. That synchronized Double step has the max count here.

For the last line, [all possible successors](../regions/task.rs) belong to 20 training states. All are also current inputs on each full batch. Holding their 60 previous scores suffices for this closed problem when the model is deterministic and acts independently on each row. A [prior learner](../learn.rs) keeps the target as well as a table, and [Slope](../slope/network.rs) uses a 30-row target table. Omitting the model would prevent arbitrary target queries and reconstruction of its weights. The CPU experiment retains it.

## The Older Indexed Control Matters

The preceding table uses dense derivatives for all A action columns. This section follows a different CPU implementation with a sparse derivative for one taken action. Comparing the two tables as if they described the same implementation would give the wrong cost for the head.

The [three CPU profiles](../../../../../burn/bench/q_control/reuse.rs) have width 127 and enumerate every legal state and action once per update. The [ordinary CPU path](../../../../../burn/bench/q_control/plan/cpu.rs) projects just the chosen action for training. With B rows, L live successors and J total legal actions on these successors, the current gradient costs BW(2I + 3) products. Each successor model costs W(LI + J). Double evaluates two. The [static calculation](opportunity.py) integrates the [grid transitions](../../../../../envs/src/grid.rs) and the [inventory demand law](../../../../../burn/bench/q_control/problem.rs) over one complete batch. For the lake, mixing directions preserves total mass on each direction across the four actions.

| Profile | B | E[L] | E[J] | Double Products | Reuse All Current Scores | Old Indexed Path, Common Work |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cliff | 148 | 147 | 588 | 3,802,380 | 1,860,804 | 1,184,148 |
| Lake | 44 | 34 | 136 | 368,300 | 195,580 | 128,524 |
| Inventory | 55 | 55 | 256.25 | 449,262.5 | 202,565 | 134,493 |

Reading all predictions from the B current rows would eliminate both successor projections, saving 47% to 55% of these products against the ordinary cursor. The existing [indexed control](../../system/cache.rs) already does better. It evaluates U distinct inputs, restores original rows before gradient reduction, and pays BW(I + 2) + UW(I + A) products plus a target projection costing UW(I + A) on refresh. U is 37, 11, or 13. Even if the target is recomputed every step, the full B-row alternative costs at least 23% more products on each task. We therefore keep that alternative at the calculation stage.

The indexed control compares each target weight with its saved bits at every step until the first difference. At a known copy the next online projection can supply the target table directly. For T updates per copy with changing weights, removing that extra projection saves at most the following shares of the indexed product count. This ignores saved comparisons and table transfers. Time can move differently.

| Profile | T = 1 | T = 2 | T = 7 | T = 28 |
| --- | ---: | ---: | ---: | ---: |
| Cliff | 17.11% | 9.35% | 2.86% | 0.73% |
| Lake | 17.86% | 9.80% | 3.01% | 0.77% |
| Inventory | 18.10% | 9.95% | 3.06% | 0.78% |

If time were proportional to product count, a saved share p would give a speed ratio of 1/(1 − p). The corresponding ratios are 1.103 to 1.110 at period two and at most 1.032 at period seven. We use period seven as a low-saving control. Period one has a cheaper specialized alternative that needs no delayed model at all. It receives no timing claim here.

Each dense pair of score tables consumes 1,184, 352, or 520 bytes in single precision. The old extra copy for detecting target changes takes 26,940, 10,684, or 9,672 bytes. The [CPU cursor](../../../../../burn/bench/q_control/plan/cpu/decision.rs) still needs its two models, both Adam moments, and staging buffers. Indexing also consumes memory. Even two-byte state identifiers over 1,024 batches would take 604,160, 159,744, or 225,280 bytes in expectation. The actual index uses native `usize` entries plus batch offsets, distinct inputs, and an activation table. On a 64-bit host the identifiers alone cost four times those illustrative figures.

### A Separate Opportunity in the Backward Pass

The indexed algorithm still restores all B rows before reducing gradients. In real arithmetic, one can first add the derivatives at repeated hidden activations and then multiply by the U distinct inputs. This replaces BWI by UWI while retaining both chosen-action products per row. The three common costs become 507,492, 61,468, and 65,151 products, reductions of 57.14%, 52.17%, and 51.56%. The inputs are dense vectors with a distinguished coordinate. An identity matrix would permit a simpler lookup.

Changing the reduction order can change a floating-point sum. For example, first adding 1 to 2²⁴ in single precision and then subtracting 2²⁴ gives zero under rounding to nearest with ties to even. Adding 1 after cancellation gives one. A separate study of the grouped derivative must measure numerical differences and policy outcomes before claiming a saving. It is excluded from the exact check.

## Large Supports

With U possible keys and M independent uniform requests during one target lifetime, the expected number of distinct keys is U(1 − (1 − 1/U)ᴹ). At 6,400 requests the expected fraction of repeat queries is 84.03% for U = 1,024, 26.14% for 10,000 and 0.32% for a million. A lazy frozen cache can avoid at most these fractions of the requested frozen projections under that law. Online projections change each step.

For a hypothetical 512 × 256 × 16 model, the representation has 131,328 parameters and one head has 4,112. Even K = 9 fits the packed inequality. A complete frozen table needs 16,384, 160,000, or 16 million entries at the three support sizes. The full model has 135,440. A lazy table still needs a source for unseen keys. The previous index falls back when U exceeds one batch. These examples illustrate the effect of support size. The [continuous braking example](../../../../../burn/examples/braking.rs) does not guarantee a small closed support.
