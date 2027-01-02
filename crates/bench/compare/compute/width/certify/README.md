# When Can Two Paths Prove the Same First Move?

**Stop before timing. Keep the exact controls.** On eight scheduling problems a shared-state certificate reduced the work of the best ordinary check at the same depth. Most of the reduction required changing which suffix to solve next. A deeper cut needed fewer answers but spent more building the comparison. On eight routing maps the specialized solver used less work than any method with a cut. Neither family met all [development criteria](protocol.md).

## Decision and Comparisons

Minimize cost over a deterministic graph and return the lowest index among optimal first actions. Reading an exact suffix solves the remainder at one state with a fresh request's shared cache. The [analysis](proof.md) lets the cheapest prefix to that state rule out costlier prefixes while the remaining value is still unknown. Distinct states may share hidden downstream costs. Treating their intervals as independent gives a sufficient test that can miss a proof.

This tests decision proofs on public graphs. It assumes the solver can enumerate the available moves up to a cut. It leaves the [library's visit allocation and proof rules](../../../../../../docs/design/bounds.md) unchanged. No comparison with a learned evaluator or the default search's action quality follows.

The number after each rule is the move depth of the cut. **Value** proves the optimal cost and action. **Ordinary** stops at a proof from separate action intervals. **Owner** uses the common suffix. All three query the smallest lower pair first. **Rival** and **Other** instead target threats to the current first choice under ordinary and shared bounds respectively. **Special** solves directly using the same exact solver as the paid suffix queries. **Full** inspects every reachable candidate once.

The [summary](../../../../measurements/samples.md) (`screen.tsv`) gives totals over eight requests per family. Every exact method returned the full solver's canonical action on every input. The hindsight column counts the fewest distinct answers sufficient for the shared proof under the original intervals. It assumes the best order for each input. The last two columns count work before and after adding sorting keys, label updates, and proof checks. The counts represent different operations. They do not measure latency.

| Task | Rule | Answers | Hindsight | Candidate Steps | With Checks |
| --- | --- | ---: | ---: | ---: | ---: |
| Jobs | Full | N/A | N/A | 196,608 | 196,608 |
| Jobs | Special | N/A | N/A | 36,517 | 38,665 |
| Jobs | Value2 | 98 | N/A | 31,931 | 35,565 |
| Jobs | Ordinary2 | 95 | N/A | 31,642 | 35,261 |
| Jobs | Owner2 | 92 | 64 | 31,136 | 34,806 |
| Jobs | Rival2 | 95 | N/A | 31,642 | 35,382 |
| Jobs | Other2 | 72 | 64 | 29,108 | 32,751 |
| Jobs | Rival4 | 33 | N/A | 57,186 | 105,799 |
| Jobs | Other4 | 10 | 10 | 55,416 | 82,869 |
| Stations | Full | N/A | N/A | 1,581,312 | 1,581,312 |
| Stations | Special | N/A | N/A | 127,439 | 184,783 |
| Stations | Ordinary2 | 245 | N/A | 199,988 | 268,423 |
| Stations | Owner2 | 245 | 197 | 199,988 | 268,423 |
| Stations | Rival2 | 205 | N/A | 199,155 | 268,384 |
| Stations | Other2 | 205 | 197 | 199,155 | 268,109 |
| Stations | Rival3 | 130 | N/A | 423,676 | 746,942 |
| Stations | Other3 | 72 | 64 | 422,787 | 744,838 |

### What Changed the Bill?

**Jobs.** At depth two, replacing the proof alone saved three queries and 455 units with checks. Changing the order under the new proof saved another 20 queries and 2,055 units. Changing the order under ordinary bounds saved zero queries and added 121 units. The order and certificate interact. Other2 beat Ordinary2 by 7.12% on the second count overall but cost up to 228 more on a single input. The gate also requires fewer answers than the lowest ordinary answer count **across depths**. Other2 used 72 against Rival4's 33. Other4 needed no answer on five inputs. Its preparation alone cost 53,952 candidate steps, exceeding Ordinary2's complete 31,642.

**Stations.** After two moves the state still identifies the first destination. Owner2 and Ordinary2 agree. Other2 and Rival2 differ only in checks. After three moves histories can merge. Changing Rival3 to Other3 cut calls by 44.62% but candidate steps by just 0.21%. Both reuse most of the same exact continuations. Even preparing that cut requires 352,512 candidate steps against Special's 127,439 for complete decisions.

### Could Another Query Order Pass?

**No, for these fixed cuts, bounds, and solvers.** The [additional checks](test_bounds.py) compare the hindsight minima at the shallower cuts, 64 and 197, with the ordinary totals of 33 and 130. Deeper preparation alone fails the work comparison.

There is also a physical reason to stop in Stations. No instance had a proof before the first depth-two answer. Computing one calls the exact solver on one state now, 32 next turn, and all 1,024 states at each of four later turns. Each state needs at least one penalty check. The sorted lists require 32 base evaluations now and 1,024 per later turn. That means at least 4,129 checks and 5,152 base evaluations per map. With 106,752 preparation steps over eight maps, even this optimistic bill reaches **181,000 candidate steps**. The second count separately requires at least **238,856** units, including prefix labels, the initial scan, and one sorted key per base. This exceeds Special's 184,783 with checks. Both bounds concern the specified implementation. Changing the work done by its first call could change the comparison.

A [separate pricing calculation](prices.md) tests when charging for each suffix answer changes the least expensive method.

## Predictions and Opposition

Choosing a feasible upper cost without any suffix query is a prediction. On Jobs, direct priority, one forced job before priority dispatch, and the depth-two prediction lost value on four, five, and two inputs respectively. Their worst losses were 228, 186, and 186 tardiness units. The depth-four prediction matched every canonical choice and entered the eligible controls. Only five of those choices already had a shared proof. On Stations the two-step direct forecast lost one tick on one input. The cut predictions lost one tick on three and two inputs respectively. Never install these estimates as exact leaves.

The prefix argument assumes one objective. On one [Tag](../../parallel/waves/world.md) map, letting the first player choose the opponent's reply changed 719 moves across 2,352 starts despite using exact continuations after the reply. Of those changes, 646 lost value against a real opponent. The worst loss was 28 ticks. These starts share a map.

## Accounting and Reproduction

The first count adds prefix transitions, newly examined candidates, bound items, feasible movements, and separate station penalty checks. A single pass computing both job bounds counts each placement once. The second adds sorted keys, propagated labels, and inspected frontier entries. Recursive lookups include terminal calls and are shown separately. Neither count prices bit operations, allocation, or cache traffic. Inputs are public. The independent scoring references inspect 24,576 subset edges per Jobs input and 262,144 edges per Stations map. They supply no decisions or observations to the planners.

The [source list](source.sha256) binds the original development calculation. The opportunity checks are retrospective. From the repository root use Python 3.11 or later.

```sh
d=crates/bench/compare/compute/width/certify
sha256sum --check "$d/source.sha256"
python3 -BS -m unittest discover -s "$d"
python3 -BS "$d/study.py" --check
```

This [level 2 experiment](../../../../../../docs/alpha/foundations.md#what-can-enter-the-library) used a single shared Linux x86-64 CPU thread. Python 3.12 and 3.15 reproduced the integer results. There were no timed comparisons or blind panels. Reconsider where suffix values are truly expensive and independent, or where prefix information is already available before planning.
