# Following a Single Continuation on a Fixed Tree

**Stop at development. Keep the standard recommendation.** Following the visit leaders down one branch made the average first decision worse in both tasks. It also missed good delivery plans that the same search had already evaluated. The [registered rule](protocol.md) stopped the study before it generated validation inputs. All results are exploratory. They can reject further spending under this rule but cannot establish a general loss or select a new default.

## Development Screen

The 32 delivery instances (L) each serve 16 customers. The 32 Connect Four positions (F) each have 16 empty cells. Each input crosses uniform and informed priors, two deterministic rollouts, and 32 and 128 visits. Each row below averages 128 paired decisions. Regret is the loss in exact first-action value divided by the span of legal values in L or by two in F. Flat positions contribute zero. Smaller is better.

| Task | Visits | Native T16 | Frozen P/N | Selected Fixed | Direct I | One Step A | Retain K/N | Specialized |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L | 32 | 0.03637 | 0.04947 | 0.03427 | 0.04251 | 0.04464 | 0.03249 | 0.03621 |
| L | 128 | 0.02698 | 0.04036 | 0.02698 | 0.04251 | 0.04464 | 0.02339 | 0.03165 |
| F | 32 | 0.08203 | 0.08203 | 0.06250 | 0.12500 | 0.12500 | 0.07813 | 0.06250 |
| F | 128 | 0.05078 | 0.06250 | 0.03516 | 0.12500 | 0.12500 | 0.05469 | 0.03906 |

The development winners among twelve fixed controls were W16, T16, P16, and W16 in table order. Their scores include selection on the same inputs. P16 here denotes PUCT. P/N denotes the proposed read on T16. The specialized methods were a beam of four and iterative deepening alpha-beta, both using informed move ordering at both priors. I directly applies the informed ordering. The other direct policy Z duplicates I with informed priors and takes the first legal action with uniform priors. A evaluates a complete rollout for each possible first move. Differences in actual work appear in [costs](../../../../measurements/samples.md) (`costs.tsv`).

T16 visited every legal first action. An oracle choosing among the visit leaders could have improved at least one decision on 22 delivery instances and five game positions. The attainable mean gains were 2.17 and 2.15 percentage points. P/N instead **lost 1.32 and 0.59 points**. The paired intervals for gains were [−3.12, +0.47] and [−1.95, +0.77] points under the planned 14-contrast adjustment. Both include zero. No validation test ran.

- On L, P/N changed 51 of 256 decisions, improving 13 and worsening 38. Seven changes lost at least a quarter of the legal span. They affected five of 32 distinct inputs. Three severe gains affected two inputs.
- On F, 15 positions had flat exact payoffs. There were 188 decisions with a tie in visits. Of 61 changed decisions, two gained one point, three lost one point, and one changed a win to a loss. The remaining 55 changed only the action. Averaging all eight settings per position left just two nonzero input differences. Both were negative.

## Why the Objectives Differ

On L, choosing P/N and executing its own continuation cost 19,787 and 20,014 weighted arrival units at the two budgets. Executing A cost 19,326 at either budget. P/N did beat executing the native first action followed by the same frozen rule, which cost 20,060 and 20,154. Retaining the best known plan across all T16 root actions with K/Q cost 19,094 and 18,801. Restricting K to visit leaders with K/N gave lower first-action regret than native play in both delivery settings. This is a lead for a separate test. On F the same K/N comparison averaged to zero. None of these secondary reads can replace a failed primary candidate.

Two [recorded failures](../../../../measurements/samples.md) (`examples.tsv`) illustrate different mechanisms. These explanations use the recorded subtrees after the screen. Indices start at zero.

- On delivery input 12 with uniform priors, the plain rollout, and 32 visits, actions 4, 5, 6, and 8 each had four visits. Native play selected 5. For action 8 the rollout had already achieved 22,277. P instead followed a line costing 25,909 there. Its preferred line started with 4 and cost 24,815. Even with optimal subsequent planning the switch from 5 to 4 raised cost by 2,452. K/N kept action 8, the optimal first stop.
- On game input 9 we used uniform priors and informed rollouts. After 128 visits the leaders were actions 2 and 6. The native estimates were approximately −0.488 and zero. P valued both at −1. The tie went to column 2, a forced loss. Column 6 was a forced win. A single projected line erased a useful distinction.

Holding the original standardized scale fixed preserves its visit multiplier even though P follows just one line. The change affects the relative weight of the prior. A different scale or online backup would require another test. On the original T16 trees the empirical replay E/N and native recommendation agreed on all 512 decisions.

### Compare the Plans Behind the Beam Decisions

This **post hoc** check uses only the development cases and the rollout calls already charged to the two beams. Their recorded actions and work counts passed the independent check. The archive stores their first moves. The following reconstruction prices the best complete route seen during those calls. The beam uses the same informed ordering under both priors, so one copy per rollout setting suffices.

| Visits or Beam Steps | K/Q | Beam of One | Beam of Four |
| --- | ---: | ---: | ---: |
| 32 | 19,093.5 | 19,149.0 | 19,143.1 |
| 128 | 18,801.5 | 18,459.1 | 18,928.8 |

At 128 visits, following one promising prefix produced cheaper plans than K/Q even though the beam of four was the stronger first-action reference. The work caps match only on transitions into the tree. Across 128 settings the beam of one used 172,288 rollout moves against 223,150 for T16. It averaged 291 microseconds for a first action. T16 averaged 678 before any K/Q replay. Neither price measures emitting a complete route. This comparison provides no reason to expand the study.

Run this Python check from the study directory. Compare its two means per budget to the KQ retained column in [lines](../../../../measurements/samples.md) (`lines.tsv`).

```python
import json
from statistics import mean
from world import HERE, World, jobs

def cost(g, rich, budget, width):
    layer, best = [(0, 0, g.start)], float("inf")
    while layer:
        out = []
        for _, paid, state in layer:
            for a in g.rank(state, True)[0]:
                child, reward = g.step(state, a)
                total = paid - reward - g.rollout(child, rich)[0]
                best = min(best, total)
                budget -= 1
                if not budget:
                    return best
                out.append((total, paid - reward, child))
        layer = sorted(out, key=lambda row: row[0])[:width]
    return best

keys = jobs(json.loads((HERE / "reveals.json").read_bytes()), "dev")
routes = [World("L", int(row.split()[3])) for row in keys if row.startswith("L ")]
for b in (32, 128):
    print([mean(cost(g, v, b, w) for g in routes for v in (0, 1)) for w in (1, 4)])
```

## Work and Limits

The screen generated 6,144 trees with 491,520 visits. They used 461,739 model rows including the roots, 455,595 transitions, 4,236,898 rollout steps, and 35,208,800 heuristic probes. Repeated terminal visits need no new transition. Direct and specialized controls used another 61,218 rows. These tasks have cheap geometric and tactical heuristics. The measurements cannot predict relative cost with a neural evaluator.

P/N used no new model calls. Its read alone cost 3.35 times native on L and 2.76 times native on F, adding 724 and 304 nanoseconds on average. Counting construction and release reduced the differences to 0.17% and 0.18%. Extracting the full P route increased the L ratio to 1.0106 relative to the native first decision. This last comparison gives only the incremental price of extraction. It does not time two complete route planners.

On a shared x86-64 Linux system the worker ran pinned to CPU 8. The optimized build with Clippy took 29.34 seconds. The decision process took 2.41 seconds including warmup and evidence export. The independent scoring process took 0.58 seconds. Collection, verification, and reporting took 52.20 seconds overall, including 47.68 seconds of Python replay. Repeating the archive review under Python 3.12.12 took 47.49 seconds. A 4.74-second check with the frozen executable reproduced every non-clock field, including all action values stored in the traces. The clocks describe this machine and these workloads.

## What Each Read Can Do

Each solver assigns one exact payoff to every legal first action. In L, lower total weighted arrival time is better. The oracle can change the order of every remaining delivery after that action. In F, a win, draw, and loss against perfect play score +1, 0, and −1. Search sees only a heuristic rollout, the legal actions, and the specified prior. Both tasks have deterministic transitions. No model is trained.

T16 uses the library's sequential halving, up to 16 candidates, Tracking, and standardized values. It uses zero root noise. On a fixed tree, N limits eligibility to the most visited actions and breaks ties by standardized score including the log prior. Q instead compares values over all visited actions. The first letter in a two-letter read identifies the value source.

- O uses the stored search estimate. T16/O/N is the native recommendation.
- P follows one continuation chosen by N using each interior decision's original Q values. It keeps the leaf forecast and applies every reward on that path. Only T16/P/N is eligible to advance.
- E replays the empirical visit mean. G backs up the mover's best revalued child. K also retains a better prediction at an incomplete decision. These share a public [revaluation](../../../../../../src/search/_outcome/_revalue/_many.rs) traversal for auditing. V follows the existing [variation](../../../../../../src/search/_outcome/_variation.rs), which uses the prior among visit leaders.

P reuses the same evidence for choosing a continuation and estimating it. It cannot remove the bias caused by selecting on noisy estimates. A frozen opponent can overlook a reply. In L every evaluated prefix has an executable rollout, so K gives the best known complete plan after the chosen first customer. Even where every next customer has been visited, one child reproduces the rollout. This proves the claim by induction. For any evaluated action the frozen plan costs at least as much as K, and K costs at least as much as the fully optimized suffix. We did not run a new search after each action.

## Reading the Tables

[Selection](../../../../measurements/samples.md) (`selection.tsv`) locks the native fixed controls and any continuation to validation. [Information](../../../../measurements/samples.md) (`information.tsv`) gives the first-action ceiling under a visit tie. [Cases](../../../../measurements/samples.md) (`cases.tsv`) crosses both priors and rollout types with the two budgets. Each combination has 32 inputs. The [cost matrix](../../../../measurements/samples.md) (`costs.tsv`) gives mean normalized and raw first-action regret. Missed regret comes from failing to visit the best action. Within-set regret comes from the final choice among visited actions. For each budget, rows, transitions, rollout steps, and probes are totals over 128 decisions. Read variants reuse the same work. The solver runs once per input, independent of budget. Microseconds are means. For each tree they include search construction, one read, and release. The read is the median of five for O/N and P/N. K/N is timed once after both. Auditing before release can affect cache state. Only measured alternatives have their own times. Path extraction for P is extra. Its extra time and work appear separately. All deployment comparisons time a single first action.

[Lines](../../../../measurements/samples.md) (`lines.tsv`) prices the chosen first delivery with an optimized suffix, immediate rollout, P path, or best retained completion. [Mechanism](../../../../measurements/samples.md) (`mechanism.tsv`) uses a full two-by-two-by-two comparison of T16 versus the selected generator, O versus P, and N versus Q. Positive effects reduce regret. Each interaction subtracts all lower-order effects on its subset. The seven effects sum to the change from T16/O/N to the selected tree with P/Q. If the selected generator backs up a maximum or allows a redraw, the tree effect also changes O. The last column repeats the generator contrast under a common empirical replay. It cannot infer which nodes a new online backup would have visited.

[Pairs](../../../../measurements/samples.md) (`pairs.tsv`) averages the eight settings on each physical input. Wins and losses use these 32 input means, and the sign test omits exact zero differences. Severe losses and gains count each affected input once in each direction. Action changes, gains, losses, visit ties, and severe changes count individual decisions. F also lists single-point changes. The severe rates use all decisions, decisions tied on T16 visits, and decisions where the challenger and comparator differ. The [largest losses](../../../../measurements/samples.md) (`examples.tsv`) use raw units. The [family gates](../../../../measurements/samples.md) (`gates.tsv`) include the union of affected inputs across reference methods. The [summary](../../../../measurements/samples.md) (`summary.tsv`) combines independent family means with equal weight. Development intervals and pass flags are exploratory. A spending rule on validation would only justify a new independent test.

## Reproduction

Use the [protocol](protocol.md), [frozen source inventory](source.sha256), [build digest](../../../../measurements/samples.md) (`freeze.json`), [commitments](../../../../measurements/samples.md) (`commitments.json`), and [opened salts](../../../../measurements/samples.md) (`reveals.json`). The study uses the original sources in the `compute-promises` export. The build instruments a temporary copy. It requires Rust 1.101.0 and no network access or Cargo cache. Use Python 3.12 or newer with the standard library. From the source root, run ordinary tests or collect fresh clocks without the archive.

```sh
d=crates/bench/compare/compute/width/promises
python3 -BS "$d/test_promises.py"
mkdir -p archives/lab
w=$(mktemp -d "$PWD/archives/lab/promises.XXXXXXXX")
cpu=$(python3 -BS -c 'import os; print(min(os.sched_getaffinity(0)))')
python3 -BS "$d/build.py" --work "$w/worker"
taskset -c "$cpu" python3 -BS "$d/test_promises.py" --worker "$w/worker/screen"
taskset -c "$cpu" python3 -BS "$d/review.py" --records "$w/records" \
  --worker "$w/worker/screen" --fresh "$w/tables"
```

Fresh collection compares [every non-clock field](decisions.sha256), including played actions, visited branches, visit counts, raw estimates, work counts, exact labels, and route IDs. For a complete review of the recorded times, restore the [original files](records.sha256) into one directory and run `python3 -BS "$d/review.py" --records "$records" --source`. Missing or altered records fail. Independent Python logic reconstructs each visited subtree, checks the root count schedule, recalculates the decision columns from observed visits, and solves both tasks. Only rerunning the worker repeats the online allocation.
