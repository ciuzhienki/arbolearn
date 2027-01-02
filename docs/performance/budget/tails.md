# How a Missing Fall in the Model Cost 17.55 Points

The [budget experiment](switch.md#compare-with-simply-spending-more-visits) lost 17.54567 at slippery cliff seed 8951177 when search increased from eight to 128 visits. **Restoring the short search's action at state 25 recovered 17.54198.** The fitted transition table omitted the fall. More visits to that table could never encounter it.

This is a retrospective diagnosis. We selected the largest gain and loss in each of the six existing task and panel groups, then replayed those 12 fits. The selection exaggerates extreme outcomes. It cannot estimate how often a mechanism occurs or validate a new intervention.

## Follow the Loss from Reset

Both policies start at state 36. On the [slippery grid](../../../crates/envs/src/grid.rs), action 3 can slide up to 24. Action 0 there can slide right to 25. The probability of this shortest route is 1/9. Summing over all routes, the longer policy reaches 25 at least once with probability 0.75681 in 512 transitions.

| Visits | Move at 25 | True Outcomes | Fitted Counts out of 16 |
|---:|---|---|---|
| 8 | 0, up | 24, 13, or 26 | 4, 5, and 7 |
| 128 | 1, right | 13, 26, or a fall back to 36 | 12, 4, and 0 |

Each true outcome has probability 1/3. For a row fixed in advance, the chance of missing the fall in all 16 independent draws is `(2/3)^16`, about 0.15%. This probability does not apply after selecting a loss across many fits and actions.

A step costs one point. A fall costs another 99 and the episode continues. State 25 was the only source of falls under the longer policy. Its expected discounted visit count was 0.531537. First arrivals contributed 0.394997 and repeat visits 0.136540. Multiplying each by 99/3 gives 13.03491 and 4.50582 points of fall penalties. The short policy never fell. Its discounted step count was 9.972818 against 9.977764 for the long policy.

```text
17.545673 lost = 17.540728 in additional penalties + 0.004945 in additional steps
```

### Why the Tree Changed Its Recommendation

At state 25 subtract the estimate for up from the estimate for right. The true optimal action gap was −33.00636. The fitted model instead favored right by 0.00804 under optimal continuation. The [tree decomposition](../../../src/search/_outcome/_explain.rs) adds the next three terms to that fitted reference. All columns use the same two actions.

| Budget | Up Visits | Right Visits | Fitted Reference | Predictions | Later Choices | Chance | Final Q Gap |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 3 | 3 | +0.008042 | −0.008668 | 0 | −0.007135 | −0.007760 |
| 128 | 48 | 48 | +0.008042 | +0.004895 | +1.292729 | −0.476393 | +0.829273 |

At 128 visits later simulated decisions cost 1.79696 under up and 0.50423 under right. This difference outweighed the opposing chance term. The actual recommendation agreed with the highest visited Q at both budgets. Changing the final comparison to that maximum would have preserved the mistake.

Rerun the state with priors fixed and let visits move. Substituting true dynamics selected up at 128 visits. Supplying the true optimal critic alone kept right. Changing both selected up. These interventions replace the whole transition model or critic during search. They do not measure the effect of adding one observation.

### Contributions and Action Replacements

The [policy comparison](../../../src/rl/mdp/_policy/_comparison.rs) weights each action change by discounted visits under the long policy and scores it with the short continuation at the correct remaining horizon. Those contributions sum to the full change. The last two columns instead evaluate a new policy from reset, keeping a single substitution on every visit. Positive numbers improve its starting policy.

| State | Short to Long | Contribution | Insert into Short | Restore in Long |
|---:|---|---:|---:|---:|
| 5 | 0 to 1 | +0.003650 | +0.004006 | −0.002415 |
| 9 | 1 to 0 | −0.001934 | −0.002610 | +0.002098 |
| 13 | 1 to 0 | −0.001496 | −0.001584 | −5.165247 |
| 20 | 1 to 2 | −0.003720 | −0.003439 | +0.003471 |
| 25 | 0 to 1 | −17.542173 | −22.722054 | +17.541976 |

At state 13 the short move can slide down to 25. Restoring it alone raises discounted visits to 25 from 0.53154 to 0.68809. With the dangerous move still active, this **costs another 5.16525**. This interaction explains why adding up the last column would misstate the effect of changing several actions together. The separate `worst_state` in the [switching records](../../../crates/bench/measurements/index.md#budget-verification) describes a different policy and reference.

## Other Extreme Fits

The [seven sources of falls](../../../crates/bench/measurements/index.md#budget-verification) count each selected state and action once per budget. All seven had zero fitted falls. This includes repeated rows shared by both policies.

- **Different move.** At 8950089 the long policy changed from up to down at state 26. Restoring up gained 4.81684, more than the net loss of 4.56221. At 8950090 the same change ran in reverse. Inserting up into the short policy recovered 9.55149 of the 9.55243 gain. The fitted Q gap at 128 visits favored up by only 0.000689.
- **Different path.** At 8951234 both policies chose down at state 28. The probability of ever reaching it fell from 0.63097 to 0.29235. Discounted falls fell from 0.03949 to 0.00983. The largest positive contribution came from state 16.
- **FrozenLake.** At 8951058 only state zero changed. The larger search lost 0.02303. The highest visited Q belonged to a third move, action 3. Substituting it would have cost another 0.02352. Replacing either dynamics or critic in search restored the original move.
- **Contracts.** At 8951082 the fitted optimal gap favored contract 4 over 2 by 0.5625. The prediction term shrank in magnitude from −1.57875 to −0.42559 as visits increased. The resulting change lost 2.09052. The [repeated payment mechanism](calibration.md#how-depth-repeats-a-model-error) requires no missing chance outcome.

## Reproduce

The [optional replay](../../../tests/adaptive_reanalysis/budget/switch/tails.rs) uses 392 initial rows and 25,280 recurrent rows to reconstruct the policies. Rechecking the 44 changed states at both budgets under four model settings adds 352 initial rows and 23,223 recurrent rows. Direct finite-horizon evaluations, pilot calibration, and tree inspection are separate.

```sh
cargo test --locked --release -p arbolearn --test adaptive_reanalysis inspect_budget_tails -- --ignored --nocapture --test-threads=1
```

The [88 readouts](../../../crates/bench/measurements/index.md#budget-verification) give both budgets for every changed state. `other_gain` inserts the other policy's action. Each correction column gives the action from a new search and its gain if substituted only at that state. Each gap subtracts the score of the eight-visit move from the score of the 128-visit move **on the same tree**. The optimal Q references use the continuing models with Bellman residual at most 1e-12. Policy returns and replacements use exactly 512 steps with discount 0.9. The [tail bound](switch.md#two-decisions-from-one-pair-of-tables) applies to the latter.

The replay prints the full transition graphs in `tail_edge`. Reconstruct a return by summing `true_discounted_visits × probability × reward` on real edges. For first arrivals, start with unit mass at reset, retain the mass reaching the target at each decision, and propagate only the other states. Multiply first arrivals at step t by `0.9^t` with the initial decision at t = 0. This calculation preserves all repeated routes before first arrival.

### Rebuild the Two Tables

To reconstruct both CSV files from the Rust output, save the optional standard library example as `replay.py`. In an empty output directory, feed the command's standard output to `python3 -S -B /path/to/replay.py`. The script refuses to overwrite existing files.

```python
import csv, re, sys
from collections import defaultdict

parts = defaultdict(list)
for line in sys.stdin:
    match = re.search(r"tail_(case|edge|read|action),(.+)", line)
    if match:
        parts[match[1]].append(match[2])
case, edge, read, action = [csv.DictReader(parts[k]) for k in ("case", "edge", "read", "action")]

def key(r):
    return r["task"], r["seed"], r["budget"], r["state"]

def save(name, rows):
    with open(name, "x", newline="") as out:
        writer = csv.DictWriter(out, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

scores = {key(r) + (r["action"],): r for r in action}
returns = {(r["task"], r["seed"]): r for r in case}
visits, falls = {}, defaultdict(float)
for r in edge:
    k = key(r)
    visits[k] = r["true_discounted_visits"]
    if r["task"] == "Cliff" and float(r["reward"]) == -100:
        falls[k, r["action"], r["source"]] += float(r["probability"])

cases = []
for r in read:
    k = key(r)
    short, long = r["played"], r["other"]
    if r["budget"] == "128":
        short, long = long, short
    a, b = scores[k + (short,)], scores[k + (long,)]
    result = returns[k[:2]]
    r.update(j8=result["j8"], j128=result["j128"], visits=visits[k],
             n_short=a["visits"], n_long=b["visits"], max_q_value=scores[k + (r["max_q"],)]["q"])
    for col in ("true_optimal_q", "fitted_optimal_q", "predictions", "choices", "chance", "q"):
        r[col + "_gap"] = float(b[col]) - float(a[col])
    cases.append(r)
save("tails.csv", cases)

events = []
for (k, move, source), p in list(falls.items()):
    if source == "real":
        events.append(dict(seed=k[1], budget=k[2], state=k[3], action=move, probability=p,
                           fitted_hits=round(16 * falls[k, move, "fitted"]), visits=visits[k],
                           discounted_falls=p * float(visits[k])))
save("tails-falls.csv", events)
```
