# When Does a Greedy Backup Preserve the Decision?

**Continue at the mechanism stage.** Under independence, greedy used the wrong value but chose optimally with all eight forecasts. With four, the best placement depended on outcome dependence and disclosure. This [synthetic experiment](protocol.md) keeps the search default.

## The Same Forecasts, Different Responses

Offer compares a certain 5/8 with a contract. If accepted, the buyer picks one of four services. An opponent selects one of its two required guarantees. A cell pays zero or one. Each probe reveals one low or high forecast with success probability 1/4 or 3/4. The eight forecast classes are independent fair bits. After acceptance both players see all classes. They act optimally with the information then available.

Let `h` in each cell equal zero or one for a known class and 1/2 otherwise. Write `p = 1/4 + h/2`. The next two formulas score the same available evidence.

- **Independent** reveals all successes before the row choice. Conditional independence gives `I(p) = 1 − ∏ᵢ(1 − ∏ⱼ pᵢⱼ)`. Success needs both guarantees in some row.
- **Shared** also reveals successes first. A single uniform draw from one through four decides all eight successes. At one, every cell wins. At four, every cell loses. At two or three, only high cells win. The value is `C(h) = 1/4 + I(h)/2`.
- **Delayed** reveals independent successes after the column choice. For each complete forecast, the value is the largest row minimum of the probabilities. It is 3/4 precisely when some row has two highs. Averaging over unread classes gives exactly `C(h)`. This equality concerns optimal values. Shared can use outcomes that Delayed cannot see.

Demand reverses both moves, taking the smallest row maximum, against a certain 3/8. Complementing the classes and payoff gives its values. Without probes, Independent gives 175/256 and 81/256 respectively. A backup preserving identical marginal inputs gives 1/2 in either order. A probe cannot identify the protocol.

## What Four Probes Buy

The table gives expected Offer payoffs, accepting only above 5/8. Pairs reads two complete rows. Mixed reads a pair and two singles. Spread reads one cell per row. These cover all 70 placements up to symmetry. Optimal direct choice gives **0.68359** under Independent and **0.62500** otherwise.

| Protocol | Placement | Average T | Redraw W | Greedy M | Count | I | C | Best on Paid Evidence |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Independent | Pairs | 0.62500 | 0.64171 | 0.70351 | 0.70442 | 0.70442 | 0.70351 | 0.70442 |
| Independent | Mixed | 0.62500 | 0.64043 | 0.67261 | 0.70644 | 0.70644 | 0.69600 | 0.70644 |
| Independent | Spread | 0.62500 | 0.62500 | 0.62500 | 0.70772 | 0.70772 | 0.67924 | 0.70772 |
| Independent | All eight | 0.63591 | 0.68534 | 0.73337 | 0.72348 | 0.73337 | 0.73337 | 0.73337 |
| Shared or Delayed | Pairs | 0.62500 | 0.63281 | 0.67969 | 0.66406 | 0.64062 | 0.67969 | 0.67969 |
| Shared or Delayed | Mixed | 0.62500 | 0.63281 | 0.65625 | 0.65234 | 0.64648 | 0.66211 | 0.66211 |
| Shared or Delayed | Spread | 0.62500 | 0.62500 | 0.62500 | 0.64648 | 0.64648 | 0.64648 | 0.64648 |
| Shared or Delayed | All eight | 0.62939 | 0.65479 | 0.71045 | 0.67334 | 0.71045 | 0.71045 | 0.71045 |

T, W, and M use all slots with unread probabilities set to 1/2. W replaces a below-average draw for the mover with one independent draw. These are arithmetic controls on a fixed menu, without tree allocation. **Count** gets the best possible response to the total number of highs. This grants free exact calibration. It matches I at four probes under independence. In Pairs, M trails I by 0.00092 under independence and beats it by 0.03906 under the other protocols. The best adaptive four probes reach 0.71669 and 0.68750, respectively. These are separate offline optima with known protocols.

### Three Losses

The optimal value averages `max(certain payoff, conditional contract value)`. Restrict information first to the paid forecasts and then to the propagated scalar. Finally, compare that scalar directly with the certain payoff.

For M on Spread under independence, the full value of 0.73337 falls to 0.70772 after restricting probes, to 0.69679 after scalar compression, and to 0.62500 with the actual threshold. M cannot exceed 1/2 with an unread partner in every row. Dropping unread cells lets one high suffice, giving 0.69679. Adding one prediction of 1/2 per internal decision to the observed support gives 0.62500 again. Each observed child contributes its count including that prediction. The greedy selection assigns all child weight to the best reply. Count accepts with at least two highs and needs no row identities here. The [calculator](screen.py) reports both orders and all loss terms exactly.

## Post Hoc Analysis

### Thresholds and Row Count

M gives the exact value for Shared and Delayed with full forecasts at every row count. At the registered thresholds, Offer accepts on a double high and Demand rejects on a double low. **Independent agrees on every forecast only at four rows.**

In Offer with n rows, the highest Independent score without a double high is `L = 1 − (13/16)^n`. The lowest with one is `U = 1 − (7/16)(15/16)^(n−1)`. A threshold permitting both decisions must belong to `[1/4, 3/4)` for M. For agreement, intersect this with `[L, U)` in Offer or `[1 − U, 1 − L)` in Demand. Both require strict improvement to accept. At four rows these intervals are `[36975, 41911)/65536` and `[23625, 28561)/65536`. At each upper endpoint an exact tie changes the action without costing value. Trivial agreement includes always rejecting at one.

- With one through three rows, one double high and otherwise all lows gives Independent at most 2521/4096, below 5/8. M accepts. With one row Independent always rejects. With two or three it accepts all highs.
- At five rows, one high per row gives 677283/1048576, above 5/8. All lows give 289201/1048576, below it. Both give M 1/4. Recalibrating that score cannot fix both decisions, though a higher certain payoff between L and U restores agreement.
- From six rows on, `L > U` since `(13/15)^(n−1) < 7/13`. No threshold permitting both actions works. From sixteen rows on Independent accepts even all lows at 5/8.

### Minimum Expected Probes

For four rows, test a partner only after a high. Stop on a double high. Demand swaps high and low. Every forecast has positive mass and a strict winner, so matching full value requires determining this event. Let n count fresh rows and m count pending partners. Eliminated rows give no information. Testing a partner costs `1 + E(n,m−1)/2`. Starting a row costs `1 + (E(n−1,m) + E(n−1,m+1))/2`. Substitution gives

```text
E(n,m) = 2(1 − 2^-m) + 6 × 2^-m × (1 − (3/4)^n).
```

When both tests are possible, starting a row costs an extra `1 − 2^-m`. Thus **525/128 probes on average** are necessary and sufficient, with eight in the worst case. At other row counts the recurrence only prices the pair event under independence. The break-even prices 0.01214 under independence and 0.02083 otherwise divide the gain over zero probes by this expected count. The calculator divides by fixed counts, eight for full coverage. Neither comparison optimizes stopping at a positive price. They exclude scheduling and computation. The adaptive four-probe bound uses 1,697 offline states per order.

**Disclosure matters.** Reveal outcomes before choosing a row. Given any complete forecast, let one shared draw have four equally likely values. Let the first cell in every row succeed on the first one or three draws according to class, its partner on the last one or three. Offer pays at most 1/2. Instead start both sets at their row number and wrap around. Some row always succeeds twice. These opposite decisions preserve every marginal. If outcomes stay hidden until after choosing a column, both constructions give the same greedy value.

## Scope and Checks

The [tests](test_screen.py) check all 256 forecasts and independently enumerate one through six rows for the [later analysis](certificate.py). No archive is required.

```sh
d=crates/bench/compare/compute/width/propagation
python3 -BS "$d/test_screen.py"
python3 -BS "$d/screen.py"
python3 -BS "$d/certificate.py"
```

This is [level 2, experiment](../../../../../../docs/alpha/foundations.md#what-can-enter-the-library). The [earlier blind study](../backups/README.md) found little benefit outside Dots and Boxes. A supported option needs a defensible joint model and disclosure schedule, independent tasks, and gains over direct decisions at measured cost.
