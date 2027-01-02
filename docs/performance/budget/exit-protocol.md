# Can a Local Check Improve a Long Search?

## Preregistration

The [action comparison](action-cross.md) allowed a longer search to replace a short policy one decision at a time. That reduced the frequency of losses on both grids. It also lost useful moves on FrozenLake. The [guard](guard.md) used an independent verifier and the short policy's continuation. The [slot comparison](slot-cross.md) found that changing the representation of repeated outcomes could move the decision in either direction.

Here the incumbent is the **long policy**. Its challenger is the highest prior action, available without another tree. Test whether following the incumbent until the first change of state gives a useful, inexpensive continuation for comparing those two moves. Neither the model nor its search branches change. The check can use every fitted state and transition row available to both planners. This requires a finite model and a complete stationary policy.

Freeze two fresh panels at **9020000 through 9020255** and **9021000 through 9021255**, inclusive. Use FrozenLake, the slippery cliff, and Contracts. Retain all 256 fits in each of the six groups. Earlier fits only motivate the question. Use the existing pilot at 510000 through 510063 for prior calibration. Reuse the [two streams](pooled.md#change-only-the-model-used-for-search) of 16 draws per estimated row each, critic C from B, and prior from A with C. Every search and every additional evaluation uses the **same pooled model AB**. No new observations or verifier episodes are available to the check.

## Make a Decision

Use the existing deterministic [search schedule](../../../examples/budget/audit.rs) and fresh trees at each budget. Freeze L, the recommended action in every decision state at that budget. Copy forced moves and keep terminals empty. P chooses the largest existing prior, breaking ties by the smallest legal action. Whenever L and P agree, retain L with no additional model evaluations. Otherwise compare the two actions by their exact one-step expectation in AB with a common continuation. Replace L only if P scores strictly higher. Reconsidering other decisions uses the same frozen L throughout.

For each distinct live successor t of a disagreement with nonzero discount, consider taking L(t). Write p, r, d and u for an outcome's probability, reward, task discount, and next state. The learner discount γ is 0.9. Define

```text
w(t) = Σ_{u=t} p γd
b(t) = Σ p [r + γd 1{u≠t} C(u)]
X(t) = b(t) / (1 − w(t))
```

All terminal values are zero. The denominator is positive because w ≤ γ. The identity X = b + wX sums repeated self transitions with their observed rewards and discounts. It follows L until the state changes and uses C on exit. A return to the same state after leaving it receives no special treatment. This calculation uses the fitted probabilities once per distinct successor. It assumes that the policy keeps choosing L on that self transition. Deploy the resulting decisions together as a new stationary policy. Its true return can be worse.

Report all of these readouts. Each letter stands for the policy produced by the indicated continuation or rule.

| Policy | Rule |
|---|---|
| S | Independent eight-visit search, only for measuring budget losses |
| P | Highest prior by itself |
| L | Original search recommendation |
| C | Compare P and L using the existing critic |
| J | Compare using one ordinary update following L and then the critic |
| X | Compare using the first exit formula above |
| H | Compare using 511 full transitions of L under AB from a zero tail |

J measures the effect of adding one layer. X differs from J only through continued self transitions. H is a slow diagnostic of a longer continuation with the same proposals. It still uses the fitted model. S and the other diagnostics are absent from deployment. Require J and X to agree if the queried rows have no positive discounted self transitions. Require X and H to agree on Contracts, where every successor of the initial choice pays the same fitted mean forever. Check the first exit identity to 1e-9. Invalid inputs, non-finite outputs, and control failures stop the run.

## Reserve Work before Searching

Run the experiment at 128 visits and at a reduced budget determined from AB before seeing search outcomes. Count D states with at least two legal choices. For every live state t let m(t) be the maximum number of positive outcome slots in one of its actions. For the reduced budget use

```text
bound = 4 Σ_{decision states} m(t) + 2 Σ_{live states} m(t)
reserved visits per root = ceil(bound / D)
reduced budget = 128 − reserved visits per root
```

The first term covers two passes over both proposals at each disagreement. One collects distinct live successors and the other compares the proposals. The second covers two passes over one incumbent row per distinct successor. The passes compute the self weight and b. Require the reduced budget to exceed eight. Count the actual work even for states unreachable from reset.

Record the number of differing decisions, slots in the paired rows, distinct live successors, slots in their incumbent rows, and successors with positive self weight. Charge X **four row visits per disagreement plus two per distinct successor**. Its logical outcome reads are twice the sum of slots in the paired rows and incumbent rows. Charge J one fewer pass over the successor rows. C uses the comparison pass alone. H uses that pass plus up to 511 full policy sweeps, which can stop at an exact fixed point. Skip this evaluation when no proposals differ. Count the prior and row length scan separately across all legal rows.

Report actual initial and recurrent search rows separately. Adding one unit per logical outcome read to recurrent rows is an explicit cost scenario. Under that accounting the reduced search with X must fit the nominal limit of 128 times D. Compare against the **actual** recurrent work of L at 128 as well. Terminal reuse can make it lower than the limit. This accounting gives no speed guarantee.

Measure deployment time in a separate run on an isolated CPU. Use one warm fit per task at seed 510000 outside the panels. Rotate L at 128, X at 128, L at the reduced budget, and X at the reduced budget across successive seeds. Include model compilation, every search, and any prior scan, reservation, and local check used by the arm. Exclude the common fitting of AB, prior, and critic, the warm fit, scoring, and output. Match measured policies and work to the quality run. Report medians and nearest-rank 95th percentiles per task and panel. Record the machine and any interference or unavailable measurements.

## Compare before Deciding

Freeze all decisions at both budgets before evaluating them on the true task. Score each policy by its expected discounted return from reset over 512 transitions with zero tail. The primary outcome is the absolute return change **X minus L with 128 visits**. The deployment comparison is **X at the reduced budget minus L at 128**. Separate the latter into the change from cutting visits under L and the effect of X at that budget. Include P, S, C, J, and H as controls. Report X minus J explicitly so that an advantage of a shared continuation alone cannot count as evidence for repeating self transitions.

For every task and panel keep paired mean differences, standard errors across fits, medians, signs, extrema and seeds, and the range of means after omitting any single fit. For each policy report the frequency and mean of max(0, return of S minus policy return) including zeros. Count changed decisions, gains and losses, and archive all policies, scores, and work. Use 1e-9 only for event labels and numerical checks. An unchanged policy must have an unchanged score.

Advance X for broader testing only if both primary and deployment contrasts have nonnegative means in all six groups, and both stay positive after any single omission on both panels of at least two tasks. Require no increase in mean shortfall below S in any group compared with L at 128. The reduced X must also match or beat the median and 95th percentile deployment time of L at 128 in every group. These are descriptive screens. No default changes in this experiment.

## Reproduce

```sh
cargo test --locked -p mcts --example budget pooled::exit -- --test-threads=1
cargo build --release --locked -p mcts --example budget
target/release/examples/budget --exit-cross > exit-cases.csv
target/release/examples/budget --exit-cost > exit-costs.csv
```

The [experiment](../../../crates/bench/compare/budget/exit.rs) writes two quality rows per fit, one for each budget, and four timing rows per fit. Match by panel, task, seed, and budget. Count observations and the S search once per fit. Each policy string has one action digit per state and `x` at a terminal.
