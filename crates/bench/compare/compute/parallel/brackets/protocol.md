# Can Better Bounds Change the Scan Decision?

## Before the Supplement

Keep [the first study](../temporal/protocol.md), its [additional controls](../temporal/controls.md), and all of its results fixed. This is an **informed reanalysis**. Both original bounds failed at 2,048 steps on Switch with penalty 1/4 and four Newton updates. The measured errors and choices passed there. The original work count excludes eight scan updates. Reviewers independently suggested tighter accounting. A reversal would justify an engineering experiment on new inputs. It cannot establish transfer or a speedup.

Keep every original model and method, all registered checkpoints, the full Jacobi control, and both initial guesses on Wait. Use the same local solves, wave order and readout. Evaluate the following in real arithmetic and audit the calculations against the original high precision reference with the original discrepancy allowance. Use no calibration.

## Replace the Two Bounds Together

Let `x[t+1]` be the supplied difference at the two local solves at t. Write `r[j] = x[j] − D[j](x[j+1])` for the signed discrepancy at levels 1 through H−1. Set `r[H] = 0`. Keep the original all-pairs coefficient K for the error in this difference.

1. Replace the absolute value bound by `Σ_t max(P[t]) |r[t+1]|`. The maximum covers both states and both actions. This charges each unpropagated discrepancy once. Keep the bound identical for every output in a model.
2. For the probability bound use the old gap width divided by `λ (∛p + ∛(1−p))³`, capped at one. Here p is the prior of the second action. Tabulate the coefficient once per distinct prior. Report separately which change matters in the named Switch cell.
3. Count every local solve, scan, application, join, and gradient as in the original comparison. Neither formula needs another scan. Report scalar changes separately. These are bounds in real arithmetic. Small rounding discrepancies are checked against the reference. Retain the original choices, tie accounting, discrepancy tolerance and all accuracy thresholds. An observed greedy match is an audit condition. Also count all nonstructural choices with no proof at this tolerance.
4. Measure the achieved raw return of each approximate policy by evaluating that policy with the actual model, retaining every conditional state. Report the worst absolute error relative to the exact raw policy return. Charge H extra paired steps for this serial audit, outside every planner. It is not a test used at deployment. Exclude these extra checks from the original gates.

## Compare Fairly

Repeat the first gates and also give the original potential counts separately for Newton, Posterior, Midpoint, and Jacobi. Merge Stay and Flip when reporting distinct mechanisms. Test an additional opportunity to falsify a derivative advantage. At both long horizons and k in {4, 8}, compare the same zero start with both alternative scans at **every** integer update count through k. Compare Jacobi at every count through `2k log₂ H` (same stage ceiling). Its largest update count within the scan's work ceiling is `floor(k(3H−3)/H)`. Report both. A comparison at the stage ceiling can spend more work than the scan. A comparison at the work ceiling can use a different number of stages.

For each fixed k and penalty require all the following at both long Switch horizons before advancing the derivative specifically to a new engineering experiment.

- The original potential criterion with the revised bounds passes at k. Newton qualifies at k, changes at least one initial greedy choice, and uses at most 24H work units.
- No competing scan qualifies at any of the added or original counts through k. No zero-start Jacobi qualifies up to the same stage ceiling. Give the decision with only a work ceiling separately.
- Report the policy evaluation error, unproved choices and all failed numerical checks even if the decision is positive.

Apply the same counts and summaries to the other long models. Do not use those outcomes to replace Switch. Preserve the old decision on the old criteria. Use the improvement, if any, to distinguish a loose test from a limitation of the method. Further engineering still requires strong initialization controls, new models, floating point verification, and actual hardware measurements.
