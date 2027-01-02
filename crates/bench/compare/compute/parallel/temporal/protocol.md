# Can Recursive Improvement Run across Time?

## Question

An immutable model gives two states at each of H decisions and two legal actions per state. Both states can reach the same successor. At every decision maximize expected payoff less a fixed penalty times the divergence from the prior to the policy. Propagate the **raw** policy payoff. Test a consequence of the [variational formula](../duality/protocol.md). Can independent policy solves followed by parallel scans give accurate policies over a long horizon in a few waves?

The reference is exact backward induction on this fixed graph. Compare with simultaneous updates from the previous wave, called Jacobi. Each update uses the same analytic local solve. No rule generates new evidence. Search that decides what to query next and policies with a penalty that changes with the scores lie outside the comparison.

## Inputs

Use every combination of H in {32, 128, 512, 2048}, penalty in {1/4, 1/64, 1/4096}, and the four families below. These are public deterministic specifications of stochastic models. The entire model is available to every algorithm. No sampling, learned weights, or seed selection enter this calculation.

All discounts equal one. Terminal payoffs in states 0 and 1 are 0 and 1. Row order in the table follows the pairs (0, 0), (0, 1), (1, 0), (1, 1) of state and action. Each entry gives the probability of state 1 at the next level.

| Family | Probabilities | Purpose |
| --- | --- | --- |
| Reset | 1/4, 1/2, 1/2, 3/4 | Weak dependence on distant differences |
| Stay | 0, 1/64, 63/64, 1 | Persistent state with rare changes |
| Flip | 1, 63/64, 1/64, 0 | Negative derivative for the difference in values |
| Wait | 0, 0, 0, 1 | A distant prize behind a decision to continue |

In the first three families let t range from 0 to H−1. The prior probability of action 1 in state s is `(1 + (5t + 3s) mod 7) / 8`. Reward for action a is `(((17t + 11s + 7a) mod 23) − 11) / 16`. In Wait the prior is uniform, only row (1, 1) has a nonzero reward, and that reward is `−1/(4H)`. Horizon enters that price to keep the prize worth pursuing under hard optimization. Legal actions can tie.

## Algorithms and Evidence

Let x be the next value of state 1 minus the next value of state 0. From a row's immediate rewards and next-state probabilities form its two scores with next values (0, x). Write `F_s(x)` for the raw policy payoff, `D = F_1 − F_0`, and K for the largest absolute difference between a transition probability from state 1 and one from state 0.

1. Use the terminal difference one and initial guesses zero elsewhere. Jacobi applies D simultaneously at every level. Newton replaces each D with its tangent at the current input. Solve the entire affine recurrence with an associative scan. Neither method uses the solution of backward induction to initialize itself.
2. Evaluate fixed schedules of k updates followed by one full readout. Use k in {0, 1, 2, 4, 8, 16}. Keep each schedule's cost separate. Include the first successful schedule as a diagnostic with hindsight. Reuse identical prefixes during verification.
3. At readout recover the common payoff offset with an affine scan. Compute the absolute residual of each equation in the differences. Propagate a bound on the error by multiplying the next bound by K and adding this residual. Use it to bound the error of every raw state value, both policy probabilities, and each action gap. Keep uncertain greedy decisions visible. Resolve ties by first index.
4. Match the exact finite graph on small instances with the independent [policy oracle](../factor/reference.py). Use a separate high precision implementation to check the serial solution across all inputs. Check a nonuniform prior, a constant shift, an extreme gap, and the failure of using the policy as the derivative. Verify convergence by H updates on small inputs and include a construction requiring H waves in a limit.
5. Use binary64 for the prototype. Derive bounds in real arithmetic. Flag a violation when an actual absolute error exceeds its bound by more than `10⁻⁹`. This allowance checks implementation agreement. It does not turn a real bound into an interval proof about floating point.

## Cost and Decision

Count paired state solves at each level, affine compositions, applications, and the longest dependency chain. Charge one stage for simultaneous local solves, one per scan level, and one per final reduction level. For H a power of two, an exclusive scan of all next inputs takes `2 log₂ H − 1` levels. Two independent scans at readout can run concurrently. Add `log₂ H` for aggregating the error checks. These stages include the arithmetic on individual entries at scan boundaries. Count it as work in any timing study. Report memory growth. Call counts and dependency stages give different comparisons. Neither measures latency.

A schedule qualifies if the largest bound on a policy probability is at most `10⁻⁵` and on a raw value at most `10⁻⁴`, with zero observed greedy changes, and all numerical checks pass. Report ambiguous decisions even when they agree. Separate the number of waves from the size of each wave.

- **Mechanism.** At least one schedule qualifies with at most eight Newton updates at both larger horizons in Stay or Flip at the same penalty. It must use fewer waves than every qualifying Jacobi schedule at each of those two inputs.
- **Potential.** At k = 4 or k = 8, the same schedule qualifies in at least two families at both larger horizons for at least two penalties per family. Require at most half the serial dependency stages and at most nine times its local solves. Give threshold counts for each fixed schedule separately. Keep Jacobi as a serious alternative where it also qualifies.
- **Engineering.** A potential pass warrants an independent cost measurement. It grants no speed claim. A slower result on this binary model estimates how much more expensive local solves would need to be. A failure on Wait bears on propagation across hard choices. It cannot rule out acceleration in other models.

Allow one documented implementation correction for a numerical discrepancy. Do not change any input, schedule, or gate in response to the results. Generalization and deployment would require other state widths, independent task families, and hardware measurements at equal accuracy and cost.
