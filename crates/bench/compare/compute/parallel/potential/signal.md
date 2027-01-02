# Supplementary Check With an Early Signal

[The main witness](protocol.md) isolates a change of reward representation. At step four its estimates give no useful information. All normalized ratios happen to be one. This separate designed example tests what happens when an informative estimate and competing actions appear before selection. It leaves that protocol and its results intact.

## Question

Can parent selection exploit an informative early estimate even though the running mean gives no guidance yet? Does an error at a later choice change that benefit? Can the extra sibling evaluations buy more than spending the same model calls on independent draws? These finite constructions demonstrate possibilities only. The outcome formulas follow from the design. There are no fitted parameters or population estimates.

## Two Arms

Use the same reward unit `U` and temperatures. Give Safe and Route equal prior and fixed zero noise. Run one outer round of the same two-level algorithm, with two candidates and depth five. Each arm has n particles. Select parents after step four or omit selection. The fifth inner transition has zero discount. Earlier discounts equal one. Use uniform priors on all menus.

- Safe pays `U/20` immediately. Inner steps one and five each offer no fee or a fee of `U/100`. Predictions are zero. Other inner steps have one action.
- Route pays zero. At step one draw A or B. At step two draw a sign c. At step five draw a success or failure. Steps three and four have one action. Only a success on A pays, with reward `6 U` at step five. For B both outcomes pay zero.
- Use zero estimates except after the first three steps of A, with estimates `2 U`, `ce U`, and `−(2 + ce) U` respectively. Test `e = 0` and `e = 2`. The first prediction favors the useful branch. The second can distort normalized likelihood ratios and the third cancels the first two estimates in the running mean. This is a stress test of the mechanism.

The normalized rule with n = 2 pays 20 mutations and ten sibling calls in addition to two outer transitions. The raw and centered rules with n = 3 pay 30 mutations and two outer transitions. All use 33 predictions. Compare each rule with and without selection. Keep the normalized calculations in both runs to isolate the parent draw. The cheaper control uses its extra particles on actual trajectories. Each selected run also draws `2n` parents. Compute cost here counts model calls and omits wall time.

## Exact Checks

The planner plays Route exactly when at least one A descendant succeeds. Without a success, its score is zero. With one, the final weighted mean for some A identifier reaches at least `6 U/n`. Its weight on a success is no smaller than on any failure in its family. Averaging over five steps, at most n identifiers, and a root policy giving A at least half the mass yields at least `6 U/(10n²)`. This exceeds every Safe estimate, which lies in `[0.03 U, 0.05 U]`.

Without selection, the hit probability is `1 − (3/4)^n`. With selection, condition on all independent branch and sign choices and write p for the probability of an A parent at step four. The hit probability is the mean of `1 − (1 − p/2)^n`. Check these probabilities independently by summing ordered parent choices and success draws. Replay all paired A and B signal cases in the scalar reference with fixed parent quantiles. Verify sibling charges explicitly. Compare estimated and true action choices only within this task.
