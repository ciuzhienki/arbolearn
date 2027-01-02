# Using a Changing Prediction as a Baseline

## Decision to Test

Test whether past outcomes can turn a signed feature into a useful baseline for a **single common action**. The control must be known before the current action. Its scale may change without validation data. The primary endpoint is expected greedy return on a fresh state. A variance reduction alone cannot pass.

This is a development calculation with designed examples. Exact identities, a counterexample for a single outcome, and the symmetry behind the optimal decision are known before the comparison. Freeze this protocol before evaluating the finite budgets. Hash the calculators and tests before generating the table. Enumerate the complete finite laws. There is no holdout, seed search, model fit, or claim about empirical populations.

## Information and Action Costs

Each independent state reveals a sign X, equally likely to be +1 or −1. The order t starts at 1. A single action A, also ±1, returns R in {0, 1}. In the main design choose A uniformly and independently. Write Y = 2R − 1. Two independent fair signs θ and s remain fixed through the experiment. Conditional on these signs, the current state, action, and time, each outcome uses fresh randomness.

```text
E[Y | X,A,t,θ,s] = θ A / 4 + s f(t) X / 2
```

At budgets N = 4 and 8, use each of these schedules for f.

| Schedule | Sequence |
| --- | --- |
| Flat | All zeros |
| Stable | All ones |
| Switch | +1 through N/2, then −1 |
| Alternate | Repeat +1, −1 |
| Block | Repeat +1, −1, −1, +1 |

The nuisance changes with the **paid outcome index**, including when a pair uses the same state. One decision applies to all deployment states. The better action is θ and the mean reward gap is 1/4 in every state. The baseline need not predict this gap. X predicts a common shift. Average over X on a fresh deployment state. Its schedule value does not matter.

Each main method sees the same N states, N actions, and N outcomes in order. No simulator copy, extra call, or supervised validation is available. X is a public feature. Using an existing value prediction would require computing it before the action. Charge a forward pass at each state if otherwise unnecessary. Inference reads one sign. Report information requirements separately from return count.

## Rules Fixed Before the Calculation

Use U = AY, V = XY, and W = AX = UV. The proposed rule, Ridge, starts at S = 0 and H = 1. Before the action predict `c = X S/H`. Add `A(Y − c)` to a running score. Only then add V to S and one to H. The two extra scalars use unit weights here. All main estimates of the gap divide the score by N unless specified otherwise.

| Reference | Score or Estimate | Extra Information |
| --- | --- | --- |
| Zero | Sum U | None |
| Raw | Sum U − W per row | None |
| Fixed | Sum U − λW per row | Best single real λ for that schedule and budget, averaging over both signs of s |
| Informed | Same fixed form | Also reveal s before choosing λ |
| Leave | Sum U − W times the mean of the other N − 1 values of V, per row | All outcomes before scoring, independent observations given θ and s |
| Predict | Use `c = X f(t) E[s given past]/2` in place of the fitted prediction | Exact law including schedule and prior, both signs hidden |
| Exact | Use the posterior mean of θ after N observations, scaled to estimate the gap without bias | Same law as Predict and a population scale for the estimate |

Optimize the two fixed references for greedy accuracy in the population at no charge. Enumerate every finite breakpoint `sum(U)/sum(W)` with nonzero denominator, the midpoints between successive breakpoints, zero, and a point one unit beyond each extreme. Use smaller absolute coefficient then smaller signed coefficient to settle ties among those representatives. Optimize Informed for s = +1 and negate its coefficient for s = −1. The other methods do not observe s or θ.

## Collection Controls

When the experimenter can assign actions, also use the unadjusted sum of U under two alternative designs. For Pair draw a fair sign independently for each consecutive pair. Multiply that sign by (+1, −1) to assign W. Take A = WX. For Four use an independent sign for each four rows and the pattern (+1, −1, −1, +1). Block is a negative control aligned with this last pattern. A fresh state still costs one outcome. Pair also describes opposite actions on one common X when this costs one state visit and two outcomes. The estimates rely on the design averaged over its random signs. Conditional support for each action on each row can fail.

## Comparison and Stop Rule

Decide by the sign of the score, splitting exact ties equally. Report accuracy, tie probability, expected reward, regret against θ, and mean squared error of the gap estimate. Compare exact fractions before rounding. For each budget and schedule average over the four possible hidden sign pairs. No sampling interval or multiplicity adjustment is needed for these population values.

1. On Stable, does Ridge strictly beat Fixed in expected return at **both** budgets? This asks whether learning the sign helps even against a separately tuned fixed coefficient.
2. For use on a fixed log also require Ridge to match or beat both Zero and Leave in all ten cells. For controllable collection also require parity or better with both Pair and Four in all ten cells. Informed, Predict, and Exact measure the cost of missing information. They are outside these tests.
3. Stop after the exact calculation. A failure blocks recommending this mechanism as a general default on the strength of these examples. A pass would justify only a separate study of a real source of predictive information.

Check the algebra independently. Include a leakage example for each of the current outcome, the current action weight, and future feedback. Include a failure of decision accuracy despite a smaller variance. Separate a predictable sequence of estimates from adaptive changes to the distribution of training states, policies, or deployment actions.
