# What if Both Methods Get B Proposals?

This is a follow-up to the [fixed comparisons](protocol.md). An external review suggested averaging two labels on fallback at B of 2 on Rare and Tied. The original results and these examples were known before the extension. Use all 60 positive cases, the same error measure, and the same tolerance. No new training or data enter this check.

## Conditions

In the original Batch a positive Poisson length k that fits consumes one proposal and k returns. Pack in advance, even past attempts that will later succeed. A zero ends the plan with **one new proposal**, even when earlier returns would give that proposal zero weight. An overrun ends it without a proposal. In the latter case draw r fresh labels only if the residual coefficient is positive and average them. Compare one draw, two draws, and the exact prior on overrun. These are diagnostic controls. They allow more than B proposals on some paths.

For a strict cap, pre-draw exactly B labels as Group does. Use at most B−1 for positive lengths. In place of any last positive length that would fit, stop and take the last independent prior label. This changes the length plan only when all first B lengths equal one. Charge all planned returns, at most B. With j positive attempts and u = B−j labels left, compare the following alternatives.

- Keep a zero as one label. Use one label, the first min(2,u), or all u labels for an overrun. Unused labels are still charged.
- Also average all u labels on a zero. This changes the original zero attempt into an estimate of its conditional mean.
- As a stronger control use the supplied prior on true overruns. A zero and a suppressed last positive still use one fresh label. The remaining draws are charged even when the prior makes them unnecessary.

The draw on a zero and the overrun labels come from the unused suffix. No return is shared with that suffix. At B of zero the original comparison uses a single label. There is no sparse target with a strict zero draw budget unless more information is provided.

## Calculation

For the positive attempts let A be the accepted mass on action 1 after integrating the tickets. Let F be the product of all rejection factors and let Z be the estimate of prior mass p used at the end. The final mass is `X=A+F Z`. Given the lengths, positive labels, and returns,

```text
E[X]  = A + F p
E[X²] = (A + F p)² + F² p(1−p)/r.
```

A known prior removes the final term. When r depends on the plan, average the whole term, preserving the dependence of F and r. These formulas preserve the mean within a schedule. The two schedules have different means in general.

For a fitted length k let I indicate the second action and let W be the product of its returns. Conditional on the action, the first two moments of W are the return moments raised to k. Propagate the mean and second moment for a supplied prior on both terminal branches using `X = I W + (1−W) X'`. Propagate each terminal noise contribution separately by multiplying its suffix value by `E[(1−W)²]`. A suppressed last positive occurs only with B consecutive ones. Its contribution to the expectation of F² is the probability of that event times `E[(1−R)²]^(B−1)`. Keep model rows and proposals independent of ticket outcomes during planning.

## Excess Proposals

Write d, a, and b for the probabilities of lengths zero, one, and two. Let h and g be a and b multiplied by the respective conditional chances of W below one. A zero at proposal B+1 has probability `a^B d`. This is also possible with a supplied prior on overrun. Overrun needs extra labels only with positive F. After B positive attempts this has joint probability `h^B (1−d)`. After B−1 attempts the corresponding probability is

```text
h^(B−1) (1−d−a) + (B−1) h^(B−2) g (1−d).
```

The two terms count all ones and exactly one two. With one fresh label only the B case exceeds the cap. With two fresh labels both cases do. The B case then takes B+2 proposals. These events concern a whole conditional target, including speculative proposals. Sampling a single action has a different workload.

## Check the Costs

Run `python3 -BS reserve.py` in this directory for each case, or append `--summary` for the [comparison counts](README.md#matching-the-proposal-limit). The [script](reserve.py) checks the original means and both original RMSE values against [the fixed table](../../../../measurements/samples.md) (`group.tsv`). At B of 2 it also sums over all positive outcomes and the final label directly. The independent length law uses Poisson masses through 256. The remaining tail is at most the mass at 257 divided by `1−16/258`, below 10⁻²⁰⁰ here.

- `raw` retains the original schedule. `draws` includes the proposals used for the whole target. `above_one` and `above_two` give the chance of exceeding B proposals for one or two labels on overrun. `extra_zero`, `extra_over`, and `extra_two` are the three disjoint events above in order. Use decimal arithmetic for these probabilities.
- `cap` uses B proposals. The first four error columns use one remaining label, up to two, all remaining on overrun, and all remaining on both branches. `cap_known` uses the supplied prior on overrun. `rows` counts expected model rows, including any speculative suffix. `mean` gives the probability of label 1 and `return` uses fresh outcomes.
- `change_plan` is the probability of dropping a final positive length, `a^B`. It is also the expected reduction in model rows. The mean mass lost is `a^B (1−qbar)^(B−1) p(1−p) (q1−q0)`, where `qbar` is the prior mean return. On the affected paths the prefix has B−1 independent one-row rejection factors. The final one-row attempt would add the covariance between label and return times their product. The script checks both identities.

For example, on Even at rate 2 and B of 2, the original two-draw rule averages 1.9940 proposals but exceeds two with probability .2670. A zero alone accounts for .009915. The strict plan drops one model row with probability .073263. At rate 2 the three reversals seen with two unrestricted labels all disappear under the strict cap. This comparison changes both the plan and the number of labels available on overrun.
