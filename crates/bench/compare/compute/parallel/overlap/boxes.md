# A Ceiling on Expected Gain Against Mirror

On the finite grid the active comparison has a deterministic answer. Run `python3 -BS boxes.py` here to reproduce the bounds without a key. The [calculation](boxes.py) uses integer masses and exact ratios. These table entries round outward.

| All Design | Lower Bound on Expected Regret | Upper Bound on Expected Net Gain Over Mirror |
|---|---:|---:|
| I or G | 0.00531160 | 0.00217560 |
| S or SG | 0.00698412 | 0.00050307 |

Mean gain equals Mirror regret minus candidate regret, even when their draws are coupled. [Mirror](mirror.py) has expected regret below 0.00748720. A gain of 0.005 would require candidate regret below 0.00248720. The following lower bound uses just the half of inputs with zero shock scale. Every omitted case contributes nonnegative regret.

## Count Only Certain Errors

Take direction +1. The common shift cancels because every assignment contains two records from each action. Split the displacement grid into eight equal intervals. Cut again at both gate boundaries and remove the two midpoint bins that straddle a rank median under either action. Within each remaining interval the gate is constant. The distance to the target is monotone because the target is already a cut. Thus both payoff extrema occur at interval endpoints.

For each unordered group of four intervals, allow repeats. Assign two positions to A and the other two to B. With strata, keep a subset only when the records for each action use different halves of its rank range. Give each subset weight equal to the product of its four action masses. Use interval totals for the group probability and single-bin masses for the posterior. For probability, each subset represents four assignments to labeled slots without strata and one with strata. Divide by the factorial of each interval multiplicity to undo repeated counting. The four slot normalizers are each D without strata and D/2 with strata.

Let W be the sum of the posterior weights and Wᵢ the sum assigning record i to A. The sign of the estimated advantage after price C is the sign of

```text
Σᵢ (2Wᵢ − W) Yᵢ − 2CW.
```

Allow each displacement and its payoff to vary independently over their respective bounds. This enlarges the possible inputs. Each weight uses one affine factor per displacement. The displayed expression is affine in any single variable with all others fixed. Its extrema on this box occur at corners. Check the 16 displacement corners, choosing each payoff endpoint by its coefficient sign. Count a group only if the estimate strictly favors the wrong action throughout. Charge its probability times the absolute true net margin.

Reflecting displacements, swapping actions, reversing rank halves, and negating C reverses both signs. Strict errors therefore give the same bound in direction −1, even though ties favor B. Average over the five prices, two tilts, and two gates. Halve for the shock restriction. This rules out the target in expectation for these four active comparisons. It leaves the passive question and individual sample gains open.
