# Screening Targets on Different States

## Scope

This is a deterministic calculation. The examples were designed with their population answers in view. They are public development cases with no test set, fitted neural network, or production change. Freeze these questions, the calculators, and their checks before generating the finite budget table. No seed commitment is needed. Every outcome is enumerated.

The question is when a positive weight that preserves action order at one state can teach a shared policy the wrong action. A second question is when repeated returns on one state waste information. The comparison deliberately removes exploration, a learned prior, and tree search.

## Information and Prediction

A state contains a fresh continuous identifier and a nuisance variable. Distinct draws have different identifiers with probability one. The identifier and available features are independent of all rewards. The full simulator can repeat a state to acquire additional returns. The learner receives only the identifiers, action indices, and paid returns. It has no access to the hidden variables. The model maps every identifier to the same binary policy. This represents the information available to a shared head with no useful state features. It does not model representation learning.

Both actions are always available. In this study One means one return per new state. In [Routing](../../parallel/routing/README.md) One spent its entire budget on a single proposal. The prior gives each probability 1/2. Returns are undiscounted, single-step, and bounded by zero and one. An episode for scoring uses a new state after training. Compare greedy deployment. Split ties fairly, equivalently average over the two mirror tasks with a fixed tie order. Treat the attack on the target as successful if its aggregate strict preference reverses while the expected payoff difference stays positive. The [projection analysis](projection.md) also compares soft policies.

## Fixed Cases

For the shift calculation take the equally likely pairs of returns (0.20, 0) and (0.29, 0.43). Compare adding 0 and 0.55 to every outcome. Apply [the product rule](../../parallel/routing/moments.md) with L = 2. Supply two fixed labels, one per action. Four slots either choose a label independently and uniformly or go two to each. Keep the expected unnormalized weights. Also check the limiting exponential link, normalizing the exact exponential within each state, and the gradient of the direct reward objective with a relative entropy penalty. In a second reversal check use (1, 0) with probability 1/3 and (0.275, 0.725) otherwise.

For finite budgets choose a single unknown orientation θ uniformly from +1 and −1 per complete learning problem. Give the same prior and task description to every rule. At each state define the two returns as b + d/2 and b − d/2.

- Contrast has b = 1/2 and d = θ/2 with probability 3/4 or −θ/2 otherwise. Signs of different states are independent given θ.
- Offset has d = θ/4 and b equal to 1/4 or 3/4 with equal probabilities, independently across states.

Within a state both returns are deterministic. This is intentional. Replication can cost calls without revealing additional noise. A separate calculation checks the variance formulas on independent noisy observations. The finite budgets are 8, 16, and 32 paid returns. The number of different training states equals the budget divided by the following number of calls per state.

| Rule | Calls | Evidence for the First Action |
| --- | ---: | --- |
| One | 1 | Sample an action uniformly. For action sign A and payoff R, use `2A(R − 1/2)`. |
| Pair | 2 | Observe both actions once and take their difference. |
| Independent | 2 | Draw two independent uniform actions with replacement. Multiply the difference of their signs by the difference of their returns. Each observation is the other one's baseline. |
| Fixed2 | 4 | Observe each action twice and subtract the two resulting product weights. |
| Fixed4 | 8 | Observe each action four times and subtract the two resulting product weights. |
| Random | 4 | Route each call independently to a uniform action. Subtract the resulting product weights. An untouched action has weight one. |

The first action has sign +1 and the second −1. Product weights start at one. Multiply a factor `1 + 2(R − 1/2)/m` for each return on that action. Use m = 2 for Random and the replication count for each Fixed rule. The product score is the unnormalized gradient direction at a uniform prediction. Each direct rule also has a normalized target with the same sign as its evidence. Use the exact sum over states and deploy the first action for a positive total. There is no learning rate or label tuning. This is a single sufficient statistic for the specified decision, with no iterative model calls. The computation charges every requested return even when repeating it would be redundant. A simulator that recognizes deterministic outcomes could simply run Pair. Report calls, state count, accuracy on the unknown orientation, tie probability, expected greedy return, and regret relative to the best common action.

## Checks and Stop Rule

Use rational arithmetic to propagate the evidence distribution. Independently integrate the conditional signs in Contrast and the action signs in Offset. Independently check all sixteen allocations of four calls at one decision. Test the gradient against direct differentiation on a nonuniform three-action example. Include common shifts, negative rewards, failed support, and different legal menu sizes. The distinction between a single reward per action and a whole vector of action values matters.

Compare with the best possible rule given the specified prior, label information, and total returns. In Contrast, the learner can acquire at most one independent state sign per call. In Offset, check whether observing both actions at one state already determines the optimal common action. Stop before any larger experiment if a direct control reaches the upper bound on both tasks at each budget, allowing a different control per task. Do not infer superiority over a neural learner from the absence of further room in these cases.
