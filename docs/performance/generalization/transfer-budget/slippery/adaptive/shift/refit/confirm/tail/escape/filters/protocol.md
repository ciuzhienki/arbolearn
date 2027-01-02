# When Should the Search Keep Its First Choice?

The previous [Escape panel](../README.md) improved mean return, yet many individual policies lost return after a substitution. Compare two separate restrictions with Guard and unrestricted Escape. Retain all unchanged cases. Do not combine or tune the restrictions.

## Two Fixed Restrictions

- **Fall** allows an Escape substitution only when the original primitive itself has at least one observed fall at this state. Use the same combined mask as Escape, including calibration, probes, and completed first commands.
- **Variation** allows Escape only when at least one sixth of the 1,184 calibration draws disagree with their modal outcome. Use the exact integer test `6 * disagreements >= 1184`.

Keep Guard whenever a restriction blocks a change. Use the [same collector, menus, calibration calls, and scoring](../protocol.md). Neither restriction makes a new model call. Reuse scores only for identical complete policies. Evaluate any mixed policy by propagating probabilities forward over all 64 primitive steps for each starting distribution.

## Paired Checks

Use histories 1600 through 1695 in one group and 1800 through 1895 in another. Keep all seven laws, both caps, all three menus, and 12 paired offsets. Assess each restriction by two criteria in each panel.

1. At 96 calls, pool 70% intended motion and one third. Require fewer expected reset returns below −1,000 than Guard.
2. On the full grid, require fewer losses to Guard than unrestricted Escape has to Guard. Each loss means a reduction greater than 1e-8 in return averaged over 37 starts.

Report wins given up, losses avoided, changes in mean return, completion, and probability of any fall. Include both the uniform distribution over all live starts and the reset at state 36. Average within histories before calculating paired standard errors. Keep the previous panel, law, cap, and menu breakdowns.

Compare return and completion to Escape when a filter blocks a substitution at reset. Also compute the probability of never leaving reset over the horizon. For a fixed primitive this is the 64th power of its probability of returning to the same state after one step. Include falls that return the agent to reset. Reserve the transition law for evaluation.
