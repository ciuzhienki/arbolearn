# Reusing search outcomes on slippery cliffs

The [deterministic experiment](../reuse.md) saw no return losses from vetoing an immediately fatal command. Repeat the comparison on `CliffWalking::slippery()`. The intended direction and its two neighbors each have probability one third. A fall costs 100 and returns the agent to state 36. Keep the two action menus, source skill from demonstrations 0 through 15, maximum simulation depth 24, caps of 96 and 768 primitive model calls per state, and 64 primitive steps for evaluation. Use two fresh blocks of 128 seeds starting at 3277001 and 3387001, sharing search streams across menus and caps at each of 37 states.

Freeze each policy before evaluation. Record the number of visits, search mean, first observed fall indicator, and count of immediate falls for each visited command. Only complete simulations vote. Charge every primitive transition within skills and the final incomplete simulation. The following readouts all use the same completed votes. Rank eligible commands by visits, mean and original position. Fall back to the ordinary choice when every visited command is excluded.

- Full uses the ordinary vote.
- First excludes a command whose first sampled primitive step fell on its first visit.
- Any excludes a command if its first primitive step fell on any visit.
- Oracle excludes commands with positive immediate fall probability under the true law. This is a diagnostic requiring the transition model. It cannot see future steps within a skill.

The primary comparison is Any minus Full in mean expected undiscounted return over all 37 starts. Report the other two contrasts separately. Average within each seed before computing means and paired standard errors. Compute expected goal probability and expected falls, at reset and across all starts. Count return losses both within seeds and at individual starting states with absolute tolerance 1e-10. Integrate all slips exactly over 64 decisions in primitive time, including any continuation inside the skill. Keep the deterministic records unchanged. Do not select a new default.
