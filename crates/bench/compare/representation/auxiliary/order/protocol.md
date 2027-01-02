# Order, Ties, and the Search Budget

The [prior experiment](../frontier/README.md) found that reversing either the first or the later menus removed a large advantage for a budget of 32 on CartPole. Replacing the leaf values at readout alone gave nearly 500 steps at 32 visits and about 87 at 128. Ties were common, but their overlap with the changed choices was unknown.

## Matched Tests

Freeze this design before seeing new blocks. Use the same two simulators from public observations and fresh deterministic trees with depth 16 and discount 0.97. All live leaf estimates during search are zero. Use 32 and 128 visits. For each task t and block b use seed s = 40,000,000 + 10,000t + 100b. Use eight blocks of 32 real starts per task as before. Estimate mean per-step reward m from 1,024 independent uniform transitions at s. Use s + 1 for paired deployment. Use s + 2 for 512 uniform diagnostic transitions and s + 3 for per-episode random choices. Each deployment controls its own trajectory.

* At 32 visits on CartPole predict that matching both orders will outperform mismatching them. Compare half the difference between the sum of Base and Both and the sum of Root and Inside. Check how this changes at 128 visits. Also report the effect on Pendulum.
* Compare replacing zero leaf values only at readout while keeping the search recommendation on ties against doing so with the first largest score. The earlier high CartPole score at 32 visits may depend on which action wins a tie. Report both budgets in both tasks without assuming the direction of the difference.
* Report each policy's change from 32 to 128, including individual failures. Use paired block means and standard errors. Count better and worse blocks and starts, and the smallest difference. Do not select a default from this experiment.

## Policies

Base uses the original recommendation. Root, Inside and Both reverse the action order at the initial menu, all later menus or both, respectively. Action IDs keep their original meaning. Shuffle permutes each menu independently with a stream keyed by the episode, step, and simulated action path. Use the search recommendation. No extra visits.

First, Last and Random use Base allocation and choose the lowest ID, highest ID or a uniform draw among exact maxima of empirical Q. For ShiftFirst, ShiftLast and ShiftRandom, make the same choices on scores recalculated after the tree closes. ShiftKeep keeps the search recommendation if it maximizes the recalculated score and otherwise takes the lowest maximizing ID. ShuffleShift uses Shuffle allocation and a uniform draw among recalculated maxima. Use no tolerance for any decision.

The new score replaces a live leaf estimate by the sum of mean reward over the remaining discounted horizon. Independently subtract m from each reward, subtract the missing discounted tail at a true terminal, and restore the full discounted mean at the root. At step k on CartPole the only penalty is the unearned tail after early failure. With no early failure on either branch, both new scores must be the same in real arithmetic. Count exact ties and check the reconstruction.

## Diagnosis

At the same 512 diagnostic observations, compare Base individually to Root, Inside, Both, and Both on the reflected observation. For the reflection, also map actions back to the original convention. Reflection negates all coordinates on CartPole and the sine and angular velocity on Pendulum. Count recommendation changes, changes of the highest empirical Q, strict reversals, and changes in the visit counts or action values after aligning IDs. A strict reversal requires unique maxima on both sides. Allow the public simulator to break a symmetry. Record differences.

On each deployment record raw and recalculated ties, first-max changes split by tied or strict scores on both sides, changes from the recommendation and the number on recalculated ties, and model work. For CartPole classify the final public observation by the rail and tilt thresholds. Keep unresolved boundaries visible. Store every return in start order. Count calibration and diagnostic work separately from deployment.
