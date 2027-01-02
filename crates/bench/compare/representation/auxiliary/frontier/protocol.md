# Do Repeated Visits Explain the Decline?

The [length comparison](../horizon/README.md) found a loss from 32 to 128 visits on CartPole. Filling live leaves changed the allocation below its two root actions. Pendulum showed a large interaction between the value at a live leaf and the final choice. Freeze the following confirmation and diagnostics before drawing new starts.

## Confirmation

Use eight new blocks per task with s = 39,000,000 + 10,000t + 100b. Task t is zero for CartPole and one for Pendulum. Block b starts at zero. Estimate m from 1,024 uniform transitions starting with s, as in the [previous design](../horizon/protocol.md). Use 32 common evaluation starts per block from s + 1. Each policy searches on its own observations. Keep both 32 and 128 visits on both tasks, the previous simulator, and all other search settings.

* On CartPole compare 128 visits with 32 for Base. The predicted difference is negative.
* On Pendulum compare Fill Q with Base at 128 visits. The predicted difference is positive. Check the interaction between choosing Q and filling the live leaves against the same contrast at 32 visits.

For both primary comparisons, report means, paired block standard errors, counts of blocks and starts that improve or worsen, and worst losses. Record every start. No method selection on these blocks.

## Mechanisms

Base and Fill use the search recommendation. Base Q and Fill Q use the first highest empirical Q. Fill uses the predicted mean reward m for each remaining step to the horizon of 16. Base uses zero. All four use the same terminal values. Hold visits fixed within an action when changing the following readouts.

* **Base to Fill** and **Fill to Base** change the leaf prediction only after the search, then choose Q. This completes a two by two comparison of where to spend visits and how to value the evidence. Compute the change by shaping each backup with the difference in leaf predictions and restoring the potential at the root. Compare with direct accumulation of path returns.
* **Base once** and **Fill once** count each distinct prediction in the model tree once in the final Q. Count the first expansion of each internal node. Discard later visits ending at an already known terminal or horizon cutoff. Also try removing just terminal repeats or just cutoff repeats with Base. Each action keeps all its evidence for search allocation. No extra model calls at readout.
* **Short** and **Long** change only Base's maximum simulated depth to 8 and 32. **Root order** reverses only the root menu and **Inside order** reverses only the later menus. Both retain original action IDs. Keep recommendation play.
* **Even** uses a uniform prior with zero Q multiplier for visit tracking and for halving scores. Play the first highest empirical Q. With two root actions both receive the same count as in Base Q, which isolates the effect of balancing interior visits. With three actions this also changes root elimination. Check the visit counts.

## Accounting

Use a fresh single-agent tree with no chance outcomes or shared nodes. Each completed visit either generated one new transition, returned to a terminal, or returned to a horizon cutoff. Check this identity for each root action. Match new transitions to the measured model calls. Count interior decisions with at least as many outgoing visits as legal actions and report how many of these still omit an action. Record root changes and close top scores with a gap at most 10⁻¹⁰. Use exact maxima for play. The tolerance is diagnostic only.

Record work and reward for all policies on both tasks. Interpret changes to final scores separately from changes to visit allocation. Revisiting a known payoff may be useful for following a good policy. Counting unique predictions changes the policy being evaluated. It does not make those predictions independent.
