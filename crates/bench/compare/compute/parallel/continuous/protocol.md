# Continuous Control With a Finite Search Menu

## Questions

For deterministic, two-step linear quadratic control, does a vanishing coverage radius or correct prior mass suffice for the modal action of [recursive search](../recursive/README.md) to approach the best continuous action? Does a larger budget always help with an exact critic? A single exact counterexample refutes a universal claim. Derive sufficient conditions as well. This is an analytic check and a finite implementation test. It has no sampled panel, parameter selection, statistical test, or change to the default.

## Information

Start with x uniform on [−1, 1]. Choose any u and v in [−1, 1] in turn. The intermediate state is y = x + u. Pay u² on the first transition and v² + (y + bv)² on the second. The gain b is either 1/2 or 2. Both the simulator and execution follow this deterministic law within each fixed task. Use negative costs as rewards, discount one, and one player.

- **Fixed simulator.** Weight the two tasks equally. The search has a generative interface. With Hold, the root prediction is zero and the continuation estimate is −y². Neither the state handle, the menu, the priors, nor any first transition reveals the gain. A second transition can distinguish the tasks. Charge every query. Use a separate evaluator for continuous optimality.
- **Known model.** In the Exact diagnostic provide the true gain to the predictor and return the best continuous continuation value at y. Keep the same zero root initialization. This is additional input. It tests selection even under favorable information.
- **Hidden gain.** In a distinct decision problem, redraw the fair gain for each real episode. Planning simulations cannot identify that episode's draw. Average costs before choosing u. Use this problem only to interpret the lower bound analytically. Report separately the cost of information and regret against the feasible policy.

Deploy each first choice with the same second action −2y/5. This is legal without the gain. Separately restrict the second action to its nearest menu point. For each execution use its own best attainable menu cost and split continuous regret into that menu floor and excess above the floor. Keep costs in original units. Two real steps always follow the choice.

## Exact Checks

For m in 2, 4, 8, 16, and 32, use the same m uniform midpoints on both decisions. At n = m transitions each root action of the equal-prior recursion gets one credit. Compare Hold, Exact, the hidden-gain optimum rounded to the menu, and Pair. Pair simulates each first action followed by its nearest menu feedback and chooses the least total cost. It uses 2m transitions, each with a successor row, plus the initial row. It exploits this family's common feedback. Count an unrestricted feedback version separately. Integrate over the full start interval by rational partitions for both gains. Resolve equal costs in increasing action order.

Use two known-model witnesses at width two. At x = 1/8 and b = 1/2 enumerate all four ways to visit one second action under each first action at n = 4. Use independent uniform offsets for this probability calculation. At x = −1/2 and b = 1/2 map the uniform proposal t through t + (1 − t²)/4. With the exact physical masses of the two cells and one visit each, compare the posterior mode at c = 1 and c = 1/4 and the mode after dividing each posterior by its prior weight. The latter only changes the root readout. Count both probes and any absorbing work. Do not assume independent worker hashes.

## Optional Implementation Test

Use the [CPU worker](../segments/main.rs) with the two witnesses and a Cartesian product of x in ±3/8 and ±7/8, both gains, Hold and Exact, widths 8, 16, and 32, and budgets m, 2m, and m(m + 1). Compare uniform midpoints and warped midpoints with either unit or physical weights on warped cells. Select one deterministic offset key, zero, for the product. For each witness use the first key realizing each required allocation, determined by integer addresses only. Apply the native ties of K0.25, K1, T16, R16, and M16. Keep all controls at the same number of transitions. No winner is selected.

The simulator table has m + 2 rows of m actions, including a zero absorbing row with unit weights. Construct it once per request. This constructs m + m² possible physical transitions and m padding entries outside the logical planning charge. Each planner only looks up its queried transitions. Require n transitions and n + 1 prediction rows. Charge padding only on departure from the absorbing row. Validate finite outputs, support, budgets, depth, and decompositions. Independently compute the recursive allocations, padding, backed values, and action probabilities. Require agreement within 1e−9 and exact credit counts. Any failure invalidates the test. Discard wall clocks. Report no throughput, generalization, or superiority estimate from the fixed fixtures.
