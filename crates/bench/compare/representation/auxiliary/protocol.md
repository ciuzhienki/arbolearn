# Does Predicting Motion Help a Policy?

Freeze this design before the first fit. Use the [same observations](../observation.rs) and task limits as the [partition study](../aggregation/protocol.md). CartPole uses actions 0 and 1. Pendulum uses torques −2, 0, and 2 in that order. For each task run eight blocks with base seed s = 36,000,000 + 10,000t + 100b. The task index t starts at zero for CartPole and b runs from 0 to 7. Keep every block, including failures.

## Labels

Collect 2,048 uniform random transitions with seed s and 512 separate diagnostic transitions with s + 1. Respect resets. Use the actual final observation even on a terminal or time limit. For motion, take the change in the two visible positions. For Pendulum these are the changes in cosine and sine. The previous displacement used as a history feature remains the signed angle. Fit all [scales](../../../../../src/learning/_standardizer.rs) on training rows only.

Use [deterministic search](../../../../../src/rl/planning/_deterministic.rs) to label the current observation with one recommended action. Reconstruct the simulator input from the full public f32 state. Supply no time feature. Use uniform priors, sequential halving, 128 visits, zero root noise, a horizon of 16 transitions, discount 0.97, and zero bootstrap. Count initial and recurrent model rows. Count roots where all action estimates are equal. The recommendation may still depend on search allocation and tie breaking. Also check how often reversing the legal order at the diagnostic root changes the recommendation. Keep the original label in every fit. Use streams s + 4 and s + 5 to draw the training and diagnostic root seeds. Reuse the diagnostic seeds for reversed menus. Share all labels across the three input views and all students.

## Training

Use a ReLU network with four inputs, 32 hidden units, and C legal actions. Initialize a C + 2 output model with s + 6. Keep exactly its hidden and class columns for the policy fits. Share these weights across views. Set unused feature coordinates to zero. Use Adam with rate 0.001 and batches of 32. Draw epoch permutations from s + 7 and the control permutation from s + 8. Reuse each epoch order in all arms. Fit the following students for 12 epochs. Report diagnostics at epochs 4, 8, and 12. Do no selection on these results.

* **Policy** fits the action by cross entropy.
* **Motion** adds the mean squared error of the two standardized changes in position.
* **Shuffled** uses one fixed permutation of the training motion vectors. Both coordinates move together. Evaluate against real changes.
* **Position** reconstructs the two standardized current positions. The input contains the target, which has the same width and nominal scale as motion. Gradient norms can still differ.

Each joint fit adds the two losses with unit coefficients. The behavior action never enters the model. The motion loss estimates mean displacement under the uniform behavior policy given the available observations. A partial view can hide its cause.

Continue the policy fit through floor(12 × (4 + C + 2) / (4 + C)) epochs. This **Longer** control uses at most the same number of forward matrix products counted as scalar multiply-adds. Record training examples, updates, and projection work. This proxy omits losses, memory traffic, optimizer state, and launch costs. It cannot establish equal elapsed time.

## Tests

Use a common MCTS reference and a uniform policy on 32 new starts per block with seed s + 3. Test each final student on those same starts with greedy legal actions from the class head. Use 500 steps for CartPole and 200 for Pendulum. Report undiscounted reward without a bootstrap at the limit. Count real actions, network rows, and teacher calls separately.

The primary comparison subtracts the real reward of Policy from that of Motion. Report it separately for each task and view. Average within a block before computing means and standard errors across the eight blocks. Keep adverse starts and report matched wins and losses. Compare the other controls on the same starts. Track diagnostic cross entropy, action agreement, and auxiliary squared error separately from control reward. A lower prediction loss alone cannot justify a new default.

## Interpretation Checks

Reconstruct each root Q from the sum over visited edges with their actual discounts. Repeat with reward one on each edge to estimate its discounted path length. Compare the recommendation with the unweighted mean over the other actions. Report the duration gap, the number of shorter recommendations, and the number of recommendations below the highest Q. Check reconstruction on both tasks. CartPole pays one per step, so the two results must agree. An unequal path length can reflect either the training target or how far the search reached.

The [CartPole integrator](../../../../envs/src/classic.rs) updates position with the incoming velocity. One step reveals that velocity up to observation rounding. In the full view Motion can reconstruct an input. Pendulum updates angular speed before position. Here the sampled torque changes the motion target on the current step. Keep estimates descriptive across the six task and view comparisons. Do no significance screening or promotion of the best view.
