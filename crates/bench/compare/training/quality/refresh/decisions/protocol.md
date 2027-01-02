# Can a Lower Training Loss Improve Decisions?

This is a paired experiment with concealed final seeds. Develop on offsets 1--16 from replay 3577000 and initialization 3687000. In development a 10% instability threshold gave exactly the period-28 copy times on 15 of 16 Double DQN Huber cliff runs. Use one third in the final experiment. Include the pairwise residual diagnostic because individual large negative rewards can shift every action in a centered row. No further selection on the two test panels.

## Fixed Budget and Blind Evaluation

Freeze this file, the collector, the training code, and a SHA-256 commitment to `seeds.tsv` before collecting. Its two lines contain a panel name, replay seed base, model seed base, and 128, separated by tabs. The four bases are sampled without replacement from multiples of 10,000 in [1,000,000,000, 9,000,000,000). Add offsets 1--128 to both bases per panel. The driver passes the bases to the worker. Inspect only counts, exit status, timings, and checksums until both archives are complete. Reveal the seeds and score every fit. This is an internal protocol with a local commitment, without an independent custodian.

Each seed pair runs the three tasks and two estimators with identical samples, action order, and initialization across four losses and five clocks. Use the optional CPU MLP replay plan, width 127, Adam rate 0.004, discount 0.95, and 1,024 updates. Each update uses one shuffled sweep of all legal state-action pairs with one sampled transition per pair. The batch sizes are 148, 44, and 55 for CliffWalking, slippery FrozenLake, and inventory respectively. Paired comparisons are within a task. The [earlier experiment](../periods/protocol.md) used ordinary Burn and batches of 128.

Every fit has one initial online prediction over all live states, one every seven updates, and one at the final update, totaling 148 reads. Only the online legal values enter the clock. Every fit receives a single terminal policy evaluation, with no early stopping, validation selection, or ground-truth labels in the optimization. Total cost is 30,720 fits. The test holds out seeds on these three tasks. It makes no claim about new task families.

## Objectives

Use sampled DQN and Double DQN labels `y` with gradients stopped. For an action `i` write `e_i = q_i - y_i`. Let `H` be unit Huber, `m` the number of legal actions in a state, and `B` the sum of `H(e_i)` over that state. Sum the following over states and divide by the batch size.

- **Huber** uses `B`.
- **Centered** uses `0.25 B + 0.75 sum_i H(e_i - mean(e))`. Differentiate through the predicted mean.
- **Pairwise** uses `0.25 B + (0.75 / m) sum_{i<j} H(e_i - e_j)`. This matches the centered objective in the quadratic region. Clipping the differences limits how one outlier affects other pairs.
- **Ranking** uses `B` plus a sum over unordered pairs with distinct labels divided by `m - 1`. Add zero for a singleton. For each pair let `g = y_i - y_j`. Charge `H(max(0, min(1, abs(g)) - sign(g) (q_i - q_j)))`.

## Target Copies

Start with the online network as target. Always use the old target for the update that triggers a copy. Compare fixed periods 7, 14, and 28, a stability rule, and a reverse timing diagnostic.

At each seven-step probe, mark a state unstable if its greedy action changed or its top-two gap is at most half the previous gap. A persistent tie counts as unstable. A singleton is stable. Copy after 14 or 21 steps if at most one third of all live states are unstable. Copy unconditionally at age 28. The reverse diagnostic replays the completed intervals in reverse order with the same last copy time. It is an offline control and depends on its paired stability run.

## Primary and Secondary Comparisons

Use the mean 256-step discounted return across live starts in Double DQN. Test Huber stability against Huber 14 and Huber 28, and ranking against Huber at fixed 28. Report task-specific paired deltas and standard errors, direction by panel, and wins, ties, and losses at tolerance 1e-10. Use simultaneous approximate 95% normal intervals for these nine primary contrasts with Bonferroni adjustment. Require a positive lower bound and positive mean in both panels to claim improvement for a contrast. Do not pool raw task scales.

Report all arms and DQN replication. Secondary measures include reset return, cliff completion, pairwise concordance excluding true ties, top-two gap error, top-one optimality, mean optimal action regret, Q RMSE, and the common unmodified Huber loss over all updates and the last 112. Count paired cases where lower late Huber loss accompanies worse return, including the reverse direction. Estimate policy metrics independently from the archived legal scores and known transition laws. All secondary findings are descriptive.
