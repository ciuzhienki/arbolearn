# Action Choices and State Visits

On Inventory with seed 41, the trained policy never orders stock. At zero stock it used to order one unit. Keeping every other trained action and restoring just that order raises expected return by **8.024509** from a uniform start and **7.979310** from reset. Both gains exceed the loss from training. This intervention includes the effect on later visits. Gains from separate interventions need not add up.

## A Lower Q Error Can Hide a Worse Policy

The [original study](../README.md) reports a loss on all three tasks for seed 41 after 35 Double DQN updates. The A16 runs reproduce its initial and trained actions. The following table splits the change in return into changes in action quality and in which states the policy visits. A positive term increases return. Uniform starts give each live state equal probability. Reset starts use the environment's initial state.

| Task | Changed Actions | Uniform Change | Uniform Action | Uniform Visits | Reset Change | Reset Action | Reset Visits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Inventory | 12 of 13 | −4.473501 | +1.998197 | −6.471698 | −5.349472 | +1.583742 | −6.933214 |
| Lake | 6 of 11 | −0.003022 | +0.004851 | −0.007873 | −0.007600 | +0.007085 | −0.014685 |
| Cliff | 7 of 37 | −14.243996 | −42.662150 | +28.418154 | 0 | 0 | 0 |

* **Inventory.** With a uniform start, expected discounted visits to zero stock rise from 2.335 to 16.849. With reset they rise from 1.769 to 16.754. Seed 9111 exposes a different failure. Both policies already order nothing at zero stock. Uniform visits there rise from 14.122 to 16.849 and return falls by 0.988738. Restoring the old action there has no effect.
* **Lake.** From reset the trained policy can reach only live states 0, 4, and 8. Any exit leads to a hole. Restoring the old action at 8 alone raises reset return from zero to 0.040623. With seed 9111 the uniform return rises by 0.010191 while reset return falls by 0.049114.
* **Cliff.** Both policies stay at reset state 36. From state 13 the new route through 25 falls off the cliff. Restoring just the old action at 13 raises uniform return by 9.665544 and leaves reset return unchanged.

## How the Split Works

For each policy `i` and step `t`, let `d_i(s,t)` be the probability of visiting live state `s` times `0.95^t`. Let `g_i(s,t)` be the loss from taking that policy's action once and then acting optimally, relative to acting optimally throughout the remaining `256 − t` steps. Dynamic programming uses the true transitions and a zero terminal value. The weighted sum of those losses equals the shortfall in return from the optimal policy.

Index 0 denotes the initial policy. Index 1 denotes the trained policy. Sum each term over states and time.

| Term | Contribution |
| --- | --- |
| Action | `(d_0 + d_1) (g_0 − g_1) / 2` |
| Visits | `(d_0 − d_1) (g_0 + g_1) / 2` |

The two terms add to the return change. Averaging both orders of substitution shares the interaction equally. The terms describe this choice of accounting. Actions themselves affect future visits. The separate [policy comparison](../../../../../../src/rl/mdp/_policy/_comparison.rs) assigns credit using the old continuation at visits under the new policy.

In the [96 held training runs](../../../../../../crates/bench/measurements/index.md#burn-cpu-stability) with matching data and model seeds, all had lower Q RMSE after 35 updates. Of 36 losses under uniform starts, 16 had a positive action term. Of 28 reset losses, 15 did. Even the average one-step loss at the initial horizon, weighted equally over live states, improved in 30 and 25 of these losses respectively. This is a retrospective check on the same 32 seeds per task.

## Reproduce the Comparison

Run from the repository root with the Python standard library.

```sh
python3 -BS docs/performance/burn/cpu/stability/reach/check.py
```

The [policy table](../../../../../../crates/bench/measurements/index.md#burn-cpu-stability) groups the eight [workspace reports](../../../../../../crates/bench/measurements/samples.md) (`../../../profiling/a16-workspace/quality.csv`) and the standard JAX [pool report](../../../../../../crates/bench/measurements/samples.md) (`../../../profiling/a16-pool/quality.csv`) by workload digest. Each of three tasks has four training settings. For each setting the two workspace reports compare the same training problem against a baseline and JAX. Seed 41 adds another JAX comparison. These 54 observations across both sides of 27 comparisons represent **12 workloads**. Repeated timing calls and backend variants reuse each workload's initialization and replay. The configurations also change with seed. Seed 9107 had one DQN update and no action changes. Seed 9109 had 32 Double DQN updates and improved both returns on all tasks.

Each policy records action IDs in increasing live-state order after the prefix `a`. The IDs come from the maximum Q slot in the [worker's shuffled legal order](../../../../../../crates/burn/bench/q_control/problem.rs). The two columns use the initial inference output and the fitted output. The driver's [policy comparison](../../../../../../crates/bench/compare/training/control.py) compares workers within each phase. Both sides chose the same actions. The gap columns record the smallest difference between the top two predicted scores across all arms and eligible states for each phase. Each gap was at least 713 times the corresponding maximum absolute Q difference between workers. These observations rule out a backend tie flip on the measured endpoints. The raw Q vectors are necessary to extract labels and gaps again.

The [check](check.py) reuses the [transition rules](../acceptance/accept.py), verifies both returns for every arm, checks both optimal shortfall identities, and prints the separate interventions. It uses an absolute tolerance of 1e−8 for return checks and loss counts. The optimal continuation requires the known model and is used only for analysis.
