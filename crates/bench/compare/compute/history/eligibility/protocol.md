# Can Adaptive Q(λ) Improve Online Control?

The [previous immediate targets](../instant/README.md) saw shuffled groups of states. The [earlier streaming averages](../../stream/README.md) saw repeated sweeps through every legal pair. Here each action changes the distribution of the next input. Test whether [Adaptive Q(λ), Algorithm 1](https://arxiv.org/pdf/2605.06764#page=10) improves greedy policies over matched online training with Adam. Evaluate rewards during learning separately. This screen can justify independent confirmation. It cannot change a default.

Transfer the update rules alone. Use [StreamQ action selection](https://github.com/mohmdelsayed/streaming-drl/blob/main/stream_q.py#L42-L70) and its [ObGD step](https://github.com/mohmdelsayed/streaming-drl/blob/main/optim.py#L1-L27) for one control. The original benchmarks also used sparse initialization and normalization of rewards, observations, and hidden activations. Any conclusion here concerns the small network and raw units below.

## Online Tasks

Use the original [lake](../../../../../envs/src/grid.rs) and [inventory](../../../../../burn/bench/q_control/problem.rs) laws at discount 0.99. Lake starts in the top left of the slippery four by four board. Reset on a hole or the goal. Apply no time limit. Inventory starts with six units, allows orders from zero to four subject to capacity twelve, and runs continuously. These new seeds for known tasks cover sparse terminal credit, sustained feedback, variable legal sets, and asymmetric costs.

Pair initial weights, fixed legal permutations, and fixed features by task and seed. The current state coordinate is one. Draw other coordinates uniformly between −0.125 and 0.125. Use the [MLP initialization](../../../../../burn/src/_network.rs), zero biases, single precision, and 32 ReLU units. Take the first maximum in the permuted legal order.

Pair independent exploration, action, and outcome tickets by absolute interaction number. Take one action, observe one transition, and update once. No replay or validation queries enter training. Decrease the probability of a uniform legal draw linearly from 1 on interaction 1 to 0.1 on interaction 3,072, then hold it there. Otherwise act greedily. Actual transitions can differ across learners.

## Updates

Let `g` be the chosen score gradient and `δ` the reward plus discounted continuation minus that score. Use the largest legal online successor score except for H100. Terminals have zero continuation. Differentiate only the current score. Set `c = clip(δ, −1, 1)`. Start traces and moments at zero. First update `z = p z + g` with `p = 0.99 λ`, even on terminal steps.

| Arm | Update | Persistent Values for P Parameters |
| --- | --- | ---: |
| H1 | Adam on the unit Huber gradient `−c g`. Use the online model for both roles. | 3P |
| H100 | As H1, with the online winner evaluated by a frozen copy. Copy initially and after every 100 updates. | 4P |
| A | λ = 0.8. Update `v = p v + (1 − p) g²`, then add `η c z / (√v + 0.1)`. | 3P |
| A0 | Same with λ = 0. Both `z = g` and `v = g²` are temporary. | P |
| Q | λ = 0.8. Add `η δ z`. | 2P |
| C | λ = 0.8. Add `η c z`. | 2P |
| O | λ = 0.8. Add `η δ z / max(1, 2η max(1, abs(δ)) ‖z‖₁)`. | 2P |
| Table | Start at zero. Add `η δ` to the chosen entry. | One per slot |

Following Algorithm 1, clear z **after** the update on termination or an action different from the first maximizer. Exploratory errors thus affect earlier decisions, while subsequent rewards cannot propagate along the cleared trace of the exploratory action itself. A uniform draw matching the winner preserves the trace. Keep v across episodes. A uses squared score gradients without bias correction. A0 removes both memories. C isolates the denominator and Q also removes clipping. Clipping can shift the learned target away from a mean. Even with optimal Q, inventory errors range from −2.30 to 2.20. Use [project Adam](../../../../../burn/src/_adam.rs) with coefficients 0.9 and 0.999, bias correction, and ε of 0.00001.

Weighted Cauchy gives `z² ≤ v / (1 − p)²` per coordinate in exact arithmetic. A thus bounds each absolute change by about 4.81η. O bounds their sum by 0.5. Neither guarantees stable policies.

## Development and Screen

Read the same trajectory after 3,072 and 12,288 interactions, 72 and 88 steps after the last H100 copy. Record current weights L and uniform weights U. For each stop T use a fresh double precision sum of the nine models at `T/3 + jT/12` for j from zero through eight. Divide once and cast to single precision. Only the early window spans changing exploration. Apply both readouts to Table too. Either deploys one model. Neither alters training.

Develop on 24 seeds per task. Select a fixed rate and readout per task and arm by mean greedy return from reset over both stops and all seeds. Only the offline evaluator sees the laws. H1 and H100 each match A's tuning budget. Use their stronger development choice H* as the primary control, charging twice the budget. Within 1e−10 of the maximum prefer H1, then smaller rates, then L.

| Arm | Rates |
| --- | --- |
| H1, H100, A, A0 | 0.0001, 0.00046, 0.001, 0.004, 0.016 |
| Q, C | 0.0001, 0.001, 0.005, 0.03, 0.16 |
| O | 0.0001, 0.001, 0.01, 0.1, 1 |
| Table | 0.01, 0.03, 0.1, 0.3, 1 |

Commit separate seed digests before development. Lock selections before opening 64 new seeds per task. Include two fixed L recipes, A at 0.00046 from Table 2 of the paper and H100 at 0.001 from [DqnConfig](../../../../../burn/src/dqn.rs). Reuse matching fits. Report boundary selections without attributing differences to mechanisms at the boundary.

Check scores, targets, errors, gradients, traces, moments, and weights for finite values. Stop failures immediately, recording their step. Exclude any failed rate from selection. If all fail, record that arm as unavailable and run the lowest rate for diagnosis. Withhold incomplete comparisons. Unavailable or failed selected arms block qualification except for Q and Table, which affect only their own comparisons.

## Evaluation

Solve discounted Bellman equations for the optimal, legal uniform, and deployed policies to maximum residual below 1e−11. Report return at reset, optimal shortfall, and mean return, optimal action regret, and hits within 1e−10 over live states. Average absolute error in the top two score gap over states with multiple legal actions. Count visited states and actions, terminal wins or demand frequencies, exploratory draws, resets, and exploratory updates with previous credit. Report how often O hits its cap and errors exceed one in each training segment.

Pair by task and seed. Subtract H1, H100, H*, A0, Q, C, O, and Table from A. Also subtract fixed H100 from fixed A. Zero differences within 1e−10 before aggregation. Use the positive reset return difference D between optimal and legal uniform policies as the opportunity. It is about 0.530 on Lake and 61.940 on Inventory. Only evaluation uses this scale.

Count losses, drops strictly above 5% of D, and drops above the historical cutoffs of 0.05 and 1 respectively. Report the worst change, the mean of the four lowest changes, and severe losses at either stop. A pass can hide six distinct severe losses or an arbitrarily poor policy within the attainable range. Give no safety assurance from low counts.

Compute paired means by stop and after averaging stops within each seed. Include A minus H* on mean reward per interaction through each stop. Use approximate paired intervals with 63 degrees of freedom and multiplier 3.6 for 58 means across 54 return and four reward comparisons. This conservatively covers the nominal 95% Bonferroni adjustment under the Student approximation. Heavy tails or zero variance limit inference.

## Stopping

Require all of the following per task before considering confirmation.

- A beats H* at both stops and in each consecutive half of 32 seeds after averaging stops. Require the combined mean above 0.02D plus one positive standard error. Allow at most three drops above 0.05D per stop.
- A has positive combined means against A0, C, and O. Report Q and Table separately. Prefer either for this task if it matches or beats A in combined mean within 1e−10 and stores fewer persistent training bytes including U. This preference leaves the screen decision unchanged.
- All required arms pass the numerical checks. If A trails H* in reward per interaction by more than 1e−10 at either stop, restrict follow-up to the trained policy.

If neither task qualifies, stop. One qualifying task warrants only a narrow follow-up. Any default change requires independent confirmation, different tasks, and separate risk evaluation.

## Costs and Checks

For T neural updates with N live successors count T current predictions shared with differentiation, N successor predictions, and T backward passes. H100 adds N frozen evaluations and `1 + floor(T/100)` copies. Never reuse activations across updates. Count projections, averages, table operations, and offline evaluations separately. U adds 8P bytes and a temporary export. Record host, flags, concurrency, training clocks, and evaluation clocks.

Development uses 1,680 neural fits and 240 table fits. Screening uses 896 to 1,152 neural fits and 128 table fits. Check small explicit trajectories including exploration, ties, illegal actions, terminal credit, and target refresh. Check interruption with the environment, draw positions, weights, moments, target, trace, and accumulator. Verify paths, exact returns, selection, and decisions independently. Retraining must reproduce deterministic results. Keep raw records outside Git.
