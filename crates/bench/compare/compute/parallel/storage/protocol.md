# Random Inputs for Day-Long Storage Dispatch

## Question

Does complementing random inputs on trajectories shared across actions improve the first decision under asymmetric shocks, saturation, and rare large losses? This tests the limits of the [sign calculation](../antithetic/README.md). Track sensitivity to how a simulator maps uniform tickets to events. Use one synthetic task and two shock rates. A favorable result can support more research only. There is no new default, public interface, or claim about physical plants.

## Task

Run 24 hourly transitions from state `(t, b, g, w)` with clock t modulo 24, charge b in 0--31, previous output g in 0--7 and a weather bit w. All eight integer outputs u in 0--7 are legal. Use the following loads L and prices p.

| Hours | Load | Price |
| --- | --- | --- |
| 0--5 | 3 | 2 |
| 6--8 and 17--21 | 5 | 6 |
| All others | 4 | 4 |

Demand uses the current weather. Set `d = L + w + η`. In increasing order, η takes values −1, 0, 1, 16 with masses `(128, 256, 128 − q, q)/512`. Use q of 1 and 4. Independently conditional on the state, the next weather bit is one with probability 1/8 if w is zero and 6/8 otherwise. Compute `x = b + u − d`, charge limited to [0, 31], deficit `s = max(0, −x)` and spill `f = max(0, x − 31)`. Pay `p u + (u − g)² + 2 f + 256 [s > 0] + 32 s` using the previous output g. Then update g to u. Subtract three times the final charge from the total. Use no discount.

After the first action use fixed feedback. Add `floor((12 − b)/4)` limited to [−2, 2] to `L + w`. Limit this result to legal outputs within one of g. Direct feedback at the root costs one policy call and zero transitions.

## Information

Only the simulator and offline scorer use event probabilities. Each planner receives the observable state, legal outputs, feedback, and a resettable step function. Submit two independent uniform 16-bit inputs per step for weather and demand. For ordered inputs each channel uses the high nine bits as an increasing quantile index. For scrambled inputs first apply an independent uniform permutation of the 512 indices per channel, fixed for a block. The planner sees neither coding, permutation, q nor future outcomes. Pairs complement each input as `65535 − ticket`. Both inputs retain uniform marginals under either coding, even when demand is skewed. Only ordered tickets guarantee opposite quantiles. A simulator with inaccessible random inputs cannot use these procedures directly.

Commit to four salts before sampling. Draw 32 independent development blocks. Validation covers all 2,048 initial states with [fixed repetition counts](inference.md). Two further salts remain closed for future protocols. For each block derive independent keys for the initial state and tie order, simulator permutations, and planner draws. In development draw initial clock uniformly from 0, 6, 12, and 18. Draw b, g, and w independently and uniformly with replacement. Shuffle the eight action indices once per block. Reuse that order and the same planner key for all methods, widths, rates, and layouts within a block. A new planner draw can repeat a visible state. No task or dynamics transfer follows from these splits.

## Equal Transition Budgets

Use W of 8 and 32. Every search pays for `8W` complete trajectories, `192W` transitions and `184W` feedback calls. There is no training, calibration, early termination, or learned prediction. Use streams by panel, block, and shuffled action slot. Share via slot zero. Index each stream by visit within that slot, hour, then channel in weather and demand order. Latin and Array work by coordinate then row in stream zero. All flat designs estimate the cost of each action from W samples. Choose the smallest mean, breaking ties by the shuffled order.

- Independent uses separate random inputs per action.
- `XDD` starts independently. Within each replicate, actions at the same state and later depth use the earliest matching slot's inputs. Their continuations agree. Charge each invocation. See [the coupling for policies that agree after one step](https://arxiv.org/pdf/2605.04732#page=5).
- Separate pairs complements half as many independent input sequences per action.
- Shared uses W sequences common to every action.
- Shared pairs uses W/2 shared sequences and their complements.
- Latin shares a randomized Latin hypercube. At each of 48 coordinates independently permute W equal strata across replicates and jitter uniformly within each.
- Array strengthens Latin as a control. Within each successive group of up to `W − 1` coordinates, assign distinct nonzero masks in random order. For row r starting at zero, use parity of `r AND mask` plus an independent fair bit modulo two as the high bit. Independently shuffle the W/2 strata in each half per coordinate and jitter within each. Any two high bits within a group cover all four outcomes equally. Independent shifts, shuffles and jitters keep each row uniform across coordinates. See [randomized orthogonal arrays](https://www3.stat.sinica.edu.tw/statistica/j2n2/j2n27/j2n27.htm).

Use independent samples per action and visit for the library controls unless stated otherwise. [T16](../../width/defaults/method.rs) uses the default halving cap of 16, uniform priors, zero initial value without a rollout, zero root noise, Tracking, and Standardized. Represent each visited action by a forced chain. Each new child evaluates a fresh 24-step return as its value. Edges pay zero with discount one. Check all action means and total visits. Use the library recommendation. Twin gives T16 shared inputs by visit ordinal. Commit the action before requesting its next sample. Earlier draws in another slot can reveal correlated outcomes, so conditional independence under adaptive allocation is lost. Sampled UCT runs a fresh world per visit, reducing each rollout to one move with terminal utility equal to negative cost. Use exploration coefficients 8, 32, 128, and 512, spanning one quarter to 16 times the variable unit of shortage cost. Select by visits then mean. These test root allocation. The continuation admits no interior choice.

## Scoring

Score only after planning. Use exact finite-horizon dynamic programming. Primary regret is expected cost minus the minimum over eight first actions under the common continuation. Credit all exact ties. Also score the selected first action under optimal recourse against the unrestricted optimum. Report the optimal cost gap between both policies and agreement of their best first actions. Track selection rank, absolute severe regret of at least 32 cost units, and severe paired changes in either direction of at least 32. This equals one variable unit of shortage cost. Report worst losses, shortfall probability, expected shortfall count after the first, probability of a spike with a shortfall, and average maximum deficit in the worst 5% of episodes. Use the exact distribution per decision with fractional mass at the cutoff, then average over decisions.

Count all search steps, feedback calls, ticket generation, and tree operations separately from offline scoring. Report CPU timings including sampling and allocation. Record root coverage, simulated failures, and exposure to spikes in the first hour and overall. These describe exposure only. Wall time is descriptive. Never use hidden events to select an action.

## Decision Rule

Use one paired observation per block, averaging the two rates within each width and layout. Positive gain means control regret minus candidate regret. Choose controls for each cell of width and layout by development mean regret across the rates. Choose the secondary candidate once per width across both layouts and rates. Break ties by list order. Lock all choices before validation.

- Primary compares Shared pairs to the selected control among Independent, `XDD`, Separate pairs, Shared, Latin, Array, T16, Twin, and all four UCT settings in ascending order.
- Secondary compares the selected method among Shared, Latin, and Shared pairs to both the control selected among Independent, `XDD`, Separate pairs, T16, and all four UCT settings and to T16 itself. Both contrasts must pass. Retain duplicate slots if T16 wins selection.

Require development gain above one paired standard error and the [effect and safety screens](inference.md). Validate only questions and cells that pass development. Require the same practical screens and a simultaneous positive lower bound in validation. Report every slot, including reasons for closing branches. Any missing or invalid result invalidates the panel. For infrastructure failures record the interruption and rerun the panel with the same seeds. Repairs that can change results require a new freeze and fresh salts.
