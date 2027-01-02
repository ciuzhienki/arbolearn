# Where Should a Deployed Policy Spend Its Search Budget?

## Question

The [earlier comparison](../protocol.md) scored a root action assuming optimal play later. Here a planner must produce one deterministic action at every live state. Deploy that same map at every subsequent decision, starting at the environment's reset state. Does concentrating search on frequently visited states with competing forecasts improve this complete policy? Does it outperform prioritizing visitation or disagreement alone? A state reached often under the old policy may disappear under the new one.

## Graphs and Information

Use the repository's finite models of slippery `FrozenLake` on four by four and eight by eight boards and slippery `CliffWalking`. Use the [inventory process](../protocol.md#decisions-and-information) with demand levels 4, 11, and 20. A separate transfer task replaces the levels by 1, 7, and 23 without changing any other inventory rule. Draw three independent weights uniformly from 0.1 to 1.1 on each inventory graph and normalize them. Discount all transitions by 0.9. Use no runner time limit. A fall costs 100 and resets to the start within the same discounted return.

The five tasks have 11, 53, 37, 24, and 24 live states. Each fit includes all legal actions at every live state, even unreachable ones. Draw three independent batches A, B, and C of 16 transitions per state and action. Use inverse cumulative probabilities in the model's branch order and a fresh open uniform draw per transition. Expose the empirical counts, observed destinations and rewards, legal slots, and reset state to the planner. Zero counts contribute no transition. Withhold the true probabilities and evaluation labels from all planning code. Inventory transfer changes the demand support. Each task still provides observations at every live state. The study tests new fits, new inventory dynamics, and one held-out map in two task families.

For zero and paid search use empirical dynamic programming to estimate optimal continuation values separately on B and C. Use value iteration to a residual of at most `1e-12`. Let q be one step under A with the B values, and r one step under C with the C values. The mean forecast defines the prior by taking the exponential of its standardized scores, with uniform weights on constant rows. Zero search takes the first maximum of the mean. Both forecasts contribute to the prior but search still uses A and the B continuation. Searching high-disagreement states may increase reliance on a noisy estimate. Include the direct control below to measure this possibility. The pooled control instead fits a single empirical model to all 48 observations per legal row and solves it by the same dynamic programming procedure. It uses no additional information. Charge each deployment its own required fitting and policy construction work. The pooled control is an essential comparison on dense finite tables.

## Allocation

For the zero policy z estimate discounted state visits d under A, starting with one unit at reset. Sum the masses before transitions for 320 steps, multiplying by 0.9 at each transition and removing terminal mass. For each live state compute

```text
g = (max q + max r - max (q+r)) / 2.
```

This is the average loss of committing to z across the two forecasts. It vanishes when both have a shared maximum. It is a heuristic for useful search, without a guarantee about the true value of information. Round nonnegative d and g separately to multiples of `1e-9` with half ties upward. Order by exact integer products when multiplying the two. Use one seeded uniform permutation of the live states on each graph to break ties, shared across methods. Allocation never observes the outcomes of searches on other states.

Give each graph with L live states a budget of bL visits for b of 8 and 16. For a concentrated schedule, assign up to 32 visits to each successive state in descending priority until exhausting the budget. A final partial search receives the remainder. States without search retain z.

| Schedule | Policy Construction |
| --- | --- |
| Joint | Concentrate by d times g |
| Visits | Concentrate by d |
| Gap | Concentrate by g |
| Random | Apply the same concentrated quotas to the seeded permutation |
| Floor | Give every state b/2 visits, then distribute the rest by g up to 32 total visits per state |
| Balanced | Use the floor rule with priority d times g |
| Tuned | Use the joint allocation with a configuration selected for that allocation |
| Direct | At the states selected by joint take the first maximum of q without search, otherwise keep z |
| Uniform | Give every state b visits with the selected fixed configuration |
| Play | Give every state b visits with 16 candidates, Tracking, and unrestricted depth |
| Zero | Deploy z without tree search |
| Pooled | Deploy empirical dynamic programming without tree search |

Floor assigns its complete budgets before searching, so it uses one tree per state with no pilot restart. All nine paid policies run independently with `FiniteModel` on A, the B values, and the same mean priors. Use the public `ModelSearch`, serial single-row inference, Sequential Halving, zero root noise, and standardized value transformation. Except for play and tuned, use the selected uniform search configuration throughout a graph and budget. This comparison changes allocation, including the halving schedule induced by each visit count. It leaves updates during execution and rescheduling after policy changes untested.

## Selection and Split

Use 64 development and 64 validation graphs per task for the small lake, cliff, and original inventory. On each panel evaluate all configurations separately for uniform and joint placement at both budgets. Cross Tracking and PUCT at 0.4 with first-play reduction 0.2, depth limits of two recurrent edges and unrestricted depth, and candidate caps of 2 and 16 on the grids or 2, 4, 8, and 16 on inventory. The library may admit more candidates than there are visits. Record admitted, visited, and final actions separately.

For each placement, task, and budget advance the two configurations with highest mean deployed start return in development. Choose the better by validation return. At either stage break exact ties by fewer recurrent rows, then configuration name in ascending order. Transfer the small lake choice unchanged to the large lake and the original inventory choice to changed demand. Lock all twelve choices before creating blind jobs. Run two independent blind panels of 512 new graphs **per task** on all five tasks. Both budgets and all policies share a graph and its observations. Sort graph jobs by SHA-256 of the ASCII string `order:<decimal seed>`. Randomize the order of the nine paid methods and direct across both budgets within a graph. Run zero and pooled once per graph, ordering their preparation by the low bit of the seed. All repetitions of a search at one state share a seed. The library may consume their random draws in different orders.

Draw independent panel salts with `secrets.token_hex(32)`. Commit the SHA-256 of each lowercase ASCII string without a newline in [commitments.json](../../../../measurements/samples.md). Use the first sixteen hexadecimal digits of SHA-256 over the ASCII text `occupancy:<salt>:<task>:<decimal index>` as a seed. Indices start at zero. Reject duplicate seeds. Lock executable inputs and this protocol before any panel, keep salts outside the source tree until the blind runs finish, and open the two panels together. These are local commitments with no independent timestamp. Keep partial recordings and report interruptions. Only an incomplete panel interrupted before inspection can be repeated with identical settings. Synthetic checks use unrelated seeds and supply no selection or test observations.

## Deployment and Feedback

Score each fixed map by the exact expectation of 320 transitions under the true model from reset. The remaining discounted tail is below `2.3e-12` even for the cliff. Use the chosen action every time the state recurs. A separate Python implementation regenerates the graph, empirical observations, and rankings. It solves linear systems for infinite-horizon values and occupancies, checks Bellman optimality of fitted controls, and validates the Rust deployed returns. Treat differences up to `1e-9` as numerical ties in counts. Check recorded d and g against the independent solve to within `0.55e-9`. Use the recorded integer rounding to resolve possible half-unit ambiguities. Check admission against the independently reconstructed mean scores with tolerance for single-precision prior ties. Every fresh search has a positive depth and a recurrent call even when its first edge reaches a terminal state.

Report visitation changes separately from return. For each policy p use true discounted live-state visits under p to weight its one-step advantages over zero with zero continuation. Their sum must agree with the deployed return difference. Also compute the sum using visits under zero. This second sum freezes the old state distribution. It can miss changes caused by the policy itself. Report the sign reversals and the fraction of visits at searched states using d, the true zero occupancy, and the true deployed occupancy. Count visits spent on zero product priorities. Distinguish changes unreachable from reset. Record candidate coverage, final optimal-action hits, worst cases, and the number of changed maps. A changed map differs at any live state, including an unreachable one. Additionally count maps with a changed action at a state reached with positive probability.

## Evidence and Costs

For each task and budget make three one-sided tests, each requiring every listed component. Use a Bonferroni tail of 0.05/30. A complete benefit claim in a setting requires all three. Report other contrasts, including pooled and play, descriptively. One observation is a whole independent graph fit. States and repeated decisions supply no additional independent samples.

1. Joint improves mean deployed return over uniform, floor, and zero.
2. Joint improves mean deployed return over visits, gap, and random.
3. Against uniform and zero separately, joint loses severely on fewer than 5% of all graphs, graphs with a changed map, and graphs with a changed action reachable from reset. Require all three rates for each reference. Reachability follows all positive-probability edges under either policy until no further state is discovered. The first differing action on any path is reachable under both.

Require positive means in both panels, positive paired pooled normal lower bounds, and positive distribution-free lower bounds on gains. A zero sample variance cannot establish improvement. With 1,024 graphs, a single approximate normal contrast needs about 0.118 paired standard deviations for 80% power. Sparse changes and rare catastrophic losses may distort this approximation. Report the sensitivity to omitting the largest absolute graph difference.

For independent graph differences D with D at least −R and common mean m, the expectation of the product of (1+D/R) is (1+m/R) raised to N. Markov's inequality gives a one-sided lower bound of

```text
R (exp((sum log(1+D/R) + log(alpha))/N) - 1).
```

Use −R if any difference equals −R. Use R of 0.069 and 0.0065 for the two lakes. Nonnegative rewards and the reset values of 0.068891 and 0.006412 rounded up under optimal continuation imply these bounds. Verify the optimal values independently. On the cliff at most one of three equally probable moves at any live state can cost 100. Thus expected reward per step is at least −34. Use R of 340. On inventory the reward lies in [−0.57,1], giving R of 15.7. Subtract `1e-10` from the lower bound for evaluation tolerance.

Even with constant gains the respective means must exceed 0.0004324, 0.00004073, 2.131, and 0.09838 approximately to clear this bound. Dispersion raises the requirement. Small effects on inventory or the cliff can be practically undetectable by this test. Present normal and strict evidence separately. A negative bound alone does not establish harm.

For severe loss use a strict drop of more than 0.02 on the small lake, 0.002 on the large lake, 5 on the cliff, and 0.05 on inventory. These [earlier thresholds](../plan.py) now apply to the deployed return. We tightened the large lake threshold because its optimal start return is below 0.02. Require exact one-sided binomial upper limits below 5% and observed rates below 5% separately on both panels. At most 31 severe losses can pass with all 1,024 graphs. Mark empty panel denominators and pooled denominators below 125 as insufficient. Failure of any component rules out promotion. For a deployment recommendation on these dense tasks also require mean return within 1% of the severe threshold of pooled or higher on each panel and mean construction time no greater than pooled on each panel. These are descriptive vetoes. Never infer superiority from them.

Selection costs 4,718,592 observations and a planned 4,718,592 visits. Blind evaluation costs 76,480,512 observations and a planned 32,956,416 visits. Count observations once per fit. Every scheduled search needs an initial model row. Cached depth or terminal hits can consume visits without recurrent rows. Report actual visits, initial and recurrent rows, exact matches, maximum depth, skipped states, and allocation and deployment times. Never claim equal inference cost from equal visits alone.

Time acquisition separately. Charge a deployment for fitting, forecasts or the pooled solve, building its model if needed, computing priorities, all scheduled searches, reading out the complete policy, and releasing search scratch. Common preparation is measured once per graph and added once to each applicable policy. Distinguish shared preparation from the actual cost of running the entire comparison. Exclude truth evaluation, recording, independent review, compression, and transport. Time is descriptive with one process at a time per CPU. The two blind panels may run on separate pinned processors at the same time. This measures construction of a reusable policy before execution. Subsequent execution needs one action lookup per live transition.

## Review before Collection

The original draft had SHA-256 `01886c97ade9f8874612d4d14f0f94ddf77c75f4123bb838bad98340ae150542`. Before collection, review added the reachable denominator, the bounded mean check, three additional controls, a stricter large lake threshold, and explicit comparisons with pooled planning. All four seed commitments are unchanged. The configuration selected at a uniform budget can be poorly suited to a longer concentrated search. Tuned measures this possibility separately without changing the primary planner. Balanced isolates the floor intervention under product priority.
