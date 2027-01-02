# Can Recent Bellman Errors Correct a Fixed Policy?

## Development Screen

The [memory comparison](../retention/README.md) improved average return mainly under stability and failed the risk limits after changes. Its largest synchronous loss involved an action with no recent or historical labels at that state. Test whether the same observations can correct a fixed policy while ruling out those unsupported changes. The proposed correction uses one trained model and its own cached successor scores. No new model calls, labels, or optimizer updates enter this correction on the fixed grid.

Use the [same environments](../retention/protocol.md#paired-environments) with fresh seeds. There are 30 observed starts and three legal actions on Dispatch and Reserve. At every update draw all three actions or two per state using the same fixed mask as before. A binary event governs immediate reward and the next state. The final stage has no successor. S is stable. J changes all contexts together. L changes them at independent times. Change times are uniform integers from 169 through 300. The probability p becomes 0.6p + 0.2. Only the simulator and the offline evaluator know these probabilities and times.

Keep the [earlier selections](../../../../measurements/samples.md) (`../retention/selected.tsv`) for F, A, and K, including their averaging windows. F uses a tuned fixed memory. A uses evidence from past binary successors to mix eight memories. K knows the regime at deployment and uses separately tuned fixed memory and readout. The old tuning used 128 development seeds per task and considered 64 fixed memory and readout pairs per setting. K has privileged information but its choices can still lose. Use the same Huber learner, Adam, Double Q, and 28-update target copies. Each fit reaches T = 336 and 672 on one trajectory. Use the same initialization, transition tickets, and mask within a task and seed across budgets, regimes, and methods.

## One Correction

Fix the greedy actions of F at the endpoint using its single precision scores with the first action winning exact ties. For each visible action, revalue each observation with the immediate reward plus 0.95 times the maximum F score at the sampled successor. Use zero continuation at terminal states. This reuses 30 cached maxima. A target refresh alone cannot change which observations were seen. A new endpoint changes their continuation values. The correction retains 30 maxima and their actions. Both the earlier and later observations helped fit F. Their empirical scores can be optimistic. Use double precision for sums and corrections after taking the single precision network maxima.

Split the observations into the first three quarters and the last quarter. Use this split as a simple common scale spanning at least three target periods. For each observed state and action record mean returns u and v, respectively, and squared standard errors U and V from the two sample variances divided by their block sizes. Every visible action appears on every update, so even the shortest fixed window has at least 28 observations. Abort if a variance would have fewer than two. Support the bounded rewards of these two tasks only. Check that observed rewards have magnitude at most 1.5. Round tiny negative variances from cancellation to zero, aborting below −1e−12. Within a context pool all six states and their visible actions. Define

```text
D = sum((u - v)^2)
weight = min(0.75, sum(V) / D) if D > 0 else 0.75
estimate = weight * u + (1 - weight) * v
variance = weight^2 * U + (1 - weight)^2 * V
```

The weight approximates a common coefficient on older samples. With independent observations and fixed continuation values, the expected squared discrepancy equals the squared change plus both sampling variances for two stationary blocks. Minimizing the sum of squared estimation errors for the recent means then uses the recent variance sum divided by the expected discrepancy. Substitute the observed discrepancy and cap the old share at its sample fraction. The cap never gives an older observation more weight than a recent one. Mixed regimes inside either block, reuse of training labels, fitted continuation values, and a data dependent weight limit this approximation. Rewards at terminal states also contribute evidence. The pooled change signal assumes that actions and stages at one coordinate can inform a shared choice. Pooling can dilute an isolated change in one action. The scalar weight depends on all those same observations.

R retains the F action if that action lacks labels. Otherwise take the best visible action by estimated return with the first index winning ties. Switch only if its advantage over the F action exceeds the square root of the sum of the two variance estimates plus 1e−10. This is a noise scale under fixed independent estimates. It gives no confidence or safety guarantee. The candidate and reference use separate action observations but share fitted scores and the estimated weight. Make every correction against the original F continuation, without recomputing it after other decisions change. Also report R0, which uses the same weights with a zero multiplier on the noise scale. R0 reuses the same histories and scores. It makes a second pass over the actions. The correction only applies at the requested endpoint. No weights persist into training.

## Controls and Costs

Tune a strong fixed policy correction G on the 32 new tuning seeds per task. Give it the following ordered choices.

- Retain F.
- Use the last 1, 2, 3, 4, 6, 8, or 12 blocks of T/12 updates with equal weights.
- Mix the older three quarters and recent quarter with fixed old weight 0.25 or 0.5.

For each choice after F try multipliers 0, 1, and 2 on the noise scale in that order. Keep the support check and use sample variances under the fixed estimator. Include G1, the best fixed weighting with multiplier one. The empirical planner P uses the same nine window and mixture choices. Estimate rewards and successor probabilities independently of F. Interpolate a missing action from the nearest observed coordinates on both sides at the same stage and condition, or use the nearest value at a boundary. Solve the empirical problem by backward induction over all legal actions. The mask leaves at least three coordinates per stage, condition, and action. Reject data with fewer than three observed coordinates in a column. Choose the lowest index at exact action ties. P can omit neural training. K, KG, and KP report the controls given the regime. KG and KP know the regime only for choosing their fixed correction or planner, and KG retains F's network. The true optimal policy knows the law and gives an upper bound.

Within each task, budget, and coverage choose by mean exact development return, weighting S and J equally for G, G1, and P. KG and KP select within each regime, including L. Choose the first within 1e−10 of the maximum. Lock these choices before generating 64 independent screening seeds per task. Deployable choices have no access to regime labels, change times, exact returns, or hidden action observations from the current fit. The new fixed controls use 32 seeds and the earlier network choices used 128. Their tuning budgets differ. The strongest comparison within the new tuning budget is between R and G using the identical F. Count candidate evaluations, observation storage, and additional work separately from the cost of a single selected method.

## Decisions

Evaluate the endpoint law at the 30 equally weighted starts with every action legal. Treat the paired seed as the unit. Report equal weights across budgets, coverage levels, tasks, and designated regimes. Compute descriptive standard errors by averaging within a seed before combining independent task strata. These development estimates have no confidence or multiplicity claims. Report declines beyond 1e−10, worst differences, and losses of at least 0.025 allowing 1e−10. Count severe losses separately by outcome and by task and regime with a seed flagged if either budget or coverage has one. Report weights by regime and budget, the rate of unsupported F actions, and actual corrections.

Consider an independent confirmation only if all of the following hold on the screen.

- The balanced S and J mean of R exceeds F by more than 0.0005 and exceeds A, G, and G1.
- Both task means on that mixture exceed F.
- The J and L means separately exceed F minus 0.001.
- No screening outcome loses at least 0.025 to F.

Compare P separately to assess whether training is useful when the ordered table fits in memory. This small screen can miss rare losses. Failure ends the study. A pass requires new independent registration and draws. There are no blind tests or default changes here.

Count unique indexed transition tickets once per seed. Three simulated tapes share the tickets. The two visible actions use a subset of the full tape. Report generated observations and the total training inputs across repeated fits separately. Each fit evaluates 30 online states per update, 20 successor states for the initial target cache and every 28 updates, and 30 states for each of eight readouts at both endpoints. State counts do not depend on action coverage. Exclude timing from the deterministic payload and include it in the archive checksum.

Use the two 128-bit roots in [the seed list](../../../../measurements/samples.md) (`seeds.tsv`), locked in [the commitment](commitment.sha256). Take the first eight bytes of SHA-256 of ASCII `residual/root/panel/task/index/role` in little-endian order for roles `replay`, `initial`, `mask`, `switch`, and `local`. Use indices starting at zero. Commit both roots before collecting either panel. Record the source and protocol fingerprints for each phase. The tuned control file gets its own digest before any screening sample is generated. This ordering does not hide the screening root. Reuse the indexed generator and schedules in the retention study. Abort on missing or inconsistent records, estimates outside the finite range, or failed checks.
