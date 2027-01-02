# Transferring Skills When Several Routes Look Alike

The [earlier study](../README.md#where-transfer-failed) needed a complete correspondence between two graphs. Every accepted match happened to be correct in its blind panels. Here we ask whether one observed delivery or miss can improve decisions on **other routes** when correspondence is ambiguous. We expect a benefit when rewards persist and a loss when one moves. The source evidence and the probe must be identical in this comparison.

## What a Probe Can Identify

Use the rooted binary tree of depth three with physical terminal sequence `ACCDBCDE`. A route is a string of three binary actions, numbered zero through seven locally. At each internal node either ordering of the two actions is possible. With independent local labels only equality of observed endpoints has meaning across routes within a graph. The target sensor combines some endpoints. An observed label can therefore stand for two different rewards.

For example, take rewarding terminals A and B. Combining B with D leaves two compatible action correspondences. In one numbering the paying routes are 0 and 4 under one correspondence, and 2 and 7 under the other. No number of further observations without rewards can distinguish these worlds. With equal weights, a single chosen route can deliver with probability at most one half. A single reward on route 0 distinguishes them perfectly. Combining C with E also leaves two correspondences, but both assign the same rewards. In that case no reward observation is needed if the source rewards are known and unchanged.

More generally, suppose two distinct binary reward assignments remain possible and one is correct. A fixed probe at any route on which they disagree identifies the assignment. No adaptive choice can improve on perfect information. Record how often this case occurs and whether the chosen probe separates the assignments. More than two assignments can require more evidence. An assignment outside the proposed set can also make the inference harmful.

## Data and Information

Randomly choose two of the three source terminals with a single incoming edge, A, B, and E, to pay. Only the generator knows their physical identities. Every policy knows the number of paying terminals, the source topology without local action labels, the possible sensor mergers, and that a target delivery pays one and a miss zero. No policy receives the correspondence, true target rewards, change indicator, history seed, source quality, or any future observation.

Generate three sources and a target with independent local orderings at all seven nodes. Renumber observations independently. Use local action prefixes as the internal keys. The unique path to a node makes a prefix sufficient. Record each terminal by its first occurrence in local route order. Observe each of the eight routes once from reset on each graph without rewards. This interface reveals the terminal partition. It cannot reset to a chosen internal state.

Collect eight additional three-step source episodes from each of three policies on separate source graphs.

- An instructor chooses a uniformly drawn paying route with probability 0.90 in even histories and 0.35 in odd histories. Otherwise it draws uniformly over all routes.
- A learner tests unused routes in ascending local order until it sees its first success, then repeats that choice.
- An explorer samples all eight routes uniformly with replacement.

Every paying arrival in a demonstration independently fails with probability 0.15. Other arrivals always fail. Score successful demonstrations +1 and failures −1. Keep every attempt. All three sources have the same physical reward law. Successful examples are reliable in the source because there are no false successes.

In **Pair**, merge two uniformly chosen terminal labels in the target. In **Triple**, include one further uniformly chosen label in that same group. Use the same local actions in both. The target transitions and rewards are deterministic. **Reuse** keeps the rewarding terminals. **Move** replaces a uniformly drawn one of the two with the remaining eligible terminal. Pair both changes within each history. Only the sensor differs between Pair and Triple. Only the rewards differ between Reuse and Move. The deployment policies plan for persistence in all four cases.

## Source Evidence and Assignment

Test all 128 action permutations that preserve the branching of the tree. Two fully observed source partitions have a unique correspondence. Align demonstrations by this correspondence. For the target keep every permutation for which merging exactly one group of the specified size in the source yields the observed target partition. Never compare the numeric labels from different graphs.

Use the following five sources of evidence. All have access to the same probe interface. Each can retain at most two distinct paying routes. Even the union of three libraries cannot exceed this limit. Every retained route must have delivered, the sources agree, and each paying endpoint has a single incoming edge. Verify this limit. Separate still requires three fits instead of one.

- **Structure** uses just the public source topology and target partition. It gets no demonstrations.
- **Hits** keeps every route that ever succeeded after alignment.
- **Separate** fits two slots with Arbolearn's `Skills::discover` on each source separately, then takes the union of the aligned routes.
- **Pooled** fits two slots once, after aligning all 24 episodes.
- **Whole** uses that same fit and requires the skill to start at the root.

Separate and Pooled also admit a skill that starts after the first step. Require an observed successful path with the right endpoint and all commands from the start through delivery. Supply its recorded first action to reach the start. The learner can discover a junction when both paying routes share their first step. Dropping the prefix can then hide valid skills. Check the extracted commands independently and count complete routes and suffixes. This test concerns evidence from discovered skills. The target executes three local actions without installing new options in its library.

Enumerate all pairs of eligible source terminals that include the retained routes. For Structure retain every pair. Give each pair and each compatible target permutation equal weight. Carry multiplicity through the calculation. Use the fraction paying on a target route as its score. These are working weights. They ignore counts of failures and differences in collection frequency. They need not be calibrated probabilities.

## Probes and Controls

**Before** uses the eight scores directly. All other rules get exactly one complete target route with an observed payment. Pick the route whose score is closest to a fixed fraction in `{0, 1/4, 1/2, 3/4, 1}`. Prefer lower local route numbers on ties.

- **Local** replaces only the probed score with the actual reward.
- **Joint** filters assignments by that reward, then scores every route again. If no assignment remains, filter Structure's assignments by the same reward. It requires no second probe.
- **Value** uses Hits and Joint. Before probing, try each possible probe in the proposed assignments. For each possible answer, total the number of consistent assignments paying on each route. For each of the 28 unordered pairs of routes, take the larger count. Sum over pairs and answers. Choose the probe with the highest sum and break ties by lowest local route. These calculations use only the proposed model.
- **Target** uses no structure, demonstrations, or model. Probe local route zero. Give it the observed score and the others one half. This shows the cost of starting without a structural estimate. Structure is the stronger control without demonstrations.

After freezing the scores, draw a uniformly random pair of available routes and take the better one. Resolve exact ties uniformly. The primary return is the probability of delivery. Evaluate it exactly over the 28 pairs and both tie outcomes. One available pair can have zero, one, or two paying routes. Perfect knowledge gives `13/28`. Uniform choice gives `1/4`. Also report the chance of delivery when all eight routes are available. Do not supply any of these evaluation labels to the fitted policies.

## Selection and Cost

Use Pair with Reuse for development and validation. For each evidence source independently tune Local and Joint by validation mean return across the five fractions. Break ties by the smaller fraction. Retain the entire grid. Use Joint at Local's chosen fraction for the primary Hits comparison. This gives both methods the very same probe. For every secondary comparison, including Value against Joint, use each method's own selected fraction. These comparisons can change both the probe and the evidence.

As a diagnostic, also force every Joint policy to observe route zero. This is the same information as Target and isolates differences in evidence. Report the sizes of the retained libraries, including empty sets, and gains by size. Record contradictions that force a fallback to Structure. Split the primary difference by whether this happened and give both fractions and conditional means. This descriptive split cannot establish the effect of the fallback in isolation.

A source history costs 72 primitive steps in demonstrations and 72 steps in observations without rewards. The target partition costs 24 more steps. Each reward probe adds three steps. Deployment adds three more. Thus the full transfer rule needs 174 steps from scratch, 30 with a prepared source, and 6 with both partitions and the source evidence. Structure with the public topology needs 30 and Target needs 6. Count source alignment, discovery fits, permutation evaluations, projected assignments, and hypothetical reward branches separately. Each independent trial has one reward budget across all methods except Before, which gets none. The evaluator pays once for each distinct probe within a condition and gives each policy only its own answer. These comparisons match the number of rewards. They leave the cost of gathering structure and demonstrations unequal. No policy makes neural model calls. Report actual shared collection and the standalone costs of tuning and deployment. Offline integration executes no deployment steps.

A reward observation can require a separate service from a transition observation. If the two are interchangeable, observing all eight target routes with their rewards costs 24 steps and yields the perfect score. A transfer gain over one observed reward cannot justify the full setup cost in that setting. Record this reference for every condition.

## Paired Checks

Each independent history supplies all four conditions. Both blind panels contain 384 histories, 192 per instructor quality. Pool into two disjoint groups of 384 by quality. For each combination of sensor and reward law compare the following returns.

| First | Second | Question |
|---|---|---|
| Joint on Hits | Local on Hits | Does the same observation help other routes? |
| Joint on Hits | Joint on Structure | Do successful demonstrations add value? |
| Joint on Hits | Target | What does the full setup buy? |
| Joint on Hits | Before on Hits | Does one reward observation help? |
| Joint on Hits | Joint on Pooled | What does compression discard? |
| Joint on Pooled | Joint on Separate | Does alignment before fitting help? |
| Joint on Pooled | Joint on Whole | Does keeping suffixes help? |
| Value | Joint on Hits | Is planning the probe worthwhile? |

The first row is primary. Also subtract its Move difference from its Reuse difference within each history for each sensor. These two interactions test the cost of assuming rewards persist. The other rows are secondary. Report the two panel means, both quality means, wins, ties, losses, and worst histories. Use integer half points over the 28 pairs before dividing by 56. For each of the 34 means use a two-sided normal interval at error `0.025 / 34`. The estimated variance of the mean equals the sum of the two within-quality sample variances divided by 1536. Mark a direction only with positive variance, a strictly matching interval, and both panel means on that side of zero. These approximate intervals can miss rare losses. Report a separate 95% simultaneous Hoeffding sensitivity across the same 34 means. Use widths 6/7 for paired differences and 12/7 for interactions because scores lie between 1/28 and 13/28. This sensitivity has no role in the decisions.

For the 32 direct comparisons, call a history severe when the first rule loses more than two expected deliveries per 28 offered pairs, strictly more than four half points. Give each instructor quality a separate exact one-sided binomial upper bound with error `0.025 / 64`. Together these checks allocate 5% nominal error. Count individual pair reversals separately. The severe criterion concerns the expected score within a history. It cannot bound losses on one deployment.

Require positive primary differences and both upper bounds below 5% in **both** Reuse conditions to support the proposed benefit there. Require negative primary differences on Move and positive interactions on both sensors to support the predicted reversal. A secondary gain cannot substitute for either decision. No result changes a default.

## Local Commitments and Stop Rule

Exploratory checks used the [earlier development cases](../protocol.md#freeze-and-review) and synthetic histories 25340000 through 25340031 and 25341000 through 25341095. They used a count approximation to discovery and included merging two disjoint pairs. Triple is new. New histories still come from one task family.

Use seeds 25410000 through 25410031 for development and 25420000 through 25420127 for validation. For each blind panel read the first six bytes of its own 32-byte random draw as a big-endian integer, multiply by 65536, and take 384 consecutive seeds. Reject starts below 67108864 or overlapping the other panel or any preceding transfer panel. Recommit before proceeding if this happens. The following SHA-256 commitments have no external custodian or timestamp.

- A uses `640700c4e8548664908ba3ee71b323a97b9489a39029dc3d0d4d83e74909b4b4`.
- B uses `bdb111dc619d8d1163bf477964a99dade3e29e2046eda112f8b98a3086b3d2d6`.

Freeze the sources before validation and the selected fractions before the blind panels. Keep both draws outside the source tree until both panels finish. Inspect only status and elapsed time during collection. Keep every history. Preserve interrupted records and restart unchanged in a new directory. Any subsequent change to the tests is exploratory. Verify the seed ranges, observed histories, assignments, actions, rewards, costs, and result tables with a separate implementation.

## Amendments before the Freeze

The first draft had SHA-256 `5b88337e352736105ee8460e5cebd9d94916a0064d7d61c926400fea51239f48`. We clarified the capacity and setup costs, selected each secondary control independently, and added checks at a common probe, conditional fallback summaries, and bounded intervals. The commitments and primary decisions remain unchanged.

A second review prompted us to separate the number of assignment checks across the 16 hypothetical branches in Value from the number of surviving assignments. Each candidate survives exactly one answer per route. Test the complete program with public seeds 903 through 906 and the smoke checks separately from the experimental costs. Additional synthetic checks used seeds 907 through 914. These small tests include Triple for program verification and supply no selection evidence.

The [library](../../../../../../src/rl/options/_skills.rs) requires another step after a command for the key to start a skill. Single-step suffixes therefore cannot initiate. In this tree, each paying endpoint has a unique path. Its skill requires at least two successes and more successes than failures on that path. Two positive paths diverging after a shared step create a junction even when one of the paths has succeeded only once. The independent count check applies only to this graph, these rewards, and this library capacity.
