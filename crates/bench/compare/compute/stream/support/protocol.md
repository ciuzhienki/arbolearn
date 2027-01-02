# Choosing an Average from Biased Training Observations

## Questions

[Full sweeps](../choice/README.md) made it possible to select a parameter average from replay. They also made direct planning unusually strong. Test whether one pooled empirical model can select among the same eight averages when training omits some actions. A second rule refuses switches that depend on a single observation. Test superiority in return subject to a risk ceiling. These tests cannot establish either a reduction in severe-event rates or the preservation of an existing gain. Neither rule can change a default.

## Training and Coverage

Use lake and inventory from the earlier experiment. Keep the CPU Double DQN learner, 127 hidden units, Huber loss, step size 0.004, discount 0.95, and target refresh every 28 updates. At each update visit each live state once in increasing order. Give each state a preferred physical action drawn uniformly once per fit, independently of menu order. Choose that action with probability 127/128. Otherwise draw uniformly from the whole menu. Draw the transition from that action. This is a biased sample at each state with known legal menus. The sampler has access to the simulator. The learner sees only sampled transitions, state features, and menus. It still backs up over the full legal successor menu. Nothing supplies missing labels.

Observe the same training path at 768 and 1,536 updates. Each update uses 11 samples on lake and 13 on inventory. Each other action in a four-action menu has probability 1/512 per update. Its expected count rises from 1.5 to 3. At each horizon measure absent and single-observation slots, the proportion of live states without an observed optimal action, and how often a deployed action would change without the count restriction.

Use the [local seed commitment](commitment.sha256). Each row holds a panel name, replay and initialization bases on disjoint 10,000-wide blocks, and a count. Add offsets starting at one. Add another $10^{16}$ to both seeds for inventory. Use the replay seed to draw menus and features. Add $10^{15}$ for behavior, $2 × 10^{15}$ for transitions, and $3 × 10^{15}$ for preferences. Draw one preferred physical index per live state in order. At each visit draw an index from 128. Zero triggers a second draw over physical actions. Other tickets select the preferred action. Keep integer seeds throughout and check every stream for overlap. Evaluation uses new histories on known states and dynamics. There is no matching uniform logger. The two budgets vary training time, coverage, and read dates together. No difference identifies the causal effect of missing actions.

## Decisions

For a horizon `T`, use nine reads at `T/3 + jT/12` for `j` from zero to eight. Keep running means separate from the optimizer and target. In order, use uniform averaging, exponential updates with incoming weight 1/8, 1/4, or 1/2, then uniform averaging over the last two, three, five, or seven reads. Each exponential average starts with the first read. Each policy chooses the largest predicted value among actions meeting its minimum count. Break exact ties in menu order, preserving the learner's greedy rule. Independently sampled preferences prevent ties from always favoring the best sampled action. All eight candidates use a minimum of one.

At each horizon pool the observed transitions for each physical state and action. For each policy run 256 synchronous empirical Bellman backups starting from zero. Score the mean over live starts. Select the best policy, keeping the tuned fixed average unless estimated gain exceeds `1e-10`. For a positive gain take the first eligible candidate above this threshold within `1e-10` of the maximum. Deploy one model with the count mask.

- **Pooled** admits all eight averages.
- **Repeated** excludes a candidate if, at any state where its action differs from the tuned average, either action has fewer than two observations. The reference is always eligible. This guard gives no statistical guarantee.

The choice uses only these observations and model outputs. The same data train the learner and score the policies. This can bias selection. Exact returns and true probabilities are available only to the external evaluator.

## Calibration and Controls

Share 96 development fits and another 96 validation fits per task across all methods. Tune separately per task and horizon using exact discounted mean return across all live starts. In each development list keep the best three. Pick the validation winner from these finalists. At each pick use the first remaining item within `1e-10` of the best score. Use the following lists and order.

- **Fixed** tunes the eight averages with the same count mask as the selectors.
- **Grid** tunes both the model and the deployment mask. For each minimum count in order 1, 2, 4, 8, and 0, choose three finalists from a list of the eight averages followed by the nine single reads in chronological order. Pool the 15 finalists for validation in threshold order and then development rank. Zero allows never observed actions.
- **Planner** tunes the minimum count for empirical value iteration from 1, 2, 4, and 8. Pool all observations without learning. Use 256 synchronous iterations from zero and choose the first action within `1e-10` of the maximum on the final iteration.

Each selector also faces the **uniform** average at count one and **exchange** of its chosen index with the adjacent fit. Exchange keeps the recipient's own models and count mask. Its index can violate the recipient's repeat requirement. Report eligibility, switching frequencies, and the effect of reverting to fixed on such exchanges. Use this as a diagnostic only. Report unrestricted fixed decisions, the final read, and empirical planning at count one as diagnostics. Only the grid may deploy unsupported actions in the primary comparisons. Each live state has an eligible action under every positive threshold by construction. The grid and planner each tune their own masks while the selectors fix count one. A loss to the grid alone cannot rule out selection with a different mask.

## Tests

Freeze sources, calibration choices, and the analysis before opening the two new panels of 512 fits per task. Run all cells. Pair consecutive fits within each panel. Only check counts, timing, and completion until both panels finish. Stop on any malformed observation, wrong seed, missing budget, or numerical disagreement. Retain failures. A numerical change after opening a panel requires fresh confirmation seeds.

Use exact 256-step discounted returns on the original environment. For each task and budget compare each selector minus each of its five controls and repeated minus pooled. This gives 44 comparisons. Zero individual differences of magnitude at most `1e-10`. Average adjacent differences for inference, yielding 512 pairs. For both a Student interval with 511 degrees of freedom and a [common percentile bootstrap](../intervals.py) of 200,000 samples of whole pairs, use 0.05 divided by 88 per tail. Round the tail count down to use the 113th sorted draw from either end. Condition all comparisons on the single calibration exercise. These procedures approximate uncertainty and can miss unobserved rare losses.

Require a positive standard error, positive mean in both panels, and positive lower bounds from both intervals for a gain. Reverse the signs for harm. Report wins, losses, the worst case, the mean of the 52 worst differences, and separate reset returns. A severe event is a loss exceeding 0.05 on lake or 1 on inventory for the live mean or the reset return. The protected risk is the probability of at least one severe event per independent pair. A better outcome for the other partner cannot offset it. Also report individual events. Use a separate exact binomial upper limit with one-sided tail 0.05 divided by 44. A pass requires both a gain and an upper risk limit below 5%. At most 11 affected pairs pass the risk check. Keep all comparisons even where controls coincide. Report the chance of clearing the risk limit at several illustrative pair risks. No calibration result can increase the sample count or change the rule.

Support for selecting per fit in a cell requires passes against fixed, grid, uniform, and exchange. Preferring selection to planning also requires a pass against the planner. Prefer the repeat requirement only with a pass against pooling as well. Call a result consistent across these settings only if its criterion holds in all four cells. Do not infer safety or equivalence from an inconclusive comparison.

## Work and Verification

Count shared training, calibration labels, reads, accumulator updates, dense predictions, transition inserts, empirical scoring, and planning. Separate matched collection costs from one deployed method. Charge a selector for eight averages and predictions plus one replay table. Exchange depends on another fit. Report elapsed time, worker CPU time, and buffer sizes with scope. A fixed deployment needs only its chosen model and mask. A tabular policy needs only an action per live state.

Independently regenerate the seeded menus, actions, transitions, and counts. Check the two prefixes, parameter projections, greedy decisions, empirical policy estimates, planner actions, and true returns. The archive review must fail on missing or changed data. Ordinary tests use only synthetic observations and source.
