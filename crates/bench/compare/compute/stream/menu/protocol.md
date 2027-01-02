# Which Successors Belong in a Double DQN Target?

## Question

[Biased observations](../support/README.md) left many actions unseen. Even the best of eight parameter averages using true returns often fell short of direct empirical planning. The learner could still select an unobserved successor action for its training target. Test whether restricting that choice improves both attainable return and the policy selected with a separate calibration simulator. Keep all changes inside a private CPU example.

## Paired Training

Use the same lake and inventory tasks, features, action order, and one sample per live state per update as the earlier study. Freeze a 127-unit hidden layer, Huber loss, step size 0.004, discount 0.95, and target copy after every 28 updates. Read the same fit after 768 and 1,536 updates. Pair the training variants by initialization, samples, and batch order within each task and logger. The variants each train through both horizons. At every live successor let the online network choose the action and the frozen target evaluate it.

- **All** may select any legal successor action.
- **Prefix** may select only actions sampled at that successor through the current batch. Take all observations in a batch before computing labels. Each batch samples each live state, so at least one action remains. Keep the original shuffled legal order to resolve ties. Do not mask the current state or read future samples.

Greedy deployment normally requires one observation of the chosen action in the whole training prefix ending at the evaluation horizon. Use this same rule for both training variants. Only the grid among neural controls may tune this threshold. Thresholds up to eight always retain an action since a live state gets at least 768 draws over at most five legal actions. An empty live menu fails the check. The simulator generates samples. The learner receives no true probabilities or optimal targets. Only evaluation uses the true task to score decisions.

Generate one preferred physical action uniformly per state and fit, independently of the shuffled menu. Follow that preference except on exploration, when the draw is uniform over legal physical indices.

- **Steady** explores with probability 1/128 each step.
- **Late** holds exploration at zero for the first 384 updates of each 768-update block and uses 1/64 for the last 384. Both schedules expect six exploration draws per state per block. Realized counts and action coverage can differ.

Use disjoint panels for the loggers. Late changes the behavior distribution on the same tasks, states, and dynamics. No estimate compares loggers as a paired treatment or isolates the effect of introducing an action later.

The [seed commitment](commitment.sha256) binds six rows with the panel, replay base, initialization base, and count. Reserve disjoint blocks of 10,000. Add offsets starting at one. Shift both bases by $10^{16}$ on inventory. Follow the [earlier seed mapping](../support/protocol.md) for menus, features, behavior, transitions, and preferences. Each visited state draws a ticket from 128, including phases with zero exploration. Ticket zero triggers exploration in Steady. In Late no ticket qualifies in the first half and tickets zero and one qualify in the second. Exploration draws one extra uniform action. Derive two additional Late calibration panels by adding $5 × 10^{15}$ to the Steady development and validation bases. Keep unsigned seeds intact and check collisions.

## Calibration

Use 96 Steady fits per task for development and another 96 for validation. Tune separately by task, horizon, and training variant. Lock these recipes before collecting Late calibration. Use them for Steady and transfer them unchanged to Late. Separately tune all controls again on 96 independent Late development and 96 Late validation fits. Evaluate these local recipes on the same Late test histories as the transferred recipes. The transfer comparison measures changes in behavior with no access to Late calibration, while local tuning checks whether conclusions depend on that restriction.

Use discount 0.95 over 256 steps of the true environment, averaged uniformly over live states. Calibration assumes the developer can evaluate policies exactly on the specified task.

Read nine checkpoints at `T/3 + jT/12` for `j` from zero through eight at each horizon `T`. Keep the [eight parameter averages](../choice/worker.rs) in order. Use uniform averaging, exponential averaging with incoming weights 1/8, 1/4, and 1/2 initialized at the first read, and means of the last two, three, five, and seven reads. Maintain inference weights separately from the optimizer and target.

- **Fixed** takes the three best averages on development and selects one by validation.
- **Grid** considers the eight averages followed by the nine single checkpoints. At each minimum count in order 1, 2, 4, 8, and 0, take the best three development models. Choose one of these 15 by validation. Zero admits unobserved actions.
- **Planner** uses the same observations for value iteration over supported actions. Use 256 synchronous updates from zero. Keep three of the four minimum counts 1, 2, 4, and 8 by development score. Choose one by validation. Plan once for both variants. This policy needs no learner.

At each pick take the first remaining option within `1e-10` of the maximum. In pooled grid validation, preserve threshold order then development rank. Deduplicate shared scores. For **Matched**, apply the All fixed recipe unchanged to the Prefix fits. For **Best**, select among eight masked averages separately on each fit by true mean return. This upper bound covers only those eight averages with count one. It excludes single reads and other thresholds. A more variable set of candidates can raise the ceiling even if its best fixed choice gets worse. This diagnostic uses test outcomes and cannot justify deployment.

## Registered Comparisons

Run two fresh panels of 512 paired fits per task and logger. Combine each of Steady, transfer, and local Late with both tasks and horizons. Test the following nine contrasts in all 12 settings. Keep repeated contrasts even when the recipes coincide.

| Left | Right | Question |
| --- | --- | --- |
| Prefix Matched | All Fixed | Does changing training alone help? |
| Prefix Fixed | All Fixed | Does the result survive separate tuning? |
| Prefix Grid | All Grid | Does it survive tuning reads and masks? |
| Prefix Fixed | All Grid | Can a fixed average compete with the wider control? |
| Prefix Fixed | Planner | Is there a reason to prefer this learner to planning? |
| Prefix Best | All Best | Does the upper bound improve? |
| Prefix Best | Planner | Can the candidates exceed planning on average? |
| All Fixed | Planner | Does the original training method beat planning? |
| Prefix Grid | Planner | Can tuning the mask and read beat planning? |

Zero absolute differences up to `1e-10`. Average paired differences on 1,024 independent fits per cell. The two horizons share histories. Use a Student interval centered on the paired mean with its sample standard error and 1,023 degrees of freedom. Also use a percentile bootstrap with 200,000 draws of whole fits. Use the [common bootstrap seed](../intervals.py) and the 46th sorted draw from each end. Accumulate each bootstrap mean in draw order with ordinary binary64 addition. Python generates all indices. An optional Rust routine may sum draws and find the same endpoints after checks against Python on calibration and synthetic samples. Allow 0.05/216 per tail for each method across 108 comparisons. Require positive standard error, positive means in both panels, and positive lower limits from both intervals for a gain. Reverse all signs except the standard error for harm. Report both intervals as approximate and conditional on this calibration.

A severe loss means the right side beats the left by more than 0.05 on lake or 1 on inventory on the live mean or reset return. Reset starts at state zero on lake or six on inventory. Mark at most one event per fit. A separate exact binomial upper bound uses one-sided tail 0.05/108. A pass requires a gain and a risk limit below 5%, which allows at most 29 events. Report individual losses, worst cases, and the mean of the 52 worst differences. These criteria test superiority subject to a risk ceiling. They do not test whether either training method reduces risk.

Require passes on the first four comparisons to claim a robust return advantage among learners in a setting. Require the fifth as well to claim an advantage over planning for Prefix Fixed. Report both ceiling contrasts separately. Require all 12 settings for consistency. Horizons reuse fits and both Late evaluations share all test data. These settings do not represent 12 independent replications. All conclusions concern these two tasks. The intervention changes the number of actions as well as their support. Results cannot isolate the two effects. No practical margin or cost threshold justifies a deployment recommendation or default change.

## Accounting and Checks

Measure training, schedule construction, exports, averaging, dense forecasts, action projections across all targets with live successors, and the separate cost of preparing and solving the empirical table. Count shared reads and transitions once. Separate total study costs from one learner, including the count buffer needed for deployment. Measure the shared 1,536-step setup with sampling and trace generation as included components. Compare model training and planning after acquisition. Count stand-alone checkpoint probes separately from cumulative probes. The grid pays for joint validation and all 17 candidate forecasts for a single horizon. A single selected candidate can avoid other forecasts and averages. It still needs observations up to the horizon for the final counts. Distinguish elapsed time, CPU time, and retained buffer bytes. Report restrictions, regret, hits, rankings, and gap errors. At the shared read dates measure how often the unrestricted greedy action at a live state lacks evidence so far. This diagnostic samples model outputs. It does not measure actual argmax choices in every backup.

Use one thread per worker. Measure one resident model decision including a count mask and compare it to a direct tabular lookup. Use a synthetic workload on each task with an initialized model and all actions observed. Warm up for 512 calls each. Time 16 alternating blocks per method with 4,096 calls per block, cycling through live states. Report the median block time per call. These timings describe CPU operations at a fixed shape and mask. They cannot establish application latency on another host.

Verify matching physical rows and successor menus throughout training. Independently reproduce all sampled rows and both menu digests from seeds. Check parameter projections, recorded prediction bits, plans, choices, observed counts, and policy scores. Ordinary tests must cover both menu rules, late exposure, and malformed records. Stop for mismatched inputs, failed numerical checks, missing data, or incomplete panels. Hash the protocol, seed commitment, local compiler inputs, and collection code before calibration. Hash both sets of fixed choices, calibration archives, and analysis code before blind collection. Inspect only completion, integrity, and cost until all four blind panels finish. Any decision change after opening test scores needs new seeds.
