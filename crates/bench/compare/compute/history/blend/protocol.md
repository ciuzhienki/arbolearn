# Can Observed Support Guide Policy Blending?

The [missing actions study](../missing/README.md) found higher neural means under sparse ordered coverage, large individual losses, and strong pooling when coordinates were shuffled. Test whether training observations can identify when to use neural and empirical Q together. The main question is whether conditional choice reduces the probability of a large shortfall against a strong fixed mixture at similar mean return. Both tasks and their dynamics are familiar.

## Fits and Transfer

Keep the two [task laws](../regions/protocol.md), discount 0.95, five training anchors, and three legal actions. Use 30 observed states per fit. All methods use the same transitions, supports, and coordinate assignments. Preserve the [mask and training rules](../missing/protocol.md). Each stage and condition has a separate cyclic action order balanced across physical anchors. Keep the first one or two actions per state. Cycle through the available labels, collecting one transition per state and update. Unobserved actions have zero direct gradient but remain eligible in bootstrapping and deployment.

Use 336 and 672 updates, or 10,080 and 20,160 transitions. The shorter run is a prefix. One visible action receives T observations and each of two receives T/2. Retain Huber loss, Adam at 0.004, target copies every 28 updates, and nine checkpoints per budget at T/3 + jT/12 after the copy. The two budgets share samples and initialization.

Develop and validate on a balanced factorial of one or two actions and ordered or shuffled coordinates. Evaluate on two blind panels. Each blind panel has five settings per task and budget.

- One action, ordered coordinates.
- One action, shuffled coordinates.
- Two actions, ordered coordinates.
- Two actions, shuffled coordinates.
- **Transfer** draws independent support probability p and distortion q uniformly on [0, 1) per base fit. At each physical state retain a second action with probability p. Assign the grid of displayed coordinates to physical contexts in increasing order of `(1 − q)x + qU` with independent uniform U per context. Break ties by physical index. Use the same q and independently generated assignments for training and queries.

Use q = 0 for ordered and q = 1 for shuffled presentations. Preserve anchor and query membership. The physical coordinate x uses the original [0, 1] scale. The transfer parameters vary continuously. Realized coverage and permutations are discrete and can match an endpoint. No learner receives p, q, physical indices, permutation keys, or the setting name. Features and tables use displayed coordinates. Score transfer separately. Do not infer individual effects of training distortion, query distortion, and sample concentration.

## Policies

Use the [seven averages](../average.rs) in the previous order and the [three empirical planners](../missing/protocol.md). Local and quadratic complete missing reward and successor entries with interpolation and nearest endpoint extension. Pooled merges observed samples for each stage, condition, and action across coordinates before planning. For local prediction interpolate empirical optimal Q between the nearest bracketing anchors. For quadratic prediction fit all five completed anchor values by ordinary least squares. No planner queries the task laws.

For each legal action use `(1 − w)Q_table + wQ_neural` for weights w from zero through one in eighths. Neural predictions round to single precision first. Combine in double precision and take the lowest index at equal scores. The 157 unique policies comprise local, quadratic, pooled, seven pure neural averages, and 147 interior blends. Enumerate interiors by neural index, then table index, then increasing weight. For tuning maximize mean empirical policy return and use the first policy within 1e−10 of the maximum. A single deployed decision uses at most one neural and one table evaluation.

For each task and budget compare six methods.

- **Neural** and **table** are the respective pure-family development winners.
- **Pooled** is the direct coordinate-free control.
- **Fixed** is the development winner among all 157 policies including the endpoints. Record and deploy the best interior blend as a descriptive check.
- **Coverage** selects the development winner on each side of mean visible actions 1.5. Use the lower side at equality.
- **Adaptive** learns at most one split using the same candidates. Include no split, the coverage split, or a split on coordinate reliability at the development first quartile, median, or third quartile. For a fraction f use sorted element number ceil(fn), counting from one. Reject empty leaves.

Calculate reliability only from observed training entries. For all unordered pairs of distinct anchors sharing an observed stage, condition, and action compute the coordinate distance and the squared difference in empirical mean reward. Separately use the squared difference in successor probability on stages with a successor. Correlate each squared difference with absolute coordinate distance over its eligible pairs using the Pearson coefficient. Return zero for a correlation with no variation. Treat a population standard deviation at or below 1e−12 times the larger of one and the absolute mean as numerical noise. Take the equally weighted mean of the two coefficients. A positive correlation suggests that nearby coordinates have similar outcomes. Few donors and different stage scales can make it noisy. With one visible action there are only twelve reward pairs and eight successor pairs. With two visible actions these counts rise to 72 and 48.

## Development and Separation

Use two independent development panels D1 and D2 of 64 base fits per task each. The same five anchors used in the blind fits include 0, 1/4, 3/4, 1, and either 1/8 or 7/8. Score development only at **1/16 and 15/16** using a separate balanced stream with 672 observations per state and action. Pool outcomes into empirical reward and transition estimates and evaluate policies by backward induction. These 24,192 evaluation transitions per base fit are shared across the four settings, both budgets, and all candidates. This costs 3,096,576 extra observations per task across D1 and D2. The pooled control needs none. At distortion one the two query points swap with probability one half. The exterior probes lie at most 1/16 from an anchor, compared with almost 1/4 near the gap center. They miss the interior action boundary on Throughput. The same distortion can shuffle adjacent test points while leaving every anchor in order. A negative result cannot separate poor calibration transfer from a poor split statistic. No development signal comes from the 16 interior midpoints or their outcomes.

For the adaptive rule, fit thresholds and leaf policies on D1, then evaluate each proposed split on D2. Exchange the roles and take the equally weighted mean. Require both folds to have nonempty fitted leaves. Prefer no split within 1e−10, then coverage, then the correlation thresholds in increasing order. Refit the chosen rule on both panels combined. All fixed and coverage controls also use both full panels. Give each of the four development settings equal weight. Tune on mean return to avoid turning an uncertain model of the exterior optimum into a risk label. Test shortfalls separately against the exact optimum offline. Freeze the control file and its digest.

Use 32 fresh validation fits per task with the same exterior protocol. Replay every validation fit and check the chosen policies before collecting the blind panels. Validation changes no choice and provides no early stopping signal. Then run A and B with 1,024 new base fits per task each. Only blind fits have 96 gap queries at the [original 16 midpoints](../regions/protocol.md). Freeze the policies before using the physical laws for offline gap scoring. No inference rule sees outcomes at the probes or in the gap.

Commit SHA-256 digests of the source inventory and a file of five independent 128-bit roots before development. Derive a stream from the first eight bytes in little-endian order over SHA-256 of `blend/root/panel/task/index/role`. Use roles `replay`, `initial`, `layout`, `mask`, `anchor`, `query`, `support`, `distortion`, and `labels`. Reject collisions against earlier history streams and across roles and base fits. Use indexed SplitMix64 for draws. The support stream uses index zero for p and indices one through 30 for the second actions. Use distortion index zero for q. Share underlying draws across settings at the same physical state, action, and occurrence.

Inspect only timings, checksums, and status during blind collection. Publish the roots locally with the results. Stop on verification failure or a changed digest. Preserve partial records. Report deviations before proceeding.

## Inference and Safety

Average exact discounted return over the 96 test starts before comparing policies. Compute the optimal return over the same starts. A fit has a **large shortfall** when its return is at least 0.025 below optimal. This threshold may saturate on difficult settings. Separately, a **severe decline** means losing at least 0.025 to the named alternative on that same fit. Use absolute return units in both tasks.

Within each of 20 settings compare adaptive to fixed, coverage, neural, table, and pooled. Compare fixed against neural, table, and pooled. Compare coverage against fixed. This gives 180 paired comparisons. Keep repeated controls in the correction. Report the first method minus the second in return and the second minus the first in shortfall rates. Positive values favor the first method. Treat absolute return changes up to 1e−10 as zero.

Use 2,048 independent paired base fits per task conditional on development. Each panel has equal weight. Controls, budgets, and observation settings share fits. Allocate the 5% family error as follows.

- Allocate 2% to 180 two-sided paired normal intervals for mean return change with Bonferroni multiplier about 3.865. Coverage is approximate.
- Allocate 1.5% to both directions of exact paired McNemar tests for the large shortfall indicator. Compare each one-sided binomial tail among discordant fits with 0.015/360. A comparison with no discordant fits has probability one.
- Allocate 1.5% to exact one-sided binomial upper limits on severe decline rates in both directions. Use 0.015/360 per limit. A limit below 1% allows at most four severe declines.

Require a mean lower limit above 0.0005 and positive changes in both panels for a mean gain. Require a corrected McNemar result, at least one percentage point of observed reduction, positive reductions on both panels, and a mean lower limit above −0.0005 for a useful shortfall reduction. A recommendation additionally requires the severe decline limit below 1%. Flag gains blocked by safety. Check the reverse criteria as well. Report full counts and limits even where rules coincide.

Support coverage if it reduces shortfalls against fixed. Support a learned reliability split only if adaptive chooses that feature and reduces shortfalls against fixed and coverage. When a simpler rule wins development, reliability has no blind test in that cell. Each recommendation requires the 1% severe decline limit, both tasks and budgets in transfer, and no supported reverse gain against the relevant controls in any known setting. Require the same evidence over both pure-family winners and pooled before recommending replacement in a given setting. Retain fixed options and avoid changes to defaults.

For planning, paired standard deviations of 0.01, 0.03, and 0.05 give about 80% power per mean gate at true improvements of 0.00154, 0.00362, and 0.00570. At 20% discordance the shortfall test alone needs roughly a 4.7 percentage point difference for 80% power under a normal approximation. Joint power can be much lower. High variance and severe losses blocked many means in the previous experiment.

## Cost and Verification

Record the two-worker execution order, shared draws, training, model predictions, completion, planning, decision features, split fitting, threshold application, deployment, validation, and review. Distinguish matched and standalone work. Charge all retained averages needed before the final split is known. Report numeric storage and timing scope. Record chosen weights, gap returns, regret, hits, shortfalls, severe declines, and worst fits. Describe rates of shortfalls within 0.001 of the cutoff and report observed support, split frequencies, and feature values. Report realized rank correlations for anchors and queries independently, including transfer by distortion quartile. These diagnostics use latent information only offline.

Replay all training and probe samples. Reconstruct fitted controls, displayed coordinates, plans, blends, and policy returns independently. Save witnesses for the first fit in each panel, task, and setting to check the neural outputs from checkpoint weights. Verify a separate backup and repeat collection from a clean source copy.
