# Does Averaging the Target Help Beyond Delaying It?

## Question

The [single omission](../../../training/quality/refresh/README.md), [fixed periods](../../../training/quality/refresh/periods/README.md), and [exchanged clocks](../../../training/quality/refresh/decisions/exchange/README.md) changed when the learner copied the latest network. The [selection ceiling](../ceiling/README.md) concerned full action coverage. Here a [sparse learner](../coverage/README.md#two-or-three-visible-actions) often chose actions without labels for its backups. Change which weights produce **training labels**, holding the time of each replacement and the mean age of its inputs fixed in the main contrast.

Test a mechanism on two familiar tasks. Only a successful screen opens an independent test on states absent from fitting and calibration. Neither stage tests an unknown task or a change in dynamics. Keep library defaults and public interfaces unchanged.

## Paired Fits

Use [Recovery and Throughput](../regions/protocol.md#two-nonlinear-tasks) with five ordered training coordinates, three stages, and two conditions. The extra coordinate is 1/8 for an even layout seed and 7/8 otherwise. Follow [path C at one visible action](../coverage/protocol.md#matched-observations). The [sampler](../missing/sampling.rs) assigns one action per state for the whole fit. Each update takes one fresh observation at each of 30 starts in index order. Exactly 20 labels have a live successor. The observed action affects the gradient. All three actions participate in Double DQN selection and deployment. Resolve equal scores by lowest action index. Count every actual online backup choice outside the successor's observed action, divided by the 20 live backups per update. On the screen also report the deployed fraction over observed starts. Interpret results only for one visible action. The design cannot determine whether a change stems from extrapolation, noise, or coverage.

Use an isolated copy of the [Burn CPU plan](../../../../../burn/bench/q_control/plan/cpu/decision.rs) with access to the target from a private test. Initialize a three-input, 32-unit ReLU MLP with three outputs using `Mlp::new` and the paired initialization seed. Use the [regional features](../regions/task.rs), Adam at 0.004, unit Huber loss, and discount 0.95. Pair all seven fits by initial weights, masks, and transitions. Keep separate optimizer states. Read the same trajectory at 336 and 672 updates. Round inputs, rewards, and continuation weights to single precision for the learner. Only the simulator and offline scorer use the true laws.

## Target Clocks

Start with online weights `w(0)` as the frozen target. Every update uses the old target. Install a replacement only after the optimizer has produced `w(t)`. Only the frozen network evaluates the online greedy action. Training never uses the inference average.

| Clock | First Replacement | Period | Installed Weights |
| --- | ---: | ---: | --- |
| H7 | 7 | 7 | Current |
| H14 | 14 | 14 | Current |
| H28 | 28 | 28 | Current |
| F | 28 | 14 | Current |
| M | 28 | 14 | Midpoint `w(t−7)` |
| S | 28 | 14 | Mean of `w(t−14)`, `w(t−7)`, and `w(t)` |
| E | 28 | 14 | Mean of the endpoints `w(t−14)` and `w(t)` |

For S and E, sum each coordinate in chronological order in `f64`, divide once by the number of inputs, and round to `f32`. Start the next sum with the current online weights. The shared endpoint appears in two successive targets. M stores the midpoint until the same replacement time. Charge all replacements, including the terminal one that cannot affect the current readout.

Measure age against the online model just before each update. F, M, S, E, and H28 have identical online weights through update 28. Thereafter F uses ages 0 through 13. M, S, and E use mean input ages 7 through 20 at exactly the same steps. H28 uses ages 0 through 27. Each horizon has whole 28-step blocks after warmup. H28, M, S, and E therefore have exactly equal mean age over all live labels. H28 changes the replacement frequency and distribution of ages. The comparison of S to M holds the clock and first moment of age fixed. It changes the spread of ages and includes later feedback through the greedy actions and Adam.

After the common warmup, the variances in input ages for M, S, and E are 0, 98/3, and 49 in squared updates. Given the same trajectory in exact arithmetic, let `d = w(t) − 2w(t−7) + w(t−14)`. Then S minus M equals `d/3` and E minus M equals `d/2`. Even the deterministic sequence `w(t) = t²` gives differences of 98/3 and 49. Check these identities on the first replacement and on synthetic paths. Later trajectories can diverge. E tests the effect of a larger spread at the same mean age. A return difference cannot establish noise reduction.

## Independent Inference Choices

For horizon T read nine online models at `T/3 + jT/12` for integers j from zero to eight. Every date is a replacement boundary for every clock. U uses the [recursive uniform average](../average.rs) over all nine. Also test exponential averages with incoming weights 1/4 and 1/2 starting at the first read, then uniform means of the final 2, 3, 5, and 7. Include all nine single reads in chronological order after these seven averages. Deploy one model with one forward pass per state. Keep training to the full budget for paired measurements and report any earlier stopping option for single reads.

Use 64 development seeds per task. Follow the [balanced evaluation design](../missing/protocol.md). Draw 672 independent transitions per state and action at the 30 observed starts. These 60,480 labels per fit cover all actions and are shared across all methods and both horizons. Only the evaluator receives them. Compute each candidate's empirical discounted return by backward induction on this separate sample. Average over the 30 starts, then over fits. Tune separately by task and horizon. No true return enters tuning.

Choose S*, M*, F*, and H28* independently over 16 readouts each. Also choose H* over H7, H14, H28, and F in that order, each with all 16 readouts. Reuse shared scores. For each choice take the first candidate within `1e-10` of the maximum. H* is a stronger search over 64 candidates and costs four fits per seed. F* and H28* match the budget of 16 candidates for S* and M*. U keeps the deployment rule fixed without tuning. E uses only U.

Use only the training observations to fit the [local, quadratic, and pooled planners](../missing/README.md#controls). Evaluate at the supplied coordinates. Lock the best planner P* by the same development rule in that order. Report all three. Never use hidden states for development or screening. Freeze all choices before the screen. No per-fit method uses a validation label.

## Development Stop

Use 128 independent screening seeds per task. Compute exact discounted return over the 30 observed starts offline. This screen assumes access to the task laws after selection. Its outcomes can authorize further study only. No fit or readout uses them. Keep ten paired contrasts in every task and budget.

| Left | Right | Question |
| --- | --- | --- |
| S with U | M with U | Does temporal averaging help at the same mean age on every step? |
| S with U | F with U | Does it beat a current model at the same replacement times? |
| S with U | H28 with U | Does it beat a current model with the same overall mean age? |
| S* | M* | Does it beat a tuned delayed model? |
| S* | F* | Does it beat a current model after equal tuning? |
| S* | H28* | Does it beat the slower clock after equal tuning? |
| S* | H* | Does it beat tuned hard copies including the period search? |
| S* | P* | Can it compete with direct planning? |
| E with U | M with U | Does the larger spread change return? |
| S with U | E with U | Does including the midpoint help? |

Set paired return differences of magnitude at most `1e-10` to zero. Count a drop of at least 0.025 as severe. For each task and comparison first average the two horizon differences within each fit. Compute the standard error of this mean over 128 fits. Keep counts and means by horizon too.

A task qualifies for further study only if the following conditions all hold.

- The first contrast has positive means at both horizons and in both consecutive blocks of 64 fits after averaging horizons. Its overall mean must exceed 0.0005 plus one standard error.
- The second and third contrasts each have a positive mean over horizons.
- For each of these first three contrasts require at most one severe loss per 128 fits at each horizon. This screens observed frequencies against 1%.

Separately flag a deployment opportunity if contrasts four through seven all have positive means and at most one severe loss at **each** horizon. Report the same flag against P* separately. Neither deployment nor endpoint results can open the blind stage. Stop if neither task qualifies. Otherwise test both tasks and retain every comparison. No screen establishes population safety, harm, or superiority.

At paired deviations of 0.006 and 0.020 for the two-horizon average, approximate 80% power for the first mean gate alone requires true gains of 0.00148 and 0.00376. The larger deviation is plausible from the [earlier restriction contrasts](../../../../measurements/samples.md) (`../coverage/contrasts.tsv`). The joint gates are harder. Even zero events among 128 fits gives an unadjusted one-sided 95% upper limit of 2.31%. The later test uses an adjusted upper bound for the same 1% target.

## Conditional Test on Unseen States

Use two fresh panels of 512 paired seeds per task. Score all ten contrasts at both horizons over the 96 starts on the 16 unseen coordinates `(17 + 2j)/64`, j from zero through 15. No training transition crosses coordinates. These are new states within known tasks. Neither panel may affect tuning or the choice of comparisons.

For each of the 40 paired means report two approximate intervals using the 1,024 independent fit differences. Use two-sided normal intervals with sample standard errors and stratified percentile intervals with 131,072 draws. Use [packed sums](../shrink/stats.py), rounding each difference to the nearest multiple of `2^-42`. Draw whole fits within each panel with Python `Random(17291)` and common indices across comparisons. Allocate 0.0125 family error to each method, or `0.0125/80` per tail. Use the 20th sorted draw from each end. Reserve 0.025 for one-sided exact binomial upper limits on severe losses, at `0.025/40` each. Keep repeated contrasts. The inference conditions on the development choices.

A mean gain requires nonzero sample variance, positive means on both panels, and both lower limits above 0.0005. Flag a pass only if the upper severe loss limit is also below 1%. At most one severe loss can pass. Report severe gains separately, alongside wins, ties, declines, worst cases, and the mean of the worst 52 return changes. These paired loss limits cannot establish a reduction in underlying risk.

At paired deviations of 0.006 and 0.020, approximate 80% power for the normal mean gate alone requires true gains of 0.00133 and 0.00328. At true paired loss probabilities of 0.1%, 0.5%, and 1%, one severe-count gate passes with probabilities of 99.25%, 86.51%, and 63.34% on 128 fits and 72.69%, 3.63%, and 0.0385% on 1,024 fits. Joint power depends on shared fits, budgets, and comparators. Do not multiply marginal probabilities. Large falls against planners were common in the [prior single-action study](../coverage/README.md#one-visible-action).

Require mean gains over M, F, and H28 with U at both budgets for evidence of a return advantage at controlled ages on one task. Report risk failures alongside this finding. Require full passes on the first seven contrasts for a tuned neural recommendation and on the eighth as well for a case against planning. Require both tasks to claim replication. Endpoint contrasts describe sensitivity to spread. Report optimal-action regret, hit rate, pair concordance, top-gap error, stage-zero return, and training loss separately. None changes a gate.

## Costs and Reproduction

Each fit uses 672 optimizer updates and 20,160 labels, with 13,440 live backups. Every seed generates one shared sequence of batches per task. All seven clocks process those labels separately. At each horizon development scores 97 neural candidates and three tables. The extra evaluation labels cost 3,870,720 draws per task. A single fixed readout with no tuning needs none. Screening and any blind run score the ten listed neural policies and three tables, charging coincident choices separately.

| Stage | Neural Fits | Training Samples | Optimizer Rows | Extra Evaluation Samples | Policy Scores |
| --- | ---: | ---: | ---: | ---: | ---: |
| Development | 896 | 2,580,480 | 18,063,360 | 7,741,440 | 25,600 |
| Screen | 1,792 | 5,160,960 | 36,126,720 | 0 | 6,656 |
| Conditional test | 14,336 | 41,287,680 | 289,013,760 | 0 | 53,248 |

S and E each add one running sum of 227 doubles, 1,816 bytes. M adds 908 bytes for the midpoint. Report deployment storage separately. Measure setup, training including target work, checkpoint exports, averaging, forecasting, planning, scoring, and total collection. Rotate the seven fit positions by seed offset. Count forecasts, table backups, scratch storage, validation cost, and copy events. Keep system load and independent review costs separate. One CPU thread per worker. Use no GPU.

Before collection commit locally by digest to the protocol, source inputs, worker build, analysis, and seed list. For each stage, panel, and task draw four distinct unsigned seed bases for replay, initialization, layout, and mask. Draw one additional independent base per task for the development labels. Draw without replacement across all purposes from multiples of 4,096 between `2^55` and `2^61`. Add offsets from one. Reject any collision. Open development and screen rows only at their stage. If blind testing proceeds, verify all panels and inspect only completion, integrity, and cost until all finish.

Test exact replacement dates, equal ages, retained midpoint and sum, and resume across partial windows and multiple target copies. Verify unchanged ordinary hard copies against the unmodified fit. Reconstruct masks, observations, target arithmetic on retained traces, and choices independently. Check exact policy values by forward and backward evaluation. Charge additional verification fits separately. Require complete records and input digests. Stop on missing data or unexplained mismatch. No replacement seeds or automatic exclusions. A corrected analysis after inspecting scores is exploratory.
