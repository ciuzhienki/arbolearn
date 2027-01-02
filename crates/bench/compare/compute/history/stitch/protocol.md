# Linking Exact Successors Across Streams

## Question

Can a learner use other independent transitions in its current batch to propagate rewards farther before each gradient step? The [lag study](../lag/README.md) varied the age of a frozen network. [Triangle](../triangle/README.md) changed how to average a finished trajectory. The [ranking study](../retarget/README.md) recomputed a one-step target from a cumulative transition table. Here the changing quantity is the length of the backup in one fresh batch. Keep the public learner and search defaults.

[Tree Backup in RLax](https://github.com/google-deepmind/rlax/blob/main/rlax/_src/multistep.py#L323-L357) and [Arbolearn's trace code](../../../../../../src/rl/returns/_off_policy.rs) describe continuation along one stream. [PQN](https://arxiv.org/abs/2407.04811) studies deep temporal difference learning without a delayed network. [Horizon-Scalable Q-Learning](https://arxiv.org/abs/2611.10987) and its [implementation](https://github.com/ryanxhr/hql) test a logged action against samples from a behavior policy. We use a discrete legal maximum, look for its action at the same exact state in any stream, and take every match once.

## Targets

Before each update freeze the online greedy action π at each distinct live successor. Use the first maximum in legal order. F is the frozen target score of that action. Let G be the following value for an entering edge. Supply y = r + dG through the public `Dqn::update_returns` interface. At a terminal use y = r.

- D uses F, the ordinary Double target.
- T looks for current rows at that successor taking action π. With matches it averages their D labels. Without a match it uses F. This extends by at most one edge.
- J makes the same match, using the matches' J labels in reverse stage order. Without a match it uses F. A complete batch needs no target inference.

Use exact state IDs, including stage, condition, position, and task. The environment version and legal menu are constant inside a batch. Reject cycles and ambiguous IDs. Never match by similarity in model inputs. A batch without any match reduces to D with identical projections. Mean the f32 labels in row order in f64 and round the mean to f32 before the single-precision backup.

Under a fixed pre-update policy, independent outcomes in different layers, and complete coverage, each J label has the expected return for its prescribed first action followed by π. At terminals this is immediate. Conditional on the next state, every matched label has the desired mean by induction. No label in this batch chooses π. With one draw per state and action, dense J evaluates a fixed policy in a single sampled transition table. Any benefit can include both a longer backup and the removal of bootstrapping. Shared continuations make labels dependent. With gaps, any bias in F can enter at the first missing action. Hidden common shocks, changing dynamics, same-trajectory selection, or missing time information can invalidate substitution. An offline tape reused to train π on the same outcomes also breaks independence. These restrictions are part of the hypothesis.

## Matched Observations

Use [five training positions](../regions/task.rs) chosen by the layout stream. There are two conditions c and three actions a in index order at each position x and stage t starting at zero. The binary outcome becomes the next condition, and the position is fixed. Use features 2x − 1, 2t/(H − 1) − 1, and 2c − 1.

- Recovery has H = 3 and discount 0.95. A success occurs with probability 1 − (1 − (0.50 + 0.35c)/(1 + 2x²)) × 0.6ᵃ. Pay the success indicator less 0.18a at every stage.
- Relay is a new six-stage task with discount 15/16. A success has probability 0.05 + 0.78c + (0.08 + 0.20x)(1 − 0.75c)k with k equal to 0, 1, or 1.5 by action. Charge 0, 0.055, or 0.127 respectively at every stage. Only the last transition pays the additional success indicator.

At each state and action draw three independent outcomes per block of three optimizer steps. Dense batches take one draw for every action at every update. Sparse batches cycle one action per state from an independent phase and use all three draws for that action at once. Both arrangements consume exactly the same observations by the end of each block. Every batch has 90 rows on Recovery or 180 on Relay, regardless of arrangement. Batch order, action coverage, and the dependence of repeated labels can all change. Compare methods within each arrangement.

Use a Burn CPU MLP with 3 inputs, 32 hidden units, 3 outputs, Adam, and unit Huber. A mean label identity does not guarantee a mean fit. For labels 0 and 2.5 with probabilities 0.8 and 0.2, the mean is 0.5 but the Huber optimum is 0.25. Count absolute pre-update residuals above one on witness dates using a separate forward pass per distinct state. These are diagnostics because projection grouping may affect rounding. Check all samples, selected actions for support, and inference counts across histories. For the first history per task and panel, check every fitted configuration on updates 1, 2, 7, 8, 14, 15, 28, 29, 48, 49, and 96. Require exact reconstructed f32 labels. Require the public D targets and a separate scalar replay of readout weights to agree within 0.0001 in score units, allowing different reduction orders. Every physical fit has its own online weights, Adam state, frozen target, and external running sums. Share initialization and observations. Record stops at 48 and 96 along a single fit. L uses the last online weights. U uniformly averages nine online parameter vectors from one third of the stop to the stop, spaced one twelfth apart, in time order in f64. Each deployed policy needs one model.

## Selection and Cost

Use [disjoint seed bases](seeds.sha256) per task and panel for outcome, initialization, layout, phase, and, in development only, selection observations. Add offsets from 1. Fit 12 development histories per task and arrangement. Search target periods 1, 7, 14, and 28, rates 0.004, 0.016, and 0.032, and both readouts for D, T, and J. Dense J never uses F, so run only period 1 for that arm. Period 1 uses the same online scores for selection and evaluation. Keep the physical target copies on that clock.

Give every candidate the same independent empirical table with 96 additional draws per training state and action per history. Evaluate policies on the 30 or 60 training starts with equal weights over starts, both stops, and histories. Choose one period, rate, and readout per task, arrangement, and method. Break ties within 1e-10 of the maximum by smaller period, smaller rate, and L before U. Select each method separately at period 1 as an equal selection budget comparison with three rates and two readouts. The full search gives D and T four times as many distinct candidate choices as dense J and reuses the same evaluation labels. It can also amplify selection noise. Freeze before the screen.

In addition to the tuned choices, retain fixed 0.016 comparisons for all methods with period 14 and both readouts. Use the identical period-1 result for dense J. Deduplicate shared fits. Include P, an empirical planner using all the same training outcomes through the stop. Interpolate each action's mean reward and successor probability linearly between adjacent anchors, then solve backward. This exploits known position order. It serves as a descriptive reference when the table representation is available.

Report the cost of arranging all 96 batches once per arrangement. The same layout time appears at both stops. Exclude it from the marginal cost of a shorter fit. Record generation, matching and target assembly, online and target calls and input counts, optimizer time, parameter export and readout costs, actual copies, and planner work. Count every sampled, reused, and selection row. The common batch, links, and reverse labels use space linear in batch size. There is no long-lived table for the neural methods. Report the experiment's two running sums separately from the single-model requirement. Time on a shared CPU is descriptive.

## Development Stop

Use 20 new histories per task. Test interpolation on eight new positions (9 + 2j)/32 for j from 0 through 7. Compute exact discounted return averaged equally over all starts, including intermediate stages. Evaluate under the task law only after fitting. The independent unit is one outcome and initialization history, shared across arrangements, methods, starts, and stops.

Dense batches are primary. For each history average the two stop differences before computing a mean or standard error. Advance only if all conditions hold.

- On Relay, mean J minus D must be at least 0.001 and above one paired standard error, with positive mean at both stops.
- Mean J minus D on Recovery and J minus T on each task must exceed −0.0025.
- Against D on each task at most two histories may lose at least 0.025 at either stop. No loss may reach 0.05.

These exploratory requirements use the tuned choices. Sparse results, other arms, and timing cannot rescue a failed screen. Retain all negative results. The cap through the screen is 1,512 tuning fits and 680 screening fits. Count repeated commitments once. No tuning on either test panel. The screen rejects unpromising fits cheaply. It cannot certify low risk. With a true 10% risk per history, the probability of at most two severe histories in 20 is about 68%. The chance of zero in 64 is only 0.12%, assuming independent histories.

## Conditional Confirmation

Only after advancement, check two validation histories per task and then open panels a and b with 32 independent histories per task each. Validation uses training starts only. Both test panels use 16 new positions (17 + 2j)/64 with j from 0 through 15. Repeat the same analysis without another selection. Any sample, selection, arithmetic, or witness disagreement stops the study.

Use 16 one-sided lower bounds for two tasks, two stops, two arrangements, and two tuned controls D and T. Subtract 3.1 paired standard errors, conservative under a Student approximation with 63 degrees of freedom at family level 0.05. For promotion within an arrangement require positive means in both panels against each of D and T, gains at least 0.0005 with positive lower bounds over D, lower bounds above −0.0025 against T, and no loss of at least 0.025 to D or T. An absolute severe failure loses at least 0.025 against the exact optimum. A relative severe failure loses at least 0.025 against the indicated method. With zero events in 64 independent histories the one-sided 95% upper bound on the event rate is still about 4.57% before multiple comparisons. Report the number of regressions beyond 1e-10, the mean of the worst two, absolute and relative severe failures, and the worst history. A pass motivates replication in independent tasks and budgets. No claim of tail safety follows from zero observed events.
