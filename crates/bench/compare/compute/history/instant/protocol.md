# Is a Frozen Network Necessary Here?

## Mechanism and Scope

Remove the frozen target from a controlled Burn CPU learner. When a transition has a live successor, project the online network once and use its maximum legal score. Treat this label as a constant for the current update. With equal weights and the same reduction tree this must give the same labels as Double DQN copying at every update. H1 names this immediate rule. Verify equivalence step by step before collection. H1 uses no persistent frozen weights, though the common runner briefly allocates a target during setup. It retains the optimizer, current parameters, and work buffers. The experiment does not introduce new environment parallelism, normalization, or a full implementation of another learner.

Compare H1 with hard copies after every 7, 14, and 28 successful updates, and F with its first copy after update 28 then every 14. F uses a frozen target even after warmup. For H1 the effective input age is always zero. At a readout the most recent update of H14 used a target aged 13 steps. Test these **complete training procedures** at one learning rate, one phase, and one action coverage level. At fixed readout and loss, the schedule can change returns. Reusing the identical online projection changes only the computation.

Cross each of the five clocks with two loss functions. H is the existing unit Huber loss. Q is one half the square of the TD residual. For row residual e and batch size 30 the gradient entering the network is respectively `clamp(e, −1, 1)/30` or `e/30`. Both losses agree on the unit interval. Every update checks every actual row slope and records a bit for each absolute residual above one. There is no global gradient clipping in this CPU plan. Report peak pre-Adam gradient norm, the share of affected rows, and the share of fits with any affected row. The shared Huber score remains available for both trajectories. Adam and later action choices can amplify or damp an initial difference. A low count need not imply equal training.

This follows the [target-age comparison](../lag/protocol.md) and the [Oracle objective correction](../../../training/quality/targets/README.md). That Oracle experiment used Huber on known optimal values. Here all training targets come from sampled transitions. A descriptive inspection of the preceding experiment's few retained models suggested that the Huber threshold might engage more often on Recovery than Throughput. Do not use that observation to infer frequencies or tune a threshold.

## Paired Work and Choices

Use the [same two familiar tasks, ordered features, sparse replay, and optimizer](../lag/protocol.md#paired-fits), with fresh disjoint seed blocks. At each update a single fixed action per observed state receives a fresh label. All three actions remain legal in every backup and decision. Pair ten fits by initialization and replay. Each fit consumes 672 batches of 30 rows with 20 live backups. Obtain both horizons 336 and 672 from it. Keep the three empirical planners. All methods use the same data. Rotate the ten fit positions by the fit index modulo ten.

Use the [same nine dates, 16 choices, balanced labels, and tie rule](../lag/protocol.md#independent-inference-choices). Develop on 64 seeds per task. Offline evaluation gets 672 additional samples per observed state and action for each seed. Train all ten fits, score all 160 neural candidates and three planners at each horizon, and freeze choices by task and horizon. Use the first candidate within 1e−10 of the largest mean. Order losses H then Q. Within each loss order the clocks H1, H7, H14, H28, F. Keep the registered order within clocks. In addition to the uniform U and last checkpoint of every clock keep the following choices.

| Choice | Fits per Seed | Neural Candidates | Meaning |
| --- | ---: | ---: | --- |
| H1 or H14 star within a loss | 1 | 16 | Choose only the readout |
| Hard star within a loss | 4 | 64 | Choose H7, H14, H28, or F and its readout |
| I | 2 | 32 | Joint choice for H1 over both losses and readouts |
| C | 8 | 128 | Joint choice over all delayed clocks, losses, and readouts |

P is the planner selected from local, quadratic, and pooled in that order. All choices share the same development labels. The larger grids can find better clocks and can favor chance gains on the development labels. Interpret them as complete selection procedures. Comparisons against H14 within a loss provide controls with the same number of candidates. Select I and C directly over their full candidate grids. Include independent forecasts for each selected neural policy even when selections coincide. No screen state or reward enters training or tuning.

Use 128 new screening seeds per task. Evaluate exact expected return offline at all 30 observed starts. Count loss and severe loss per paired fit. Keep the same 16 comparisons in both tasks and horizons. Number individual contrasts from one to 16 in the following order, two per group.

1. Compare H1 with H14 under U within each loss, first H then Q.
2. Compare Q with H under U at H1 and at H14.
3. Compare independently tuned H1 with H14 within each loss.
4. Compare tuned H1 with the stronger hard star within each loss.
5. Compare I with C and with P.
6. Compare U with the last checkpoint for H1 within each loss.
7. Compare H1 U under each loss with the hard star under H.
8. Compare the hard star under Q with the hard star under H. Compare I with the hard star under H.

Set paired differences of magnitude at most 1e−10 to zero. Tabulate means, standard errors, each half, wins, ties, losses, worst return difference, the mean of the worst 5% rounded up in count, and gains and declines of at least 0.025. Check policy returns by backward induction and forward occupancy. Report mean optimal-action regret, hit rate, rank agreement, gap error, deployment outside the observed actions, and online backup choices outside them. No loss or accuracy metric substitutes for return.

## Stop and Independent Test

H1 can eliminate one successor projection, so a small return tolerance is meaningful. Examine three distinct opportunities. All tests here are **descriptive development filters**. A comparison clears a margin if both 64-fit half means exceed it and its overall mean exceeds that margin plus one sample standard error. Split by consecutive offsets 1 through 64 and 65 through 128. Require at most one severe loss (paired change ≤ −0.025) per comparison at that horizon.

- Simple immediate training requires comparisons 1 and 13 to clear −0.0005. This uses H1 with H and U against H14 with H and U and a tuned delayed H model.
- Tuned immediate training requires comparisons 9 and 16 to clear −0.0005 and comparison 7 or 8 for the loss selected by I to clear the same margin. Require I to select the same loss at both horizons. Its readout may vary.
- Changing the objective in delayed training requires comparisons 4 and 15 to clear +0.0005.

Keep the mean and severe-count filters visible separately. Require the same opportunity at both horizons within at least one task before allocating further training. If none clears, stop. Failure at this sample size cannot establish inferiority or equivalence. A pass only justifies a separately registered test on states absent from training and development. It cannot justify a default. Reserve two independent seed commitments for such a test. Freeze the inference rules including correction across at least 64 contrasts before opening either. This protocol authorizes no blind evaluation.

## Costs and Integrity

Development uses 1,280 fits and 2,580,480 distinct training samples, 25,804,800 optimizer rows, 7,741,440 additional evaluation samples, and 41,728 policy scores. The screen uses 2,560 fits and 5,160,960 training samples, 51,609,600 optimizer rows, no extra evaluation labels, and 15,872 policy scores. These include 20 fixed forecasts, six within-loss selections, two joint selections, and three planners per horizon. Charge shared replay once, and each optimizer step, target copy, exported average, and forecast to its own trajectory. Charge H1 for initialization before discarding the target. Report validation time separately. Include checks of slope, support, and gradient in the audit cost. The core clock includes initialization, optimization, and any target copies. Exclude exports, forecasts, and the separate audit clock. Both losses compute a common Huber diagnostic in the optimizer loop, so Q pays for this as well as the square calculation. Compare timings within each loss. Treat them as instrumented costs.

Use the [same seed commitment scheme](../lag/protocol.md#costs-and-reproduction). Store unsigned inputs as integers. Lock the code, protocol, binary, and seeds before opening development. Use single-threaded workers. Require exact reconstruction of observations, all empirical policies, and all backup counts. For retained models check the next actions and all clipping bits on the next step, along with the independent scalar forecast, optimizer schedule, and copies. Validate all three regular hard-copy periods against the unmodified CPU fit. Stop on mismatch or missing data. Preserve observations outside Git. No GPU, default change, or public API extension.
