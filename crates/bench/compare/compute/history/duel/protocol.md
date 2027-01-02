# Does a Shared Value Improve an Affine Q Head?

## Hypothesis

A common component of return may be easier to learn when every observed action updates a scalar state value. A centered head may then improve action rankings on states absent from replay. It can also spread an erroneous update to missing actions. Test both a task with substantial common value and a counterexample whose optimal Q scores sum to zero.

Follow the average in [equation 9 of Wang et al.](https://proceedings.mlr.press/v48/wangf16.pdf#page=5) with a narrower architecture. Keep one shared hidden layer and omit any private nonlinear layers in the two branches. All eight actions remain legal and enter the mean. The state value is the action mean of the model scores. It need not be the value of the greedy policy.

## Models and Geometry

Use the public Burn CPU Double DQN with one hidden ReLU layer of width 32 and three features. Let z include a final one for the output bias. For each of its 33 coordinates use one row of eight output coefficients. Write A for that row, m for its arithmetic mean, and V for an additional scalar.

| Name | Effective Row | Initial A | Initial V | Trainable Scalars |
| --- | --- | --- | --- | ---: |
| Q | A | Ordinary MLP row | None | 392 |
| B | A + V | Same row | Zero | 425 |
| D | A + (V − m) | Same row | m | 425 |

Form each effective row inside the differentiable forward pass **before** multiplying by hidden activations. Apply the identical operation to the bias. Initialize V for D with the same float32 reduction. The correction therefore starts at zero. B supplies a control with the same parameter count and state branch. Each model represents exactly the ordinary affine function class. Exporting the effective coefficients gives one ordinary 392-scalar MLP requiring no extra action reduction. To resume training retain the original model, its Adam moments, its own target, and the data position.

For a row of the effective gradient g, B and D give V the sum of g. B gives A the original gradient. D gives A the gradient minus its mean. At matching effective rows the gradient into the trunk agrees in real arithmetic. Under plain gradient descent D amplifies the common mode by eight and leaves contrasts unchanged. B amplifies it by nine. Adam changes this conclusion. With a single active bias residual and negligible epsilon, the first step in units of the learning rate moves the chosen output and each other output by (1, 0) for Q, (2, 1) for B, and (2.75, 0.75) for D in the direction of the target. Check these signs and magnitudes on a separate example before collection. Use a residual of −0.5 and include [Adam's actual epsilon](../../../../../burn/src/_adam.rs) of 0.00001 for this check. Equal scalar learning rates alone do not equalize the induced steps.

## Two Experiments With a Common Replay Design

The state is (i, j, t), with t in 0, 1, 2. Input features are x = i / 6, y = j / 6, and t − 1. Even coordinates are −6 through 6 by twos. Odd coordinates are −5 through 5 by twos. The training grid uses two even coordinates. The development interpolation grid uses odd i and even j. The reserved screening grid uses two odd coordinates. There are respectively 49, 42, and 36 starts at t = 0. Score every start uniformly. Preserve both coordinate parities on every transition so no interpolation or screening observation occurs as a training successor.

Eight actions use the compass displacements (u, v) in this order.

```text
(1,0) (1,1) (0,1) (-1,1) (-1,0) (-1,-1) (0,-1) (1,-1)
```

For a live transition advance to t + 1. With probability 3/4 add (2u, 2v). Otherwise stay at the same coordinates. Reflect a coordinate w above 6 to 12 − w and one below −6 to −12 − w. All actions terminate at stage two. Use discount 0.95. Add independent noise of +0.30 or −0.30 with equal probability to every observed payment. Only the simulator and evaluator know the formulas and transition probabilities.

### Courier

The delivery center (p, q) moves from (−0.5, 0.25) to (0.25, 0.5) to (0.5, −0.25). A large part of the current payoff depends only on the distance to that center. The action affects both a smaller movement reward and the future route. Use the following mean reward.

```text
0.45 − 0.23 ((x − p)² + (y − q)²) + 0.10 ((p − x)u + (q − y)v) − 0.04 (u² + v²)
```

### Pairs

Use opposing quotes. Let c equal 0.75 on diagonal actions and 1 otherwise. For a state s define

```text
b(s,a) = 0.38 c (u (x + 0.25 (t − 1)) + v (y − 0.25 (t − 1)))
```

Pay b(s,a) on termination. Otherwise pay b(s,a) minus 0.95 times the largest quote at the sampled successor. This constructed cancellation makes optimal Q exactly b by backward induction. Opposite actions have opposite scores, so the optimal action mean vanishes at every state. The learner sees only the sampled total. It may still benefit from shared updates while its estimates are inaccurate. The cancellation applies only to optimal Q. With near-zero initial successor scores the negative opportunity cost can give early targets a large common component. All five unobserved actions can move together when the observed ones update. Differences across tasks also reflect the distinct reward laws.

### Coverage and Draws

Use one row per training state in each update. Order by stage, i, then j, all ascending. Select a fixed support of three actions at each state independently for each history. Sort the eight indexed support draws, breaking ties by slot. Keep the first three in that order. Sample one uniformly at each update. The five omitted actions at a state remain eligible for selection and backup. A full update has 147 rows including 98 live successors.

Use [indexed SplitMix64](../task.rs). For a zero-based row r the support slots use counters 8r through 8r + 7. For update k from zero and row r set h = 3 (147k + r). Use replay draw h for the action via the floor of three times the draw. Move if draw h + 1 is below 0.75. Give positive noise if draw h + 2 is below 0.5. Reserve all counters even on terminal rows. No policy can affect its replay.

## Equal Budgets and Strong Controls

Each history supplies the same initial MLP, support, row order, and random outcomes to all arms. Use unit Huber loss, Adam, and a hard target copy after H successful updates. Apply the public update once per batch. Use strict first-winner selection for online and deployed decisions. Only labels at matched initial scores must agree across heads. Later targets use each learner's evolving online and frozen scores. A shared label rule does not force later labels to agree.

Train each head at (learning rate, H) in this fixed order.

```text
(0.004, 14) (0.002, 14) (0.004, 7) (0.002, 7)
```

Read after 120 and 288 updates of each trajectory. At each stop T evaluate both the current model L and a uniform average U of nine folded parameter vectors taken at multiples 4 through 12 of T / 12. This is the [prior nine-date schedule](../triangle/running.rs) on divisible budgets. Sum in chronological order in float64 and cast once to float32. U averages parameters. Predictions can differ from the mean of nine forecasts because the hidden layer is nonlinear and both layers change. Neither readout touches training. U requires the stopping date in advance. Deploy one MLP in either case. Rotate the order of the distinct fits left by history offset minus one modulo fit count. Start with heads Q, B, and D in that order. Within each head use schedule order.

## Selection and Opening

Use independent [development](development.sha256) and [screening](screen.sha256) commitments. Each panel has three independent random bases per task ordered as payment replay, initialization, and support. Use a base plus the one-based history offset for each seed. Verify no SplitMix64 counter state repeats, including the four words that initialize the MLP stream. Keep the screen bases sealed until expansion. Never replace a seed. Freeze the protocol, code, executable, and development plan before training. Open the screen only after a separate review of the development decision and its locked choices.

Use exact expected discounted return R by backward induction, independently checked by propagating state probabilities forward. For comparability define a score (R − R0) / (`Rmax` − R0) where R0 uses uniform legal actions and `Rmax` is optimal. Report original units too. Exact evaluation is offline. Training never reads the evaluator.

Start with **12 development histories per task**. Select a single recipe per head over four schedules and two readouts. For each candidate average its normalized score equally over the training-grid results for all histories, both stops, and both tasks. Resolve ties within 1e−10 in schedule order and then L before U. Keep these same choices for both tasks and stops. Compare the selected D with selected Q and B. Also compare D with Q at the recipe selected for Q and with Q and B at the recipe selected for D. Common recipes include the readout. These contrasts separate tuning from the architecture. Reuse identical trajectories and readouts.

Two additional development diagnostics hold H at 14 and take L at both stops. Subtract Q and B at 0.004 from D at 0.002. In the ideal single-bias calculation only, all three make the same first change in the difference between chosen and other actions. Updates to the action mean, effective rates on later batches, and changes to hidden units can still differ. This comparison uses existing trajectories, has no role in the expansion decision, and receives no inferential claim.

Use the development interpolation grid to decide whether to spend more computation. Average the two paired stop differences within each history before estimating the standard error across histories. Require all of the following to expand.

- On Courier, the selected D minus selected Q mean exceeds both 0.01 and one standard error, with a positive mean at each stop.
- On Courier, D at the Q recipe beats Q on average. The selected D trails selected B by less than 0.005 or beats it.
- On Pairs, selected D minus selected Q exceeds −0.01 on average. On each task, at most one history loses 0.10 or more to selected Q at either stop. Impose the same limit separately against selected B.

The two development grids use the same histories. Recipe selection can favor interpolation by chance. This one-coordinate interpolation differs from the two-coordinate interpolation in the reserved screen. These thresholds prioritize investment. They do not supply a significance test. If a condition fails, stop, keep the screen sealed, and report the point estimates and uncertainty. No revised tuning grid, tasks, or alternative thresholds.

If admitted, run **32 fresh histories per task** with the selected recipes and the three matched contrasts only. Use the reserved odd-by-odd grid as the primary outcome. Also report training-grid returns. Report approximate two-sided 95% paired normal intervals with Bonferroni adjustment across ten means per panel, five contrasts and two tasks with the stops averaged. Interpret intervals for selected development contrasts as descriptive only. Show individual stops, ordinary standard errors, worst paired losses, and counts losing at least 0.10 at either stop. Pair on independent histories. Never treat states, actions, or repeated stops as independent observations.

Only flag an option for further work if Courier's adjusted lower limits for selected D against selected Q and B both exceed zero, its mean gain over Q exceeds 0.01, both stop gains over Q are positive, and the two matched D versus Q means are positive. Require the Pairs lower limit against selected Q above −0.01 and at most one severe loss to each of selected Q and selected B on each task. No result in this study can promote a default.

## Verification and Work

Check every fit's folded initialization against the shared MLP, including Q scores and the first loss within a history. Compare direct and exported live models for score differences and changed greedy decisions at both stops. Check the centered and additive branches on a synthetic one-step example, then check a mid-period training checkpoint against continued training. Reject a non-finite value, an unexpected clock, a broken replay pairing, or a mismatch between the live and exported policies. Record differences from computing the same formula after the last projection on a synthetic example. This arithmetic order is outside the measured learner. Require bitwise identical live and exported scores. Independently check recorded float32 scores using scalar double precision within 0.0001 times one plus the absolute recorded score. Report changes of winner in that diagnostic and always evaluate the actual recorded policies.

Report average squared error in the action mean and in the centered action scores separately against exact optimal Q. Record held-out returns and missing-action choices at observed starts. Keep timing, optimizer row counts, current and successor projections, added head work, copy counts, folded inference, training parameters, and averaging cost separate. The primary budget is optimizer updates. Additional reductions and Adam state have a cost. Paired timings on a shared CPU do not establish equal-time learning quality.

The development limit is 288 trajectories and 82,944 optimizer updates. A screen would add at most 384 trajectories and 110,592 updates. Use four single-threaded CPU workers at most, one process per independent history. Keep the raw measurements outside Git. Stop on any failed invariant.
