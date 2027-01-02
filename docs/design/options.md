# Options and Variable-Duration Decisions

Use [`rl::options`](../../src/rl/options.rs) when the next decision can be several environment steps away. The controller follows the initiation, internal policy, and termination structure in [the original options paper (1999)](https://www.sciencedirect.com/science/article/pii/S0004370299000521). The execution layer is available with just the `rl` feature. Discrete actions and option IDs share a menu, so the existing root rules and learners can pick either one.

## Back Up One Decision

Suppose a decision consumes $k>0$ primitive steps. Write $r_i$ for the reward, $d_i$ for the task continuation and $\gamma$ for the per-primitive learner discount. Natural termination makes $d_i=0$. A time limit retains the final observation and its continuation.

$$
R = \sum_{i=0}^{k-1}\left(\prod_{j<i}\gamma d_j\right)r_i,
\qquad
D = \gamma^{k-1}\prod_{i=0}^{k-1}d_i.
$$

The returned `Step` carries reward $R$ and discount $D$. Pass the **same** $\gamma$ to the learner or [`Deterministic`](../../src/rl/planning/_deterministic.rs). The [search backup](../../src/utility.rs) then gives $R + \gamma D V(s_k)$. A custom recurrent model can use `outcome.next.backup(gamma)` directly for its edge. Keep the duration and cost in the caller's transition metadata. Tree depth still counts model edges. The shared prefix accumulator also handles [action repetition](../../src/rl/wrappers.rs) without dividing by $\gamma$ at zero.

A three-step program paying 2, 3, and 5 with unit task continuations and $\gamma=0.5$ returns reward 4.75 and discount 0.25. A learner bootstrapping from 8 therefore gets 5.75. If interrupted after step two, the reward is 3.5, the discount is 0.5 and a bootstrap of 8 gives 5.5. The raw task scores are 10 and 5 respectively. Read `Info::reward_sum` when handling a simulated outcome. For real interaction, [episode evaluation](../../src/rl/_evaluation.rs) reads the undiscounted total through `Env::step_reward_sum`. This applies to individual episodes, batch evaluation and comparisons that fork a real trajectory. `Episode::steps` still counts decisions.

[Action repetition](../../src/rl/wrappers.rs) and [option environments](../../src/rl/options/_execute/_environment.rs) preserve the rounding correction across decisions. A wrapper that changes only observations or actions forwards the total. Apply a reward transformation inside the option to score transformed primitive rewards. Applied outside, it defines a new score from the returned decision reward. Both totals must remain finite. An environment that sends only collapsed steps across a process boundary must also carry the total if it wants to report primitive scores.

### Simulate Nested Decisions

Use [`run_scored` or `run_batch_scored`](../../src/rl/options/_execute.rs) when a dynamics reply can already represent several steps. The ordinary `run` and `run_batch` count each supplied reward as the task score. The scored variants accept a pair `(step, score)` for each request and return a pair `(outcome, score)` for each input. The `Continuation` carries the undiscounted score and its rounding correction. Read `outcome.info.reward_sum` for the rounded total.

- For a primitive use `Continuation::new(step.reward)`. When stepping a wrapped environment, take `env.step_reward_sum()` immediately after the call if available.
- For an inner scored simulation, pass on its score and `outcome.next`. Restore the inner menu for the outer controller and give the inner executor the original task menu. If only a rounded sum was saved, `Continuation::new(outcome.info.reward_sum)` carries that sum without recovering lost precision.
- Use the same per-primitive $\gamma$ at every level. The inner `Step` already contains the discount within that decision. Leave it unchanged so the outer executor applies one more factor between inner decisions. Apply the last factor in the learner or search.

For example, with $\gamma=0.5$ two primitive rewards of 2 and 4 give an inner reward of 4, discount of 0.5 and score of 6. Running that program twice gives an [outer reward of 5 and score of 12](../../src/rl/options/_tests/_nested.rs). A bootstrap of 8 gives a search value of 5.5.

Each level counts calls to the layer directly below it in `Info::duration`, `OptionEnv::elapsed`, limits and `Work::environment_steps`. In this example the outer executor counts two calls and the inner executor counts four. Apply physical time limits at the primitive layer. A nested batch numbers its lanes within the current request slice. Use `requests[inner_lane].lane` to find the original outer simulator after other lanes finish.

When an outer program calls an inner skill, set the outer signal first. Create the inner executor with [`outer.nested(controller, limit)`](../../src/rl/options.rs). It inherits the discount and shares the signal. The parent admits each decision. A signal between dispatch and the inner call still permits [one physical step](../../src/rl/options/_tests/_nested.rs). Two [independent executors](../../tests/option_lane.rs) check admission separately, even if they use the same flag. The inner one can cancel after the outer one has already acted. Reserve the outer work plus a bound on each nested call. A clean interruption can refund unused work. Dropping a failed job keeps the full charge and adds no observation.

Check the target task's full primitive vocabulary against `OptionIds::option_ids` when transferring skills. The menu detects a collision where both choices are offered. Direct simulation and `work_bound` treat every ID on the input observation as a primitive. Passing an already extended menu can bypass the skill entirely.

## Execute or Simulate

1. Supply a primitive `Discrete<S, A>` and reserve disjoint IDs for options. Keep the allocation fixed across a model snapshot and its replay.
2. Choose a [controller](../../src/rl/options/_controller.rs). `Sequences` accepts previously defined programs as parts and indexes them without expanding the full sequence. `PolicyOption` wraps any stateless `BatchPolicy` and tests termination before each further inference. [Combine controllers](#combine-controllers-on-one-menu) to offer both. Implement `Controller` for other policies.
3. Set the primitive discount and the maximum steps per invocation in `Options::new`. Use `menu` at each decision boundary to append the eligible IDs. Pass the **primitive** observation to `run` or `run_batch`. Both return the primitive successor, ready for another menu.
4. For a real task use `options.environment(env, seed)` with [`Runner`](../../src/rl/_runner.rs). It manages both views and keeps the option RNG separate from dynamics. Each reset gets an independent stream. Reusing the same seed and reset state repeats option draws even when earlier episodes had different lengths. Read `runner.env().last()` after each step to retain its duration, raw reward and stop reason. The runner's time limit counts outer decisions. For a primitive horizon use `options.environment(env, seed).with_primitive_limit(limit)` and read `elapsed()`. In batch simulation, `Input::with_remaining` sets an independent primitive horizon for each lane. The final step keeps the successor menu and bootstrap after truncation.

`PolicyOption` always takes its first primitive before checking termination. For a stochastic check, start `Rng::new(call.seed)` inside `terminate`. The callback receives a seed derived separately from the policy draw. Reusing one coin for both decisions would let the stop rule eliminate an action on every surviving lane. This change can alter trajectories for callbacks that read the seed. The policy and custom controllers retain their original seed streams.

Each [simulation input](../../src/rl/options.rs) can carry two independent positive limits, measured in primitive steps.

| Call | What happens at the limit |
|---|---|
| `input.with_limit(n)` | The smaller of `n` and the limit in `Options::new` applies. A continuing option returns control with `Stop::Limit`. The episode stays open. |
| `input.with_remaining(n)` | A continuing episode ends with `End::Truncated` and `Stop::Boundary`. The final observation can still supply a bootstrap. |

For example, `input.with_remaining(three).with_limit(two)` lets the outer policy replan for the last step if the option runs for two. Subtract `outcome.info.duration.get()` from the remaining time before constructing the next input. When caching predictions, keep both limits fixed for each state and action. Include the remaining time in the state key if it changes the outcome.

If the task itself ends at a deadline, report `End::Terminated` in the dynamics so the final payoff has no bootstrap. If both limits coincide, the [episode boundary](../../src/rl/options/_execute.rs) takes precedence. Natural termination keeps `End::Terminated`. After a continuing step, a directly chosen primitive reports `Stop::Primitive`. For a running option, interruption takes precedence over `Stop::Limit`. The [batch tests](../../src/rl/options/_tests/_interrupt.rs) cover coincident and independent limits.

To reserve a shared allowance, call [`options.work_bound(&inputs)`](../../src/rl/options.rs) before dispatch. Use a checked sum of the costs your scheduler charges. Primitive steps and controller queries count rows. Batch counts track rounds instead. A final controller query can finish or interrupt an option without taking another step. [The budget test](../../src/rl/options/_tests/_accounting.rs) reserves 23 units for four decisions, nine queries, and ten primitive steps. Early returns leave six queries and five steps to pay for, releasing eight units for another batch. Count nested searches and model work separately.

For a [fixed program](../../src/rl/options/_controller.rs) of expanded length L with at most H steps before the earliest external limit, reserve `min(H, L)` environment requests and `min(H, L + 1)` controller queries. When H exceeds L, the extra query can return `Finish`. Combined controllers ask the owner of each ID. Unknown fixed programs, unavailable first commands and empty primitive menus decline the quote.

The default [`Controller::duration_bound`](../../src/rl/options.rs) leaves H unchanged. Override it only to promise a hard bound for every continuation from that observation. A learned controller with two commands can loop for the whole horizon. Returning `None` declines the quote. Execution does not enforce a custom promise. A quote cannot guarantee admission or account for work inside callbacks.

For batched rollouts, save the execution result **before the next reset**. Two identical transitions can take different numbers of primitive steps.

- Pass `|label, env| (label, env.last().copied())` to [`collect_batch_with`](../../src/rl/_runner/_batch.rs).
- For parallel rollout, create [`RunnerPool::with_capture`](../../src/rl/_runner/_batch/_pool.rs) with `|env| env.last().copied()`. Call `collect_with` using `|label, result| (label, result)`. Only the environment result crosses back from each worker. The policy label stays on the calling thread.

Both paths preserve the metadata for each successful decision, including a partial round. The [replay test](../../tests/option_capture.rs) checks durations, rewards and stop reasons across resets and worker replacement. To measure the duration of a replay window, sum its per-decision durations.

The [executor](../../src/rl/options/_execute.rs) leaves a continuing episode open at an option's own limit or a voluntary return. Use `Command::Interrupt` for one lane or `with_interrupt` for a shared atomic signal.

- **At admission** to an independent decision, a pending signal cancels the entire batch before movement if any lane requests an option. A primitive-only batch can still proceed. A direct `OptionEnv::step` retry after cancellation preserves the observation and random streams. Through `Runner`, every environment error causes a reset before the next action. To pause a runner without a reset, check the signal before submitting a decision.
- **After controller inference** one signal check covers all replies. Each option with a nonempty prefix stops before dispatching another primitive. A newly admitted option still executes its first step, so replay never receives an empty edge. The executor remembers this interruption through that step. A controller that explicitly finished keeps `Stop::Finished`. Invalid counts, illegal actions, empty options, and controller failures still report errors.
- **After dynamics** a signal applies to the resulting nonempty prefixes. Termination and truncation take precedence. Reset affected real lanes after any failure that could have advanced the environment.

Use [`Work::environment_steps`](../../src/rl/options.rs) to count dispatched dynamics requests, including failed ones. [`OptionEnv::elapsed()`](../../src/rl/options/_execute/_environment.rs) counts successful inner steps since reset. Those steps still count if a later controller call fails. For one successful decision, read `Info::duration`.

### Combine Controllers on One Menu

Use [`Combined::new`](../../src/rl/options/_combined.rs) to let search choose between a fixed sequence, a learned skill, and a policy. For example, `Combined::new(skills, Combined::new(policy, sequences)?)?` offers eligible skills first, then the policy, then the programs. Primitive actions keep their original positions. The combination adds no new action or tuning parameter.

Each controller declares its option IDs once. An option keeps its controller after leaving the states where it can start. Construction rejects duplicate IDs even when their initiation sets never overlap. Programs also reserve their primitive labels. A skill library reserves observed primitive labels and retired IDs. Keep all remaining primitive IDs separate when designing the action head. For a custom controller, implement `OptionIds` and keep this vocabulary fixed during use.

The [mixed batch tests](../../src/rl/options/_tests/_combined.rs) check that each active controller receives one group in request order with the original lanes, seeds, and elapsed times. A single active controller receives the original batch directly. The executor waits for all commands before moving any lane. `Work::controller_batches` counts outer rounds. Read the individual controllers through `controllers()` to measure their own inference cost.

The [end-to-end tests](../../tests/combined_options.rs) compare individual environment steps with complete expansion and a batched tree on FrozenLake and CliffWalking. They check early termination, time limits, changing discounts, and the work done by nested searches.

## Parameters and Accounting

| Input | Category | Source and dependency |
|---|---|---|
| Legal primitive IDs, action mapping, state keys | Task definition | The environment and any transfer adapter must agree. |
| Per-primitive `gamma` | Return objective | Shared with the learner, model, and all internal steps. Changing it invalidates collapsed replay. |
| Program contents, initiation and termination predicates | Controller definition | The caller supplies fixed programs or a policy. `Skills` can learn all three from paths. |
| Maximum primitive steps per option | Resource ceiling | `Options::new` requires a positive bound. `Input::with_limit` can lower it for one invocation. It also bounds a nested policy's root calls per outer expansion. |
| Available skill IDs | Resource ceiling | Free slots in the existing action head. The fit can leave them unused. |
| External signal | Operational control | Check at admission and after each controller or dynamics batch. |
| Primitive episode horizon | Task or collection limit | The optional per-episode or per-lane limit truncates with a bootstrap. Natural termination takes precedence. |
| Reference return and bootstrap | Training data | Compare like starts and use a value at a cutoff. A terminal ignores its bootstrap. |
| Independent seeds | Reproducibility | One per invocation in simulation. The environment adapter derives a stream from its seed and the reset generator state. It consumes no extra draws from the environment. |
| Visit limits and search horizons | Planner resources | Apply at every level. The example uses 16 visits and depth one per planner, with at most three inner roots per option. |
| Shared work allowance | Planner resources | The example quotes scheduling, model requests, and primitive dynamics up front. Remaining credit bounds the option length. |

There is no user-set skill count, gain threshold or merge distance. The finite-key fit requires two positive trajectories to establish reuse, discards nonpositive mean gains and requires compatible overlapping commands. These are fixed modeling choices. An arbitrary user-supplied controller can still carry its own learning and exploration settings.

## Train and Reuse Skills

[`Demonstration::from_rows`](../../src/rl/options/_skills.rs) scores a contiguous primitive trajectory by its discounted return minus a reference return from the same start. A partial trajectory needs the final value. Search-collected rows can retain any policy labels. A caller with external paired scores can also supply primitive key-action pairs and a gain directly. Use keys that include the information needed to act. A recurrent state or a relative coordinate can carry history across decisions.

One gain applies to every command in a demonstration. Split each recorded episode with `rows.split_inclusive(|r| r.next.backup(gamma).discount == 0.)` as in the [transfer example](../../examples/common/transfer.rs). The action that cuts off future credit belongs to the segment it ends. Its reward counts and its bootstrap is zero. Score the next segment from its own start, keeping negative examples. A zero discount alone leaves the environment and recurrent memory running. With `gamma = 0`, each demonstration contains one action and provides no evidence of a useful multi-step skill. Passing multiple segments to `from_rows` returns `Invalid::Path`.

`Skills::discover` is a finite-key heuristic. Endpoints and junctions on at least two positive trajectories become candidate subgoals. Waiting at a goal neither adds a path nor contributes a vote for reaching it. Leaving the goal and returning can contribute. The fit splits paths at these keys and keeps the last departure per key in each segment. It estimates mean gain per action, including negative evidence, and chooses the best positive action. Successful multi-step suffixes establish initiation. A backward pass through successful transitions under the selected commands discards states with no observed route to the goal. This catches a closed cycle assembled from individually successful paths. A loop with a demonstrated exit can survive, so the invocation limit remains necessary. A reached subgoal, unknown key, or missing legal continuation returns control.

Include failed and neutral attempts. Suppose two improving paths each earn one and first reach a subgoal on step two. A third record contains the same two pre-step keys and actions, ends elsewhere and scores a loss of ten. The subgoal receives a mean of $-8/3$ even if the improving paths continue for several more steps. The two-step record contributes nothing to a goal first seen on step three. A matching final segment reached through a different earlier history also stays separate.

Each trajectory contributes at most once per goal. An intermediate arrival scores only the goal actually reached there. At the final recorded action the score also applies to goals first reached by improving peers with exactly that decision history. Only actual positive arrivals establish starts and routes. Natural termination drops the bootstrap and truncation keeps it. After scoring, the demonstration contains no boundary label. Keep the original rows to distinguish these cases later.

Proposals with nonpositive mean gain are discarded. The fit uses the same exact summation as the root, so reordering demonstrations preserves the mean even when large gains and losses cancel. A single gain still describes the entire trajectory. It can give too much credit to an incidental command.

When many trials follow the same recorded history, the fit can [trace the route once](../performance/generalization/skill-evidence.md) and share an exact sum and count. Each loss and tie keeps its weight. The benchmark reports both the gains on repeated routes and the slowdowns seen with few repetitions.

Free action slots cap the number of controllers. Take the highest mean gain first, breaking ties by goal key. Merge compatible policies that share a start, then check candidates that share any newly added start. For example, if a third policy links two compatible policies with disjoint starts, the three can use one slot. Check each candidate against all commands and stopping keys already in the slot. Conflicting policies can still compete for the next slot. The fit indexes each start together with its first command. This skips candidates that disagree immediately, even if they all start in the same state. Conflicts later in the path can still require pairwise checks. The index borrows trajectory keys until the fit selects a controller.

`compose` joins two learned policies if every first goal starts the second and their commands agree. The caller reserves an additional free slot for each composite. Action labels seen in rejected paths and IDs of retired skills stay reserved until a new fit. Evaluate composites afresh.

Pass `&skills` to `Options::new` or `Combined::new` to share a fitted library between live runners, search, and validation. Only the controller table is shared. Create each executor separately for independent work counters and interruption flags. An executor that must outlive the library, such as a [persistent worker](../../src/rl/_runner/_batch/_pool.rs), can take ownership of its snapshot. The [grid tests](../../tests/combined_options.rs) reserve work with `work_bound`, charge the rows actually submitted, capture durations in replay, and compare Q-learning targets against primitive returns on FrozenLake and CliffWalking.

For each target task, begin with the original snapshot. `refined` requests paired advantages for each proposed command. A missing, zero, or negative mean removes that command and its eligibility as a start. Encountering the key during execution returns control early. The original goal set remains available for checking actual completion. `validated` requests paired improvements over a fallback for each complete controller. Only a positive mean retains it. Both calls return independent snapshots with unchanged surviving IDs and pass the full candidate to the evaluator. Never pool scores by numeric slot across tasks or different fits.

For a custom root evaluation, call `Skills::discovery_menu` once to get `[fallback, original, route]`. Compare whole libraries because the same action ID can mean different things in different slots. Empty proposals keep their positions and need no draws. Each choice reserves all IDs used by either fit. The [bounded comparison](../performance/generalization/option-certificates/) shows when a fixed set of rollouts can pick a winner early.

Use [`Skills::discover_validated`](../../tests/skill_candidates.rs) during fitting to choose one complete library for a target task. Compare each assigned start against a fallback with matched randomness. The second fit ignores extra entrances to junctions from closed walks. Both fits retain every path for scoring and keep conflicting commands when leaving a key, which can signal a hidden change such as collecting a key before returning. As in discovery, a step that stays at the same key contributes no junction.

Supply shuffled, independent validation starts. One distinct library receives all starts. Two alternatives split the starts, which can increase uncertainty. Each candidate is evaluated as a whole, so the winner may contain individual skills that need further checking. Use fresh cases for any subsequent command pruning with `refined` or skill retirement with `validated`. The two fits cost extra work, and matching the number of episode pairs can leave physical step counts unequal.

The [held-out comparison](../performance/generalization/option-selection/README.md) counts both episode pairs and physical steps. Two further checks isolate [when to return control](../performance/generalization/option-commitment/README.md) and [how duplicate commands compete for search visits](../performance/generalization/option-aliases/README.md).

The fit uses path-level gain as a proxy for local utility. Selection bias, aliased keys and changes to the dynamics can all make it misleading. Repeated paths need independent evaluation. No monotonic improvement guarantee follows from the empirical filter. The caller chooses the reference, the validation metric and the vocabulary size. Keep fresh test seeds separate from both discovery and filtering.

## Fit a Model and Use Accelerators

Feed rows with the augmented current and successor menus to [`mdp::Empirical`](../../src/rl/mdp/_empirical.rs). Its estimates of reward and discount conditional on the successor preserve the empirical expected backup even when durations vary. In particular, using $\gamma$ raised to the *mean* duration would give a different value. The snapshot models expected returns. Store durations separately for latency or risk estimates. If arrival time changes the available actions or future value, encode remaining primitive time in the state key. The [model test](../../src/rl/options/_tests.rs) compares a shared successor with two time-specific keys at the same physical endpoint. Changing $\gamma$ requires recomputing the collapsed rewards from primitive experience.

[`crates/device/tests/options.rs`](../../crates/device/tests/options.rs) fits this model from a variable-length batch, compiles a `FiniteModel` to a resident table and checks both the outer Q values and the inner batched policy against explicit primitive returns. The same test runs on CUDA with the device feature enabled. Variable-length control and the environment run on the host. Only active policy requests enter inference. Dynamics also receive compact batches with stable original lane IDs. The one-lane environment adapter cannot batch separate workers' inner policies. Use `run_batch` to share them.

To expand several options in search, use [`Deterministic::batched`](planning.md#plan-from-a-simulator) with `Options::run_batch`. The device test expands two primitive actions and one option for each of five roots in one call. The dynamics receive 15 requests in the first round and three in the second. The inner policy uses the resident table. The host compacts the active lanes and applies interruption rules. Each state includes the remaining primitive budget. A state and an action must have the same result regardless of the other rows. For random outcomes use a chance model.

The primitive menu passed to a device planner excludes actions only at the current root. At greater depth the planner uses the model's menus again. For an inner search that can only use primitives, restrict the model at every state or keep the search at depth one. The executor enforces `with_remaining` but does not add time to the controller's input. Include the time left in the primitive observation if the inner policy needs it.

For a deterministic finite model, [the two-player test](../../crates/device/tests/options.rs) feeds `Options::run_batch` directly into `BatchedModel::materialize`. Supply the reward and discount from `next.backup(gamma)` to the tree. Use the actual successor's actor and keep rewards and values in fixed player order. A program can include a forced reply. Return control when the other player has a choice. At a cutoff, keep the final value and mask every child action to stop expansion. Natural termination already has zero continuation.

If two cutoffs with equal current values can acquire different estimates, call [`with_leaf_keys`](../../crates/device/src/recurrent/materialize.rs) before building the table. The key must then accept leaves, including natural terminals. For example, two cutoffs with reward 1 and discount 0.5 start at the same Q of 1. Changing their values to 4 and −4 in [one refresh](../../crates/device/tests/callback/leaves.rs) gives Q values of 3 and −1. The default builder can share a row when the original predictions match.

The resulting table supports CPU and CUDA search without changing a network. For replay, pass the original steps to `DecisionSteps::from_transitions` and apply the same gamma in the return scan. In the test two identical two-step prefixes earn zero with effective discount $1/8$. The continuing lane backs up $2/8$ from the next decision. The truncated lane uses its final estimate of $8$ and returns $1$, independent of the following reset.

Two decisions that follow the same forced path can receive different scores when search depth counts decisions. In the first test lane, the one-step scores are $-1$ for the primitive and $1$ for the option. They use estimates at different turns. Replacing the live estimates with the exact returns makes both scores $0.25$ at the same budget. The dynamics, action masks and cutoff estimates stay fixed.

At depth two the test also compares tree and replay backups at $\lambda=0.5$ with the original estimates. Discount rewards per primitive step and apply trace decay once per subsequent decision. The live option gives $(8+2)/2/8=0.625$. The cutoff still gives $1$. If only the root excludes the option, the next player can use it. The first primitive then scores $1+0.5(-4-1.5)/2=-0.375$.

For [V-trace](../../crates/device/src/returns/decisions/recorded.rs) record the probability of choosing the outer action. An option's internal draws are part of the transition. The outer probability ratio alone cannot correct for changes to the internal policy, termination rule or execution limits. Keep these fixed when comparing outer policies on the same data.

## Measure Work and Transfer

Run the [transfer and recursive planning example](../../examples/options.rs).

```sh
cargo run --release --example options
cargo test --example options
cargo test --lib -- rl::options rl::wrappers
cargo test --manifest-path crates/device/Cargo.toml --test options
cargo test --manifest-path crates/device/Cargo.toml --features cuda --test options
```

The example trains on 16 trajectories from a stochastic one-row FrozenLake with a value-iteration bootstrap. It maps the learned coordinate and action conventions to the safe row of CliffWalking. The paired controllers execute the same primitives on 32 new seeds per task. Both the raw reward and number of primitive steps must agree exactly for every pair.

| Task | Primitive Steps | Primitive Decisions | Decisions with Options | Controller Queries | Mean Raw Reward in Both Runs |
|---|---:|---:|---:|---:|---:|
| CliffWalking | 416 | 416 | 96 | 384 | -13 |
| Slippery CliffWalking | 15,509 | 15,509 | 13,730 | 8,620 | -8735.6875 |

These results measure decision compression. The stochastic controller has poor returns under the 512-step cap. The separate [generalization study](generalization.md#second-panel) allows the planner to change its actions and measures the resulting task score and cost. `Work` separates decisions, environment steps, policy checks, and batches. [`Measured`](../../src/rl/planning/_measured.rs) counts actual model requests, including nested searches.

## Detect Negative Transfer

[The transfer check](../../examples/options/adapt.rs) adds a lower row of safe cells to the source corridor. One target leaves the original route open. A second changes its sixth square to a hole, requiring a detour. Both tasks run for at most 64 primitive steps with $\gamma = 0.97$. The fallback takes a uniform primitive at every state. An enabled skill takes precedence wherever it can start. This comparison directly tests the transferred controller. The [generalization example](generalization.md#second-panel) separately lets search decide when to use a candidate.

Three sets of independent seeds serve different purposes.

1. `refined` compares an individual command and a uniform first action over 256 paired draws per key (910000 through 910255). The same frozen 63-step uniform continuation from the target model supplies the bootstrap. This experiment requires a target model and a mapping between state keys. A rejected command can no longer start or continue an option.
2. `validated` separately checks the whole source skill and the refined candidate on 256 paired episodes (920000 through 920255). The metric is discounted return. A rejected skill leaves the fallback in control.
3. Scoring uses 1,024 paired episodes (930000 through 931023). The policies share a stream of fallback draws indexed by primitive time and a separate stream for dynamics. No signal from these episodes changes the controllers.

| Target | Move Probability | Uniform | Source | Validated Source | Refined | Validated Refined |
|---|---:|---:|---:|---:|---:|---:|
| Open | 1.0 | 73 | 1,024 | 1,024 | 1,024 | 1,024 |
| New hole | 1.0 | 12 | 0 | 12 | 99 | 99 |
| Open | 0.9 | 83 | 1,024 | 1,024 | 1,024 | 1,024 |
| New hole | 0.9 | 19 | 12 | 19 | 97 | 97 |

The table counts successes. The unmodified controller always runs into the hole in the deterministic case. A local filter retains eight of the ten original starts, interrupts before the dangerous command, and can resume on the safe suffix. The whole-controller check rejects the original option on both changed maps. Compared with the fallback, the refined skill gains 96 successes and loses nine on the deterministic target. The stochastic target gains 94 and loses 16. Absolute success still falls below 10% with the uniform fallback on these maps.

The choice of score matters. With a new hole and move probability 0.9 the original option succeeds less often on the final panel, yet has a slightly higher mean discounted return than uniform play (0.00635 versus 0.00504). Faster rare successes earn more discount-weighted credit. The refined controller reaches 0.04853. These results cannot establish monotonic improvement or robustness to unseen kinds of map changes.

[Transfer from recorded episodes](details/skill-transfer.md) removes access to the target simulator during fitting. It compares first-visit returns with a learned transition model, tests independent confirmation and traces negative transfer back to individual commands. The study also reports fitting time and peak memory.

A [separate transfer study](../performance/generalization/option-projection/README.md) hides part of the state from the skill. Checking a recommendation during execution helped on Slippery Cliff in 15 of 16 new fits. On the large slippery lake the same rule lost in all 16. Keep commitment and review as explicit choices. Compare them on fresh episodes and include the cost of validation. Track the effect of restarting a skill too. A restart reset the review schedule before [53 extra failures](../performance/generalization/option-projection/crossing/README.md) at a changing light.

## Bound Recursive Search

[The recursive example](../../examples/options/nested.rs) caps both searches at 16 visits and one model edge per root. The inner planner sees only primitives, bounding recursion. A [reservation](../../src/root/_reservation.rs) covers scheduling, model requests, and simulated primitive steps. The [work root](../../src/sampled/_work.rs) uses the same reservation when jobs compete on expected gain per unit of work. Timed deployment would need calibrated costs and independent evidence of decision quality.

With four legal primitive actions and cached predictions at depth one, an outer primitive-only search needs at most ten units. Scheduling and the initial root cost two. Four outer edges and four dynamics calls cost eight. An option adds one outer edge. Each internal step costs at most six units for an inner root, four inner predictions, and one dynamics call. This bound relies on the depth-one cache. A deeper planner needs its own quote.

| Allowance | Maximum Steps Inside the Option |
|---|---:|
| Below 10 | No search |
| 10 to 16 | Primitive actions only |
| 17 to 22 | 1 |
| 23 to 28 | 2 |
| 29 or more | 3 |

The full 29-unit plan consumed five outer expansions, seven simulated primitive steps, three inner searches, and twelve inner expansions in addition to the scheduler and outer root. An interruption after one internal step consumed 17 units. Settling its actual charge returned 12 units. The same pool could then fund a ten-unit primitive search. Dropping an unfinished reservation leaves the full quote charged.

## Measure Host Dispatch

Run [the host benchmark](../../crates/bench/examples/option_batches.rs) with `cargo run --release -p arbolearn-bench --example option_batches`. Each case first compares the complete output of scalar and batch execution, including duration and stop reason. The timed paths include input copies, a constant-work controller, synthetic dynamics, and output disposal. Each uses four warmups and 31 samples with alternating order. A sample repeats whole batches to reach at least 24,000 primitive steps. The median and P95 are quantiles of the mean time per batch in each sample.

[One AArch64 run](../../crates/bench/measurements/samples.md) (`../performance/generalization/option-batches.csv`) covers 1, 32, 256, and 1,024 lanes with primitive-only, fixed-length, staggered, long-tail, and interrupted workloads. In the long tail one lane in 64 runs to the 128-step limit and the others finish after one step. The executor retains only active lanes for the next round. The original slot numbers stay fixed.

The executor now shares one temporary menu across admissions and switches to stack requests when only one lane remains. `PolicyOption` stores a slot mapping only for surviving calls after the first completed row. Each surviving root retains its own seed and prediction, even for identical observations. [Batch tests](../../src/rl/options/_tests/_batch.rs) compare the outputs and call order with scalar execution and cover every completion mask for five rows. The recorded timings below predate these allocation changes.

For 256 mixed lanes the scalar and batch medians were 131.34 and 232.76 microseconds. P95 was 133.26 and 234.01 microseconds. Scalar execution was faster for these cheap callbacks. Batching reduced controller calls from 2,472 to 32 and dynamics calls from 2,408 to 31. Use a representative inference backend to measure whether sharing these calls offsets the dispatch overhead.
