# Removing Duplicate Projections at a Known Target Copy

## Development Question

The [original CPU table](../../system/cache.rs) already exploits repeated observations. The [follow-up](../../system/repetition/README.md) found no reliable gain above 5% for retaining target predictions alone on the lake. A separate [restart trace](../../system/trace/README.md) and [public example](../../system/public/README.md) found that changing the number of projected rows could affect results on Arm. A complete current batch offers a way to avoid successor forwards, but the [work calculation](costs.md) favors the older indexed approach on these workloads. This study asks if removing redundant work **within that approach** merits a timing panel.

The baseline re-evaluates the frozen network on the entire index when it detects changed parameters. At initialization and immediately after an explicit copy, both networks have the same weights. The next update already computes an online table on those exact indexed features. Can we copy that small table instead of comparing whole models and computing the same scores twice?

This document specifies development work. Compilation, static calculations, and synthetic checks precede any timing. No validation or blind set enters this study.

## Implementation and Invariants

The [staging script](build.py) uses a separate copy of the Burn crate prepared by the [existing study](../../system/stage.py). Its four paths share the [CPU cursor](../../../../../burn/bench/q_control/plan/cpu/decision.rs), fixed replay generator, initial model, Huber objective, and optimizer.

- C calls the original cursor. It preserves the original projection shapes and row order, including repetitions.
- F uses the [earlier unconditional control](../../system/repetition/build.py). It evaluates both models on the same distinct inputs every step.
- A and B call the unchanged indexed implementation, including its saved copy of target bits. The repeat diagnoses timing variation.
- O uses the same index, shapes, row order, legal action selection, gradient reduction, and optimizer as A. It omits the saved bits. One [owner](owner.rs) handles creation, updates, every copy, and recovery.

A new run starts in `Same`. A copy after an update puts it back in `Same`. The next pre-update online output fills both tables before any label is read. A successful update leaves `Held`, which keeps the old scores. A restart begins `Cold` and evaluates the actual checkpoint target once. A failed update cannot change the committed optimizer, target, replay position, or ownership state. Scratch may have changed. The count of frozen projections includes unsuccessful cold attempts. A newly attached table always starts cold. Only the factory that actually initializes the two networks can promote this to `Same` before the first update. Never infer equality from a step number. Retain the full target for model export, queries, rollback, and recovery. The optimization removes a projection and a redundant shadow copy of the weights. It keeps the regular target copy.

Exact reuse requires all of the following.

1. One immutable plan fixes the catalogue of feature bit patterns, the network layout, and the meaning of output slots. Each lookup keeps its own ordered legal menu, discount, and reward. Terminal rows need no prediction. The old index abandons the table when distinct features exceed one batch.
2. The frozen evaluation must be repeatable using the same feature matrix, shape, precision, order, and model parameters. There can be no external mutation, untracked normalization state, batch-dependent features, independent dropout draws, or changing preprocessing.
3. A and O must use the same deterministic projection. Agreement with C additionally requires unchanged scores under regrouping. The [matrix kernel](../../../../../burn/src/_matrix.rs) alone supplies no such general guarantee. Stop on a mismatch even if the sampled action stays unchanged.
4. Every successful step, manual copy, and recovery must go through the owner. An unrelated caller mutating the target would invalidate its table. Do not expose this as a replacement for `Dqn::target` or a general `Network` implementation.

A direct current-row shortcut and an unconditional frozen-only cache with arbitrary successor shapes both lack an equality guarantee across changing batches. They have no timing result here. The old A versus F contrast isolates the existing target caching strategy while preserving its indexed matrix shape.

## Admission

Use only Python 3.11 or newer for the [analytic checks](README.md#reproduce-the-calculations). For the private tests, use the locked dependencies available offline and an empty staging directory name.

```sh
h=crates/bench/compare/compute/history/heads
base=$(mktemp -d archives/lab/heads.XXXXXXXX)
export CARGO_BUILD_JOBS=2 CARGO_INCREMENTAL=0 RAYON_NUM_THREADS=1
python3 -BS "$h/build.py" "$base/cpu" --build
runner="$base/cpu/system-runner"
"$runner" --test-threads=1 dqn::plan:: --skip '::compute::'
"$runner" --test-threads=1 '::compute::owner::' --skip owner_probe
```

The analytic checks include counterexamples to reusing the old head on changed features. The small compiled tests cover ties, varying legal action order, mixed terminal rows, Huber and ranking objectives, both selectors, index overflow, manual copies before and after nominal boundaries, recovery inside a copy period, and rejected updates. The four CPU paths compare losses, label vectors, predictions, activations, gradients, optimizer moments, online and target weights, and clocks on successful test steps. Stop on disagreement. No outside measurements are needed.

## Optional Timing Screen

The small screen uses six processes. Each process covers one [control problem](../../../../../burn/bench/q_control/problem.rs) at one copy period. T = 2 is the main question. T = 7 is a low-saving comparison. We added period two during review because removing target arithmetic alone at period seven is unlikely to reach the time threshold. T = 28 remains an arithmetic sensitivity check. T = 1 is a correctness test only. We excluded this setting before timing because it would require a specialized immediate learner without a target copy as a control. Each case has 336 steps, 127 hidden units, discount 0.95, Adam rate 0.004, and Double DQN. Use Huber and model index zero. Task order is Cliff, Lake, Inventory. Use replay seeds 6,732,301 through 6,732,303 in that order, paired across periods. Initialize using the [existing rule](../../system/mod.rs). Each task has a complete batch of 148, 44, or 55 actions respectively. The three task histories form the comparison units. Timed repeats of a fit do not create more histories.

The ignored `owner_probe` first verifies all four paths against the original cursor on that case, restarting after steps 1, T, T + 1, and 335. During the timed fits it uses the same period and no restarts. Outside every timer it compares every loss bit and both exported models against that verification and checks the exact target projection count. Rotate `CAOFB` to the left by the zero-based case number modulo five, then append its reverse. The first three cases have T = 2. A and B invoke identical unmodified cache code.

Each row prints method, cumulative preparation time, cumulative time through updates, total time in nanoseconds, and the number of indexed frozen projections. C has no index. Preparation covers replay conversion, decision plan construction, indexing, model setup, and allocation. Total includes exporting both models and dropping the plan. Data generation, initialization of the supplied weights, correctness checks, and process startup lie outside the timer. Account for them separately in process cost. The principal ratio is the geometric mean of the four total times of A and B divided by the geometric mean of both O times. Also report F and C. Compare the two time orders and A versus B separately. These descriptive ratios cannot establish a population speedup.

Advance a period to independent measurement only if at least two tasks reach 1.05 against both the original cache and F, no task is more than 10% slower than the fastest reference, and A versus B stays in [1/1.05, 1.05] on every task. Require full numerical agreement and zero frozen projections on an uninterrupted O fit. If only timing noise fails, record that result. Allow one new development design for a documented cause such as timer resolution. Keep the original evidence. A later study would need fresh histories, independent machines, balanced process order, measured memory, and corrected uncertainty before changing defaults. The period-seven result cannot rescue a failed period-two comparison.

For a new development measurement on one pinned Linux CPU use the private test binary above and a new records directory. The [collector](panel.py) checks the source registration, input identities, runner hash, period, time order, duplicate control, and projection counts. A mismatch stops the run. The special test is excluded from ordinary builds and tests.

```sh
python3 -BS "$h/panel.py" --runner "$runner" --records "$base/records"
python3 -BS "$h/panel.py" --records "$base/records"
```

## Separate Learning Study

Reopen the [learning question](README.md#which-questions-remain-open) only for a problem with C > 8H in the [packed model calculation](costs.md), at least five transitions from the initial choice to informative feedback, and no practical exact table. Require a tuned immediate learner to lose at least 0.025 in development mean return on a unit range against a tuned delayed control at each of two budgets. These are screens for a suitable workload. No frequency of encountering such a workload has been established.

Compare K = 1 and K = 3 with full target DQN, complete Double DQN, immediate updates, a fixed parameter average, three successive immediate updates on one batch, three-step returns where the observation process provides them, direct empirical planning, and any available exact solution. Use independent initial output columns, including head zero, and keep Adam moments in their original slots at a shift. Also check a matched initialization of head zero from head one as a reference for any initial mismatch. Use detached squared losses and max selection for the algorithm from the paper. Keep Huber and Double as distinct controls. Separate the original random online head policy from single-head deployment. Match initialization, observation counts, validation labels, and tuning opportunities across learned controls. Give each up to six development settings and reserve at most six more per method for a demonstrated defect such as an initialization mismatch. Charge the extra heads and optimizer traffic. Evaluate both equal interactions and matched time. Retain per-task return, regret, severe losses, memory peaks, and action agreement. This proposal authorizes no data collection.
