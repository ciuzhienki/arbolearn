# Can Counts Replace Two Settings in Tabular Q-Learning?

**Keep both rules experimental.** A learning rate based on the number of writes to each state and action pair is worth testing on inventory problems. Against a constant rate of 0.2, it improved final return by 3.50 ± 0.57 on the first 64 online seeds and 3.36 ± 0.50 on 64 fresh seeds. Adjusting exploration by state visits cost the learner about ten extra falls per run on the slippery cliff in both panels. The [paired results](../../../crates/bench/measurements/index.md#replay-budget) include losses and ties.

## What Each Count Measures

The [experiment](../../../crates/validation/examples/replay_budget/counts.rs) changes two settings independently. `Fixed` uses exploration probability 0.15 and learning rate 0.2. Each single change keeps the other setting fixed. `Both` uses both rules.

- `Explore` sets `epsilon = sqrt(A / (A + N))`. The state has `A` legal actions and `N` previous online decisions. On its first visit the learner explores uniformly. Replaying an observation never increments this count.
- `Rate` sets `alpha = 1 / sqrt(1 + K)`. The learner has already made `K` successful writes to this state and action pair. The first write has weight one. Repeated draws in the same batch count in order. A second write can reuse the same evidence.

These rules remove one manually chosen scalar each, or two together, from this online comparison. They introduce counters and fix the square root in the algorithm. Tuning the exponent would add a choice back. The [replay budget](../../design/details/replay-budget.md) and discount stay the same across all arms. The rules live in the validation example, so the library's [parameter count](../../design/details/learning-parameters.md) stays unchanged.

Each fit starts with a zero table and uses [one-step Q-learning](../../../src/rl/control/_table/_learner.rs) with discount 0.97. The replay buffer holds 2,048 rows. Every 64 arrivals trigger eight batches of 16 uniform draws with replacement. Each fit accepts 4,096 rows, draws 8,192 samples, and makes 512 learner calls.

- `Online` follows the current epsilon-greedy policy with a 100-step episode limit. Changing either setting can change subsequent actions and training data. The collection score sums rewards across all 4,096 steps, including any partial episode.
- `Coverage` shuffles the legal state and action pairs on each pass and samples a successor for each pair. All arms receive the same ordered rows and replay indices for a given task and seed. This requires a simulator that can start from any legal pair. Exploration has no role here, so only the learning rate can change the fit.

The [four tasks](../../../crates/validation/examples/replay_budget/tasks.rs) are dry and icy FrozenLake, slippery CliffWalking, and inventory control. Freeze the greedy policy at rows 2,048 and 4,096. After training, evaluate each policy from the task start for 100 steps with discount one. This gives the exact expected return, which on a lake equals the probability of reaching the goal. Higher values are better throughout.

## Changing the Two Settings Together

The first panel uses seeds 83,000 through 83,063. The primary outcome is final success on the online icy lake for `Both` minus `Fixed`. Pair runs within a task, stream, and seed. Each uncertainty is one sample standard error of the 64 differences. The remaining comparisons are descriptive. No adjustment for multiple comparisons enters these estimates.

Each change below uses `Fixed` as its reference. The final column measures how much the effect of `Rate` changes when `Explore` is active. Compute `Both - Explore - Rate + Fixed` per seed before averaging.

| Online Task | Fixed Final | Explore Change | Rate Change | Both Change | Final Interaction |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dry | 1.0000 | 0 ± 0 | 0 ± 0 | 0 ± 0 | 0 ± 0 |
| Ice | 0.3277 | −0.0529 ± 0.0284 | +0.0628 ± 0.0298 | +0.0591 ± 0.0350 | +0.0492 ± 0.0389 |
| Slippery | −150.80 | −10.06 ± 6.33 | −6.29 ± 7.97 | −2.78 ± 6.15 | +13.57 ± 9.24 |
| Inventory | 43.80 | +0.63 ± 0.69 | +3.50 ± 0.57 | +3.67 ± 0.55 | −0.45 ± 0.83 |

On ice, `Both` reached 0.3867 success. It beat `Fixed` on 34 seeds, lost on 29, and tied on one. The primary estimate of **+0.0591 ± 0.0350** leaves considerable uncertainty. Adding `Explore` to `Rate` changed success by −0.0037 ± 0.0339. On inventory that extra change was +0.18 ± 0.40. Neither comparison gives a clear reason to require both counters.

| Online Task | Both Minus Fixed at Halfway | Both Minus Fixed During Collection | Collection Interaction |
| --- | ---: | ---: | ---: |
| Dry | −0.0469 ± 0.0347 | +0.09 ± 10.73 | −1.86 ± 0.97 |
| Ice | +0.0690 ± 0.0269 | +1.11 ± 1.36 | −1.66 ± 1.31 |
| Slippery | +2.34 ± 9.36 | −722.39 ± 178.72 | −77.34 ± 258.69 |
| Inventory | +5.89 ± 0.72 | +146.46 ± 21.52 | −45.87 ± 23.05 |

The cliff charges one per step and 99 more for a fall. The combined rules cost an average of 7.30 extra falls during collection. On seed 83,021 they cost 38 extra falls and the final return fell from −144.01 to −202.82. On inventory, `Rate` alone gained 138.35 ± 17.39 during collection. That accounts for most of the observed gain from the two rules together.

## Testing Constants with the Same Reference Means

The first panel changes both the average setting and where the learner uses it. The second panel tests a constant alternative to each rule. For each task, average the 64 online `Explore` means over decisions and the 64 online `Rate` means over writes. Each run has equal weight because all lengths match. Freeze these two constants before using seeds 83,100 through 83,163. Calibration uses no scores to select settings. The learner still observes rewards.

`MatchedExplore` uses the frozen exploration probability and rate 0.2. `MatchedRate` uses the frozen rate and exploration probability 0.15. Repeat `Fixed`, `Explore`, and `Rate` on the fresh seeds. This panel tests the two rules separately. It gives no fresh estimate of the interaction.

| Task | Frozen Epsilon | Fresh Online Explore | Frozen Alpha | Fresh Online Rate | Fresh Coverage Rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dry | 0.16407 | 0.16368 | 0.10813 | 0.10907 | 0.13883 |
| Ice | 0.15969 | 0.16042 | 0.11193 | 0.11134 | 0.13883 |
| Slippery | 0.26407 | 0.26520 | 0.19000 | 0.19034 | 0.24305 |
| Inventory | 0.16547 | 0.16434 | 0.10912 | 0.10908 | 0.15421 |

The fresh online means are close to their references. Individual trajectories can still differ in mean, timing, states, and actions. Comparing a rule with its constant tests all these differences together. It cannot separate the effect of early large steps from the effect of adapting to a particular state or pair. The paired errors condition on the frozen constants and omit variation from repeating calibration.

### Learning Rate on Fresh Seeds

The first two differences below sum to the third before rounding. They share seeds, so compute the third standard error directly. The last column compares the training rewards of `Rate` and `Fixed`.

| Online Task | Rate Minus MatchedRate | MatchedRate Minus Fixed | Rate Minus Fixed | Collection Change |
| --- | ---: | ---: | ---: | ---: |
| Dry | 0 ± 0 | 0 ± 0 | 0 ± 0 | +2.61 ± 0.81 |
| Ice | +0.0793 ± 0.0258 | −0.0583 ± 0.0207 | +0.0210 ± 0.0263 | +0.41 ± 1.20 |
| Slippery | +9.42 ± 6.48 | +6.01 ± 7.63 | +15.43 ± 6.85 | +154.69 ± 147.50 |
| Inventory | +5.94 ± 0.61 | −2.58 ± 0.49 | +3.36 ± 0.50 | +119.80 ± 18.52 |

On inventory, `Rate` averaged 47.54 against 41.60 for `MatchedRate` and 44.18 for `Fixed`. It beat the matched constant on 57 seeds and lost on seven. Simply lowering the constant hurt performance. Against the original rate it still lost on 12 seeds, including a drop from 48.40 to 42.53 on seed 83,113.

On ice the advantage over the matched constant shrank substantially against the original rate. On seed 83,107, `Rate` observed 15 goals during training but finished with zero success. Its policy `03030x2x320xx20x` requests left at state 14. Slipping can send the agent up or down, so it can never move right into the goal. The other neighbor of the goal is a hole. `Fixed` reached 0.7298 on the same seed. On the cliff the change against `Fixed` switched sign between panels.

### Exploration on Fresh Seeds

| Online Task | Final Minus MatchedExplore | Final Minus Fixed | Collection Minus MatchedExplore | Collection Minus Fixed |
| --- | ---: | ---: | ---: | ---: |
| Dry | 0 ± 0 | 0 ± 0 | +41.92 ± 14.48 | +31.00 ± 14.70 |
| Ice | −0.0196 ± 0.0313 | +0.0093 ± 0.0281 | −0.69 ± 1.26 | −0.78 ± 1.31 |
| Slippery | +4.50 ± 6.64 | +3.56 ± 7.03 | +1,648.97 ± 164.16 | −952.88 ± 158.09 |
| Inventory | +0.71 ± 0.59 | +0.93 ± 0.58 | +29.01 ± 20.37 | +25.10 ± 21.98 |

Each cell subtracts the named constant from `Explore`. On the cliff, `Explore` averaged 106.30 falls, compared with 122.95 for `MatchedExplore` and 96.67 for `Fixed`. The rule recovered part of the cost of raising average exploration from 0.15 to about 0.265. On the first panel it also lost 940.50 ± 208.72 against `Fixed` during collection. A final policy score alone misses this cost.

### Holding the Incoming Rows Fixed

| Coverage Task | First Rate Minus Fixed | Fresh Rate Minus Fixed | Fresh Rate Minus MatchedRate |
| --- | ---: | ---: | ---: |
| Dry | 0 ± 0 | 0 ± 0 | 0 ± 0 |
| Ice | +0.1415 ± 0.0229 | +0.1914 ± 0.0217 | +0.1465 ± 0.0183 |
| Slippery | +3.08 ± 1.26 | +3.77 ± 2.22 | +1.21 ± 0.40 |
| Inventory | +1.98 ± 0.51 | +2.39 ± 0.50 | +0.93 ± 0.31 |

With common inputs, `Rate` improved mean final return on all three stochastic tasks in both panels. On fresh ice it beat `MatchedRate` 48 times with 16 ties. Coverage changes the frequency of writes, so its realized rates differ appreciably from the frozen online means. These comparisons isolate changes in the learner while combining changes in rate level and timing.

Paired differences can hide common failures. On cliff seed 83,118, all five coverage fits chose down at the start. Down and left hit the boundary. Right causes a fall and reset. The policy stays at the start for all 100 steps at an expected cost of 34 per step. Every final return was −3,400, contributing zero to every paired difference.

## Cost and Reproduction

The first panel reports 2,048 fits. The second reports 2,560. Calibration reruns two online fits per task and original seed. These 512 extra fits cost 2,097,152 arrivals, 4,194,304 draws, and 262,144 learner calls. Both commands together execute 5,120 fits with 20,971,520 arrivals, 41,943,040 draws, and 2,621,440 calls. The adaptive rules themselves need no calibration runs. Equal draw counts say little about elapsed time or the cost of storing and updating counters.

Run from the repository root. The [checker](../../../crates/bench/compare/training/replay_matched.py) uses the standard library of Python 3.10 or later. It checks the panels, work, controls, and frozen means before emitting 60 comparisons. It recomputes both policy returns by propagating probability mass for 100 steps. The logs contain mean settings, so they support bounds on the count rules but cannot reconstruct every update.

```sh
cargo run --locked --release -p arbolearn-validation --example replay_budget -- --counts > training-counts.csv
cargo run --locked --release -p arbolearn-validation --example replay_budget -- --matched > training-matched.csv
python3 crates/bench/compare/training/replay_matched.py training-counts.csv training-matched.csv > training-contrasts.csv
diff -u docs/performance/replay-budget/counts.csv training-contrasts.csv
```

In the [archive](../../../crates/bench/measurements/index.md#replay-budget), `first` minus `second` defines every paired difference. A final win or loss requires a difference larger than `1e-10` in magnitude. `loss_seeds` lists all final losses. `worst_reward_seed` identifies the largest collection loss. Use the raw rows to inspect the corresponding policies, with `x` marking inactive states.
