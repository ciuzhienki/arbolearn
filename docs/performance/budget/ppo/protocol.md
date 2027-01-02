# Do fitted horizons improve PPO training?

Compare a fresh [return mixture](../../../design/adaptive-returns.md) with the default GAE in the [queue](../../../../crates/burn/examples/dispatch.rs) and [continuous control](../../../../crates/burn/examples/reach.rs) examples. Use the examples' dynamics, networks, rollout lengths, learning rates and scoring rules. The [driver](../../../../crates/bench/compare/budget/ppo/pfit.rs) runs only in a separate copy of the Burn package.

| Task | Training lanes × decisions | γ | Default λ | Calibration pairs per update | Greedy test |
| --- | --- | --- | --- | --- | --- |
| Dispatch | 64 × 4 | 1 | 1 | 32 | Mean cost relative to optimum on 512 queues |
| Reach | 16 × 16 | 0.96 | 0.95 | 8 | Fraction settled by step 24 on 128 starts |

## Calibration and training

At each of 80 updates, form a new fit with the current frozen policy. Use half as many pairs as training lanes. Each pair starts from a fresh reset and two copies of the simulator. Use separate action, dynamics and stopping streams after the reset. For the **state reference**, sample both first actions independently.

The first branch produces candidate returns at powers of two up to the training window, using the frozen critic at live horizons. The reference follows the same policy. In Dispatch, it runs to termination. Reach applies its 24-step time limit in the training collector and evaluator. The underlying environment continues at that cut, so the independent reference follows the original dynamics until termination or a geometric stop. Count every transition past 24. At each step continue with probability γ times the environment continuation. Conditional on the underlying trajectory, the chance of seeing reward t equals the product of the preceding discounts. Sum the observed rewards without discounting a second time. A task-level truncation or a reference still live after 1024 steps aborts the experiment. No long reference is discarded.

Fit against the independent references and freeze the mixture before collecting 256 training samples. The two sets of rollouts are disjoint. A fresh [on-policy update](../../../../crates/burn/src/ppo.rs) uses each sample once per epoch for four epochs, with 64 decisions per optimizer step. Every decision starts the same mixture anew. No learner sees evaluation outcomes. There is no tuning or early stopping.

## Paired controls

The first GAE score uses the same 20,480 training samples **in count** and the same 1280 Adam steps as the fitted policy. Policies can collect different trajectories. Keep training this GAE model to the exact count of all training, candidate and reference transitions used by its paired fit. When a last partial update is needed, record the scores before and after it, its training rows and its optimizer steps. Evaluations are read-only. Report collection, calibration and update time separately. Exclude process startup, initial model construction and scoring.

Use the same model and training stream seeds within each pair. For model seed s, calibration uses s XOR `0xc411ba7e00000000` and evaluation uses s XOR `0xe7a1000000000000`. Holdout starts are paired within a seed. In Dispatch, report 100 × (mean cost / mean optimal cost − 1). In Reach, report success as a percentage. Mean undiscounted return is secondary. Analyze by training seed, preserving ties.

### Pilot

Use eight seeds `65537 + 104729 × i` with i from zero to seven. As in the examples, the training collector and shuffler start at s + 1. Run the fitted arm first for even indices and the baseline first for odd indices. Use state references only.

### Follow-up after seeing the pilot

The pilot showed that shortening the horizon hurt Dispatch. Test whether **conditioning the reference on the first action** preserves information about the action's effect. Use all 32 fresh model seeds 12300 through 12331. Keep the pilot's budgets and hyperparameters. Use s XOR `0xc011ec7000000000` for the training stream to avoid overlapping the next model's seed.

Run both calibration methods per seed. The action reference uses the candidate's first action in its own simulator. Both branches still draw actions, keeping the later streams aligned with the state experiment. Dynamics, subsequent actions and geometric stops stay independent. Repeat the equal-sample GAE control for each reference method and require identical seed-level outcomes. Use each fitted arm's own total transition count for its extended GAE control. Alternate which reference runs first by seed parity and the order within each pair by the next bit.

The direct comparison of action and state references holds training samples fixed. Total interaction costs coincide for Dispatch but may differ for Reach. Compare each fit separately with its cost-matched GAE. For all contrasts positive differences favor the first arm. Keep the two panels separate.
