# Fixed Return Coordinates

## Question

Can one estimate of an origin and a unit from a replay prefix improve greedy policy return when reward units change? Can it do so without hurting the task in its original units? Keep the learner, search, and defaults unchanged. Freeze this CPU screen before development.

[Reward Centering](https://rlj.org/papers/naik2024reward) studies subtracting the average reward in continuing tasks. [Return-based scaling](https://arxiv.org/abs/2105.05347) considers scales for reinforcement learning updates. [PopArt](https://arxiv.org/pdf/1602.07714#page=3) adjusts output parameters when normalization changes. Here the origin accounts for terminal discount, the unit stays fixed, and both networks and Adam start in the chosen coordinates. The screen cannot rank dynamic methods.

## Invariance

Write d for the actual continuation discount, zero on a terminal. Change the return to aQ + c with a positive. The corresponding immediate reward is ar + c(1 − d). A per-step constant generally changes the decision. Receiving 1 now beats receiving 1 after a step paying 0 at discount 1/2. Adding 2 to both immediate rewards at every step makes waiting pay 3.5 against 3.

On the first 24 batches let u = 1 − d and b = sum(ur) / sum(u²). Set s to the largest absolute residual r − u·b in that prefix. Learn z from (r − u·b) / s with the original d. Then r + d(sz + b) equals s((r − u·b) / s + dz) + b. Under the change of return, b becomes ab + c and s becomes as. Greedy rankings and Double backups in normalized coordinates are invariant. An unchanged training path requires identical packed tensors, initial state, random streams, and arithmetic. An invariant policy can still lose to the tuned original.

Compare four methods, each given the same transformed rewards and discounts. No learner receives a or c.

- A uses raw rewards.
- B divides by the prefix maximum absolute reward.
- C uses b and s above.
- D uses b and rounds s up to the smallest power of two at least as large. Dyadic scaling preserves this relation. A factor of 100 can break it.

Use original money O (1, 0), cents P (100, 0), a return relative to one unit R (1, −1), and eighths E (8, 0). For integer reward R0 in ticks of 1/800 and U = 8u, the transformed ticks are R1 = aR0 + 100cU. Compute V = sum(U²), N = sum(U R1) and M = max |V R1 − U N| over the prefix. C packs (V R1 − U N) / M. Decode with b = 8N / (800V) and s = M / (800V). Reduce integer ratios before conversion to f32. The chosen discounts, payments, and transformations admit exact integer preprocessing. Test a 0.95 discount and early rounding separately. General f32 inputs can lose this property.

Replay the prefix exactly once as the first 24 updates. Freeze statistics even if later rewards exceed the prefix range. Count such observations and never clip the input. Stop the panel and identify the affected history if any of V, M, or B's denominator equals zero. No retry, floor, fallback, or later data. A constant reward prefix can still identify the scale when d varies. Proportional rewards r = u·b cannot. Carry the frozen scalars and prefix identity with a deployed checkpoint. The screen covers greedy deployment only.

## Sampling and Selection

Use the [Regions tasks](../regions/task.rs) with discounts 3/4 for Recovery and 7/8 for Throughput. These are known tasks. Each history uses five anchors, three stages, two conditions, and three legal actions. Each batch contains one fresh transition per training state, with 20 live successors. Cycle actions in increasing order from an independent random phase per state. Share the 192 batches, layout, phases, and MLP initialization. Draw no unobserved training outcomes. No behavior feedback enters the tape.

Use Burn CPU Double DQN, Huber, Adam, 3 inputs, 32 hidden units, 3 outputs, and target copies every 14 updates. Stop at 96 and 192 updates on one path. Use the last weights L or U, the arithmetic mean of nine online weight vectors from T/3 through T spaced T/12 apart. Sum in order in f64, then import one model. Break predicted score ties by the first action.

The [commitments](seeds.sha256) cover separate bases for outcome, initialization, layout, and phase per task and panel, and one more for development evaluation. Add offsets from 1. Each development history gets an independent empirical table from 96 fresh draws at each of 90 anchor state and action pairs. Compute its exact policy return averaged equally over the 30 starts, both stops, and all 12 histories per task. For each method, task, and encoding select one fixed pair from rates 0.001, 0.004, and 0.016 crossed with L and U. Break ties within 1e-10 of the maximum by increasing rate then L before U. Share evaluation labels and select before validation. Also report a common zero-validation choice of 0.004 U and the same rate with L.

Use two more histories per task for validation. Run all rates in development and validation without querying unseen states. On the first validation history per task independently fit C for P, R, E and D for R, E at 0.004 against O. Require equal reward bits, every loss, both readouts, and matching online, target and Adam tensors and clocks at updates 1, 14, 15, 96, 98, 192. Check all observed outcomes, unique packed rewards, and the readouts at 0.004 for the first history per task and panel. An independent scalar forward pass must agree within 0.0001 absolute score units. Stop on any discrepancy. Only then run both test panels of 16 new histories per task, without interim selection or extension.

## Decision and Cost

Evaluate each selected policy and both fixed readouts in original units under exact task laws. Report the 96 unseen starts at 16 midpoints inside (0.25, 0.75) as primary and 30 anchor starts separately. Give every start equal weight. Also report stage-zero return, regret for a single decision followed by optimal play, best-action hits within 1e-10, agreement on strict action pairs, absolute best-to-second gap error in original units and shortfalls of at least 0.025 against the optimum. Evaluate rank and gaps before adding the common origin.

For each history take the worst of the four encoding returns for each tuned method separately. Compare tuned C to tuned A and B on this lower envelope and on O alone. Take paired differences within histories. The sensitivity analysis instead takes the minimum over four encoding means across the same 32 histories, separately by method. It represents a single unit chosen for a population. Treat this nonlinear contrast as descriptive. Tasks, stops, units and starts do not increase the number of independent histories.

Use 16 one-sided lower bounds for two tasks, two stops, two controls, and two outcomes. Subtract three paired standard errors from each mean. Under a paired t approximation with 31 degrees of freedom the upper tail at 3 is about 0.00265, below 0.05 / 16. This is an approximate screen, especially with rare losses. Require every lower-envelope gain to reach 0.0005 with positive lower bound and positive mean in each panel. For O require every lower bound above −0.0025. Report losses beyond 1e-10, worst changes, the mean of the two worst and counts at or below −0.025. A severe loss on any matched encoding against either tuned control precludes deployment. Passing only motivates replication. A miss cannot establish absence of an effect. All other contrasts are descriptive.

Deduplicate identical rational maps at the same rate except for the ten independent checks. Four A, two B, one C and two D paths per rate suffice. The cap is 756 development and validation fits, 10 checks and 1,152 test fits including the common rate, or 368,256 updates. Count sampled and replayed rows separately. Rotate fit order. Time generation, prefix statistics, preprocessing, training, weight export, readout, and verification. Report worker CPU and elapsed time, peak child memory, prefix storage, and selection labels separately from deployment. Keep all observations outside Git. No additional training for significance.
