# Continuous Decisions at Equal Model Calls

## Hypothesis

Do batches of sampled tree paths or two levels of sequential Monte Carlo choose a better first action than a tuned fixed search on a shared sample of continuous root actions? Compare at 198 and 774 transitions. Each transition requires one prediction. Charge an additional root prediction. Count all repeats. Keep the current CPU default as a named comparator. No training, terminal padding, reuse across decisions, or accelerator enters this screen.

## Plants and Policies

Use an infinite horizon, discount `γ = 7/8`, scalar real actions, and reward `−(x² + d u²)/32` with `d = 1/4`. The two variants belong to one control family.

- Immediate uses `x′ = ax + bu + ξ` and keeps `y = 0`.
- Delay uses `x′ = ax + y + ξ` and `y′ = bu`. The new action reaches x one step later.

Each block draws independent values for the following parameters. Draw `a` uniformly from [0.55, 0.85), `b` uniformly from [0.55, 0.95), the absolute starting x uniformly from [0.5, 1.5) with a fair sign, and the initial delayed y uniformly from [−0.5, 0.5). Cross both plants with independent switches for the prior, critic, and noise. Use Gaussian proposals of mean zero or `−0.4 x` and standard deviation `s = 0.5`. The predicted value is `−v(x² + y²)/32` with v zero or two. The innovation ξ is zero or independent zero-mean Gaussian noise of standard deviation 1/4. The simulator and predictor alone use their coefficients. Ordinary planners receive no model derivatives, future noise, or optimal values.

Sample four independent actions from the prior once at the root, shared by all menu methods. Couple standard normal coordinates across factors and budgets. Weight sampled actions equally. Execute the prior mean with one prediction. Try the best one-step prediction with four steps and five predictions. A zero critic ranks actions by magnitude alone.

## Planners

**Fixed controls.** Use deterministic play with root noise off. The default T16 uses Sequential Halving with cap 16, Tracking, and Standardized. Consider the [fixed interior settings](../../width/defaults/method.rs) T, U, V, P, Q, and R with [backup variants](../../width/redraw/README.md) W and M. Use cap 16 for all eight. It covers all four actions. A cap of two would truncate the menu by tie order. Both backups use Tracking. Address every node's four Gaussian draws by action history across trees and budgets. Shift them by the current mean. Flat draws 66 or 258 three-step trajectories, or 22 or 86 nine-step trajectories. Give each menu action the same base count. Give one additional slot to each of the first two actions in a fresh random order. After each forced root action, draw fresh continuous actions from the prior and finish with the critic. Select by mean discounted return. Also test both lengths drawing uniformly from the same four-action menus as the trees. Generate only the chosen entry.

**Particle tree.** Use the [weighted reference](../paths/README.md) with full path weights, merging, final correction, and no parent selection. Per [Appendix I.5](https://arxiv.org/pdf/2605.08982v4#page=32) each history has a frozen four-action prior sample with uniform logits. Compare six particles over 33 or 129 rounds and 18 particles over 11 or 43 rounds. Count duplicate expansions in full. Use defaults and repeat with the policy scale multiplied by 16.

**Two-level search.** Use the [paper's allocation](https://proceedings.mlr.press/v306/oren26a.html) on four shared continuous candidates without Gumbel noise. Use N of 12 or 48, depth 16, and two halving rounds. Recompute one outer transition per active action and round. Spend N particles over eight inner steps per round, split evenly among active actions. This costs `6 + 16N` transitions. Each inner mutation draws a fresh real action. Retain separate initial identifiers and use equal masses before improvement. Before selection average discounted returns by weight within each family for the value estimate alone. Average over depths. Freeze estimates at extinction. Draw parents globally within an arm with replacement by slot weight at depths four and eight, reset weights, and charge the last draw even though it cannot change a completed estimate. Use inverse temperatures 10 and 100 for path and policy updates. Average round values by particle count and choose the first largest final policy entry over all four candidates.

Compare [raw and centered increments](../potential/README.md). Include one version without parent draws among fixed controls. Test all at the stated temperatures and with both inverse temperatures multiplied by 16. This checks sensitivity to reward units. As a diagnostic only, give a normalized variant the analytic one-step score and Gaussian integral, using the conditional mean over process noise. This requires extra structural knowledge. It cannot win a selection or support an equal-interface claim.

## Process Noise and Pairing

The primary comparison uses deterministic dynamics. For noise, freeze an independent innovation per tree edge, including a separate draw for each root action. Repeated visits share outcomes across all methods. The error can persist at any budget. Fresh continuous suffix actions almost surely create new edges, each with its own innovation. Also run continuous Flat and two-level search with fresh root outcomes after the first trial. This gives one or two root outcomes per arm in two-level search and one per trajectory in Flat. Report these interfaces separately. Neither supports advancement.

For two-level variants address action, innovation, and parent draws separately by block, stage, arm, depth, and slot. Children inherit state, prefix, and identity. Each new slot draws independently. Use the same variates across variants even when ancestry differs. Record root coverage, distinct paths, effective sample sizes, and surviving first identifiers before and after the last draw. Within each inner search record the loss of the initial action with the least true conditional regret. Report eligibility of the best menu entry in round two and the final choice separately.

## Oracle and Gates

Let `z = x` in Immediate and `z = ax + y` in Delay. Let P be the positive solution of the scalar `Riccati` equation with state cost 1 or γ respectively and action cost d. Write `D = d + γ b² P`. The best first move is `u* = −γ abP z/D`. Report the expected return under subsequent optimal feedback and regret `D(u − u*)²/32`. Verify with two-state matrix iteration. Add `γ Var(ξ)/(1−γ)` times P or `1+a²P` to the respective optimal costs before scaling. Divide regret by `D s²/32` for comparisons. Split that loss into the menu floor, the excess for missing proposals, and the excess for choosing among tried actions. Report exact menu hits.

As a diagnostic, compare three first-round decisions using the original values, common four-step values, or corrected values. For extinct identifiers only, add the mean eight-step minus four-step change over surviving identifiers, pairing each with itself. Reject an empty pairing. Split by critic. Keep the real second round unchanged. With zero critic the raw and centered rules coincide. Reuse those results and time each actual run once.

Before collection lock the protocol, sources, worker digest, and commitments to four independent 16-byte salts. Use 12 development blocks, 40 validation blocks, and reserve two further panels of 40 blocks. At each budget choose the lowest deterministic mean normalized regret in each of three groups. These are 14 controls, four particle settings and four parent-selection settings. Break ties by method code in ascending order. Lock settings before opening validation. Report all methods. Each primary observation is the equally weighted mean of eight paired deterministic conditions within one block. No choice depends on the plant, prediction quality, or noise.

Compare the two selected challengers with the selected control at each budget. Report mean reductions, worst reversals, and two-sided paired Student intervals with Bonferroni adjustment across four comparisons at family error 0.05. Condition on development choices. A severe change is one normalized unit or more in either direction. Advance each budget separately to independent confirmation only under all conditions below. Leave confirmation salts sealed.

- Require a positive adjusted lower bound and mean reduction of at least 3% of the full control loss. Report the remaining margin above the menu floor.
- Neither plant loses on average. Severe losses exceed severe wins by at most one percentage point per plant, allowing one net loss in 160 decisions.
- Match or beat T16 and beat both cheaper rules over 320 decisions. Trail neither cheaper rule by more than 0.05 units under either prior. This tolerance is 5% of the severe threshold. Show the best validation control for context only.

Archive individual decisions and costs separately. Count transitions, prediction rows, sampling, parent draws, path lengths, process time, peak resident memory, and elapsed time. Run one scalar decision at a time. Separate Rust and Python rates. These budgets match calls only. A mismatch in labels, work counts, source checks, or paired inputs stops interpretation.
