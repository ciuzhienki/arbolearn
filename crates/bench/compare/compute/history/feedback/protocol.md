# Can an Inference Average Serve as a Target?

## Scope

Freeze the following mechanism check before evaluating the comparison grid. The motivating scalar counterexample and proposed correction were derived first. Use no archived histories, random seeds, neural fits, or device benchmarks. The development law and the challenge are deterministic calculations of expectations. Both are public. Neither is a blind result.

Use the [schedule-free iteration](https://arxiv.org/pdf/2405.15682) with no warmup, decay, inner momentum, or time weighting. The target coupling below is our adaptation. The [authors' reference](https://github.com/facebookresearch/schedule_free/blob/main/schedulefree/adamw_schedulefree_reference.py) separates the fast iterate z, deployment average x, and gradient query y. Here use a scalar SGD step with unit feature and half squared loss. Hold the label fixed in that derivative. Do not claim the results for Adam, nonlinear models, sampled successors, or changing greedy actions inside a backup.

## Process and Clocks

Use two continuing states A and B. Under their single action the next state stays with probability (1 + ρ)/2 and switches otherwise. The critic predicts (q, −q). Give every method the exact successor expectation ρq at A. Supply one independent Gaussian reward observation at A per step with mean (1 − dρ)μ and standard deviation 0.05. Reward at B is its negative. Thus the true continuing values are (μ, −μ) for the current stationary regime. This tests noise in bootstrapped predictions while removing transition sampling noise.

At a separate root, exit pays 0.58 immediately and ends the episode. Entry pays zero and continues at A one step later, so its present value is dμ. The learner enters only when its deployed estimate times d exceeds 0.58. For the switch experiment use an immediate exit reward of zero throughout. Score each policy against indefinite continuation under the regime at deployment. The time axis indexes model updates, not transitions after a root choice.

Start all models and the frozen target at zero. Enumerate every stop from 252 through 335 and from 504 through 671 with uniform weights within each range. Follow the [previous clocks](../triangle/protocol.md). No update can depend on the stop. Use three equally weighted cells per ρ.

1. Early, μ = 1 throughout.
2. Late, μ = 1 throughout.
3. Late, μ = 1 for 401 updates, then −1. Retain the full history.

Separately measure the third cell with **advance knowledge of the change boundary**. After update 401 set x to z and reset its count. The next observation has weight one. Keep z, the absolute copy clock, and any separate target. This intervention changes the training query for coupled methods. As a deployment-only diagnostic, also average just the subsequent z values from the uninterrupted run. No diagnostic enters selection.

## Updates and Controls

Count t from one. Use x and z before the update. Form y = (1 − β)z + βx with β = 0.9. Use the detached target R + ρ[(d − k)y + k x], take z ← z − η(y − target), then x ← x + (z − x)/t. The first update replaces initialization in x. The separate reset uses a local averaging count. Deploy x. Use these fixed choices.

| Name | Evaluator |
| --- | --- |
| X | k = d, the inference average alone |
| Y | k = 0, the current gradient query |
| Half | k = d/2, equal mixture |
| C | k = min(d, β(1 − d)/(1 − β)), the correction |
| D | k = d and β = d, a simpler discount-dependent rule |

Compare with ordinary SGD taking gradients at z. Use the same x for inference and the target R + dρf. For Z, f is z. For H14 and H100, copy z into f after each multiple of 14 or 100 successful steps. For Soft, update f toward the new z by 2/15 after every step, matching the mean age of H14 over a complete period. For each of these four controls also consider deployment of z. Last and mean readouts share trajectories at equal rate. Keep a direct estimator Table with the average of R/(1 − dρ). It needs no training rate. For Table both reset diagnostics clear the accumulated observations. Report the exact solution with known mean as an unattainable zero-loss reference.

## Development and Decision

Use d = 0.95 with ρ = 1, 0, −1 for development. Give each trained rule its own choice among rates 0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, and 10. Fit no random samples. Minimize expected squared error of the deployed continuing value over all nine cells with equal weights. Prefer the smaller rate on exact ties. Select rates separately for each control readout. Disqualify a rate if any active model or deployed estimate has absolute mean or standard deviation above 10,000, or becomes nonfinite at any update. Count these failures. Stop a challenge comparison at such a failure without retuning.

Keep these choices at d = 0.99 for ρ = 1, 0.95, −1. The first and last modes expose persistent and alternating rewards. The middle mode is new to the grid. Report unconditional squared error, squared bias, variance, probability of a wrong root decision, and expected root regret. At these prices every wrong action costs more than 0.025. Use the exact Gaussian tail of the deployed estimate with a separate rule for zero variance. No independent sample count or confidence interval applies.

The principal question is whether C improves over direct sharing X. Count a mechanism gain on a mode if C lowers mean squared error across its three cells and lowers expected root regret by at least 0.001 in at least one cell without increasing it by more than 0.001 in any cell. For a further learning study also require this gain over Z with its independently chosen mean rate and over Y on the same mode. Check against the best delayed control, Half, D, and Table before recommending any further study. Also compare C and Z with the same rate on the persistent mode to isolate a development rate difference. A match on the scalar constant mode alone supplies no evidence of a new algorithm. Do not promote a default.

## Independent Checks

Use exact arithmetic for the deterministic persistent example. Compare covariance propagation with separate unit impulses. Verify the noise recursion at the special step, the equivalence with Z on a persistent mode at equal rates, the alternating counterexample, and the effect of resetting a trajectory that switches perfectly. Check the root discount and exit threshold. Account separately for inference, parameter state, scratch, targets, and the cost of the selection grid.
