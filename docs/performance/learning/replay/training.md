# Late Training and the Greedy Readout

Doubling offline replay from 512 to 1,024 updates lost 3.63 successful stops per 128 starts. The loss repeated in both [held-out panels](learner.md). Across 16 new fits, 85 starts lost a successful outcome and 27 recovered one. All 85 failures reached the time limit. Five fits in each panel had new failures. Each panel used 8 fit seeds and 128 test starts per fit. The pilot seed 31 was excluded.

## What Went Wrong

In 53 of the 85 new failures, immediate stopping was possible along the failing trajectory. Each of those 53 early exits offered more reward than the late policy's chosen action under its own one-step backup. These are 28 opportunities on four fits in A and 25 on four fits in B. We compared the chosen action to the highest-reward terminal stop. Another action could still rank above the pair.

| Mean at First Opportunity | A | B | Both |
|---|---:|---:|---:|
| Q for continuing minus Q for stopping | +0.026 | +0.048 | +0.037 |
| Backed-up continuation minus exact stop | -0.365 | -0.267 | -0.319 |
| Continuation Q minus its backup | +0.181 | +0.197 | +0.189 |
| Exact stop minus its Q | +0.210 | +0.119 | +0.167 |
| Stop payoff minus actual remaining undiscounted reward | +2.131 | +2.037 | +2.087 |

The first row equals the sum of the next three. Both action scores contribute. The late critic at the next state supplied the discounted continuation. This is a decision-time counterfactual. Historical training labels used older targets and may differ. The terminal reward is exact. These comparisons condition on failures with an opportunity and cluster by fit. They alone cannot establish the benefit of deploying a new policy. See the [separate depth-one intervention](README.md).

The other 32 trajectories never admitted immediate stopping. An independent backward scan with the exact remaining horizon found the last recoverable decision on all 85 failures. At that point 24 had one decision left, 40 had two, 16 had three, and five had four. For each, the chosen action had no timely successful continuation. Training bootstraps at the time limit and the actor observes no countdown. The finite-horizon scan is a diagnostic, unavailable to the acting policy.

## Intervene on the Learner

The last checkpoint, called Flat in the protocol, is Last below. Each cell is the mean paired change in test reward per episode ± one standard error over the 16 fits. CartPole rewards count survived steps. Dispatch rewards are negative completion costs. Every row after the first uses 1,024 optimizer steps.

| Comparison | Braking | CartPole | Dispatch |
|---|---:|---:|---:|
| Last minus 512 | -0.090 ± 0.048 | +42.00 ± 24.67 | +0.980 ± 0.044 |
| Freeze target minus Last | +0.104 ± 0.045 | -41.94 ± 24.62 | -0.210 ± 0.023 |
| Also freeze selector minus freeze target | +0.010 ± 0.007 | -0.01 ± 0.01 | +0.052 ± 0.015 |
| Uniform suffix minus Last | -0.141 ± 0.091 | +16.98 ± 12.14 | +0.047 ± 0.021 |
| Cosine suffix minus Last | +0.061 ± 0.045 | -36.85 ± 23.29 | -0.157 ± 0.030 |
| Softer backup minus Last | +0.015 ± 0.065 | -19.37 ± 24.57 | +0.010 ± 0.030 |
| Weight average minus Last | +0.112 ± 0.042 | -38.83 ± 24.17 | -0.195 ± 0.030 |

Freezing targets helped braking in 14 of 16 fits on the **same** priority draws and importance weights. Also freezing action selection changed much less. Thus target refresh contributes to the degradation under that replay stream. The two controlled forks depended on the original policy's feedback. The independent continuations drew from their own adaptive replay distributions.

The braking mean in-sample live-row TD RMSE fell from 0.188 to 0.168 with additional training. Positive terminal RMSE fell from 0.404 to 0.200. Negative terminal RMSE rose from 1.241 to 1.590. Better average fit on live or successful rows still permits damaging local ranking errors.

Weight averaging helped all 16 braking fits (+0.081 in A and +0.143 in B) and hurt all 16 Dispatch fits (-0.137 and -0.252). CartPole had one win, six ties, and nine losses. Keep the default unchanged. The test used eight sequential exports, an f64 running sum plus a current export, and one final f32 model load. Parameter counts are 195, 226, and 292 respectively. Additional logical parameter reads are 1,560, 1,808, and 2,336. Deployment uses one inference row per action. These counts omit backend conversion buffers and measure no wall time.

## Pay for Policy Selection

Each cell gives reward change versus Last and additional validation actions. Every validation action costs one inference row. Add 4,096 uniform collection transitions per fit. Early requires 800, 608, and 800 mean optimizer steps respectively. The other choices require 1,024.

| Rule | Braking | CartPole | Dispatch |
|---|---:|---:|---:|
| Early stop at a plateau | +0.117 / 495 | -40.92 / 695 | -0.410 / 328 |
| Select from all three checkpoints | +0.114 / 595 | +0.24 / 2,289 | 0 / 384 |
| Pick 512 or Last | +0.094 / 399 | +0.24 / 1,991 | 0 / 256 |
| Pick Last or weight average | +0.109 / 400 | +0.01 / 2,097 | -0.002 / 256 |

The last two rules each use 32 paired starts. Their paired reward differences were +0.0149 ± 0.0125, -0.24 ± 0.24, and -0.002 ± 0.002. The weight-averaged option adds little over simple checkpoint selection here. An early plateau frequently precedes improvement in CartPole and Dispatch. Keeping 512 and Last for selection is simpler when validation experience is available.

## Costs and Adverse Outcomes

A and B together ran 48 datasets, 172,032 optimizer calls, 11,010,048 draws, 196,608 collection steps, 63,754 validation steps, 633,248 test steps, and 19,503 diagnostic simulator steps. Diagnostics also read 3,333,537 residual rows and 14,755 trajectory and opportunity rows. These totals count shared experience once, include all six training continuations, and exclude pilot runs. Rebuild the summaries and all adverse fit contrasts with the [reproduction instructions](../../../../crates/bench/compare/learning/replay/README.md).
