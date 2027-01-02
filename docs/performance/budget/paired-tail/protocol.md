# Can a paired comparison stop before the trajectories finish?

## Design fixed before collecting the panels

Use every fit in 9730000 through 9730255 and 9731000 through 9731255 for FrozenLake, slippery CliffWalking and Contracts. The first pilot, task defaults, two disjoint 16-observation streams and fitted priors are unchanged from the chance comparison. Compile centered rewards with A dynamics, B critic and the pooled AB prior. Freeze both complete recommended policies, S from eight visits and L from 128. Each budget runs a separate adaptive schedule. Report search model work for both. The observed reversal on 9400/9401 motivated this experiment and excludes those data here.

## Fresh trajectories

When S and L are equal, keep S and skip all validation for every method. Otherwise freeze 16 paired trajectories with one independent stream per fit, task and pair. The validation seed uses high bits 0xf171, task IDs 1, 2, 3 in bits 40 through 47, the 32-bit fit seed in bits 8 through 39, and pair IDs starting at zero in the low byte. The runner alone samples from the true simulator. Each pair shares transition and payment draws between policies. A new transition seed and payment draw are taken for every time index before sampling either side. On Contracts, sample a binary payment at the true rate of the current arm. One-step rates never enter the validation decision.

A fixed horizon of 512 transitions and effective discount 0.9 times the task continuation apply. Use each observed reward up to and including a terminal transition, without a bootstrap at a terminal, a zero discount or the end of the fixed horizon. An earlier external truncation with positive continuation is an error. Compare frozen policies by the exact mean of their binary64 per-pair differences rounded once. Each path uses reverse fused multiply-add backup from zero. A strict positive mean replaces S with L.

## Stop only with enough information or at the hard cap

The external budget is 2560 true transitions. This equals two times 128 pairs times ten expected steps under the previous geometric clock. It is a hard spending limit here and gives no wall-time guarantee. Each common-prefix step costs one simulator call. After the first differing action charge each live side separately even upon reconvergence. In each round advance every active pair once in ID order. Never start half a paired step. If the next step cannot be paid for, inspect the current histories and stop. This leaves at most one unused call on exhaustion.

Check at powers of two completed rounds and at exhaustion or completion. Take payoff ranges from the task definitions, including zero for terminal padding. Use [0,1] for Lake and Contracts and [−100,0] for Cliff. Bound each live remainder by backing up these endpoints for exactly the remaining number of allowed steps at discount 0.9. Back up completed edges with outward rounding. Use the direct rounded score on a completed side. This covers every possible completed binary64 return under the given bounds. Round the differences of opposite endpoints and use the same monotone exact input summation as for the final comparison. If the lower bound is positive, choose L. If the upper bound is nonpositive keep S. An unresolved comparison at the spending limit keeps S.

Only the **chosen sign on this finite validation sample** is certified before the cap. Require all settled decisions to agree with the complete 16 pairs, including an exact tie. Every accepted promotion must pass the complete check. Unresolved cases may miss promotions. No population-level safety guarantee follows. Count checks, branch observations, outward backups and actual transitions. The deterministic tail table costs two outward updates per horizon step to construct and is reusable across fits.

## Controls and reporting

* Keep S or always play L, without verification.
* Point uses precisely the same validation steps as the bounded comparison. Substitute zero for the unfinished tails at that stopping point and switch on positive mean. This checks the effect of abstaining under uncertainty. Charge both the check schedule because Point reuses its stopping point.
* Two completes the first two pairs. It always fits within the same upper limit at 2048 calls even without prefix sharing. Record its actual cost independently.
* Full finishes the entire 16-pair sample **after** recording the decision. It uses the same random draws. Its extra cost serves only the audit. Charge it for every call from the beginning.

Freeze the choices before evaluating either policy from reset under the task's exact transition law for 512 steps. Report mean discounted return, signed gain against S, downside against S, missed positive gains and simulator calls per fit. Count losses below −1e−9 and missed improvements above 1e−9 without clipping small differences from means. Compare policies within each of the 256 fits of each task and panel, including identical policies. Compute sample standard errors across fits. Neither individual steps nor the validation paths within a fit are treated as independent fit replicates. Report all failures and extrema. Compare the equal-work decision difference to Point separately from the savings against Full and the bounded-cost comparison to Two. A method that merely avoids switching can be dominated by S. The experiment is diagnostic and selects no new default.
