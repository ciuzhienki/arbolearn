# When Does Another Probe Help?

Can uncertainty about an entire command guide the next call? Compare a variable allocation with a fixed allocation chosen on separate draws. Require better return and completion and check both tails before considering a change of defaults.

## Tasks and Costs

Diagnose the archived [intermediate laws](../../../../../docs/performance/generalization/transfer-budget/slippery/adaptive/shift/refit/confirm/tail/escape/filters/gap/README.md) and [severe cases](../../../../../docs/performance/generalization/transfer-budget/slippery/adaptive/shift/refit/confirm/tail/escape/filters/README.md) separately. Fix the skills to isolate the allocation question from discovery. Draw one continuous law uniformly per band and draw ID. The law stays fixed within the draw.

- CliffWalking has 37 live states and four primitives. The intended direction has probability 0.80 to 0.88 or 0.35 to 0.74. Split the rest equally across perpendicular slips. A rightward skill on the row above the cliff stops at the last column or on leaving the row, within 11 steps.
- Bridge has 18 live positions. Wait, try a safe step, or take a fast step. A safe step advances with probability one third. A fast step advances unless it falls at one of the last three positions. A skill repeats fast steps until a fall or the goal, within 18 steps. Draw the fall probability per exposed step in the ranges 0.002 to 0.02 and 0.12 to 0.45.

A step costs one. A fall costs another 99 and returns the player to reset. Reaching the goal within 64 primitive steps counts as completion, even after a fall. The goal ends the episode without further reward or cost. Use the selected stationary policy whenever a command ends. Hold true probabilities within the simulator and the separate scoring pass.

Charge eight calibration draws per primitive and state, totaling 1,184 or 432 calls, then exactly 96 or 768 further primitive calls per live state. Pair methods on the law, calibration, and streams for each root. Separate the streams for probes by command from portable sampled UCT at depth 24. Start probes only with room for their longest execution. Stop accepting evidence before starting any simulation with fewer than 24 calls left. Run and charge the entire remaining fragment, even on early success. Preserve the previous vote. Record a ledger per state and allocation.

## Probe Allocation

Count complete probes and the entire first command of each eligible simulation. With `n` observations, `k` falls, and `d = n + 2`, the posterior failure probability `p` equals `1/d²` after no falls and `(k+1)/d` otherwise. The posterior standard deviation of the rate is `s = sqrt(p(k+2)/(d+1) − p²)`. This uses equal prior weights on zero and a uniform failure rate.

1. Fix a soft probe share at zero, one quarter, one half, or three quarters. Cycle in legal order until reaching the share or until another whole command could leave fewer than 24 calls for UCT. Give the balance to UCT.
2. For [Adaptive](../../../../../docs/performance/generalization/transfer-budget/slippery/adaptive/protocol.md), use half as the soft limit. Probe the least sampled command with no falls and fewer than `cap/12 + 6` observations until none qualify. Prefer earlier commands on ties.
3. For Uncertain, simulate first and reconsider after each completed sample while at least 24 calls remain. Keep commands with `p − s` at most the smallest `p + s`. Prefer the largest `99s/√c`, using mean duration `c` or the maximum when unobserved. Probe only if this exceeds `sqrt((M2 + 99²)/((v+1)C))`. Here `v`, `C`, and `M2` count completed simulations, their primitive calls, and the sum of squared deviations of their returns about the mean. The extra squared penalty stabilizes the estimate after one rollout. This comparison of uncertainty per square root of cost is a heuristic.

## Local and Shared Decisions

Record UCT, its whole-command veto, and local posterior selection for every allocation. Keep visited commands within 0.01 of the minimum posterior risk and use the UCT vote. Fall back to the lowest posterior risk. Retain Guard, Escape, Fall, and Variation. Use the [previous restrictions](../../../../../docs/performance/generalization/transfer-budget/slippery/adaptive/shift/refit/confirm/tail/escape/filters/protocol.md), scaling global counts by calibration size. The fixed skills and stricter treatment of fragments differ from the historical study.

For each allocation pool complete first commands, probes, and calibration across roots. Use empirical finite-horizon backups at horizons 1 through 64 on observed commands. Charge one per primitive until release or the horizon. Charge 99 times posterior failure risk at release using observed failure lengths, or sampled lengths if all observations were clean. Retain empirical successors. Use the greedy decision for horizon 64. Compare Plain with Joint on identical data. Joint adds a terminal preference of 64 to the planning objective to reward reaching the goal. This explicit tradeoff can favor unsafe departures. Every reported return excludes this preference. Time both backups together.

## Selection and Inference

Commit [four independent 64-bit seed digests](../../../measurements/samples.md) (`commitments.tsv`) and source fingerprints locally before development. Hash each line of the later seed file including its newline. No external custodian holds the seeds. Use 96 development draws, 96 validation draws, and two independent blind panels of 384 draws each per band. Draw IDs start at 0, 1000, 2000, and 3000. Use separate streams keyed by seed, draw, and band. Average the two bands within a task and draw for selection. For each task, cap, and readout take the top two fixed splits on development reset return and select between them on validation reset return. Repeat for completion as a second reference. Break ties toward fewer probes. Freeze the table before opening either blind panel.

The eight primary contrasts compare Joint with Uncertain against Joint with the selected return split on reset return and completion for each task and cap. Require positive mean changes in each blind panel and positive lower bounds in the pooled two-sided normal intervals. Use paired standard errors across 768 draw means and Bonferroni family coverage of 95%. Check robustness with the corresponding percentile intervals over 4,096 paired bootstrap samples of draw IDs. Require both lower bounds to be positive. Report descriptive 95% intervals by band.

In each band and budget veto promotion if return or completion decreases in either panel, if any new expected reset return falls below −1,000, or if the mean of the lowest 5% of expected reset returns decreases. Weight the boundary draw fractionally. Require the paired bootstrap 95% lower bound for this tail difference to exceed −1 and the one-sided 95% exact upper bound with zero new severe cases to stay below 0.5%. These are additional vetoes. They do not establish safety. Keep all comparisons with the fixed splits and disclose regressions in either panel.

Report coverage of delayed falls, reset occupancy before primitive steps, the probability of never leaving reset, any fall, expected falls after the first, and success. Include uniform starts separately. Count losses beyond 1e-8, record the worst paired case, and verify every policy by independent forward propagation.
