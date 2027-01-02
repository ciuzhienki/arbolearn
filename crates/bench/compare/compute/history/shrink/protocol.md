# Should a Learner Depart From Uniform Averaging?

The [previous comparison](../README.md) found that a uniform average beat a single checkpoint. Its observed advantage over a tuned fixed average was much smaller. Use fresh streams to test that harder comparison. Ask whether fresh sampled evidence from the same trajectory can guide a single-pass blend of both averages.

## Freeze and Pairing

Keep the [same tasks](../protocol.md), even training contexts, held-out interpolation states, stage weights, target copies, nine checkpoints, and nested budgets of 336 and 672 updates. Train Huber Double DQN only. Use a separate 128-bit local random root for each panel. Generate independent replay and initialization seeds from the first eight bytes of SHA-256 over `root/task/pair/role` in little-endian order. Commit to the roots and freeze the source and protocol before training.

Use 128 fresh development and 128 validation pairs per source task. Lock all choices after development. Validation is descriptive. Service contributes no tuning observations. Its behavior is known from the previous experiment. The two final panels of 2,048 new pairs per task hold out seeds only. Inspect only status, timing, and checksums until both panels finish. Reveal the roots then. This internal procedure has no external custodian.

## Competing Readouts

- `uniform` takes the running mean of the nine parameter vectors.
- `fixed` uses the [previous development winner](../../../../measurements/samples.md) (`../selected.tsv`) among all fixed Huber readouts. This is the mean of the last seven snapshots for Dispatch at 336 updates and an exponential average with new weight 0.25 elsewhere.
- `blend` mixes both vectors with a constant fixed fraction. Try 0 through 1 in steps of 0.05 and the mean adaptive fraction from development. Maximize development return on the training contexts within task and budget. Prefer the smaller fraction on ties. To tune Service use both source tasks with equal weight and the Service fixed rule. Compute an additional exponential average on Dispatch at 336 updates for this purpose. Share probes across both rules.
- `shrink` estimates the fixed fraction from the evidence described below. At the endpoint form a single parameter vector by convex combination. Keep all weights separate from the optimizer and target.

Every readout receives the same transitions, training updates, and nine probes over 30 training states. No new validation samples, held-out states, or true probabilities enter adaptation. Maintain two streaming parameter vectors. As proxies for their decisions, maintain the corresponding running averages of the already observed Q scores. Break ties in favor of lower action indices. Measure disagreement with the actual averaged models offline. A proxy cannot in general reproduce an average in parameter space.

## Evidence before Each Update

After checkpoint 2 through 8, freeze both proxy decisions and the latest single checkpoint scores until the next checkpoint. Exclude the interval after the first checkpoint, when the readouts coincide. For the late average start after checkpoint 3 because it has no earlier observations. This gives six intervals for that rule and seven elsewhere. There is no evidence after the ninth checkpoint. Look up continuations in the stored 30-row probe without extra forward passes. At every subsequent sweep in the interval, score the frozen pair on the new sample for each action **before** training on it. For each action use its sampled reward plus 0.95 times the largest frozen single-checkpoint Q at the sampled successor. Omit the continuation on the last stage. Subtract the value of the uniform proxy's action from the value of the fixed proxy's action at each state, then average these 30 differences. Equal actions yield exactly zero. The same sample can later enter training and a longer budget. It cannot change the predictions that scored it.

Let `b_j` denote the `k` interval means, `L = T/12` the interval length, and `s_j²` the sample variance of the sweep differences in interval `j`. Set `m = mean(b)` and `h_j = b_j - m`. Estimate uncertainty in the mean from three quantities.

- Across intervals use `v0 = sum(h_j²) / (k(k−1))`.
- Add one lag with triangular weight one half to obtain `v1 = v0 + sum(h_j h_(j-1)) / (k(k−1))` over adjacent pairs. Counting both directions cancels the half weight. Multiplying the conventional denominator-`k²` estimate by `k/(k−1)` retains the same degrees of freedom adjustment as the first estimate.
- Within intervals use `vs = sum(s_j²) / (k² L)`.

Use `v = max(v0, v1, vs)`. The fixed fraction is zero when `m <= 0` and `m² / (m² + v)` otherwise. Also score a diagnostic using `v0` alone. The maximum guards against some positive dependence and underestimated sampling noise. These short dependent histories do not provide calibrated uncertainty. The score predicts a one-step advantage with a common continuation. It need not match the return of a deployed policy.

Compare `m` with the realized advantage of the final fixed model over uniform on interpolation states. Report sign agreement, errors, and empirical coverage of `m ± 1.96 sqrt(v)` as diagnostics. Also use the mean adaptive fraction from development directly and exchange fractions across adjacent blind seeds within panel. Treat exchanged pairs as clusters for descriptive errors. These tests check whether the history of a specific fit helps.

## Inference

Use exact discounted return over all 24 interpolation starts. Within each task and budget use six contrasts. Compare uniform to fixed, blend to both endpoints, and shrink to both endpoints and blend. Pool 4,096 paired differences per contrast. Allocate 0.025 family error to two-sided normal intervals over 36 contrasts. Allocate another 0.025 to one-sided exact binomial upper bounds for severe declines in either direction across 72 tails. Apply Bonferroni corrections within each family. Count absolute changes within 1e-10 as ties. A decline of at least 0.025 is severe.

For a robustness check draw 65,536 bootstrap samples of 2,048 individual pairs with replacement within each panel. Use percentile intervals at the same mean error allocation. Use a common sequence of sampled indices from Python's `Random(6170)` across contrasts. Only marginal intervals enter the decision. To sum simultaneously, round the three differences from fixed to multiples of `2^-42`, add 16, and store each in its own 64-bit field. Check for overflow. Quantization changes any contrast by less than 3e-13. Compare against direct paired sampling in tests.

A useful gain must exceed 0.0005, one fiftieth of a severe decline. Require both mean interval lower endpoints above this threshold, positive means in both panels, and a forward severe upper bound below 1%. Test a useful loss symmetrically. If both intervals are inside ±0.0005 and both severe bounds pass, report practical parity here. An upper endpoint below 0.0005 in both intervals rules out a useful gain at this precision. Retain inconclusive estimates and risk failures. Report each panel. To recommend a method require useful gains over each simpler candidate in every cell. The previous paired standard deviations of 0.0030 to 0.0048 imply roughly 80% marginal power to detect an effect 0.00020 to 0.00032 above the threshold in a normal test. Joint power is lower.

Report descriptive returns, optimal hits, pair agreement, regret, gap error, wins, losses, severe losses, and worst changes. Separate training contexts, interpolation, extrapolation, shifted dynamics, and direct transfer to Service. Report learned fractions, sensitivity to variance, model calls, draws, memory, collection time, and failures. Both budgets share one trajectory.
