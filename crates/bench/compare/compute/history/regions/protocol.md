# Can Training Samples Choose an Average Across a Missing Region?

The [dense study](../interpolation/README.md) favored interpolated Q tables. Here the entire central half of the context range is missing. Test whether the same selector can beat strong fixed averages, fit-independent choices, local interpolation, and simple regression. Transfer the selection procedure from one source task to a second task without developing on it.

## Two Nonlinear Tasks

At context `x` in [0, 1], choose action `a` in {0, 1, 2} at stage `t` in {0, 1, 2} and condition `s` in {0, 1}. A Bernoulli outcome `y` with probability `p` becomes the next condition. Keep context constant, advance one stage, and stop after stage two. Use discount 0.95.

- **Recovery** is the source. Stress reduces unaided success to `b = (0.50 + 0.35s)/(1 + 2x²)`. Each paid retry rescues 40% of remaining failures. Use `p = 1 − (1 − b)0.6^a` and reward `y − 0.18a`. Probabilities range from 1/6 to 0.946.
- **Throughput** is the new task. Each additional unit of work multiplies availability by `1/(1+x)`. Use `p = (0.60 + 0.30s)/(1+x)^a` and reward `0.16a − 0.06[a=2] + 0.20s − (1−y)(0.25 + 0.25t)`. Probabilities range from 0.15 to 0.90.

The laws express repeated recovery attempts and load-dependent survival. Both pool information across contexts, but actions have opposite effects. Both laws are public. No development or validation fit uses Throughput. Its blind fits train from scratch on observed Throughput contexts. Only the rule and fixed control transfer.

Use five sorted training contexts. Four are 0, 1/4, 3/4, and 1. Add 1/8 or 7/8 with equal probability independently per fit. This preserves the previous sample count and balances the side with additional coverage in expectation. All methods receive the same support and samples. Withhold every context in (1/4, 3/4) from training, targets, control selection, validation, and probes. Evaluate at the 16 midpoints `(17 + 2j)/64` for `j = 0..15`. These yield 96 held-out starts per fit. No simulation can cross contexts.

Before freezing, analytic review found that four evenly spaced midpoints miss a decision boundary. At the final stage of Throughput with condition zero, action one is strictly optimal only between 1/2 and 16/29. With 16 midpoints this interval contains two starts in that condition and stage. The denser grid applies to both tasks. Results concern smooth interpolation. A localized change entirely within the gap could leave every training observation unchanged.

## Methods

Reuse the frozen [Huber learner](../learn.rs), Adam at 0.004, target copies every 28 updates, and [seven parameter averages](../average.rs). Fit 336 and 672 updates on the same stream. Each update consumes one transition per observed state and action. Read nine checkpoints at `T/3 + jT/12` for `j = 0..8` after copying. Average uniformly, exponentially with incoming fraction 0.25 or 0.5, or over the last two, three, five, or seven checkpoints in this order. Greedy neural decisions use single precision. Break exact action ties by lower index.

At each budget, fix the average with highest mean exact return on the source development fits' observed starts. Keep the first within 1e−10 of the maximum. Lock it before validation. On every fit the [existing selector](../interpolation/protocol.md) ranks greedy policies on those 30 training starts using empirical backward induction from the rewards and successor counts already observed by that budget. Prefer the fixed control within 1e−10, otherwise the first within tolerance. This tolerance applies to returns. Neural action ties require equality after rounding to single precision. No fresh draws, probabilities, or test outcomes reach the selector.

Compare the selector against five controls on each task and budget.

1. Use the development winner for both tasks.
2. Average all nine checkpoints uniformly, with no tuning.
3. Exchange chosen indices within adjacent pairs of fits in each panel and task, retaining each receiving fit's models. This preserves overall frequencies. It tests matching to the whole fit, including its support. Report changes separately when supports coincide or differ as a descriptive check.
4. Use the same pooled observations to compute empirical optimal Q by backward induction. Linearly interpolate Q between the bracketing anchors at 1/4 and 3/4.
5. Fit an unweighted quadratic by least squares to those empirical Q values at all five anchors for each stage, condition, and action. Evaluate the three polynomials at the new context. Use double precision for both table methods. Neither uses the task laws or fitted neural predictions.

Each neural comparison shares the seven averages, 210 selection rows per budget, and one forward pass per deployed state. The learner chooses actions for target construction in double precision. Selection and deployed neural decisions use single precision. Report standalone training, sampling, averaging, probing, planning, and inference costs, retained numeric bytes, and validation effort. Fixed averages can omit probes. Tables need no neural training.

Collect with two workers and write in seed order. Rotate the first neural inference timing using the layout bits above the support bit. Then time the local and quadratic baselines in that order. Charge each budget for its cumulative sample and training work.

## Panels and Reproduction

Commit four independent random 128-bit roots and the source manifest before development. Derive a stream by taking the first eight bytes of SHA-256 in little-endian order over `regions/root/panel/task/index/role`, with roles `replay`, `initial`, and `layout`. The low layout bit selects the right extra anchor when set. Check collisions within this study and against earlier history studies. Record exact seeds, versioned payload hashes, control choices, timings, hardware, and toolchain. Use an internal blind without an external custodian.

Use 64 development and 64 validation fits on Recovery. Validation reports observed-state performance without retuning or stopping. Lock the fixed indices and their digest before validation. Never score missing contexts during either panel. Then run two blind panels of 1,024 fits per task. Do not inspect outcomes or reveal the roots until both finish. The held-out law enters only offline evaluation. Replay all training tables, recompute decision rules, and check saved neural predictions directly for the first fit of each task and panel.

## Decisions

Use exact discounted policy return averaged over the 96 held-out starts. Form within-fit differences, rounding absolute changes at most 1e−10 to zero. Report mean return, optimal-action regret, pair order agreement, top-action hits, top-gap error, wins, losses, worst pairs, severe losses, and costs. Descriptively report stage-zero return, top-action ties after rounding, and the signed difference between empirical and exact training return. Reusing training samples for ranking can make the winning estimate optimistic.

For each of the 20 comparisons, use 1,024 adjacent two-fit cluster means. Split 5% family error equally between two-sided normal intervals for means and one-sided binomial limits for risks. Apply Bonferroni across 20 means and 40 risk directions. Also compute percentile intervals from 131,072 stratified bootstrap draws of clusters within panels with the same mean adjustment. Use common draws from Python `Random(9751)` and the [packed sums](../shrink/stats.py). Interval coverage for means is approximate. Assuming a cluster standard deviation of 0.006 for planning gives a normal half width of about 0.00061 and about 80% power per mean comparison at a true gain of 0.00126. The assumption is illustrative. Joint power and power after risk checks may be lower.

Use inverse empirical percentiles. For 131,072 draws with 0.000625 in each tail, the endpoints are the 82nd smallest and 82nd largest draws.

A severe loss costs at least 0.025. Report individual and pair counts. Use 2,048 independent fits for risk, except for exchange where the event is any severe loss in a pair among 1,024 pairs. This conservative gate allows at most one severe pair. Require both mean lower bounds above 0.0005, both panel means positive, and the exact risk upper limit below 1% for a useful gain. Test losses symmetrically. Practical parity requires both intervals inside ±0.0005 and both risk limits under 1%. Report unresolved results and gains blocked by risk.

Require gains over both fixed averages and exchange in all four cells to recommend neural selection across tasks. Separately require gains over both table controls everywhere to justify neural computation for this setting. A single held-out task cannot support a general default.
