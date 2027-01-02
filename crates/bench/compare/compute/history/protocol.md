# Can Training History Choose Its Own Weights?

The [earlier study](../../training/quality/refresh/decisions/selection/size/protocol.md) held out seeds. Even the correction study fitted its original learner on every state. Here the primary endpoint is greedy policy return on interpolation states absent from the learner, the target, and all probes. Test whether adaptive averaging or reliable ranking beats tuned fixed controls. Retest uniform averaging against a tuned checkpoint.

## Tasks and Splits

In these synthetic Markov tasks, a state has context `x`, stage `t` from 0 to 2, and condition `s` in 0 or 1. Choose action `a` from 0, 1, or 2. A Bernoulli draw `y` with probability `p` gives reward `r`, sets the next condition to `y`, and preserves context. Advance one stage. Stage 2 ends the episode. Discount by 0.95.

| Task | Probability | Reward |
|---|---|---|
| Dispatch | `0.35 + 0.20s - 0.25x + (0.09 + 0.16x)a` | `(1 + 0.15t)y - 0.08a² - 0.06a - 0.08(1-s)` |
| Reserve | `0.80 - 0.18x + 0.12s - (0.06 + 0.22x)a` | `(0.14 + 0.055x)a - 0.03a(a-1) + 0.38s - (1-y)(0.25 + 0.25t)` |
| Service | `0.19 + 0.44s - 0.12x + (0.28 - 0.10s)[a>0] + (0.26 - 0.15s)[a=2]` | `(0.6 + 0.4x)y - [0, 0.19, 0.44][a] + 0.12s - 0.10t` |

Before freezing, we checked probability bounds and optimal action coverage. We changed Reserve rewards because every state in the draft had the same optimal action. The final probabilities range from 0.02125 to 0.93125 across all contexts.

Train only on the five multiples of 1/4 from 0 through 1. Evaluate each split separately.

- Fresh seeds reuse these 30 states and the original law.
- Interpolation uses the four odd multiples of 1/8 between 0 and 1. Extrapolation uses −1/16 and 17/16. No update, backup, selection, or averaging probe may use either split.
- Unseen dynamics evaluate the frozen policy on training contexts with probability `0.65p + 0.10`.
- Service contributes no development or validation observations. For direct transfer, apply policies from both other tasks to Service at training contexts without fitting there. Separately fit Service on blind seeds to test whether the selection rule transfers. Only this second test enters the primary comparisons.

## Freeze and Budgets

Use 32 development and 32 validation seed pairs per source task. Freeze the protocol, source digests, and commitment to four local 128-bit random roots before development. For each panel derive independent replay and initialization seeds by taking the first eight bytes of SHA-256 over `root/task/pair/role` in little-endian order. See [the decoder](records.py) for the exact strings. Lock the selected controls before validation. Validation is descriptive, with no retuning or stopping. Inspect only status, timing, and checksums until both blind panels of 64 pairs per task finish. Reveal the roots after collection. There is no independent custodian.

Each pair shares initialization and sampled transitions across all losses. Use a standalone CPU Double DQN with 32 rectified units and Adam at 0.004. Every update samples one transition per training state and action. Copy the target after every 28 updates. Read nine checkpoints per budget `T` at `T/3 + jT/12` for `j = 0..8`. Budgets 336 and 672 share the same fit. Every read follows a copy and uses one common probe on all training states. Output and probe scores round once to single precision. All methods run to budget, even if a selected checkpoint would permit stopping earlier.

## Losses and Readouts

Use the [previous objectives](../../training/quality/refresh/decisions/protocol.md) for Huber, centered Huber, and Huber plus ranking. Before the final stage the label is reward plus 0.95 times the frozen value of the next action chosen online. Stop gradients through labels. Scale the ranking term by 0, 0.25, 0.5, or 1. Zero reuses Huber. Reliable ranking multiplies the unit ranking term per pair by `mean² / (mean² + variance)` from earlier sampled label differences since the latest target copy. Use sample variance and zero weight before two observations or at zero denominator. A diagnostic starts at one for those first two observations. These rules use no true probability or evaluator label.

- Keep each checkpoint, including the final one. Average all nine parameter vectors uniformly, or use exponential moving averages with new weight 0.25 or 0.5 after the first snapshot. For stochastic weight averaging use the last two, three, five, or seven snapshots at the constant nominal learning rate.
- For a stable window, measure the fraction of training action pairs that changed order since the last probe. Start a new uniform average at the current snapshot if that fraction exceeds the mean over previous comparisons. Keep both of the first two. Record each window length.
- For confidence weighting, use the current top pair at each training state. Compute `gap² / (gap² + variance)` using the sample variance of that pair's signed gap across earlier probes. Average across states. Use one for the first two probes and zero at zero denominator thereafter. Diagnostics start at 0.5 instead, or add the squared difference from the previous mean gap to the denominator to penalize sudden shifts.
- Average the nine Q predictions as a separate nine-pass reference. Break ties by lower action index. Keep inference parameters separate from Adam, online parameters, and the target.

Within task and budget select a Huber checkpoint, a fixed Huber readout, and a joint ranking scale and fixed readout by highest mean development return. Prefer lower ranking scale, then later checkpoints, uniform, exponential in ascending order, and late averages in ascending order. For Service use the equally weighted mean of both development tasks.

## Decisions and Costs

Compute exact discounted return by dynamic programming over both outcomes, averaging uniformly over eligible starts. Within task and budget compare uniform Huber to the selected Huber checkpoint, each adaptive Huber average to the selected fixed Huber readout, and reliable ranking to the selected ranking scale at its selected readout.

Pool 128 paired interpolation differences per comparison. Use approximate two-sided normal intervals and paired percentile bootstrap intervals with Bonferroni adjustment across 24 comparisons at family error 5%. Use 32,768 bootstrap samples per contrast and fixed analysis seeds in [the reviewer](review.py). Require positive lower bounds and both panel means positive. Count differences within 1e-10 of zero as ties. Define a severe regression as mean return change at most −0.025. Also require a one-sided exact binomial upper bound below 5% at error 0.05/24. Neither interval protects against all unobserved losses. Require all six task and budget cells to pass before considering a default. Shared budgets are dependent.

Report all other results descriptively. Include optimal-action regret, hits, hits within 0.005, pair agreement excluding true ties and giving prediction ties half credit, absolute top-two gap error, losses, worst decline, and Huber loss over the last 112 updates. For Huber on interpolation states, swap normalized adaptive weights across adjacent seeds within panel or replace them with the development mean schedule. Treat adjacent pairs as clusters for the swap. Count sampled transitions, network evaluations, inference passes, memory, and elapsed collection time. Check recovery inside a target period at update 299 for the first seed of each panel and task.
