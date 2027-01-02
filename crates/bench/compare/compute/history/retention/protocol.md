# Retaining Transition History Under Unknown Changes

## Claim and Limits

The [development screen](../memory/protocol.md) found a gain mainly under stable conditions. Confirm whether predictive weighting beats the best fixed memory chosen on the same balanced mixture of stable and changed environments. A method must also avoid unacceptable average losses or frequent serious regressions in any of three environments. The asynchronous condition can veto advancement. Passing would justify wider testing on repeated observations. These tasks, states, and change magnitudes appeared in development. Only the new draws, including the timing and masks, are independent. This experiment cannot establish transfer to new states or tasks.

## Paired Environments

Use the original 30 starts from Dispatch and Reserve, all three actions or the earlier fixed mask with two visible actions per state, and 336 and 672 updates of the same trajectory. Each visible action at each state supplies one new transition per update. Evaluate all legal actions, including those hidden during training. Share the mask, initialization, and indexed transition tickets across environments, budgets, and methods within a seed.

- Stable (S) leaves the original probability p unchanged.
- Synchronous (J) replaces p by 0.6p + 0.2 from a common update J drawn uniformly from 169 through 300 inclusive.
- Asynchronous (L) draws five independent change times with the same distribution, one per context x. Each change affects both states, every stage, and every action in that context.

Conditional rewards stay fixed. The shift amplitude is 0.4(0.5 − p). J and L have the same observation counts, expected number of changed labels, and marginal change windows per context. L spreads evidence over updates. The realized number of changed labels can differ. Report the changed fraction by environment and budget, the spread of change times, and the short-memory weight before the first change, 28 observations later, and at both endpoints. Use J for the diagnostic clock on S. On L report how many contexts have changed by the first change plus 27 updates and the lag to the last change. This diagnostic point can still include unchanged contexts, unlike J. All contexts have changed by update 336 in J and L. This tests the transition period during learning. It cannot test mixed regimes at deployment, permanent local changes, or an isolated change in terminal rewards.

## Models and Selection

Use the [screen's rules](../memory/protocol.md) unchanged. Recompute historical labels with the current Double Q greedy action and cached target values at every update. Keep unit Huber, Adam, and the target copy after every 28 updates. No method sees the regime, transition probabilities, or change times. K alone needs a regime identifier to choose among its fixed configurations at deployment.

- F selects jointly from eight half-lives (4, 8, 16, 32, 64, 128, 256, and infinity) and eight readouts.
- C uses the cumulative empirical objective and tunes only its readout.
- A weights the eight histories using predictive evidence from visible binary successors through the preceding update. Evaluate the likelihood using counts through the preceding update, before decaying them. Then decay the sufficient statistics and add the current observation to form each label. The mixed weights feed both the next label and the next likelihood update.
- M averages the same eight histories equally and skips likelihood calculations. It has the same transition, table, and model counts as A. Charge the extra arithmetic in A separately.
- K uses F's full grid separately for S, J, and L. It provides a reference with extra context.

Readouts are the final checkpoint followed by uniform parameter averaging, EMA at 0.25 and 0.5, and uniform averages of the final 2, 3, 5, and 7 checkpoints out of nine at T/3 + jT/12 for j from 0 through 8. Use one network per decision. Choose the lowest action index on exact f32 ties. Score by exact discounted return under the endpoint law from each of 30 equally weighted starts.

F selects among 64 configurations and the other three among eight. More choices can increase development error. A maintains eight tables and performs extra likelihood calculations. The comparison controls observations and network calls. Tune F, C, A, and M independently for each task, coverage, and budget on the equally weighted S and J development returns. Tune K on the corresponding single environment. Prefer the shortest half-life then earliest readout listed within 1e−10 of the best mean. No L results feed the primary choices. Use the frozen S and J selections on L. As a diagnostic, compare A with M at A's readout to separate readout choice from evidence.

## Panels and Collection

Commit fresh roots in [the seed list](../../../../measurements/samples.md) (`seeds.tsv`) and [its digest](commitment.sha256) before development. For each panel, task, and zero-based index derive the first eight bytes of SHA-256 over ASCII `retention/root/panel/task/index/role` as a little-endian integer. Roles are `replay`, `initial`, `mask`, `switch`, and `local`. Use the upper 53 bits of the indexed generator divided by 2^53, so U stays below one. Compute each change time as 169 + floor(132 U) with indexed draw zero of the switch stream or draws zero through four of the local stream.

Use 128 development seeds per task and freeze all selections. Use 32 independent validation seeds per task only to check complete records, masks, clocks, exact return calculations, and evidence. Stop on disagreement, invalid arithmetic, or source drift. Never change thresholds based on validation values. Then open independent panels a and b in order, each with 512 seeds per task. Do not inspect panel effects or stop for an outcome between a and b. Combine the panels equally and also report each separately.

Generate all eight readouts at both budgets for every requested memory and use only frozen selections. Reuse each fit across readouts, budgets, and duplicate requests. Report development, validation, blind collection, and verification costs separately. Charge every transition, update, target refresh, readout, and evaluation. Include observed stage times, shared costs, and storage relative to a fixed rule. All 30 states supply immediate rewards, including the 10 states without successors. Only 20 states supply successor evidence. The target cache evaluates the 20 states reachable at later stages, a different subset. Stage timers count training, parameter averaging, and network evaluation. Reading the parameters and choosing an action count in the full workflow timer. Full file hashes cover timing bytes, while deterministic payload hashes omit them. Timing has no effect on selection or advancement.

## Primary Family

For each task and seed average paired return differences over the two budgets and two coverage levels. For the primary mixture also average S and J equally. Keep all correlated conditions within the seed. Average the two fixed task strata equally. Combine the two independent within-task sample variances of seed means divided by 1,024, then divide by four for the overall variance. Use the normal approximation for the paired mean lower limits. Report panel, task, coverage, and budget breakdowns descriptively. Rare outliers may compromise the normal approximation. As a sensitivity check, resample the 1,024 seed clusters with replacement within each task for 4,096 replicates, using shared indices across contrasts and successive ten-bit draws from Python with `Random(1701)` in task order. Report the empirical lower quantile at the same tail probability with rank rounded up. The bootstrap cannot recover unseen tails and has no effect on the gates.

Apply one-sided Bonferroni correction at 0.05/11 to all five mean lower limits and six exact risk upper limits. The normal critical value is about 2.609. Require every limit to pass its strict bound.

- The mixed A − F lower limit must exceed 0.0005. The mixed A − M lower limit must exceed zero.
- Each of the S, J, and L lower limits for A − F must exceed −0.001.
- For each task and environment, flag the seed if **any** of its four A − F outcomes loses at least 0.025, allowing 1e−10 for rounding. Require each one-sided exact binomial upper limit to be below 1%. Treat the task strata separately so that one task cannot conceal harm in the other.

The margins use the screen's absolute return scale. A stable gain cannot excuse a large loss after a change. The gate compares policies selected on a single independent development set and is conditional on these choices. The approximate mean limits and the six risk limits make no independence assumption across contrasts. Report declines beyond 1e−10, worst losses, severe counts, and reverse severe gains. Keep risks per outcome separate from the primary risk per seed.

The screen's mixed A − F standard error of 0.000363 at 32 seeds per task projects to 0.000064. Doubling that estimate gives about 80% marginal power for a true improvement near 0.00094 against the 0.0005 margin. This is a planning estimate for one comparison. At 1,024 seeds per task each risk limit passes with at most two flagged seeds. The corrected upper bounds at two and three flags are about 0.914% and 1.080%. For scale, if the true risk in each task and environment is 0.2%, the binomial probability of at most two flags is about 66%. If these six risks were independent, the chance of passing all six would be about 8%. The actual risks share seeds. There is no reliable estimate of joint power or assurance of success on L. Any failed gate stops advancement. No further tuning, additional panels, or changes to defaults follow from this protocol.
