# Can Self Transitions Change a Learned Lake Policy?

## Admission

Only the lake passed the [synchronous propagation check](../../../../../measurements/samples.md) (`../gate.tsv`). Inventory failed. The present test uses **eight development histories**, no validation panel, and no unopened trial data. It tests the opportunity to run an independent screen later. Keep the defaults.

The earlier lake pass was for synchronous updates. Updating a table in reverse state order gave a higher mean return than the repeat rule. Passing the first stage alone gives no reason to prefer a network over direct planning.

Reserve an independent 32-byte key for a possible later screen. Commit only its SHA-256 digest in `reserve.sha256`. Should a size qualify, derive its fresh history i from SHAKE256 with the byte string `holding.screen.1/`, the private key, and i as eight little-endian bytes. Take 32 bytes and reject any collision with development. The next stage would use new pairs for training, return and risk bounds, and an equal measured time comparison. This development stage stops before opening that key.

The environment is the same slippery four-by-four lake, no time limit, discount 0.99. At each of the 44 legal state and action pairs collect 64 independent outcomes from directions left of, along, and right of the requested direction with equal probability. Use the first 8 and all 64 per pair. The two nested banks cost 352 and 2,816 samples per history. Use fixed row identities and separate streams for transitions, initial weights, features, and legal action order. Never resample a small local ratio on each update.

P is exact policy iteration on each empirical model. Start with uniform action probabilities. At each improvement use the first exact maximum in the independent fixed legal order of that state. Evaluate the resulting policy under the true law from reset. Also solve the known law O. Only the evaluator has exact transition probabilities. Use one percent of the difference between optimal and uniform return as the minimum useful gain.

Before any neural fit, check the mean regret of P at each bank size. Train on that size only if its regret exceeds the minimum gain. Otherwise even O cannot improve enough to meet the primary comparison. Use all eight histories at every admitted size. Disclose this screening on the same development labels. Do not replace failures or extend the sample to improve a result.

## Neural Controls

A single hidden layer has 32 ReLU units with zero derivative at zero. Each of the 16 input coordinates identifies one square. Set the current coordinate to one and draw each other entry independently and uniformly in [−0.125, 0.125]. Use a separate scalar output for each action. Start with zero biases and uniform weights bounded by ±sqrt(6/(inputs + outputs)). Use double precision in the standalone CPU comparison. This reproduces the update rules in a small reference, without claiming production Burn timing or arithmetic.

Each step projects the 11 live states once and reuses all 44 predictions. One action loss per pair contributes equally to a detached unit Huber objective. Average the 44 gradients, then use Adam with moments 0.9 and 0.999, bias correction and epsilon 1e−5. The original reward unit is one at the goal. Use these eight targets.

- D averages the individual one-step targets before applying Huber. Greedy successor values use the current network.
- I takes the mean Huber gradient over individual outcomes of D. Use outcome counts to avoid repeated projections. Comparing D and I checks clipping before aggregation.
- H14 and H100 use current winners and their scores from a frozen model, with the same aggregation as D. Cache its 44 predictions at initialization and before steps 15, 29, and so on for H14 or 101, 201, and so on for H100. They need no redundant second projection. The full observation support makes the cache possible.
- R uses the [repeat score](../protocol.md#frozen-transition-law) from the current external continuation. Use R for a policy only.
- G is the candidate. Recover the one-step score using the maximum R at the current state. G differs from D only on actions with observed self transitions. With an unobserved departure and no rewards on any stay, R gives zero. This concerns the empirical model alone.
- D2 applies two full one-step backups to the empirical model before each detached update. This cheap alternative propagates values across different states.
- S computes optimal action values on that same empirical bank at the first update and reuses all 44 labels. Pay for the solve inside each fit. Only P serves the table directly.

Record minimum and maximum targets and the fraction of clipped residuals. Fail on invalid arithmetic or unobserved action cells. Use the fixed state menus to break all action ties. Neither a readout nor a delayed prediction contributes to the optimizer state of another fit.

## Cost and Selection

For each bank run one trajectory per setting and initialization. Use three rates 0.001, 0.004, and 0.016. Read L from the last model and U from nine uniform parameter samples after T/3 + jT/12 updates, j from 0 through 8. Sum chronologically and divide once. No ensemble predictions are needed at deployment.

Use two lengths T of 192 and 768 updates. At each bank size, select a single rate and readout for G and one each for R, D2, and S by mean exact reset return across the eight histories and both lengths. Resolve objective differences up to 1e−10 by lower rate and L first. The short and long results share a trajectory. With less than three H100 periods at the early endpoint this control is disadvantaged. Include ordinary immediate and H14 controls.

Give each conventional learner D, I, H14, and H100 the same rate and readout choices. Also record their policies at 3/4, 5/4, and 3/2 of both endpoints on the same trajectories. Keep three selections from these methods.

- F is the best conventional procedure at the two original lengths. Use all four methods, rates, and readouts.
- F+ selects among all four methods, rates, readouts, and four length multipliers, also by the mean over histories and both lengths. Keep the multiplier fixed across both endpoints. Among near ties prefer the shorter length, then D, I, H14, H100, then the lower rate, then L.
- Ft selects separately at each of the two endpoints from all F+ choices. Apply the same tie rule.

Also choose G on seven of the eight histories at a time. Use the same joint rule for both endpoints and measure the difference from P only on the history left out. Cycle through all eight exclusions. This checks sensitivity to the extra selection budget of G relative to P. It shares the original admission rule and uses overlapping training sets for selection.

Selection is independent of host timing. F+ gives the conventional procedures up to 50% more updates, with the option to stop early. At each T and bank size also require the median cost of G at T to stay at or below the median of **every** conventional method at 3T/2, each with the best fixed rate and readout for that method at the original lengths. Otherwise this budget comparison has underfunded a conventional method. This is a conservative work allowance. It does not equate realized latencies.

Measure construction of each training bank, the direct solve, optimization through each stop, optional averaging, export, and queries on all 11 live states. Rotate fit order by history. Report both cumulative research work and single deployment charges, including the different selection grids. Training uses one worker. Report machine settings, elapsed time, and memory scope. A small table only needs 11 action IDs to answer queries, so neural compression is not a justification here.

## Decision

Evaluate greedy policies by linear solution at every readout. Restrict all tuning and comparisons to these development labels. Normalize paired return differences by the known optimal minus uniform return. For each admitted bank size require all of the following.

- At 192 updates G gains more than 0.01 on average against each of P, F, F+, Ft, D2, and S. Require the same for the held-out comparisons with P. At 768 updates each difference must exceed −0.01.
- At most one of eight histories loses at least 0.05 to any of those references at either stop, including the paired exclusions. None loses more than 0.10. Count each history once.
- Both measured cost checks pass. No selected fit fails.

Report mean, paired standard error, worst difference, losses, and severe regressions. Thresholds only screen development opportunities. No significance or deployment claim may use these eight histories. A passing size calls for a separate frozen protocol with independent histories and simultaneous lower return and upper risk limits. A failed size receives no additional trials.

Verify every source row, direct policy, return, witness, and choice. Recompute a full trajectory per target at the middle rate on history zero with an independent scalar implementation. Cross-check the static labels against rational policy evaluation. Require the exported scores within 1e−7 and the same first winning actions. Restore all original observations and timing evidence separately from a new fit. Missing evidence fails historical verification.

## Numerical and Accounting Checks

Use SHAKE256 streams keyed by the committed development seeds and distinct labels for actions, features, weights, and events. Reject byte codes outside an integer multiple of the outcome count. Form each real draw from the top 53 bits of a 64-bit word. Preserve duplicate corners and terminal transitions. Form the numerator of the normalized exit denominator as the integer n + 99(n − self count), then divide by 100 n. This prevents cancellation in 1 − d. The external continuation in R has a total coefficient at most 0.99, even on rows with many self transitions.

The timed empirical solver takes the first action within 1e−12 of the maximum in double precision and checks its Bellman residual below 1e−10. The rational evaluator independently chooses the first exact winner and verifies the optimum at every state. Reject any disagreement about action identities before fitting. Neural readouts use strict double precision ordering. Paired differences within 1e−10 count as ties.

There are eight distinct histories. The two banks, stops, rates, and targets are paired within each history. Each fitted model has six rate and readout choices per target. P needs none. F has 24 fixed choices and F+ has 96. Selection on the evaluation histories can favor a tuned neural procedure against P and favor the wider conventional grids against G. No confidence claim follows from this sample reuse.

A single deployment pays for one empirical table, one solve or fit, one requested mean if present, the final projection when applicable, and 11 menu queries. Use the median total across histories. Measure components separately. Exclude shared feature and sample generation, input decoding, grid scheduling, serialization, and audit from the single deployment charge. Calculate all bank, solve, and optimizer times from distinct intervals. Report clocks for research work separately, with one bank construction per history and size within each phase. Count each conventional trajectory through 1,152 updates and each experimental trajectory through 768 once. Charge all their readouts. For I count the multiplicities of the Huber residuals, even though the worker visits each distinct outcome once. Count a copied prediction vector at initialization for each delayed learner.

The ledger includes diagnostics such as checks for finite arithmetic, target ranges, and unit Huber clipping. A near absence of clipping can make D and I agree apart from rounding. Report G relative to the planning time even when the fitted controls meet the allowance. The direct method is the main practical alternative for this finite problem.

The witness tolerance compares implementations within a run. A fresh reconstruction must separately reproduce bitwise score fingerprints. Compiler or platform arithmetic can cause this stricter check to fail. Report any timing decision change separately. Cached prediction counts for the delayed controls cover refreshes. S instead computes a single fixed vector on each fit.
