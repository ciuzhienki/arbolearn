# A Shared Demand Draw for Training Actions

## Hypothesis

Can sharing the physical disturbance across a training menu improve the deployed policy at fixed simulator calls? A [rollout study](https://rlj.org/papers/yadav2026using) investigated coupling during planning. Our [earlier skill screen](../../risk/strata/README.md) compared stratified rollouts. This test changes the dependence of **training** rows and deploys an ordinary single neural model. Keep inference, parameter averaging, and the public learner unchanged.

For a fixed pre-update model and detached targets, write Yₐ for a sampled one-step target. With a common disturbance, the variance of Yₐ − Yᵦ changes from the independent value by −2 Cov(Yₐ, Yᵦ). Correct marginals leave the expected sum of per-row gradients unchanged. This statement applies to fresh independent menus and to fresh common disturbances. It covers half-square and Huber losses. It does not extend to expectations after a nonlinear Adam update. Within a permuted block, past observations can predict the remaining disturbances.

Common draws can harm a decision. Consider a last sale with equally likely demand one and two, unit revenue per sale, and unit penalty per unmet request. Stock levels one and two give revenues net of penalties (1, 0) and (1, 2). Constant action costs leave the variance unchanged. Sharing raises the gap variance from 0.5 to 1 before scaling. With enough supply in both actions and zero penalties, the same variance falls from 0.5 to zero. Include both tests. Also integrate all three action pairs at each of the eight terminal states under the actual laws. Use no evaluation probabilities to adapt the sampler or training.

## Stock and Demand

There are four periods t from zero, stock s from zero through three, and a low or high demand signal. Every order a in {0, 1, 2} is legal. Demand d ranges from zero through three. Uniform integer tickets from 0 to 127 move to the next demand level on reaching each of three thresholds. Use (18, 65, 105) for low and (7, 35, 78) for high. Sell the minimum of stock plus order and demand. Carry at most three unsold items. Next period the signal is high exactly when d is at least two.

Charge half a unit per ordered item. Before the last period, charge one eighth per unsold item, including spoilage. Each sale earns one unit. The shop has no shortage penalty. The clinic pays one unit per unmet request. Divide the net by four and discount by 0.95. Terminal excess has no salvage value. The two reward conditions share a transition law. They are two settings of **one new task family**.

Evaluate exact discounted policy return from a uniform initial stock and signal at period zero. Also test a shift to higher demand by lowering every threshold by six. This is a change in evaluation dynamics only. Training covers all 32 states. Use first maxima, 0-based ascending state index 8t + 2s + signal, and inputs (2t/3 − 1, 2s/3 − 1, 2 signal − 1).

## Equal Observation Counts

Each pass pays for all 96 state-action calls even when three use the same ticket. Evaluate the nested prefixes of 32 and 256 passes, with 3,072 and 24,576 calls per fit. Generate independent streams per state, history, and condition. Use blocks of 16 passes and rotate the anchor action by history. Compare the following schedules.

- I draws fresh tickets independently per action.
- C gives every action the anchor's fresh I ticket in that pass.
- S uses the exact block of C tickets. Keep the anchor order and shuffle independently for the other actions.
- B takes one ticket uniformly in each of 16 strata of width eight, then shuffles the block once. Share that order across actions.
- F takes the exact B block. Preserve its anchor order and shuffle independently for the other actions.

Every schedule gives each action the same number of calls and the same marginal law per position. C and S share the complete multiset in **every** state, action, and block. B and F share another such multiset. Verify equality of sorted tickets, cumulative transition counts, and empirical planner outputs for those pairs. At fixed model settings the comparison within each pair changes only the order and dependence. Using S instead of I shares the block multiset and can make future tickets predictable from other actions. C versus S isolates the order within this design, including its effect on conditional sampling. For fixed targets under fresh random blocks, S retains 1/16 of the contemporaneous covariance of C. The two actions point to the same original position with probability 1/16. B and F reduce marginal count noise. I and C can have different realized frequencies away from the anchor. Their difference estimates the total effect of coupling, including those frequency changes. A physical implementation of C needs one ticket per menu. Block schedules need temporary storage. No procedure learns hidden demand thresholds or accesses a future outcome.

## Training and Selection

Use the [227-parameter model](../tangent/model.rs) and [Adam update](../tangent/optimizer.rs) in f64. Train once per pass on all 96 rows. One history supplies the common initialization and ticket sources. Preserve optimizer moments, target cache, and online and averaged weights separately. Fixed target period one uses current predictions. Period 14 refreshes after each 14th update and evaluates the online greedy action from the cached scores. Keep the post-update running mean independent of training.

Use eight development histories per condition. Search the same 16 fits per schedule over half-square or unit Huber, rates 0.004, 0.008, 0.016, and 0.032, and target periods one and 14. Score last and mean weights at both stops. Each development history supplies one independent empirical evaluation table with 64 fresh observations per state-action pair shared across schedules and settings. Evaluate its policy return at the eight initial states. Average both dates and histories. Break ties within 1e−10 of the maximum by square before Huber, shorter period, smaller rate, and last before mean. Freeze the results before generating the screen.

- G uses the best **mean** setting from I for every schedule. This tests the effect of sampling under one common configuration and favors I in selection.
- X uses the best mean setting from C for every schedule as a symmetric sensitivity check.
- A selects among all 32 choices separately for each schedule at the same tuning budget.
- P uses the observed rewards and successor counts to solve the empirical four-period problem backward. This strong table assumes access to the complete finite support and known stage order.

Use 48 independent screening histories per condition. Never refit shared configurations. Time generation, fit, mean maintenance, export, and 32-state queries. Charge both mean maintenance and export to the mean readout. A standalone last model pays neither, even though the measurement fit records both. Include planner construction and tuning work separately. Report logical calls per schedule, unique training and tuning histories, actual fits, worker CPU and wall time, and archive verification work. Use one worker per condition. Do not time the same fits again.

## Decision

One history is the statistical unit. Compute the paired difference at each stop. A severe loss is a fall of at least 0.025 at either stop. Count the union over dates. Report each mean, standard error, worst difference, wins, ties, losses, and severe counts in both directions. Count differences within 1e−10 of zero as ties.

For each condition and stop, test C against I under G and again under A. Give a one-sided exact binomial sign test among non-tied histories with threshold 0.05/8. The null is no greater than half wins among discordant histories. Give separate approximate lower mean bounds with the same correction, using the normal quantile and paired standard error. Keep the conservative rule that a zero sample variance never establishes a positive lower bound. These are two assessments of the same eight cells. The sign test addresses directional consistency. The mean bounds are approximate, especially with few discordant histories.

For a condition to advance, require all four comparisons to clear the corrected sign test, achieve a mean of at least 0.0005, and have a positive lower mean bound. Both G and A may have at most two severe histories per condition. Report one-sided exact binomial upper bounds on the four union risks with error probability 0.05/4 per bound. Also require tuned C to lose at most 0.001 on average at each stop to tuned F with at most two severe histories across dates. Tuned C must cost at most 1.20 times tuned I at each stop, using median generation plus training and export.

Treat S versus I, C versus S, and B versus F as mechanism checks. A C advantage over I can arise entirely from frequencies shared within blocks. Do not claim an order benefit on that basis. Report the results under X, changed dynamics, development score minus screening score, and the empirical planner as descriptive checks. Selection uses only eight histories. The development difference mixes optimism, label noise, and finite sample variation.

Passing justifies a fresh study only for that condition. If both fail, stop before validation and blind tests. With 48 discordant histories at least 34 wins are needed for each sign test. Ties reduce effective sample size. A small or uncertain effect can fail the gate. Formal deployment would require independent task families, held-out support, stronger tail evidence, and confirmation at matched time.

## Independent Checks

Commit streams, code, and a worker digest before collection. Independently regenerate every ticket stream and planner with Python. Check both stop readouts against scalar Adam replay on the first screening history of each condition and schedule. Include both shared controls and any distinct selected fit. Require maximum absolute forecast error at most 1e−7 and identical greedy actions. Stop on a numerical anomaly, missing data, or a mismatched witness. Keep raw files outside Git.
