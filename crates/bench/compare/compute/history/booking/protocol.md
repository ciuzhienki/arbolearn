# When Remaining Capacity Is Enough

## Question

Can the value after an action replace a learned action-value network on a booking problem? The [demand experiment](../shock/README.md) varied the order of observations. Here the question is which transitions can share a continuation. [Earlier regression](../backward/README.md) fitted a separate value function per period. This study tests when a single conditional average suffices and where the necessary support or structural assumptions fail.

[Exogenous dynamics](https://arxiv.org/abs/2409.14557) can make experience reusable across actions. A [recent analysis](https://arxiv.org/abs/2601.20694) also studies linear approximation under exogenous inputs. We include a simpler time-only estimator where that assumption holds. In the [airline example](https://github.com/cornell-orie/ORSuite/blob/main/or_suite/envs/airline_revenue_management/airline_env.py) an offer set is chosen before arrival. This task observes a continuous bid before deciding. The state and timing differ from storage dispatch.

## Eight Offers

There are eight dates t from zero and up to four open slots b. The agent sees a bid x. Rejecting earns zero and leaves z = b slots. Accepting earns x/4 and leaves z = b − 1. An agent with no open slot must reject. Use no discount or terminal bonus. The last offer is accepted if possible. The total payoff lies in [0, 1].

A low bid is uniform on [0, 0.5) and a high bid on [0.5, 1). Its band j is zero or one. Start uniformly over capacities one through four and the two bands, with a uniform bid within the initial band. Given (t, z, j) with t below seven and z positive, draw the next band with probability of high equal to

`(32 + 4 ((t mod 3) − 1) + f sign(2z − 5) + h (2j − 1)) / 64`.

Then draw the next bid uniformly within its band. Use the first coefficient for f and the second for h. Examine the following **four laws in one family**. Only the simulator, the direct solver, and the evaluator know the probabilities.

| Law | Capacity Coefficient | Band Coefficient | Information Needed |
| --- | ---: | ---: | --- |
| External | 0 | 0 | Date |
| Feedback | 12 | 0 | Date and remaining capacity |
| Weak | 12 | 4 | Also the current band |
| Strong | 12 | 14 | Also the current band |

A learner can derive z from an action, and j from a price. It never sees a hidden probability. A deterministic action cost belongs on the incoming edge. If the law of the next offer depends only on (t, z), all paths to z have the same continuation. If the bid persists, that conditional equality can fail. Consider one slot, two periods, and equiprobable first bids 0.4 and 0.6 with next bids exactly zero and one, respectively. An unscaled common continuation of 0.5 makes the wrong decision in both cases, losing 0.4 each time. In the scaled convention the continuation is 0.125 and the loss is 0.1. Include both scales as a test.

## Matched Observation Banks

A generative training log provides next bids for specified source rows. One pass contains a draw for every (t, z, j), with seven nonterminal dates, four positive capacities after an action, and two current bands. Use nested budgets of 4 and 32 passes. Each full history costs 224 and 1,792 draws through those dates. A draw uses one uniform ticket for the next band and one for the bid inside it. Never draw for an absorbing state. Keep histories and random streams disjoint between laws and panels.

- Complete logs alternate rejection from b = z with acceptance from b = z + 1 when z < 4. For z = 4 only rejection is possible. A repeated action is charged each time.
- Withheld actions assign the same observations to just one of the available incoming paths per cell. Keep the path with parity (t + z + j) modulo two, with zero for rejection. Always use rejection at z = 4. This reassignment is valid by the simulator's conditional law even under Strong. No new samples or training are needed for learners using (t, z, j). Report direct cell coverage and all policies that remain defined. Verify the invariance on each bank. This is a representation check. Reassigning rows cannot establish robustness to new behavior policies.
- A capacity gap removes every observation of z = 2, leaving 168 and 1,344 calls. Filter the common bank. Do not give those observations to any fitted method. Count the omitted rows and report partial coverage even when a score cannot be computed.

Only the known horizon and zero remaining slots have zero continuation by definition. A log that ends before the true terminal date supplies no such permission. Report estimates as directly observed, completed by an explicit structural assumption, or undefined. Only the declared gap methods can complete missing-capacity estimates. Reject access to a missing observation and never substitute zero for an unknown estimate. Include a censored-tail check. Give the status and the fraction of observed cells by representation. Record decisions at continuous bids by their acceptance thresholds. No assumption about a discrete test menu is needed.

## Estimators

A policy chooses the larger of its rejection continuation and x/4 plus its acceptance continuation. Reject exact ties. For t = 7 use zero for both continuations. The afterstate learner W computes each earlier W(t, z) by averaging the next policy value over the matching rows. For a next bid y this backup is

`max(W(t+1,z), y/4 + W(t+1,z−1))`.

Sweep dates backward once. Each unknown receives the observations for that date only. Independent date streams allow conditioning on the computed continuation when taking each empirical mean. The maximum is convex and can introduce upward bias in earlier estimates. Evaluate realized policies separately from estimates. No learning rate, validation label, target copy, or optimizer state enters this fit. W stores 28 fitted numbers and handles continuous bids in one comparison. It needs a reverse-ordered log or a simulator that can provide the dates in this order. Price the shared input storage separately. Do not claim the same memory for unordered streaming.

Compare these fixed alternatives.

- D averages by original state (t, b, j) and action with separate continuations for each incoming path. F groups by (t, z, j). Both use the next bid's band for future decisions.
- E uses every bid at a date for every z. Charge all four evaluations. It pools more than W and needs only a time-specific exogenous law.
- J on the gap alone interpolates W at z = 2 halfway between z = 1 and 3 at each backward date. Report it as a separate policy. W, F, and D have no complete policy with a capacity gap.
- X, B, and T receive extra knowledge of the uniform shapes within each band. Estimate the high-band frequency by date, by (t, z), and by (t, z, j), respectively. Integrate the continuation under the fitted mixture. B and T require complete capacity support. E and X still pool the available observations in a gap.
- L has the same shape information. Fit the high-band indicator by ordinary least squares at each date with an intercept, z, and j. Clip predicted probabilities to [0, 1] and record the fraction clipped, including values at the missing capacity. The complete and gap designs have full column rank. Check the solution independently.
- O knows the law and solves the same problem directly without any training samples. It supplies the optimal reference, exact cost of planning with a known model, and the benchmark for regret.

Also solve the population versions of the structural tables on the complete balanced design. Use the true mixture under each grouping in the evaluator only. Break population W regret into the difference between the optimum and the policy with the exact pooled law and the further difference from using sampled W. The latter can be negative for an incorrect grouping. Compare mean W estimates to population W over the 28 fitted entries. Interpolating a gap across the capacity discontinuity is a deliberate stress test. At t = 6, the observed Feedback probabilities at z = 1 and 3 are 16/64 and 40/64. The log without z = 2 cannot distinguish either probability at that missing capacity. A current bid of 0.1 with two open slots leads to opposite optimal choices under those two completions. No training method can choose a representation from these results.

## Neural Control

Use a small scalar ReLU network with inputs t/3 − 1, (2z − 5)/3, and either 2j − 1 or zero. It has one hidden layer of 16 units and a linear output. It learns the continuation at (t, z, j). It shares the known immediate revenue, exact capacity mapping, and terminal boundary.

For each budget independently start at the shared initial weights. At every step use all passes at that budget and compute the mean detached label per cell. One update minimizes half the mean squared residual over all 56 available cells or 42 in the gap. Choose the next action with the current model at the sampled bid and evaluate the continuation at target period one or 14. At period 14 freeze scores before the first step and refresh after every 14th step. Even the shorter training reaches nine refreshes. Count every repeated row read.

Use f64, zero biases, a zero ReLU derivative at zero, and independent uniform weights with endpoints ±sqrt(6/(inputs + outputs)). Use Adam with moments 0.9 and 0.999, bias correction, and epsilon 1e−8. Compare rates 0.004, 0.016, and 0.032, both input options, and both target periods. Score the last weights and the uniform post-update parameter mean at 128 and 256 steps, sharing the first 128 updates. Each of 12 fits supplies four options. Export every selected network to the same 56-entry continuation format as F. This is a controlled learner for this task. It does not measure the production Burn defaults.

Choose N independently by law and budget on eight separate complete development histories per law. Evaluate the induced policy on independent empirical logs with 64 next observations per (t, z, j) per history. Share these 28,672 evaluation observations across all candidates and budgets of that law. Use the known uniform initial distribution. At later dates compute the mean return over empirical observations. Average over the eight histories. Break ties within 1e−10 by omitting j, shorter period, lower rate, fewer updates, and last before mean. Keep the grid fixed even if a choice lies at an endpoint. Transfer the selection to the capacity gap. At z = 3 a neural backup may compare a rejection with a predicted continuation at z = 2. The fit already depends on this extrapolation before deployment. It has the advantage of prior selection with complete support. The small development set permits selection noise. Screening observations never enter selection. Evaluation labels never enter training.

## Exact Evaluation and Decision

Use a separate panel of 160 independent histories per law. Each history includes both budgets, observation masks, controls, and one shared neural initialization. Integrate the policy at every decision by clipping its price threshold to each band. Use the true law for evaluation. Report the resulting mean return, regret, action disagreement with the optimal rule, failures, costs, and worst paired differences. Average action disagreement over all dates, positive capacities, and both bands with uniform bids within each band. Also report it without the final date, where all policies agree.

The primary claim concerns Feedback with complete logs. At each budget compare W with E, F, L, N, and B. Use paired differences over histories. Require a one-sided lower mean bound above 0.0005 against E and above −0.0005 against the others. Also require E minus W above −0.0005 on External and F minus W above 0.0005 on Strong, both on the larger budget. These reverse predictions check whether the assumed grouping matters.

For simultaneous reporting, divide 0.05 equally across 12 approximate one-sided mean bounds and five exact one-sided binomial bounds. Use three paired standard errors for the lower means, rounded conservatively relative to a Student critical value. Fail the directional test if the standard error is at most 1e−12. Also require the point estimate to meet its margin after replacing the best observation by a loss of 0.025. This is a single-loss sensitivity check. Even these rules can miss a rare tail. The mean bounds do not guarantee finite-sample coverage.

For each of the five Feedback controls a severe drop is a loss of at least 0.025 at either budget. Require each upper binomial limit at 1 − 0.05/17 to stay below 5%. At 160 histories this permits at most one severe event. At a true risk of 1.5% the chance of passing the risk check alone is about 31%. Shared histories do not supply independent evidence across budgets.

Time each standalone fit and export with a monotonic wall clock. Include all repeated reads and record collection separately. Time a selected neural fit once from initialization through its last update, including any averaging. Development shares both readouts and stops the fit clock at each export boundary. Count mean-vector updates separately. Also time materializing the incoming pass order in a buffer with direct indexing for the reverse sweep. No sorting is needed. Use the same buffered input for neural replay. For each Feedback budget require the median over histories of (buffer + W fit and export) divided by (buffer + N fit and export) to be below 0.5. Do not charge selection to N for this comparison. Report its selection work separately. Measure 64 threshold queries for every exported policy. Also price O including construction with its exact input law. It has zero training cost and its answer can be reused.

Report other comparisons descriptively. A pass justifies fresh validation only for this setting. A failure closes the screen before validation or blind testing. No claim on a general optimizer follows. Keep the public defaults.

## Resource and Audit Plan

Use one or two CPU workers. Lock the program, inputs, and definitions before fitting. Record calls, setup, fit, export, full decision queries, development labels and selection, independent verification, CPU seconds, wall time, model storage, and shared log storage. Rotate execution order between histories. Store the individual records outside Git.

Regenerate all next bids and verify their assigned source cells. Independently solve all empirical and analytic backups, including the linear fit. Reconstruct every policy and evaluate returns with a separate implementation. Check both readouts at both training lengths of all neural settings on the first development history and of each selected fit on the first screening history, for each law and mask fitted. Require finite outputs, maximum table and integrated return discrepancies below 1e−10, and neural forecast discrepancies at most 1e−7. Abort on access to a missing observation, an undeclared estimate, unexplained disagreement, or a numerical failure. Any failed primary method fails the screen. Preserve failures without replacing histories.
