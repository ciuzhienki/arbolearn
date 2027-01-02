# Exact Reuse Under Shared Random Inputs

## Question

Can an executor spend fewer transitions without changing a single first action in the [storage comparison](../storage/README.md)? Test complete reuse separately from stopping when all remaining costs are common to every action. Measure single-thread wall time per root on a CPU. A reduction in transitions alone does not establish a latency or hardware improvement.

## Contract

Reuse the [24-step model](../storage/protocol.md), public fixed continuation, eight actions, two shock rates, and ordered or scrambled tickets. At width W of 8 or 32 give every action the same W scenarios with equal weights. Each scenario draws 24 independent pairs of uniform 16-bit tickets. Address them by depth in weather then demand order. Choose the smallest summed cost with ties by a fixed random action order. The executor can step the simulator and use public feedback. It cannot read the ticket mapping or shock rate. A fixed permutation preserves the joint law of the shared inputs. Both layouts test mapping independence on the same blocks.

For one scenario a suffix key includes remaining depth, the full state, the continuation policy, the model version, and all remaining random inputs. At a given depth in a given scenario only the state varies. Its charge, last output, weather, and hour determine the future with those inputs. The first action is separate for each arm. Preserve incurred costs and the number of steps with a deficit. In this task a deficit occurs exactly when hourly cost before final credit reaches 256.

- Plain plays every action to the end, generating one tape per scenario. It avoids materializing eight copies of the tape.
- Scan advances every distinct group at each depth and groups equal successors by a linear scan of up to eight representatives.
- Dense replaces the scan by a 512-entry table indexed by charge, previous output, and weather. The hour is common at each depth. Tag by both scenario and depth. Start every decision with an empty table.
- ScanStop and DenseStop may stop a scenario when only one group remains. The same continuation would add the same integer cost to all actions. No result from another scenario depends on finishing this one.

When i joins j, retain the differences of their accumulated costs and counts. Link to the earlier slot j. Resolve links in slot order after the scenario. For Scan and Dense check exact totals for each arm and scenario against Plain. For both stopping methods check every difference in cost and deficit count from slot zero per scenario. Check every final action. Stopped results cannot supply absolute value or absolute shortfall counts. Never use them to infer failure risk. Score the shared first action with the independent [exact scorer](../storage/oracle.py).

Test violations of the key contract on [small counterexamples](test_coalesce.py). Include independent random inputs, a change in chance order, hidden action history, a change of distribution, unequal discounts, and a nonlinear risk objective. Check that crossing a depth or scenario cannot reuse an old table entry. A method failing any required equality is invalid.

## Offline Reference

Benchmark exact expectations with the true finite distribution separately. Never use this information in an online executor. Use the ordered simulator and enumerate its eight weighted outcomes per state and action. Plan only expected cost under the same continuation. For a cold query cache reachable suffix values within that query. For repeated queries prepare a table for all 512 initial states at each starting hour and rate. Share transition work across the previous output by adding its ramp cost separately. Use floating point for throughput. Require all eight values to match the exact integer calculation to within `1e-8` cost units.

Measure cold work and time per root, table construction, and lookup over all 512 roots. Report an amortization threshold at a single fixed starting hour, distribution, and continuation. The table benchmark includes encoding and choosing a minimum after construction, querying all 512 states in shuffled order. Building tables for all four starting hours and both rates would require eight separate builds. This is a separate information setting. It cannot win a sampling comparison.

## Collection

Commit to fresh development and validation salts and freeze all code before collection. Generate 16 independent development blocks and 128 independent validation blocks. Each uses one starting state drawn uniformly with replacement from all 2,048 configurations. Share the root, tie order, layout permutation keys, and planner key across the two rates, layouts, widths, and five methods. The follow-up tests new random inputs on a known task.

Shuffle the eight width, rate, and layout combinations within each block. For each decision run one correctness pass per method followed by five timing passes per method in independently shuffled orders. Time initialization, ticket generation, grouping, reduction, and final choice. Exclude the simulator's private ticket mapping setup and process communication. Record all actual step counts including the correctness passes, repeated runs, and offline reference. These are repeated measurements on warm inputs and include interruptions. Verify identical results across passes. Independently reconstruct every scenario in Python and charge those audit steps separately. Measure structural workspace separately from peak process memory.

Use one execution thread. Charge 24 transitions per full trajectory and one feedback call per transition after the first. Count states even when a common input leads to a previously seen outcome by chance. Record the number of active groups at each depth, the longest scenario per decision, completion and stop counts, and actual simulator calls. No extra calibration or training. Count rounds as the depth of the longest scenario in a decision. For a fixed shape print the fraction of active rows relative to Plain. There is no GPU measurement.

## Decision Rule

Open validation only after all correctness checks pass and at least one complete executor reduces total development transitions by at least 10%. The gate intentionally requires complete reuse to have a benefit, even if stopping alone saves more. Validate all four alternatives at both widths if triggered. Stop on any mismatch. Only a documented external interruption allows a retry on the same inputs. Keep failed attempts outside the record directory with the last job, completed work, process status, and diagnostics. An assertion failure, unexplained failure, or repair that can affect results requires a new freeze and fresh salts.

For each block and width sum the four condition medians of the five times for each method. Divide by the corresponding sum for Plain. Also compute the saved fraction of Plain transitions over the same four conditions. Test reduction in work separately from a timing benefit. Report paired block medians and simultaneous two-sided order statistic intervals for all 16 quantities in validation.

Use the largest k for which `640 Σᵏᵢ₌₀ binom(128,i) ≤ 2¹²⁸`. With one-based ranks, take observations k + 1 and 128 − k as the endpoints. Under independent blocks each tail probability is at most 1/640 by the binomial bound. Ties can make this conservative. Use the union bound over 32 tails for a family error of at most 0.05. Machine load may correlate timings across blocks. Treat those intervals as conditional diagnostics for this machine.

Require the lower endpoint of savings to reach 20% for a work benefit. For a latency benefit additionally require the upper time ratio below 0.90. Identify candidates worth testing on other workloads only. There is no safety or policy improvement claim.
