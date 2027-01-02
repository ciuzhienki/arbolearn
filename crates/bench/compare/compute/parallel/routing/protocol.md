# One Fixed Batch for Exponential Policy Improvement

This study tests a probability law and its use in training. It has no tree or visit allocation. All inputs are public. The [repeated action comparison](../replicas/README.md) supplied two development laws and their tuned exponential controls. The bounds and the small reversal below were derived before the numerical comparison. No data from a blind assessment enter this screen.

## Mechanism

The model supplies independent proposals from p. A requested action a has a bounded return R in [0, 1] with conditional mean q(a). Requesting the same action again gives a conditionally independent draw. The exact target weights p by exp(Lq) at positive rate L. The actor knows the rate, range, and budget. Only the evaluator can see the true q.

Use B return slots. Let m be the smaller of B and max(2, L²/4). Use n = B/m proposals at the powers of two below. Each slot chooses a proposal index independently and uniformly before any returns arrive. Each proposal starts with weight one and accumulates a factor `1 + L(R − 1/2)/m` per assigned return. Call this Random. All factors must be positive. Preserve unassigned proposals with weight one.

A planner can normalize the weights for one request. A learner can aggregate unnormalized contributions over independent requests at the same state. The first question concerns the accuracy of one probability label. The second concerns its limit after pooling. Measure them separately.

## Laws and Costs

Use B = 32, 128, 512, and 2,048 at L = 2, 8, and 16. Propose x uniformly on [0, 1]. Five laws specify what a return means.

| Law | Lower Region | Upper Region | Score |
| --- | --- | --- | --- |
| Noise | Bernoulli(3/8) | Constant 1/2 | Upper indicator |
| Reverse | Constant 1/2 | Bernoulli(21/40) | Upper indicator |
| Scarce | Bernoulli(3/8) | Constant 3/4 | Upper indicator |
| Slope | Bernoulli(x) | Bernoulli(x) | x |
| Exact | Constant x | Constant x | x |

The upper region starts at 63/64 for Scarce and at 1/2 otherwise. Score each request by the weighted average of f. Its expected fresh return is that score for the last two laws. For the others it is the lower mean plus the gap times the score. Report lost return against the optimal action, target error, effective sample size, missed upper regions, and unused proposals. Retain a separate exact reversal check at B = 4, n = 2, and L = 2 under Reverse.

Give every matched control the same n proposals and exactly m returns each. Charge B return calls, n proposal calls, and a single model batch per method. Random also pays for B routing decisions. Math counts do not match elapsed times. All methods have access to the entire proposal list, slot assignments, and returns. They cannot observe which law is active.

- **Mean** gives each proposal the exponential of L times its observed average return.
- **Fixed** multiplies the same factors as Random with deterministic assignments. This isolates the value of randomizing the counts.
- **Series** estimates the Taylor polynomial of exp(Lq) through degree m. For degree k, average the products over all k-subsets of observations at a proposal. Multiply by Lᵏ/k! and sum from zero. Include this stronger arithmetic control even if it costs more than linear work.
- For Noise and Slope also compare with the [best fixed replication in hindsight](../../../../measurements/samples.md) (`../replicas/choices.tsv`) for Mean, tuned separately for every law, rate, and B over all divisors. Report its proposal count. This gives it information unavailable online.

## Checks and Decisions

1. Derive the first two moments and the mixed moment of two distinct weights. The pooled target should have no dependence on the noise law at a fixed q and should preserve the ordering of mean values. Give a uniform approximation bound. Check the effect of dependence on the leading error at fixed L as B grows. The normalized one-request law need not satisfy the same ordering.
2. Verify tiny examples by independent enumeration, including empty allocations, a constant return, and opposite directions of noise. Check the implementation against a product computed in another order, the direct subset sum for Series, and an independent count of work. Exercise values at the endpoints. Reject dependent replications as a basis for the proof.
3. Score the pooled limit analytically, integrating over the proposal distribution. Report signed errors in f. On the development laws also check Mean against the earlier finite-sample results.
4. For one request, simulate 4,096 independent paired trials per law, rate, and B. Use the first eight little-endian bytes of the SHA-256 of this protocol as the initial key. Derive distinct streams for each condition and trial. Share the proposal labels and the first draws for each label across methods. Keep allocation randomness separate. Report root mean square error, signed bias, and expected fresh return. Compare Random with all three matched rules using paired differences of squared errors and of returns. Use normal intervals with Bonferroni correction over 360 contrasts at family error 0.05. These describe Monte Carlo precision on the stated laws. Include the largest loss of expected fresh return on a paired request. Retain ties and losses.

A mechanism passes if the moment and order claims hold, Random improves expected upper mass over the prior for Noise at n > 1, and the exact reversal on Reverse is reproducible. A separate potential test for pooled labels requires absolute error at most 0.01 in all five laws at B = 2,048 and an improvement of at least 0.05 over Mean in one of them at the same rate. Count passing rates. For single requests, pursue engineering only if one rate shows at least 20% lower root mean square error than all matched controls on two laws at both larger budgets, with all corresponding intervals favoring Random. Also report the strongest fixed Mean on the prior laws. No gate selects a production algorithm.

There is no numerical tuning of the new rules. Permit one correction for a discrepancy with the exact formulas or accounting, with the original failure recorded. Interpret a successful single-state calculation as evidence about the operator. Claiming a training benefit would require a learned policy, fresh states, and the cost of producing the labels.
