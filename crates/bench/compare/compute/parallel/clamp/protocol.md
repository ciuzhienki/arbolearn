# Exact Scans for Two States

Freeze before evaluating any instance. This is an algebraic feasibility study. Use the four [temporal models](../temporal/protocol.md) at H = 32, 128, 512, and 2048 with terminal values (0, 1). Add Switch with successor probabilities of state one `(0,1,1,0)` in the same order, uniform priors, and the following rewards at times t from zero through H−1.

```text
b_t = (1 if (t // 17) % 2 == 0 else -1)/16 + ((13*t) % 11 - 5)/256
reward(t,s,a) = s b_t − a/2
```

The executable target is hard maximization. Break ties by first index. Check the following claims with rational arithmetic and independent backward induction on both state values.

1. The difference between the two optimal state values is a clipped affine function of the next difference for Switch and Wait. Find a broader sufficient condition, derive its exact composition law for both signs, and give a counterexample beyond its scope.
2. For Reset, Stay, and Flip, taking the action preferred by immediate reward alone may give an exact affine recurrence on all reachable differences. Prove or refute this claim. Distinguish it from a global identity.
3. Apply a balanced suffix scan. Require exact agreement of every value, action gap, and greedy action in all 20 cases. Count exact ties, largest absolute differences, compositions, applications, and dependency levels. Include the common value recovery. Compare with maximum plus addition on deterministic successors. No inference about hardware speed follows from operation counts.

For a possible initial estimate of the raw reverse KL recursion, derive bounds at penalties 1/4, 1/64, and 1/4096. Also consider 1/(4H) on Wait. Determine where the hard greedy action remains valid and where it can fail. Separate any mathematical bounds from exact agreement of policies. Do not run iterative or serial soft panels, collect random samples, tune cutoffs, or change the original models. Stop after the proofs and hard checks.
