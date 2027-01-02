# Keep the Label When Improving a Policy

**A particle batch can reproduce recursive policy improvement without a pointer tree. Keep the conditional grouping.** Extra draws at other labels cannot always replace fresh outcomes at one label. A correction achieves the smallest worst bias with two or three observations per label in a binary model. It often raises mean squared error. Keep the grouping rule and defer the correction for search.

## One Batch, Two Decisions

The root actor chooses between a known payment and entry. Entry reveals a label h drawn by chance. At h choose zero or a sign with unknown probability of +1. The actor observes h before making this choice. Use a uniform prior at each decision. Fit a local policy by maximizing return less a positive penalty times the divergence `KL(p || π)` from prior p to policy π. Pass the expected payoff of this policy up one level. This is the [reverse KL rule](../factor/semantics.md) with no prediction vote.

The [CPU reference](conditional.py) takes one row per observed label. Give each row a positive outer mass, its number of positive signs, and its total sign count. An indexed reduction can use the same three arrays.

1. Take each label's conditional sign mean. Both actions have support. The zero action has a known payoff. Its prior stays one half regardless of the number of observations on the other action.
2. Improve the policy separately at each label. Record its two probabilities and raw expected payoff. A sign sample supplies chance evidence. It creates no extra copy of the outer mass.
3. Take the weighted mean of the label payoffs. This gives the entry value. Compare it to the payment for a greedy action, or improve again for the root distribution and raw value.

In real arithmetic this equals [solving the explicit graph](../factor/reference.py) on the same empirical chance laws. Each decision consumes exactly the same action values by construction. Combining counts takes linear work in the number of signs and one counter per label given fixed totals. The two policy updates need one stage over labels and one at the root, with a reduction between them. No hardware performance follows from this dependency count.

If the generator lists the exact chance masses, rational sign probabilities can use integer counts and the result equals the population calculation. In a sparse batch keep the true outer weights only when available. Independent draws from the outer law can instead give one vote per draw. Pooling repeated labels before improvement describes a different empirical graph from improving each visit separately. Use a common key only for the same information available to the actor and the same conditional continuation law. Unobserved labels or missing actions cannot acquire a value from this calculation.

With a single return at each new label and no ability to repeat, a shared path prefix supplies no additional outcome. If labels can recur, charge every fresh draw to that label. A rerun with the same random input can check a replay but cannot count as an independent sign. The [bounds](bounds.md) assume independent draws conditional on a fixed table of means.

## Why a Path Weight Can Choose the Other Action

Take two equally likely labels, unit penalty, and payment 1/8. In one table the signs are always negative at the first label and always positive at the second. In another they are fair at each label. Under the uniform behavior policy, the sign action has the same marginal return distribution in both tables. Taking the exponential of each whole return and discarding the label gives the same entry weight relative to stopping in both cases.

```text
ratio = (1 + cosh(1)) / (2 exp(1/8)) > 1
```

The recursive entry values are `(√2 − 1)/2` and zero. Only the first table warrants entry. The failure persists with a forward KL update at both levels. Its two entry values are `tanh(1/2)/2` and zero. Thus the order of integration and improvement matters even with local exponential policies. Forgetting labels removes information about how a later decision can use them.

## What the Papers Compute

- [Howard and Frankston](https://proceedings.mlr.press/v306/howard26a.html) allocate simulations by prior and optimize on retained actions in Algorithms 1, 3, and 8. Their [C implementation](https://github.com/bhoward73/rmcts/blob/69753dab928ef44af924a4b50d756cc2c31a6654/src/c/RMCTS.c#L310-L332) normalizes the retained prior and blends in a network value. We borrow the local objective and raw expectation. Replaying their deterministic tree would also require that support, the player perspective, the penalty `C/√(N−1)`, and the prediction vote 1/N. Our stochastic example fixes t independently of the sign count.
- [Twice Sequential Monte Carlo](https://proceedings.mlr.press/v306/oren26a.html), Algorithm 3, draws a first transition per active action and round. Many inner particles can share that successor. Their [weight update](https://github.com/joeryjoery/tsmcts/blob/da129a713a02f20cd9f423f54ad202ba3aed1cb4/smz/planning/impl.py#L631-L653) uses proposal ratios and model scores. Our indexed draws at every label and local policy updates answer a different question. There is no parent selection or halving in the comparison.
- [Particle MCTS, version 4](https://arxiv.org/pdf/2605.08982v4#page=5), Equations 7--10, weights paths through a frozen tree and adjusts the last expansion. It also combines duplicates and tracks effective sample size. The [software archive](https://data.4tu.nl/datasets/d19d81d6-ce24-4c3d-b4d2-606d0c635e4d/1) lists an embargo until January 1, 2028. Only the paper was available for the [path reference](../paths/README.md). The whole-return example above makes no claim about either particle algorithm.

## A Limit and a Test of the Correction

With a cap n on fresh signs at each label, the [minimum worst absolute bias](bounds.md) in estimating the population entry value is the best degree n polynomial approximation error of the local value function. This holds for any finite number of labels. It extends the [single policy draw question](../reciprocal/README.md) to estimating a conditional value across many observable states. In the equal prior case, increasing n from an even number to the next odd number cannot lower this bias floor. This places no such restriction on variance.

The [protocol](protocol.md) enumerates two labels, eight pairs of sign probabilities, three penalties, and six budgets. Each method uses two indexed label accesses and 2n independent sign draws. Plain uses the empirical graph. Jackknife uses the ordinary estimate and the average after deleting one sign at a time within each label. Smooth adds the same count to each sign. For each penalty and budget it uses the count with least mean squared entry error across all eight pairs in hindsight. It chose one at penalty 1/4 and two at both other penalties, the top of the grid. Paired averages products on disjoint pairs and centers a known remainder. It costs O(n) arithmetic after counting. Plain, Smooth, and Jackknife need constant work for each count because deleting a positive or a negative sign gives only two possible outcomes.

The table gives arithmetic means across 144 dependent cases. Entry error is root mean squared error before the root update. Policy error is mean absolute error of the root entry probability. Wrong counts the probability of the wrong greedy choice. Severe counts the probability of losing at least 1/8 in true value. Every method has a worst possible loss of 0.28603 on this grid. This maximum counts even an arbitrarily rare error. The severe loss probability distinguishes how often a large loss occurs.

| Method | Entry Error | Policy Error | Wrong | Mean Regret | Severe |
| --- | ---: | ---: | ---: | ---: | ---: |
| Plain | 0.13901 | 0.04190 | 20.50% | 0.02011 | 7.43% |
| Jackknife | 0.14484 | 0.04603 | 19.90% | 0.01892 | 6.75% |
| Smooth (hindsight) | 0.09831 | 0.03545 | 20.35% | 0.01682 | 5.48% |
| Paired | 0.14632 | 0.04708 | 19.77% | 0.01875 | 6.53% |

Each cell below counts wins, ties, and losses for Paired. Lower error or regret wins.

| Control | Absolute Bias | Mean Squared Error | Expected Regret |
| --- | ---: | ---: | ---: |
| Plain | 126 / 0 / 18 | 43 / 1 / 100 | 61 / 53 / 30 |
| Jackknife | 87 / 0 / 57 | 41 / 1 / 102 | 12 / 123 / 9 |
| Smooth (hindsight) | 137 / 0 / 7 | 24 / 0 / 120 | 43 / 21 / 80 |

The two mean squared error ties use the protocol tolerance. At penalty 4 with 32 signs and probabilities (0, 1), Plain and Jackknife are exact. Paired adds a constant with square about 2.94 × 10⁻⁴⁷, below the 10⁻³⁰ threshold.

At penalty 1/4 with four signs per label, consider probabilities 3/8 and 4/8. Paired lowers regret from 0.06735 to 0.02592 relative to Plain. At 5/8 and 7/8 it raises regret from 0.01085 to 0.06330 despite reducing absolute bias from 0.05196 to 0.00059. Entry variance rises from 0.04953 to 0.07013 in this second case. Paired attains the minimum worst bias only at two or three signs. Its [offset at four or more signs](bounds.md) leaves room to reduce that bias.

The correction can also reverse the order of evidence. With two signs, changing the number of positives from zero to one changes the estimate by `1/2 − d` for `d = √(1+t²) − t`. This is negative when t < 3/4. At penalty 1/4 four signs give estimates −0.07986, −0.16318, −0.17647, 0.33682, and 0.92014 in increasing order of positive count. A tie in greedy regret need not mean equal values. With two opposite signs, Plain gives zero and Jackknife gives `−d/2`.

The smoothing result depends on the chosen cases. As an illustration outside the grid, suppose both labels always pay +1. At t = 1 with two signs the fitted count of two per sign maps the observed mean from 1 to 1/3. Its value falls from 0.7071 to 0.1937. This control has access to the evaluation scores.

## Reproduce

Run from the repository root with Python 3.11 or newer. The [tests](test_conditional.py) include the independent graph solver, ordered sign sequences, explicit pairings, and matching laws. The [comparison](compare.py) recomputes scores at 60 and 90 decimal digits. This checks the grid numerically. The bounds use real arithmetic. For much smaller coefficient tails, subtraction can lose precision or raise an error. The first enumeration subtracted squared bias from mean squared error and reported seven tiny negative variances for deterministic outcomes. The current calculation accumulates centered squares and checks the identity separately. This changed no summary or ranking. Python 3.11 and 3.15 give identical cell reports. No data files, third-party packages, or model downloads are needed.

```sh
d=crates/bench/compare/compute/parallel/conditional
python3 -BS "$d/test_conditional.py"
python3 -BS "$d/compare.py"
python3 -BS "$d/compare.py" --cells
```

The protocol SHA-256 before enumeration was `e5b9ff189f1a906d947a031381aef2a9764a2be721048b56ecf4169ebad68405`.
