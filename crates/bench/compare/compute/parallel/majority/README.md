# Sample a Binary Root by Majority

**A single preplanned batch can sample the exact reverse KL root posterior at every positive root penalty.** Use an equal root prior and fresh independent signs whose mean is the normalized action gap. The batch size is zero or an odd number. The two-decision example also requires a child penalty above one. The probability of asking for any signs is the smallest possible under that observation model. A [nine-vote counterexample](proof.md#a-strict-counterexample-to-minimum-mean) shows why this does not minimize the expected number of signs.

The [protocol](protocol.md) fixes the mechanism checks. The nine-vote counterexample was added after that plan. The [proof](proof.md) gives the exact law, tail, and cost limits. The [controls](controls.md) include other exact samplers, a fixed-width failure and a general correction with a high sufficient budget. All figures below are arithmetic on synthetic cases. No timing, training or policy gain was measured.

## Two Decisions in One Batch

The first action enters a child with M possible actions. The other takes a known payment of 1/2. Each child action i has a fixed score `Q_i` in [0,1]. An independent sampler from a public prior on supported actions is available. A query reveals the score of one action. Repeated reads on that table can share one row. The child penalty is c > 1, and the root penalty λ is positive. Maximize the mean under a policy minus the penalty times `KL(prior || policy)` at each decision. Propagate the raw posterior mean R of the child. The required root gap is R−1/2.

1. Use [width](majority.py) with t = 1/(2λ). At zero width return a fair draw. Otherwise construct one independent [contest](contest.py) per sign.
2. At a contest slot choose a prior leaf with probability c/(c+1), otherwise open two children. Form the whole forest before reading any scores.
3. Query the distinct leaf IDs once. In each contest, if candidate scores are u and v, take the first candidate with probability (1+u−v)/2. Use fresh coins. Given the winning score w, return a positive sign with probability w.
4. Take the majority. For a probability label, integrate the final independent sign coins by a binomial count recurrence allowing different probabilities.

The contest is the existing single-node construction in `crates/bench/compare/compute/parallel/drawset/reverse.md`. Its posterior satisfies `c (π_i−p_i) = π_i (Q_i−R)` for prior p. Two independent posterior candidates yield label i with probability `π_i(1+Q_i−R)`. Mixing with the prior leaf recovers π. The tree has offspring mean 2/(c+1) below one. Filling a depth cutoff with independent posterior candidates gives the same law at every cutoff. The finite tree closes almost surely, proving the identity. The expected number of leaves is c/(c−1) and the expected number of internal nodes is 1/(c−1).

Consequently each sign has mean x = 2R−1. The root rule returns the correct posterior draw. A winning child, when needed internally, carries its known score. The final root action itself need not be scored. The integrated label is an unbiased conditional probability. It is generally random, and does not reveal the full posterior or R. No motion through the state graph depends on the paid rows until all have returned. The contest shapes are auxiliary random computations.

## Accounting for Repeated Rows

Let S have prior mass P. The probability z that a single contest touches S solves

```text
z = [c P + 2z−z²]/(1+c)
z = [1−c + sqrt((c−1)²+4cP)]/2.
```

Condition on the root width N. The probability of touching S is `1−E[(1−z)^N]`. Apply this separately to singleton labels and sum to get the expected number of distinct queried rows. Across K independent root draws sharing the same table, raise the miss probability to power K. Sharing scores preserves independence given the fixed table. Sharing the random choices of contests or signs generally destroys it.

The [certificate](certificate.py) evaluates the expectation using rational intervals. With a = sqrt(1+t²), b = 1/a and r = 1−b², change variables to y = 1/u in the width formula. Integration by parts gives

```text
w_j = integral_[b,1] (1−y²)^j dy / t
w_0 = (1−b)/t
w_j = [2j w_(j−1) − b r^j / t] / (2j+1).
```

Each interval rounds outward on a grid of spacing 2⁻⁸⁸. After j terms the remaining mass is at most r^j. The tests verify row uncertainty below 10⁻¹⁴ on the listed cases. The sampler itself uses no truncation or rounded thresholds.

### A Lower Bound for Any One-Batch Row Plan

Take two tables differing only on S. Their required root probabilities can differ by at most the probability of querying S, since on a miss both observations agree. Use the larger of the following two witnesses. Write `h(y) = t y/(1+sqrt(1+t² y²))`.

- Move all scores on S from zero to one, with all others zero. The child posterior mass on S becomes z by the posterior equation. The root probability difference is `[h(2z−1)+h(1)]/2`.
- Make the same change while keeping all other scores at 1/2. The normalized gap changes from −l to u. Here `u = [1−2c+sqrt((2c−1)²+8cP)]/2` and `l = [1+2c−sqrt((2c+1)²−8cP)]/2`. The difference is `[h(u)+h(l)]/2`.

Each singleton can use a different pair because the batch is chosen independently of the table. Summing the larger lower bounds over labels is valid even for correlated queries. This argument requires all witness tables to be allowed. It does not count prior sampling or contest arithmetic.

## Synthetic Costs

Use c = 4. The scale is t = 1/(2λ). The Any Row column gives the activation probability p. M columns give expected distinct rows with uniform prior. The concentrated prior assigns 4/5 to one label and spreads the rest evenly over 361 others. The forest still incurs its full leaf and internal costs even when many labels repeat.

| Root Penalty | Any Row | Signs | Leaves | M = 1 | M = 16 | M = 362 | Concentrated |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 0.123106 | 0.130761 | 0.174348 | 0.123106 | 0.168523 | 0.174075 | 0.138185 |
| 1 | 0.236068 | 0.293989 | 0.391985 | 0.236068 | 0.371102 | 0.390987 | 0.279387 |
| 1/2 | 0.414214 | 0.804738 | 1.072984 | 0.414214 | 0.944183 | 1.066353 | 0.579722 |
| 1/4 | 0.618034 | 2.775413 | 3.700550 | 0.618034 | 2.599878 | 3.628479 | 1.308889 |
| 1/8 | 0.780776 | 10.734690 | 14.312919 | 0.780776 | 5.892460 | 13.346669 | 3.570155 |

At M = 362 and λ = 1 the row lower bound exceeds 0.28149. The plan is within a factor 1.389 of the optimum distinct-row cost. The largest certified factor across the table is below 6.571 at M = 362 and λ = 1/8. This is a ceiling on possible improvement over the stated plan. It does not measure the actual gap to an optimal implementation. Every row is queried only on activation, so the expected number of distinct rows is at most p M. The [full solve on activation](controls.md#direct-comparisons) pays p M rows and also reveals the exact scores and probabilities on that branch. At M = 1 the costs in rows agree and the full solve avoids the contests.

The separate [sign bounds](proof.md#a-uniform-factor) concern an oracle revealing only independent signs. At the minimum call probability the expected count is within a factor 1.698 of the best such plan. Without that constraint the factor is below 2.776. The row oracle is stronger. The mechanism is worth considering for an expensive deterministic scoring service that accepts variable batch sizes and needs an unscored binary root draw. It has no demonstrated advantage for a cheap model or for policy labels at equal cost.

## Boundaries

- Changing the prior changes the target. Equal scores at a biased root give its prior, while this sampler would give 1/2.
- Reusing one noisy sign throughout a positive batch gives signed mean p x. It fails even for t = 3/4 and x = 1/2. Share only deterministic rows with identical meaning.
- Even fresh independent scores at each leaf can introduce bias if the winner keeps its score. Take one child action with a Bernoulli score of mean 1/2 and c = 4. The desired R is 1/2. A comparison of two binary scores keeps the higher one. If each leaf gets a new sample, the probability z of a winning score of one solves `z = (4/5)(1/2) + (2z−z²)/5`. Thus `z = (sqrt(17)−3)/2`, about 0.562. Carrying that score into the final sign favors entry even though the true root scores tie. This implementation requires deterministic child scores.
- The identities fix all scores before planning. Score changes driven by visits violate that contract. The root rule needs a known valid scale and independent signs. A hard cap on sign requests loses the general exact guarantee. The table model has an independent dense fallback if one pays for the entire table.
- A small expected batch gives no maximum latency. The simple implementation stores the forest, sorts its unique labels, and uses linear contest work in the realized forest size. The optional label recurrence uses a quadratic number of arithmetic operations in N and a linear number of stored probabilities. Exact fractions can grow in bit length as the sampler refines a shared uniform. Use integers or `Fraction` values for exact inputs. A `float` converts to its stored binary value.

## Relation to Earlier Work

[Regularized policy optimization, Section 3.2](https://arxiv.org/pdf/2007.12509#page=3) supplies the local objective. [Recursive MCTS, pages 3--4](https://arxiv.org/pdf/2601.01301#page=3) applies an optimized posterior recursively. This check fixes its graph, support, and penalties. Reproducing a search run would require matching its growth rule, value blending and count-dependent penalties.

[Fast simulation of new coins from old, Theorem 2](https://arxiv.org/pdf/math/0309222#page=2) guarantees exponentially decaying simulation tails for analytic probabilities on closed intervals inside (0,1). Here the request size must be fixed before the sign values and the construction includes both deterministic endpoints. The [other controls](controls.md#earlier-methods) illustrate related estimators. The sources checked did not supply this particular majority mixture and its request bounds. This observation makes no priority claim.

## Reproduce

Run from this directory with Python 3.11 or newer. Only the standard library is needed. All arithmetic checks are synthetic and independent of experimental archives.

```sh
python3 -BS -m unittest discover -v
python3 -BS certificate.py
```
