# Exact Checks for Sparse Gradients

The [rational reference](rational.py) takes integer priors, bounds, ticket lists, and one pair of integer factor and raw return per paid action. On the distinct actions of the other lists it averages the factors and their products with returns separately. It expands an integer polynomial in `u/(high−low)`, divides out one occurrence at a time, and integrates each term exactly. The [tests](test_rational.py) independently average all ticket orders on a small menu with an unpaid action.

Run from the repository root with Python 3.11 or later.

```sh
python3 -BS -m unittest discover -s crates/bench/compare/compute/parallel/gradients -p test_rational.py
```

## An Infinite List Law With Two Actions

Give the two actions equal prior, factors 1 and 2 at the lower and upper bounds, and returns −1 and 1. Each ticket ends its list with probability 1/2, independently of its label. The target high coordinate and value are `(2/3, 1/3)`. Let n and m count low and high tickets in the held list. A pilot is the set of distinct labels from the other lists.

| Pilot | High Coordinate | Value |
|---|---:|---:|
| Low | 1/2 + I/4 | −1 + 2I |
| High | 1/2 + R/4 | 1 − R |
| Both | 2/3 | 1/3 |

Here I records whether m is positive. R = n/(m+1) counts the expected lows before the first high in a random order, including every low when m is zero. Each low precedes all m highs with probability 1/(m+1). The chance of seeing a high and the expected number of initial lows both solve `t = 1/2 + t/4`. Only a low followed by continuation restarts the process. Thus both means are 2/3. Every pilot gives the target in expectation when its held list is independent.

A list is all low with probability 1/3 and all high with probability 1/3. Replaying one list four times gives means `(5/9, 1/9)`. Folds share information even with independent lists. Two of four folds can both err only when all lists are pure on the same side. Each such event has probability 1/81. The corresponding covariances are 1/1458 for the high coordinate and 20/729 for the value. Estimate uncertainty across independent packets.

Sharing only the random length still introduces bias. Suppose four lists draw independent labels at one shared length k. Write `u = 2⁻ᵏ`. Each pure pilot has probability u³ and both I and R have mean 1−u. The table gives a loss of `u³(u/2 − 1/6)` on the high coordinate and twice that on the value. Summing with length probabilities u gives means `(923/1395, 451/1395)`. A parallel implementation can pad independently sampled lists and mask the padding.

Forcing a stop at ticket N changes both means. With two lists, write P for the chance the capped pilot is pure on either side. The missing tail of each restart series is `(2/3) 4⁻ᴺ`. The high coordinate loses `P 4⁻ᴺ / 6` and the value loses `P 4⁻ᴺ / 3`. The tests enumerate every pair through caps 1, 2, and 3.

## Signs at the Actual Integer Endpoints

Use the [protocol](protocol.md) multipliers at returns −1 and 1 and set `s = 6171993/45605201`. Keep the equal prior. With three pure high lists and one list of n low tickets, the four-fold means are

```text
high  = (1 + n(1−s) + 6/(1+s)) / 8
value = (1 − 2sn + 3(1−s)/(1+s)) / 4
```

Two lows already give a negative low coordinate, about −0.001764. This event has probability `[s/(1+s)]³ s(1−s)` across the four possible held lists. At 27 lows the value falls below −1. Each high estimate starts at 1/2 or above and all its corrections are nonnegative. Clipping to the probability simplex therefore strictly lowers the mean high coordinate. Clipping the value into the return interval raises its mean since every fold is at most 1.

On a packet with a negative low coordinate, driving the student's low probability to zero takes the signed cross-entropy to negative infinity. The unbiased quantity is a gradient at a fixed student. Repeatedly fitting a packet as a probability target has no such guarantee.

Rounding also matters. At β = 1, returns ±2⁻²⁸ both give the integer factor 2²⁴. A packet with one singleton low and three singleton highs gives exactly the prior and a positive value. Keep the raw returns even when all factors match.

## Ordering and Repeated Scores

The [action sampler](../drawset/draw.py) needs the original order. At bounds 1 and 3 take factors 2 and 1 for A and B. On AAB, A wins with probability 3/4. On BAA, A wins with certainty. Sharing one acceptance height across the two A tickets on AAB cuts its chance to 1/2, as does dropping the repeat. Reuse the score and preserve independent tickets. Only the signed correction averages these orders. Its symmetry relies on a common stop probability across labels.
