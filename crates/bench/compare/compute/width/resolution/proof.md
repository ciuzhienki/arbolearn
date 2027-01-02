# Bounds for Spending a Leaf Budget

## Binary Affine Differences

The reverse calculation is repeated substitution. Each node has one value throughout the graph. A zero multiplier eliminates the whole expression even if it switches between actions. At an ambiguous node with a nonzero multiplier, [the test](resolution.py) declines to claim affinity. Other algebraic cancellations could still exist.

Suppose the resulting difference is `d + Σ cᵢ zᵢ`. Its exact range is `[d − W, d + W]` for `W = Σ |cᵢ|`. The first action's worst regret is `max(0, W − d)`, the second's is `max(0, W + d)`. Revealing a fixed set of total absolute weight A removes A from W and shifts d anywhere in `[−A,A]` relative to its original value. Thus

```text
least reduction     max(0, A − |d|)
largest reduction   min(R, 2A).
```

The least reduction can require an interior answer. For `(x+y)/2`, asking x clears the gap at either endpoint, but x equal to zero clears only half.

An adversary can move the running center toward zero by each queried weight, stopping exactly at zero if possible. This attains the lower reduction along any adaptive path. Taking the largest weights first maximizes A at every budget. For disjoint roots these adversaries can act simultaneously. The best sum of lower reductions over all budget splits is therefore tight even against adaptive schedules. The [integer calculation](resolution.py) tries every prefix size at each root and breaks objective ties toward fewer queries. There are at most `O(m B²)` transitions for m roots and budget B. The small reference copies a plan of up to m entries per transition.

A fixed split can leave a higher mean gap than an adaptive plan. Consider `(x+y)/2` and `z/4` with independent uniform answers and two queries. Every fixed pair leaves an average gap of 1/4. Ask x first and clear whichever gap is larger next. The smaller gap is `min((1−|x|)/2, 1/4)`. Its maximum stays at 1/4 and its mean falls to 3/16.

## A Distributional Result

Absorb the sign of each nonzero coefficient into its coordinate. Suppose the resulting coordinates are independent and identically distributed. For any loss that never falls as the remaining gap increases, the best expected loss after k queries is attained by taking the k largest weights. Work with exactly k calls, padding an early certificate at no change to loss.

Use induction starting with zero calls. After any first answer the induction hypothesis fixes the remaining set to the largest available weights. The whole set can therefore be chosen before the first answer. To replace a smaller weight a with a larger b, couple their answers by the same draw u. Keep all other answers fixed. Remaining width falls by `b − a` and the absolute center can fall by at most `|(b − a) u|`. The gap cannot rise. Repeating exchanges proves the claim. Use the indicator of a positive gap for the probability of missing a deadline. Nested prefixes attain every such minimum, hence minimize expected time to a certificate.

Unequal laws can reverse the ranking. Compare zero with `(3x+2y)/5`. Give each coordinate a quarter of its probability under the uniform law. Put the remaining mass for x at zero and for y equally at its endpoints. Both keep full support. Asking x gives expected reduction 2/3 and y gives 3/4.

Even identical original laws can fail. Take `(2−3x+2y)/5`. Give each independent coordinate a quarter of its mass under the uniform law and the rest at one. Under the uniform part, querying x or y reduces the certificate by 29/60 or 3/8 in expectation. At one, the gains are 2/5 and 3/5. The mixture gives 101/240 for x and 87/160 for y. The smaller coefficient wins. Reflecting the law of x makes the oriented coordinates identically distributed and restores the larger coefficient's advantage.

## A Common Answer

For each affine root with queried coefficient c the remaining gap is `max(0, W − |c| − |d + c t|)`. If c is nonzero the graph is triangular before clipping to the answer interval. Its slope changes by `|c|, −2|c|, |c|` at the left base, peak, and right base. Add changes across roots, sort once, and sweep. The extremes occur at knots. The trapezoidal integral divided by two is the uniform mean. With cached widths the work for one leaf is `O(m log(m+1))` in m roots. Each reverse pass costs linear graph work. Sorting n active leaves costs `O(n log(n+1))`. These counts ignore the size of rational numbers.

## Joint Decisions

As a separate check, let m roots choose an action tuple a before one common assignment z. For each tuple form a new action with chance weights `1/m` on its selected scores. At every z the best tuple achieves the average of the m local maxima. Thus m times the [single-root oracle](test_resolution.py) on this exponential menu gives the minimum worst total regret over pure tuples. It cannot exceed the sum of the local certificates. Equality holds for disjoint dependencies, where all worst assignments can occur together.

For `x+1/8` and `x+1/4` each compared with zero, local optimization takes both offers. The worst total loss is 13/8 at −1. Reject both and it is 19/8 at one. Taking only the first offer risks 10/8, taking only the second risks 9/8. These maxima occur at endpoints because the loss for each fixed tuple is convex. Thus a joint commitment can strictly improve on acting separately.

## Surviving Switches

The [general oracle](oracle.py) enumerates a choice at every hard node. A fixed choice pattern makes all scores affine. Add inequalities requiring each chosen action to win there. Include ties. Each nonempty cell is a bounded intersection of closed half spaces. Intersect independent sets of as many tight constraints as unknowns to recover its vertices. Over all cells the largest advantage of each rival occurs at some vertex.

Condition on one answer t. In a cell, write all points as mixtures of its vertices. Requiring their masses to sum to one and their weighted answer to equal t imposes two equations. An optimum of any linear advantage uses at most two positive masses. Otherwise some nonzero change preserves both equations, so one direction can remove a mass without reducing the objective. Interpolate the same signed rival advantage between each pair of vertices with distinct answers. Keep the largest over rivals and cells for each candidate, then minimize over candidates. A cell present at only one answer cannot create an isolated jump. All scores are continuous on the full box and the other free coordinates always have the same domain. Segment endpoints and pairwise intersections therefore suffice for the entire response. The implementation also includes chords that are never maximal.

A cheaper upper bound follows from secant slopes in the queried coordinate. Start with one at that leaf and zero elsewhere. Scale intervals by signed discounts and add by probability at chance nodes. For either hard operator take the hull of child slopes. Raising every input by between u and v raises a minimum or maximum by between u and v. At each root take the largest upper slope minus the smallest lower slope across actions. Twice this span bounds the change in every advantage because answers differ by at most two. Replacing the coordinate of any worst assignment by the reported value stays feasible. Hence the sum of these bounds limits possible gain in one linear pass. It can be loose, including when actual gain is zero. If one observation restricts other distinct coordinates this replacement argument can fail.
