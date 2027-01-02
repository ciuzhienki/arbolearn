# Two Backups from Discovery Order

Call `tickets.sequence(prior, low, high, k, order, paid)` for the exact probability of an order and the two conditional values. Supply positive integer priors, `0 < low < high`, at least two lists, and distinct labels indexed from zero. For each discovered label, `paid[i]` holds its integer multiplier in the closed interval and its fixed score as an integer or fraction. The reference only reads those replies.

## Mean and Range

Normalize the prior to `p`. Write `s = low/high`, `v = 1 − s` and `x_i = m_i/high`. The first `k − 1` lists supply the initial known set. On the known labels let `B = sum(p)`, `A = sum(px)` and `a = sum(pxQ)/A`. Define `D = 1 − B`, `G = D + sB`, `g = A − sB` and `M = G + g`.

An old terminal label returns `a`. An old continuing label leaves the state unchanged. For a new label `i`, let `Y` denote the continuation after adding it. The [reference](tickets.py) uses mixtures with the following relative weights.

| Event | First Backup | Second Backup |
|---|---|---|
| Terminal discovery | Mix `a,Q_i` with `g,G x_i` to obtain `u` | Mix `a,Q_i` with `g,G` |
| Continuing discovery | Mix `u,Y` with `vg + G(x_i − s),G(1 − x_i)` | Mix `a,Q_i,Y` with `vg,G(x_i − s),G(1 − x_i)` |

Every mixture has nonnegative weights with positive sum. Both backups stay inside the observed score range. Averaging the two events with probabilities `s,v` gives the same expression for either backup.

```text
(g a + G x_i Q_i + G(1 − x_i) E[Y]) / M
```

Let `V = sum(pxQ)/sum(px)` over the entire menu. When all labels are known, `a = V`. Assume any larger known set returns `V` in expectation. Skip old continuing labels. An old terminal then has probability `sB/G`, and each new label has probability `p_i/G`. Using `sBM + Dg = AG`, the mean becomes

```text
(A a + sum_unknown(p_i x_i Q_i) + sum_unknown(p_i (1 − x_i)) V) / M = V.
```

This proves the result for every pilot. Conditioning on discovery order preserves the overall mean and range. The argument gives no variance comparison against the original anchor.

## Independent Calculations

The [ticket chain](tickets.py) counts closed lists and discoveries, recording the pilot size when the penultimate list closes. A wrong discovery loses its mass. Only a continuing repeat leaves the state unchanged, so dividing out this loop sums every possible length. Given the pilot size and order, all later discoveries before the final one must continue. Only the last discovery's stop bit can change the two payoffs.

The [tests](test_discovery.py) also count stops by a generating function. For a prefix of length `h`, let `B_r` be its cumulative prior through position `r`. Write `t = v + sz` for an ordinary ticket. Each discovery contributes `p_r t` and its following repeats contribute `1/(1 − B_r t)`. Force the last ticket to stop by multiplying by `s/t`. The coefficient of `z^(j−1)` gives the probability of this prefix as the complete discovery order of `j` lists.

With `d` labels discovered, the chance to finish without any new label is `sB_d/G_d`. When the last list adds at least one label, its final discovery stops immediately with conditional probability `s/(s + v sB_d/G_d) = G_d`. The tests merge the surviving masses from all pilot sizes in one forward pass. Run `python3 -BS -m unittest discover -s crates/bench/compare/compute/parallel/endpoints/discovery`.
