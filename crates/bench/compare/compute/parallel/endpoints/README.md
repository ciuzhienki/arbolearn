# Four Scored Samples in One Batch

Run `cargo run --example posterior`. A deterministic one-step model returns scores for the requested actions. Use the first draw to act. The other three are independent draws from the same law. The [example](../../../../../../examples/posterior/main.rs) also estimates the posterior mean from the paid scores. It uses no data files.

**Use case.** The model can score a subset, one batch is valuable, and the client needs sampled actions with their scores. Use full scoring for a complete policy or an exact mean. Precompute the full teacher when it stays fixed and the same roots recur. This experiment leaves the default search and the public API unchanged.

## Why Bounded Lists Work

Fix positive integer priors `p_i` with sum `P`, shared bounds `0 < L < H`, integer replies `L ≤ m_i ≤ H` and scores `Q_i` in [−1, 1]. A reply must be the same regardless of the other actions requested. The target probabilities are proportional to `p_i m_i`. The [ticket proof](oracle/README.md) shows how to generate the first and last occurrences of each label and integrate omitted tickets when choosing the first acceptance. Simply deleting repeats changes the distribution.

Each literal list ends with probability `L/H` on each ticket. The [sampler](../../../../../../examples/posterior/sampler.rs) first tries a literal prefix of length at most the menu size n if `H/L ≤ n`. After n nonterminal tickets the remaining list is independent and has the original law. Taking first and last occurrences commutes with concatenation followed by the same operation. Therefore appending a compressed suffix and then retaining endpoints reproduces the complete word's endpoint law. The final acceptance calculation conditions only on that word. An early stop in the prefix and a suffix-only draw use the same calculation.

With d distinct replies and K lists there are at most `2Kd` retained positions. The terminal counts toward that limit. Temporary arrays also use `O(n)` space. The prefix, indexed sampling without repeats, and the reverse scan use at most `O(n + K n log(n+1))` work in units of integer arithmetic and uniform bounded draws. The bound excludes the model, the planner's legal checks and the number of random bits. Unbiased integer reduction can retry. Exactness assumes independent uniform words. No claim concerns preserving a literal implementation's RNG state.

For a particular i, competing with a terminal on any other action gives

```text
r_i = p_i H / (p_i H + (P − p_i) L)
Pr(query i) = 1 − (1 − r_i)^K.
```

Any single batch returning K independent scored actions must query i whenever it returns i, provided the score has no other source. At the corner with multiplier H on i and L elsewhere, the chance of at least one such return is exactly this bound. The batch precedes the replies, so that inclusion rate is necessary at every input if the entire box is admissible. The sampler meets all coordinate bounds simultaneously. A narrower model class can change the minimum. The [separate bound for nonnegative training labels](../costfloor/lower.md) has different assumptions and a different objective.

## One Pass over Discoveries

The [second backup](discovery/README.md) grows its known set after each new label. Condition on the discovery order of the concatenated lists and integrate the possible initial pilot sizes with the [prefix recurrence](../conditioning/order.md#probability-of-a-prefix). All earlier pilots now share the same prefix. Carry their combined continuation weight forward once. Before the last discovery its ticket must continue. For the last discovery use terminal probability `G_d` from the proof. Any weight left after the final discovery returns the known mean.

For K = 4 the [implementation](../../../../../../examples/posterior/sampler/value.rs) needs linear work per orientation in the retained positions and linear space in d. Endpoints preserve first discoveries in either direction, so we can average both directions at all four list boundaries. Each transformation preserves the original law before conditioning. This is an unbiased convex estimate of the raw payoff in real arithmetic. A small correction confines rounding error to the observed range. A larger excursion returns an error.

## Results

The [frozen protocol](protocol.md) tests two panels of 24 maps each. Each map has 128 starts with four requests per start. These are new dynamics in Stations under one fixed CPU network. The Go inputs are 96 previously opened positions per panel with new sampling streams. No Go games or training runs were added.

The [paired tests](../../../../measurements/samples.md) (`tables/tests.tsv`) use ratios of times within a block. Brackets give simultaneous median intervals. A smaller number favors the numerator.

| Work and Methods | A | B |
| --- | --- | --- |
| Online, planner against dense | 0.616 [0.561, 0.655] | 0.610 [0.574, 0.630] |
| Online, direct against full | 0.528 [0.496, 0.548] | 0.512 [0.494, 0.548] |
| Online, planner against growing literal | 1.021 [0.986, 1.076] | 1.002 [0.980, 1.042] |
| Online, direct against linear literal | 0.990 [0.947, 1.053] | 0.975 [0.929, 1.033] |
| Lookup, linear against previous backup on the same endpoints | 0.408 [0.379, 0.439] | 0.430 [0.388, 0.458] |
| Loose bound, direct against linear literal | 0.101 [0.091, 0.129] | 0.095 [0.087, 0.127] |

All twelve tests passed after correction for twelve comparisons. Eleven had 24 strict wins. The remaining comparison had 22 and adjusted p = 0.0002153. The two online literal comparisons test a 15% tolerance. Direct took 1.596 times the literal time on block 17 of B. The pooled ratio there over all blocks was 1.011. The data do not establish faster typical operation against that tuned control.

The [work matrix](../../../../measurements/samples.md) (`tables/matrix.tsv`) counts one pass of fresh calls and averages elapsed time across opposing orders. The online teacher scored 11.05 and 11.07 of 32 successors on average, in one successor batch plus one initial row. The [theoretical counts](../../../../measurements/samples.md) (`tables/setup.tsv`) are 11.045 and 11.036. The largest change in total variation from integer conversion at the supplied scores was below 2.42 × 10⁻⁸ across all workloads.

### Costs That Change the Choice

- Direct online scoring averaged 23.08 and 23.54 µs per call. Full scoring averaged 43.91 and 44.42 µs. Reusing the dense teacher four times cost only 11.53 and 11.73 µs per call including construction. Cache construction reads all slots once per input. Its hit rows exclude those reads. The four online uses add eight build rows per request on average. Including those rows and construction, Direct lost to Cache in all 48 online blocks.
- Sequential rejection with immediate replies took 7.93 and 8.29 µs online. It needed about 5.13 dependent batches. Its mean of four winner scores had about 13 to 14 times the squared error of the new estimate.
- A wide envelope forced almost every slot into a single batch. The largest literal packet reached 33,776 tickets on B. The endpoint packet never exceeded 256 positions there. A direct lookup of the full menu still won easily.
- On Go lookups, direct scoring took 8.85 and 8.89 µs against 6.94 and 7.72 µs for full scoring. The generic planner took 128 and 130 µs against 92 and 93 µs for dense scoring. The extra checks and masking on large menus matter. These clocks exclude network inference.

### Payoff Risk

With the same endpoints, the [mean squared error](../../../../measurements/samples.md) (`tables/accuracy.tsv`) fell by 0.65% and 0.73% online and by 4.12% and 15.22% on Go. Lookup on Stations repeats the online scores and streams. The loose-bound errors were already near zero. The intervals describe the sampled blocks. They give no general variance ordering.

Compared with the literal lists using the same growing backup but different random draws, Direct had 1.30% and 1.82% higher online mean squared error. The worst absolute error grew from 0.1543 to 0.1546 and from 0.0995 to 0.1004 online. On Go it grew from 0.1876 to 0.1894 on A and fell from 0.1142 to 0.0787 on B. Dense evaluation has zero error against this reference. The claim is about an estimate accompanying sampled actions. No game return, GPU throughput, new task family or learner improvement follows from these tests.

See the [reproduction guide](reproduce.md) for the exact checks, the two CPU receipts, and the full archived review.
