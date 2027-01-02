# A Single Guide for the Production Gaps

## Preserve the Actual Rank

Write the requested prior counts in discovery order as `c₁,…,c_D`. Their sum can be less than P, the total original count. All multipliers f are fixed in [L,H] before planning. Only requested scores are needed. After the replies arrive define

```text
S_j = Σ_{i ≤ j} c_i (f_i − L)
T_j = P H − Σ_{i ≤ j} c_i (H − f_i).
```

The [rejection-list calculation](../../../discoveries/oracle/proof.md) needs no rank when `S_j = 0`. Otherwise draw an integer r in `[0,T_j)`. If `r ≥ S_j`, continue to the visible event. Otherwise the hidden winner is the first i with `S_i > r`. Every later slot can already be present in the table. **None of them can win this lookup.** This argument preserves the entire map from integer draws to results. It also preserves whether a draw is made. A public call with invalid replies still consumes no words.

The useful inequality is

```text
T_j ≥ T_D = S_D + P H − (H − L) Σ_{i ≤ D} c_i ≥ S_D + P L.
```

It holds for every j. The next uniform integer thus covers at least the entire final table. The requested order and earlier randomness can determine j. The current draw must be fresh. A bound conditioned on already having a hidden winner would use a different denominator.

### Cost of One Static Table

Let M=S_D>0. Partition [0,M) at multiples of h, a power of two. For D≥2 choose

```text
log₂ h = max(0, ceil(log₂ M) − ceil(log₂ D)).
```

At each bucket start store the index of its first strictly greater cumulative end. Append the length as a sentinel. A linear scan over cumulative ends and their newly covered starts takes O(D) time and at most 2D+1 entries. An individual lookup checks the lower entry first. If it fails, binary search up to the next entry, which can itself be the answer. Repeated ends and long runs of zero weights are legal. A lookup takes O(log(D+1)) work even on an adversarial rank.

For h=1 the lower entry is already exact. Otherwise each end that can cause the lower entry to be skipped belongs to one bucket and that bucket is drawn with probability at most h/T_j. More explicitly, sum the number of possible intervening indices over the buckets. The consecutive differences of guide entries telescope to at most D. The extra binary-search comparisons in a visited bucket are bounded by that difference. The expected excess work on one gap, **including misses**, is thus at most Dh/T_j ≤ Dh/M < 2. A single dominant weight can occupy arbitrarily many buckets without increasing the sum.

There are at most D+K gaps and at most K successful hidden lookups. For fewer than 16 slots binary search is already bounded. Also use binary search when K times the bit length of D is at most 8D. This keeps the same linear expected bound and avoids building an index for little work. Integer rejection costs less than two attempts on average. All products and cumulative ends fit by the existing check on P H. Using the bit length of M−1 avoids ever constructing 2^128.

The same guide works for repeated terminal draws on the *unchanged* prior. A scan of all n Fenwick counts reads fewer than 2n nodes by summing the trailing-one counts. Use it only for sufficiently long batches. Building and dropping this index costs O(n), with n ≤ K/2 whenever used. The subsequent masking, discovery and restoration still use the mutable tree. No bound for this part is implied by linear-time resolution.

### The Stronger Conditional Contract

A global table does poorly if one first conditions on `r < S_j`. Take D−1 unit weights and a final weight large enough for all the early ranks to land in the same bucket. Inverting uniform ranks on the short prefix can take logarithmic time per hit with binary search or linear time with a scan. [The deterministic test](verify.rs) includes 4,096 unit weights.

For arbitrary uniform prefixes use [a separate guide per bit length](guide.rs). Index **one-based** q=r+1, so q≤M. For T=2^b count the `n_b` ends in [T,2T), including duplicates. Split this band into B equal buckets, rounding `max(1,n_b)` up to a power of two and capping it at T. Store the first end ≥ the one-based bucket start. The next bucket can be in the next band. The last band need never materialize 2T.

For a unit-width bucket there is no scan. Otherwise each intervening end can account for at most h−1 skipped positions per bucket over all q, with h=T/B. So the sum of skips in the band is at most n_b(h−1) ≤ T. A bounded binary search after a failed first check also has constant average work, by the same telescoping argument using only the ends inside the band. Summing the powers T up to any queried prefix length U gives less than 2U. The expectation is bounded even if U depends on past queries. The total guide length is at most 2D+128 plus a sentinel. Both scans are monotone. This extra structure is unnecessary for the production gaps.

### Related Methods

This is an application of [discrete guide tables](https://docs.scipy.org/doc/scipy/tutorial/stats/sampling_dgt.html). [UNU.RAN](https://github.com/scipy/unuran/blob/main/unuran/src/methods/dgt.c) scans forward and [Commons RNG](https://github.com/apache/commons-rng/blob/master/commons-rng-sampling/src/main/java/org/apache/commons/rng/sampling/distribution/GuideTableDiscreteSampler.java) uses a descending search. The integer code uses strict comparison for a zero-based rank, including at exact ties. [Independent Range Sampling, Revisited](https://drops.dagstuhl.de/storage/00lipics/lipics-vol087-esa2017/LIPIcs.ESA.2017.3/LIPIcs.ESA.2017.3.pdf) treats more general weighted intervals. [Allendorf's dynamic proposal array](https://arxiv.org/pdf/2302.05682) and its [implementation](https://github.com/Daniel-Allendorf/proposal-array/blob/main/include/sampling/DynamicProposalArray.hpp) allow changing weights using a different draw procedure. Our constraint is to preserve the realized integer stream through every prefix. No priority claim about indexing or general range sampling follows.
