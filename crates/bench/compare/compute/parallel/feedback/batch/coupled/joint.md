# Recover Two Accepted Slots Together

In each of K independent lists, draw tickets with replacement from positive prior counts c with total P. Use an independent rank in [0,H) for each ticket, shared between both scores. Stop when it is below L. Return the first ticket with rank below the student score m and the first with rank below the teacher score x. Require `0<L≤m_i,x_i≤H` and fix the scores before planning. The resulting marginal laws are proportional to `cm` and `cx`. This coupling is the single-candidate case of [coupled rejection sampling](related.md).

The [planner](../../../../../../../../crates/sampling/src/posterior.rs) samples every terminal label first. All of them are present in the known set from the beginning. Each other discovery is an ordinary ticket. Each list remembers its discovery range and terminal separately. In particular, an ordinary discovery can never be confused with a first appearance on a terminal.

## Conditional Law of a Gap

Let A be the already known labels, initially the union of the terminal labels. While a set of roles is still waiting, let f be their pointwise maximum score. Before the next recorded event there may be repeated ordinary tickets from A. Ignore repeated tickets that would accept no waiting role. The two remaining possibilities have integer masses

```text
V = PH − (H−L) Σ_(i∈A) c_i      next visible event
S = Σ_(i∈A) c_i (f_i−L)         hidden acceptance.
```

The type and label of the next visible event are independent of the run of hidden tickets before it. Conditional on that event, draw a uniform rank in `[0,V+S)`. A rank ≥ S ends the gap. Otherwise locate its interval of length `c_i(f_i−L)`. A waiting role with score g accepts precisely on the first `c_i(g_i−L)` ranks of that interval. At least one role accepts. If one remains, repeat on the **same** gap using the remaining role's scores. The independent tail up to the same visible event has the same conditional gap law. Moving immediately to the visible event could miss another hidden acceptance.

At a visible discovery, sample a single uniform in `[L,H)` and test it against both pending scores. Add the discovery to A even if both roles are settled. At the final gap assign any missing role the terminal. If H=L there are no ordinary discoveries or hidden hits. Conditional resampling reproduces the joint law of all K pairs. Unconditional independence across lists follows from the underlying independent process. Conditioning on the paid record need not preserve the original marginal laws.

### Integer Work

Use the three prefix tables for m, x and `max(m,x)`. A hidden hit is inside the known part of its table. Every rank bound V+S is at least the final S in the corresponding table, and at most PH. The [static guide argument](../guide/proof.md) applies to each attempt. There are at most D+K original gaps for D paid slots and at most K repeats. A map from terminal IDs to paid positions takes expected O(K) construction and lookup time in total. Expected work and storage after planning are O(D+K). No ticket counts or rank sums beyond u128 are needed if PH fits. The bound assumes independent uniform random words.

### Exact Choice of the Signed Edge

The two weights in [the update](endpoints.md) have form `n/(a+b)` with `a=m_i x_j`, `b=x_i m_j`, `n=|a−b|`. All three fit in u128 for positive u64 scores. A sum can need 129 bits. After multiplying both weights by their common denominator, the proportional masses are `n₁a₂, n₁b₂, n₂a₁, n₂b₁`. Never form these products.

For a nonzero factor y let l(y) be its bit length. Set d to the largest sum of lengths for a nonzero product. Pick one of the four terms uniformly. Reject a zero product. For term `yz` with lengths `j,k` accept with three independent probabilities `2^(j+k−d)`, `y/2^j` and `z/2^k`. Retry on failure. The overall chance of selecting this term in a single attempt is `yz/2^(d+2)`. The largest-length term alone gives success probability at least 1/16. This bound is independent of how close the scores are. No trial is needed if one or both edges have zero weight. Only the final reported **magnitude** requires floating point. Compute each numerator before converting to f64.
