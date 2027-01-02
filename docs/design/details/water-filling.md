# Water-Filling

This derivation shows how an allocator assigns `k` visits in one solve, states the conditions under which the solve equals `k` greedy steps, defines the degenerate cases, and gives the algorithms. It supports the [allocation](../allocation.md) design.

## Setting

A node has edges `a = 1, ..., b` in its support. For each edge, `N(a)` counts completed visits and `n(a) = N(a) + in_flight(a)` adds the visits in flight. The allocator chooses integers `x(a) >= 0` with `sum x(a) = k` over the support; the [routing](routing.md) algorithm then clips each `x(a)` to the capacity of its edge and returns the excess. Allocating before clipping is deliberate: a capped edge keeps its share instead of passing it to its siblings ([support and capacities](../allocation.md#support-and-capacities)).

## Separable Monotone Marginals

Suppose that each edge has a sequence of marginal scores `m_a(0) >= m_a(1) >= ...`, where `m_a(t)` is the score of giving edge `a` its `(t + 1)`-th unit in this packet, and that the scores of one edge do not depend on the increments of other edges. Then the greedy rule, which gives each unit to the edge whose next marginal is largest, assigns the `k` largest scores of the multiset `{ m_a(t) }`, with ties broken by a fixed order.

Proof sketch: Greedy never assigns a score smaller than one it skipped, because each sequence does not increase; if a final assignment omitted a larger score than one it contains, exchanging the two would contradict the order in which greedy picked them. Weak monotonicity suffices, which covers edges whose marginals are constant.

The condition that marginals do not depend on other edges is what packet semantics provides: within a packet, values, completed values, and the parent count are frozen ([packet semantics](../allocation.md#packet-semantics)).

## Ties and the Exact Algorithm

The greedy rule gives each unit to the largest next marginal. The [allocator](../../../src/alloc/_waterfill.rs) compares the ordered bit patterns of scores, breaking ties by lower edge index. The stored order favors the higher prior, then the action that the environment listed first. A scan suffices for a single unit.

For two edges, call the number of units that fit `m`. The split must respect the remaining capacity of each edge. To check whether edge zero can take `t` units, compare its last score at that split with the next score of edge one after `m - t` units. As `t` grows, the first score cannot rise and the second cannot fall. Bisection finds the largest feasible `t` for which edge zero wins, including a tie. The search starts at the minimum forced by the capacity of edge one, so it never asks a full edge for another score. Even the largest 32-bit packet takes at most 64 score evaluations.

For more edges, a tournament tree holds the next marginal of every edge in its leaves. Each internal node records the winner between its two children. Building it takes `b - 1` matches for `b` edges. After each unit, only the path from the winning leaf to the root needs new matches. A full edge loses every match to an available edge. The cost is `O(b + k log b)`. The [measurements](../../performance.md#allocating-a-packet) include widths that are not powers of two.

For packets averaging at least 2,048 units per edge across more than two edges, the general allocator searches the ordered bit patterns of floating-point scores for the largest threshold with at least `k` marginals at or above it. Each comparison counts a prefix of each edge's monotone sequence by bisection. The allocator takes all strictly better marginals, then consumes the tie in increasing edge order. This works even when rounding gives several consecutive units the same score. A property test compares the result with greedy allocation ([verification](../../verification.md#exact-tests)). Linear deficits allow a [shorter search](#count-units-above-a-threshold).

## Index Rules

For PUCT with a frozen factor `C = c * sqrt(1 + sum n(a))`, where `n(a)` counts completed and in-flight visits, the marginal of the `(t + 1)`-th unit is

`m_a(t) = Q(a) + C * P(a) / (1 + n(a) + t)`.

Its count above `tau` is unbounded if `tau < Q(a)`, or if `tau = Q(a)` and `C * P(a) > 0`; zero if `tau >= Q(a)` and `C * P(a) = 0`; and `max(0, ceil(C * P(a) / (tau - Q(a)) - 1 - n(a)))` if `tau > Q(a)` and `C * P(a) > 0`. An unvisited edge takes the parent value reduced by first-play urgency, `V(parent) - fpu * sqrt(visited prior)` ([allocation](../allocation.md#index-rules-by-water-filling)). The factor `sqrt(1 + sum n(a))` counts the evaluation of the node as one visit alongside completed and in-flight visits, keeping a fresh node well defined [@silver2018general].

For UCT, `m_a(t) = Q(a) + c * sqrt(ln(parent) / (n(a) + t))`, with `parent = 1 + sum n(a)` frozen at allocation. This includes earlier visits in flight. For `n(a) + t = 0` the score is positive infinity, so all eligible edges get one unit before any gets a second [@kocsis2006bandit]. The next units use the parent value until the first result arrives. Equal scores favor higher priors, then evaluator order.

The frozen factor is a definition, not an approximation that we claim to be harmless. In sequential PUCT, `C` grows with every unit, which scales the exploration terms against the frozen `Q` and can reorder edges whose scores are close. For trackers, the gap was measured in Othello endgames, and drivers cap packets at a thirty-second of the budget ([packet size](../allocation.md#packet-size)); for index rules it is not yet measured.

### Pending Values

A virtual loss `L` replaces the value of each pending visit. Let `v` be the number of completed visits, `f` the number already in flight, `n = v + f + t`, and `B = C * P`. For `n > 0` the next score is

`m(t) = L + v * (Q - L) / n + B / (n + 1)`.

If `L > Q` the score can increase. This happens even with a conventional loss when the observed return drops below that loss. A binary split can then award a packet to an edge that loses the first unit and would never win a later one. With no exploration, one visit at `-0.5` on the first edge, four at `0` on the second, and `L = 1`, the second edge wins all eight units.

Use each edge's running minimum. When an edge first wins at a given minimum, the other edges keep their scores until it stops winning. Repeating that minimum in place of every higher score preserves the winner, including the fixed tie order. Applying this argument to each winning run preserves the whole allocation.

Computing that minimum needs only `min(m(0), m(t))`. For positive `n` the sign of the next difference is the sign of `v * (L - Q) - B * n / (n + 2)`, which can only change from positive to negative. If `v = f = 0`, the first unit uses first-play urgency and every later score is `L + B / (t + 1)`. Both cases put the minimum at an endpoint. The usual worst-case loss needs no extra comparison.

### Finite Exploration

The graph and sampled planners share the UCT index. Sampled search keeps its chosen logarithm and tie sampler. A graph packet includes visits in flight. For large finite coefficients, the planners scale both the value and bonus by one common power of two before multiplication. PUCT also scales the first-play reduction and pending values. This keeps the first UCT visit ahead of every completed edge, even at the largest finite coefficient. The device kernels give unseen UCT edges explicit priority and apply the same scaling principle in both precisions.

The [paired estimate](../../../src/alloc/_noise.rs) of the UCT coefficient is the root mean square of differences between independent returns. If a difference exceeds `2^479` in magnitude, the estimator scales all differences by `2^-546`. The first such square exceeds `2^-134`, so even after dividing by the maximum number of pairs the mean exceeds `2^-198`. Taking one square root of the mean avoids rounding the ratio of two square roots up to an overflowing result. Six pairs of the largest finite return and zero exercise this boundary.

## Target Trackers

A tracker is given a distribution `pi` over the support and the total `T = sum n(a) + k` after the packet. The deficit of edge `a` is `d(a) = pi(a) * T - n(a)`, and the marginal of its `(t + 1)`-th unit is `d(a) - t`, which decreases by one per unit and does not depend on other edges. Water-filling therefore applies. With `k = 1`, the rule picks `argmax pi(a) - n(a) / (sum n + 1)`, which is the interior selection of Gumbel MuZero [@danihelka2022policy].

For `k > 1`, the tracker allocates by largest remainder against the quota at the end-of-packet total. With `pi = (0.05, 0.64, 0.31)` and `n = (0, 6, 3)`, three sequential steps give `(1, 1, 1)`, whereas one packet of three gives `(0, 2, 1)`. Since `sum d(a) = k` when `pi` sums to one over the support, an unclipped tracker never gives a unit to an edge with a negative deficit.

### Count Units Above a Threshold

Let `D` be the largest initial deficit. The [tracker](../../../src/alloc/_tracker.rs) probes levels `tau = D - m` for integers `m` from zero through `k`. The number of marginals strictly above the level starts at zero and cannot decrease as `m` increases. For each edge, start with `max(0, ceil(d - tau))` and check the boundary using the same rounded `d - t` comparison as the greedy rule. Subtract each count from the remaining budget, stopping as soon as an edge would exceed it.

Bisection finds an affordable prefix in at most 32 probes, even when a tie occurs at zero. The tracker takes the prefix and lets the general allocator finish from those counts. Every selected marginal exceeds every remaining one, so this preserves the greedy order at the cutoff. If two adjacent levels round together, the monotone count still gives a valid prefix.

Dense and sparse tracking use this shortcut for fresh packets with more than two edges when `floor(k / b)` exceeds the bit length of `k` plus two. The two extra scans find the maximum and write the final counts. The explicit `track_threshold` function also probes smaller packets. The general allocator handles earlier allocations, non-finite scores, and deficits of magnitude at least `2^52`. The [timing test](../../../src/alloc/_tracker/_cost.rs) checks all three paths against each other.

### Keep the Whole Untouched Mass

Only the first `k` untouched edges can receive a visit. All eligible edges contribute to the denominator. For example, suppose a visited edge has one visit and weight four, and eight untouched edges each have weight one. For the next visit, the visited edge's deficit is `8 / 12 - 1`, and each untouched deficit is `2 / 12`. Keeping just the first untouched weight would give `8 / 5 - 1` and `2 / 5`, reversing the choice.

When the [store](../../../src/search/_store/_blocks.rs) removes a dominant prior, subtraction can lose a small remaining mass. It sums the untouched probabilities again if the removal exceeds half the cached mass and the remainder is at most the original edge count times `f64::EPSILON`. This keeps repeated visits to a long tail of equal weights cheap. [Decision](../../../src/search/_route/_tracker.rs) and [chance](../../../src/search/_chance.rs) allocation apply the same check to temporary exclusions. They sum masked roots and restricted prefixes over the eligible edges directly, leaving the shared cache intact.

## Regularized Policy

[Grill et al.](https://proceedings.mlr.press/v119/grill20a.html) [@grill2020monte] define `pi_bar = argmax_y q . y - lambda_N * KL(pi_theta || y)` with `lambda_N = c * sqrt(N) / (N + b)`. In Rust, `Interior::Regularized` normalizes completed values to unit range on the positive prior support. This sets the strength in units of the observed range, with no user-supplied constant. Here `N` is the completed node count including its evaluation, at least one, and `b` counts eligible actions. When the values are equal the target is the normalized prior.

The [solver](../../../src/alloc/_regularized.rs) uses `pi_bar(a) = p(a) / (z + (max q - q(a)) / lambda_N)` for normalized positive priors `p`, and zero elsewhere. This substitutes `z = (alpha - max q) / lambda_N` to avoid subtracting nearby numbers at high visit counts. Total probability decreases monotonically with z. Its root at mass one lies between the prior mass on maximizing actions and one. The [shared root solver](../../../src/root/_prior/reverse.rs) starts Newton iteration at the lower bound on `1 / M(z) = 1`, where `M(z)` is the total mass. The reciprocal of mass is increasing and concave. For `r = 1 / (z + gap)` the sign of its second derivative follows from `E[r²]² <= E[r] E[r³]` with expectations under the prior. Each probe tightens the bracket. After ten steps, or if progress stalls, bisect the ordered bits of the remaining positive interval. Stop when the endpoints are adjacent. A [reference test](../../../src/root/_prior/reverse.rs) checks the exact upper endpoint against arithmetic bisection on 4,096 rows. The allocator groups untouched actions of equal value by their total prior for the solve, then distributes that mass in proportion to the individual priors. At most the first k untouched actions compete for a packet of k visits.

## Sequential Halving

Sequential halving at the root considers `m' = min(m, b)` candidates, where `b` counts the support edges with a positive prior. The schedule of `mctx` gives the new visits that the chosen candidate must have before each simulation: each phase adds `max(1, floor(n / (ceil(log2 m') * m_r)))` visits to each of its `m_r` survivors, where `n` is the whole budget; the survivors halve down to two, and phases with two survivors repeat until the schedule reaches `n` entries; with `m' = 1`, the single candidate receives every visit [@danihelka2022policy]. The implementation reads the schedule as phases: a run of equal entries is one round over the survivors, consecutive rounds of the same length form a phase, and each phase becomes a number of survivors and a quota of new visits that each must reach. Within a phase, each unit goes to the survivor with the fewest new visits, completed or in flight, ties by the Gumbel score and then by index, which reproduces the order of `mctx` one visit at a time and stays consistent when routing returns visits. When every survivor has reached its quota, the next phase starts only after every result of the current one has returned, keeping the survivors with the best scores. A truncated last round becomes a phase with fewer survivors, which is how `mctx` ends with the best-scoring candidates among those with the most visits. Quotas count the new visits of this search. The search stores a quota per phase and fills complete rounds by bisection on the visit count. Only the partial round needs individual tie breaks. Exact children absorb visits until a proven decision stops the search.

## Degenerate Cases

| Case | Definition |
|---|---|
| Fresh node, no visits | Parent counts include the evaluation. Completed values equal the evaluation and the regularized policy returns the normalized prior. |
| No visited edge with positive prior | `v_mix` equals `U` |
| Edge with zero prior | Zero target when a positive prior remains. Decision tracking uses uniform priors if blocking removes all positive priors. PUCT gives the edge a constant exploration bonus of zero. UCT still gives it a first visit. |
| All completed values equal | Normalized values are zero, so `pi'` equals the prior |
| Support empty | The node places nothing and returns `k` |
| `k` exceeds what the edges can take | The allocation still sums to `k`; clipping in [routing](routing.md#route) returns the excess |
