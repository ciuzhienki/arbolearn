# Exact Two-State Bellman Maps With a Monotone Value Difference

## Scope and Prior Work

The useful extension is a test on finite stochastic action menus and an exact representation of **both** state values. The scalar merge has precedents.
[Parallel composition on pages 6 and 7](https://theory.stanford.edu/~megiddo/pdf/twlueket.pdf#page=6)
covers parallel inversion and merging for strictly monotone piecewise linear maps.
[Lemmas 2.1 and 2.4 on arrival functions](https://sites.cs.ucsb.edu/~suri/psdir/soda11.pdf#page=3)
trace breakpoints through FIFO arrival functions. The
[Rust Road Router link loop](https://github.com/kit-algo/rust_road_router/blob/master/engine/src/datastr/graph/floating_time_dependent/piecewise_linear_function.rs#L246-L290)
advances two cursors and inverts an affine arrival segment. Its floating tie rules serve routing. Exact action comparisons here need separate treatment.
[Temporal parallel dynamic programming](https://arxiv.org/pdf/2104.03186#page=4)
uses conditional costs for deterministic control. A stochastic transition takes an expectation over its successors.

* [Clamp](../clamp/scan.py) handles a single affine segment of nonzero slope with optional saturation. Keep that cheaper representation whenever the difference qualifies.
* [Mesh](../mesh/mesh.py) already composes two coordinates on a sampled grid. [Shooting](../horizons/method.md) updates block guesses. Both target the smooth raw return of reverse-KL improvement. The exact finite representation below solves hard maximization.
* In the [public generators](../horizons/generator.rs) the minimum state-one probability minus the maximum state-zero probability is at least (995−33)/1024 for Maintenance and (576−384)/1024 for Capacity. In hard Capacity state zero switches at a positive input and state one at a negative input. The gain in transition probability is positive in both states, whereas the immediate reward changes have opposite signs. The value difference has three pieces of strictly positive slope at every layer. These facts follow from the parameter ranges alone.

## Pair and Certificate

Write the next values as (c, c+x). Fix a finite nonempty menu in each state, finite rewards, transition probabilities q in [0,1] to state one and unit discount. Menus and parameters can vary by state and time. Define

    F_s(x) = max_a (r_sa + q_sa x)
    C = F_0,   D = F_1 − F_0
    (c, x) ↦ (c + C(x), D(x)).

For earlier block A and later block B, substitution gives

    C_AB = C_B + C_A ∘ D_B,       D_AB = D_A ∘ D_B.

This is associative. A fixed block policy gives an affine payoff in x with slope equal to its probability of ending in state one. Maximizing over policies shows each Fₛ of every block is convex, continuous, and piecewise affine with slopes in [0,1]. Store the union of their genuine slope changes.

A leaf with m₀ and m₁ actions has at most m₀+m₁−2 such knots. Upper-envelope slopes increase and each distinct slope contributes at most one open piece. On the common partition D has slope q₁−q₀ for the **active** lines. Checking that all these differences are at least zero or all at most zero is necessary and sufficient for weak monotonicity, by continuity. Separation of the two raw slope ranges suffices. For example, F₀=max(0,(x−1)/2) and F₁=max(x/4,3x/4) have overlapping ranges of slopes but D has successive slopes 1/4, 3/4, 1/4. Swapping the rows reverses the sign. Signs may vary by layer. The same proof works on certified intervals if each later range lies inside the earlier domain.

## Additive Bound and Exact Retention

A common refinement for AB uses the K_B knots of B and the inverse images under D_B of the K_A knots of A. With D_B continuous and weakly monotone, each inverse image is empty, one point, or an interval. Finite interior endpoints of a nontrivial level interval are existing knots of B. On the plateau evaluate the outer pair once. This covers constant maps, rays, and repeated images without division by zero. On every remaining piece substitution is affine. Thus K_AB ≤ K_B+K_A. Only the inner difference needs monotonicity for this merge. Requiring it at every leaf closes the class under composition.

If all differences are strictly monotone on the real line, both affine tails have nonzero slope. Every real value has exactly one inverse image. If all transition probabilities are also strictly between zero and one, the union above is exact. Indeed an optimal policy for A at an inner knot finishes in state one with some probability p in (0,1). Its continuation is

    constant + (1−p) F_B,0(x) + p F_B,1(x).

It has a strict upward slope jump wherever either coordinate of B does. The optimum touches this function there and dominates it on both sides, so its left derivative is at most the smaller slope and its right derivative at least the larger. An outer knot with inverse image inside an affine piece of B survives since the input slope is nonzero. A negative input slope swaps the two outer derivatives and multiplies their difference by a negative factor, preserving the upward jump. Count coincidences once. On a bounded domain count only inverse images in its interior. On the full real line hard Capacity has 2H joint knots before coincidences. D alone can lose simultaneous equal changes in both coordinates.

The additive bound is sharp even on an invariant [0,1]. For any integer H ≥ 1 set a=1/2 and c=1/(4H). Repeat

    F₀ = 0,      F₁ = a−c + max((x−a)/2, x−a).

The increasing map sends the endpoints to a/2−c ≥ 0 and 1−c ≤ 1. Above a it subtracts c, so the inverse orbit a+jc for 0 ≤ j < H gives H distinct interior knots. From left to right the slopes are 2^(j−H) for 0 ≤ j ≤ H. This example uses boundary probabilities. The [work checks](test_knots.py) also attain the additive bound on the real line with interior probabilities.

Preserve original indices for decisions. The first line of (x/2, 0, x) wins only at zero under first-index ties and disappears from a strict hull. An inner plateau can extend this tie over an interval. Re-evaluate the original rows at each delivered suffix input, including exact endpoints.

## Parallel Cost

Let H be the horizon, M the maximum row width, N the total action count and K the sum of leaf knot counts. Count exact real operations and words. Write log n for log₂(2+n) in bounds.

1. Sort each row by slope, keep the largest intercept per slope, and form an upper hull. Parallel merge sort and balanced hull merges take O(N log M) work and O(log² M) span. Two hulls over disjoint ordered slope ranges cross once. Merge their knot lists and locate the crossing by evaluating both at the merged events, including the two tails.
2. A merge of n total pieces takes O(n) work and O(log n) span. Order the inner knots by image, reversing traversal when decreasing. Merge with outer knots, group equal runs, and insert an inverse image only for a strict crossing in a sloped piece. Include unbounded tails. Prefix scans assign piece indices and compact the output. For linear-work parallel merging, binary search the stable split of every log n output ranks, then merge each resulting O(log n) slice sequentially.
3. Each balanced time-tree level holds O(H+K) pieces. The upward pass uses O((H+K) log H) work and O(log H log(H+K)) span. Root-only construction needs O(H+K) live words beyond menus. Keeping the tree for all suffixes needs O((H+K) log H) words. Padding by identity handles uneven lengths.
4. Descend with the parent's endpoint (c,x). Give B the same endpoint and give A the result of applying B there. Retain child piece indices on the entire common refinement, including boundaries where resulting pieces agree. Any adjacent closed piece suffices at equality by continuity. One root search followed by constant work per node and parallel leaf scoring costs O(H+N) work and `O(log(H+K) + log H + log M)` span. Avoid materializing every symbolic suffix. A direct backward pass already costs O(N) work for one terminal. Measure preprocessing, storage, and the query count needed to amortize it.

### Cost of the Serial Reference

The [Python reference](reference.py) merges by a serial cursor, coalesces identical neighbors, and searches the root and each right child by binary search. It carries an odd last block to the next level. It measures no parallel span.

At level j above the leaves there are b ≤ H/2ʲ searches of right children in disjoint blocks with at most K knots in total. For b>0 concavity gives O(b + b log₂(1+K/b)) comparisons. This bound increases with b. Substitute H/2ʲ and use log₂(1+2ʲK/H) ≤ j + log₂(1+K/H). Summing over levels costs O(H(1+log₂(1+K/H))) work. The separate root lookup fits this bound because 1+K ≤ (1+K/H)ᴴ. Restoring the actions costs O(N), so total descent work is O(H+N) since K ≤ N. A path can still need O(log H log(H+K)) dependent comparisons.

These are arithmetic bounds. With b-bit bounded binary fractions and denominators dividing 2ᵇ, a length-h fixed-policy line needs O(hb+log h) bits per coefficient. An actual knot is the ratio of two coefficient differences. Reduce ratios or form them from adjacent lines. Bit cost, nearly flat slopes, and overflow can dominate. Never discard a small slope by tolerance.

## Sharp Bound for Changes of Direction

With at most m actions in each row a leaf has at most n=2m−1 pieces. Each existing affine interval meets at most n outer pieces, giving at most nᴴ joint pieces. For two actions this **3ᴴ** bound is attained with strictly interior transition probabilities. Starting with A=1, apply from inside out

    F₀ = max(x/8, A/8 + x/2)
    F₁ = max(A/8 + 5x/16, 11x/16).

The cuts are ±A/3. D at −A, −A/3, A/3, A alternates −A/16 and A/16. Replace A by A/16 and repeat. Each prior segment splits into three full traversals. Every leaf difference has slopes of magnitude only 3/16.

For m ≥ 2 choose δ>0 and α>0 with α+nδ<1. Put a=δA/n. Start the two lines with slopes α and α+δ and intercepts 0 and (n−1)a. At each cut indexed by i from 1 to n−1 in an equal subdivision of [−A,A] raise the slope by 2δ in row zero for odd i and row one for even i. Subtract 2δ times the cut from its intercept. Each row is a convex chain of m active lines. D starts at −a and its slopes alternate ±δ, so every piece covers [−a,a]. Replace A by a and induct.

This lower bound concerns explicit response curves. A continuous piecewise affine approximation with uniform error strictly below the final amplitude also needs nᴴ pieces by the alternating signs. A fixed positive error budget eventually exceeds that amplitude. One given terminal still admits linear backward evaluation. With ℓᵤ monotone runs at layer u, a more general bound is Σₜ Kₜ ∏_{u>t} ℓᵤ for the number of knots, by counting inverse images per run.

## Parameter and Arithmetic Uncertainty

Compare a surrogate with the same actions and valid probabilities. Bound
the true suffix difference by B_H ≥ |x_H| and
Bₜ = |Dₜ(0)| + κₜ Bₜ₊₁, where κₜ=max_{a,b}|q₁ₐ−q₀ᵦ|.
Use a tilde for surrogate quantities. Suppose eᵣₛₐ and e_qₛₐ bound absolute errors in rewards and probabilities. Even with unknown true parameters, valid upper bounds for |Dₜ(0)| and κₜ are the corresponding surrogate quantities plus the sum of the two row maxima of the relevant errors. Cap the latter bound at one. Set
εₛₐ=eᵣₛₐ+Bₜ₊₁ e_qₛₐ and εₛ=maxₐ εₛₐ. If E bounds difference error and W bounds maximum state-value error, initialize both at the terminal and propagate

    Eₜ = ε₀ + ε₁ + κ̃ₜ Eₜ₊₁
    Wₜ = max(ε₀, ε₁) + Wₜ₊₁.

The first bound uses the surrogate slope bound after perturbing the rows at the true input. The second uses stochastic weights summing to one. A surrogate winner a is certified against b if its gap exceeds

    εₛₐ + εₛᵦ + |q̃ₛₐ−q̃ₛᵦ| Eₜ₊₁.

Require this for every competitor. Add any certified evaluation errors. For a separated surrogate with q₁ ≥ q₀, let L=max q₀ and U=min q₁. If L>U, cap row zero and floor row one at (L+U)/2. The largest change (L−U)/2 is minimal in the maximum norm because the violating pair must close its gap. Test the opposite orientation by swapping the rows.

For a structural guarantee check separated slope **intervals** or prove the active comparisons exactly. A perturbed model can be monotone while the original folds. An unresolved knot order or winner needs exact fallback or an explicit uncertainty report. Small vertical errors give no uniform knot-location bound as an inner slope approaches zero. With inner D(x)=εx for ε>0, moving the outer hinge from zero to ε moves its inverse image from zero to one.

[Smooth value differences](chords.md) admit certified interpolation at the leaves followed by exact merges.

Run `python3 -BS checks.py` for exact backward checks of the hard examples and high-precision samples of the smooth inequalities. These checks use no experimental panels and no merge implementation.
