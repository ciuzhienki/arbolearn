# How Many Pairs Need to Interact?

Take K independent lists as in [the paired label](pairs.md), K ≥ 2. Use the [common acceptance coupling](features.md) or integrate it out. Fix a graph **before** observing the lists. Give each unordered pair (i,j) a nonnegative weight `w_ij` summing to one over pairs. Omit loops. Write `d_i` for the sum of weights incident to i and `C=Σ d_i²`. Use both orientations on every edge, giving equal weight to each. Add the resulting correction to u for a detached label, or negate the correction for an estimate of `u−π`.

Uniformly over finite positive priors, feasible proxies and teachers, at each fixed floor strictly between zero and one, the sharp constants are

```text
E ‖Y−π‖²₂                   ≤ C KL(π ‖ u),
E ‖Σ_l φ_l (Y_l−π_l)‖²      ≤ 2 R² C KL(π ‖ u).
```

The second line is for features contained in a Hilbert ball of radius R. The constants are sharp for the raw construction and for integration on individual discovery orders. The claims include any fixed action count of at least two. For a student distinct from u, the [projection](pairs.md#choosing-a-feasible-student) allows replacing the divergence by the larger student divergence.

## Variance Identity

Let F be the symmetric two-list kernel in either output space, centered at its expectation. For independent lists X and Z, define `g(X)=E[F(X,Z)|X]` and `b(X,Z)=F(X,Z)−g(X)−g(Z)`. The residual has zero conditional mean given either argument. The variances G and B of g and b satisfy `Var(F)=2G+B`. Distinct residuals are orthogonal even for edges sharing one vertex, by conditioning on the shared list. The same holds between any residual and any one-list term. Hence

```text
Var(Σ_{i<j} w_ij F(X_i,X_j)) = C G + B Σ_{i<j} w_ij²
                              ≤ (C/2) Var(F).
```

The last inequality uses nonnegative weights, since each squared degree includes all incident squared weights. Apply the [two-list bound](sharp.md) and its [feature version](features.md). Conditioning on any recorded information can only decrease squared error, provided the conditional mean is computable from the paid scores. Combining the two discovery orientations on complete tickets is one such operation.

### Lower Limit

Use the binary [fixed-floor example](fixed.md) and its notation. Let `I_i` indicate that list i contains the rare label. The `I_i` are iid Bernoulli(z). Its student draw is rare exactly when `I_i=1`. A rare teacher draw also requires discovery and has probability b. Thus its conditional probability given `I_i=1` is b/z, tending to one as t tends to zero. This works for either orientation and after integration on discovery orders. The indicators are retained by all these operations.

Every mixed endpoint contributes the same correction `t(e_common−e_rare)/(2−t)`. Conditional on the indicators and dividing by t, the limiting correction is therefore `(e_common−e_rare)/2` times the total weight across the cut. Its variance lower bounds the limit inferior of the scaled risk by conditional Jensen. Now let ε decrease to zero. The event where list i alone is rare has probability `z (1−z)^(K−1)`. On this event the squared limiting norm is `d_i²/2`. The squared mean and all multi-rare contributions are `O(z²)`. Divide by the corresponding KL coefficient `z(1−z)/2` to get C. Opposite scalar features multiply the squared error by `2 R²`. For larger menus let the extra common masses approach zero by continuity, first at fixed ε and t. For the lower bound it suffices to retain the indicators and take this limit in the bounded raw conditional expectations.

Discarding which list made a discovery can invalidate the cut argument. The [universal lower bound](fixed.md) still applies to unbiased estimators in the same experiment.

### Plans and Their Limits

Since `Σ d_i=2`, equality in `C≥4/K` requires every degree to equal `2/K`. For even K use a matching with weights `2/K`. For odd K use one triangle with weights `1/K` and match the rest with weights `2/K`. These are the sparsest positive balanced plans. Any vertex with one edge must use its entire degree there, forcing the other endpoint to have only that edge. With odd K at least three vertices remain after removing such pairs, each with at least two edges. This gives a minimum of `(K+3)/2` edges.

A star with equal weights has `C=1+1/(K−1)`. Always reusing the same list can lose the entire rate. Even a balanced sparse plan can have higher variance than the complete graph at a particular distribution. The identity gives the exact penalty `B[Σ w_ij²−2/(K(K−1))]`. For random plans independent of the tickets, average both sides over the plan. Balanced *expected* degrees alone do not suffice. Using the realized costs to choose edges can even change the mean.

### Related Work

The variance decomposition is the order-two incomplete U-statistic calculation. [Equireplicate designs](https://arxiv.org/pdf/2510.20755) study minimum variance at a fixed number of distinct equal-weight pairs. The authors' [even and odd constructions](https://github.com/CaesarXVII/IUstat_equireplicate_designs/blob/184985c1cef5f5315040156191c79050189adc3c/sim_study_functions.R#L7-L73) use a common integer replication count. Here weights can differ and the endpoint is a uniform ratio to divergence for a particular kernel.
[Direct sampling of informative pairs](https://arxiv.org/pdf/2606.02345)
targets an empirical pairwise objective with auxiliary information. Using such selection on paid lists would require a new check of the inclusion probabilities and the risk bound.
