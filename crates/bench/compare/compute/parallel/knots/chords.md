# One Interpolation per Leaf for Smooth Value Differences

Use the [mesh setting](../mesh/proof.md) with fixed positive priors and penalties, raw expected scores, exact arithmetic, and certified input intervals. The interval of each later output must fit inside the earlier domain. Sample both coordinates on the **same** leaf knots. Their difference is exactly the chord interpolation of D. Since each Fₛ′ is a convex combination of its action probabilities, separated probability ranges imply monotone D and a monotone table of differences. Compose the pairs by the [inverse image merge](proof.md) without sampling again.

## A Shifted Chord Bound

Let f be 1-Lipschitz on the real line. On a cell [a,b] of width h>0 assume f is twice continuously differentiable and

    |f″| ≤ C (1−|f′|).

Write G for its chord and s for the chord slope. For all Ch, the following holds with r = min(h, Ch²/8).

    |f(x)−G(x)| ≤ (1−|s|) r                     for x in the cell,
    |f(x)−G(y)| ≤ r                             for y in the cell and |x−y| ≤ r.

Indeed the second claim follows from the first by paying |s|r within
the cell. Outside, bound distances to the two endpoints with the chord
weights. Their weighted mean is exactly |x−y|. Any larger radius works
by the same argument.

To prove the first, choose u(t)=t−f(t) for s≥0 and u(t)=t+f(t) otherwise.
Its derivative w satisfies w≥1−|f′|≥0 regardless of the local sign of f′. Hence |w′|≤C(1−|f′|)≤Cw. The increment of u on the cell is h(1−|s|). A zero increment or C=0 gives an affine f.
Otherwise put c=Ch and normalize position to v=(x−a)/h in [0,1]. The fraction of the increment attained by v lies between

    P(v) = (exp(cv)−1)/(exp(c)−1)      and      1−P(1−v).

In fact w(a+hv)/exp(cv) decreases weakly. After normalizing both densities to mass one, the difference can change sign only from positive to negative. Its cumulative integral is therefore nonnegative. Comparing with exp(−cv) gives the other side.

The largest distance of either bound from v is at most min(1,c/8). Differentiate v−P(v). At its maximum exp(cv)=(exp(c)−1)/c. Setting z=c/2,

    c max_v (v−P(v)) = log(sinh(z)/z) + z coth(z) − 1 ≤ z²/2.

For z>0 compare power series in z cosh(z)−sinh(z) ≤ z² sinh(z)/3. At degree 2k+1 for k≥1 this reduces to 1 ≤ (2k+1)/3. Thus z coth(z)−1 ≤ z²/3. Integrating coth(z)−1/z ≤ z/3 gives the other term at most z²/6.
Multiplying the normalized distance bound by h(1−|s|) proves the result. For C>0, the exact maximum above also gives a tighter radius [log(sinh(z)/z) + z coth(z) − 1]/C. The simpler bound avoids cancellation for small z.

For the general curvature condition the leading 1/8 is sharp at small Ch. On [0,h] take f(t)=t−exp(C(t−h))/C. Its normalized increment for u equals P, and the midpoint distance 1/2−P(1/2) is asymptotic to Ch/8. Extend f by tangent lines at both ends to obtain a global 1-Lipschitz function. At x=h/2 take y=x−r for small Ch. Then f(x)−G(y) equals the positive midpoint chord error plus s times r, so the leading constant is sharp for the shifted assertion too. This example concerns the stated function class. It need not be a Bellman row.

## Consequences

* An exact merge of the leaf tables has **every suffix difference error** bounded by the largest leaf-cell r for a common terminal. Feed the same radius through each shifted bound. Interpolated outputs stay in range by convex interpolation of endpoint differences. This gives no uniform horizon-independent bound on absolute state values or rounding errors.
* The shifted bound itself needs no monotonicity. If a table with shifted radius R is sampled again, the proof in [Mesh](../mesh/proof.md) charges R plus the new r. Apply the lemma to the exact function on the shifted cell, whose curvature bound must hold there. For a single leaf with arbitrary adaptive cells, any certified vertical chord error η suffices when η ≤ (1−|s|)r.
* Preprocessing pays for every sampled row, exact inversions, and growing knot lists. Bound errors in sampling, ordering, and evaluation separately. Verify the original policy at delivered inputs. A difference certificate alone cannot resolve a tie.

## Curvature of the Raw Return

At a leaf, Qₐ=rₐ+qₐx. The policy π maximizes π·Q−λ KL(p‖π). We propagate **F=π·Q**, the expected score before subtracting the penalty. By the [reciprocal identity](../duality/reference.md), let z>max Q solve Σₐ λpₐ/(z−Qₐ)=1. Write hₐ=z−Qₐ. Then πₐ=λpₐ/hₐ and F=z−λ. Differentiating that identity twice gives

    μₐ = (πₐ²/pₐ) / Σᵢ (πᵢ²/pᵢ)
    d = F′ = Σₐ μₐqₐ
    F″ = 2 Σₐ μₐ(qₐ−d)²/hₐ.

For example take Q=(0,x), x=1, p=(99/100,1/100), and λ=1. Then z=11/10, π=(9/10,1/10), and μ=(9/20,11/20). The derivative of the raw score is 11/20. The derivative of the optimized penalized objective is 1/10.

In state s let [lₛ,uₛ] bound the probabilities q. Since hₐ≥λpₐ, use Cₛ=2/(λ min p). Taking expectations of (q−lₛ)(uₛ−q)≥0 under μ gives

    0 ≤ Fₛ″ ≤ Cₛ Var_μ(q) ≤ Cₛ (uₛ−dₛ)(dₛ−lₛ).

The [sharper constant](../curvature/proof.md) applies directly to the same variance. A constant row slope has zero curvature. Since both curvatures are
  nonnegative and min(dₛ,1−dₛ) ≤ 1−|D′|, use
  C = maxₛ Cₛ (uₛ−lₛ). A tighter or equal substitute for u−l is max((√u−√l)², (√(1−l)−√(1−u))²). Divide (u−d)(d−l) by d or 1−d and use the arithmetic-geometric mean inequality. The endpoint cases d=0 and d=1 have zero variance. To sharpen further,
  let A=1−u_other and B=l_other. The margin 1−|D′| is at least
  min(d+A,1−d+B). The same division with these shifted denominators gives max((√(u+A)−√(l+A))²,(√(1−l+B)−√(1−u+B))²). At zero denominators use the limiting bound.

## Adaptive Cells From Endpoint Slopes

Orient the two rows so f=D increases weakly, swapping the rows for this proof if necessary. Write dₛ=Fₛ′ on the entire domain of width W>0. Each dₛ increases weakly. Put lₛ and uₛ equal to its endpoint values, or use valid global bounds, and take m=1−u₁+l₀>0. Define

    a=d₀−l₀,   b=u₁−d₁,   w=1−f′=m+a+b,
    L=log(m+a)−log(m+b).

Here a increases weakly and b decreases weakly. If a probability-based m vanishes, use the true endpoint derivatives. With finite scores, positive priors and positive finite penalties, every derivative weight is positive. A remaining m=0 then forces every q₁=1 and every q₀=0. The difference has slope one throughout and needs only one cell.

On a cell write subscripts L,R for the left and right endpoints. Set

    mᵢ = 1−d₁R+d₀L,   Δ = maxₛ(dₛR−dₛL),   ρ = 1 + Δ/mᵢ.

For x≤y, the increase in w from x to y is at most a_R−a_L, and its decrease is at most b_L−b_R. The two increments have opposite weak signs. Since w≥mᵢ, this gives max w/min w ≤ ρ. Also mᵢ=m+a_L+b_R, so ρ is at most the product ((m+a_R)/(m+a_L)) ((m+b_L)/(m+b_R)) = exp(ΔL).

For a density with maximum-to-minimum ratio at most ρ on [0,1], the normalized integral up to v lies between v/(v+ρ(1−v)) and ρv/(ρv+1−v), by bounding the two masses separately. Maximizing the distance from v gives (√ρ−1)/(√ρ+1) ≤ log(ρ)/4. This also follows from [Corollary 5.2.1 on total variation](https://arxiv.org/pdf/2309.02413#page=26) with Hilbert distance at most log(ρ). Apply this to w. The shifted chord argument now proves a sufficient local radius

    h (√ρ−1)/(√ρ+1) ≤ h ΔL / 4.

With total variation V of L over the whole input interval,

    V ≤ log(1+(u₀−l₀)/m) + log(1+(u₁−l₁)/m).

For V>0, partition into k equal increments of x/W+L(x)/V. Each cell satisfies h/W+ΔL/V=2/k and hence h ΔL/4 ≤ WV/(4k²). Replacing V by a positive upper bound turns the equality into ≤ and preserves the error estimate with that bound. A constant L needs one cell. A singleton input needs only its value. Locating the cuts requires extra derivative evaluations. For fixed interior ranges the bound has no dependence on λ or the smallest positive prior. Using actual endpoint derivatives can introduce parameter dependence through V.

An alternative uses midpoint splits and reuses endpoint evaluations. For target radius r>0 accept a cell if h≤r or

    (mᵢ+Δ)(h−r)² ≤ mᵢ(h+r)².

This test needs no logarithms, square roots, or inversions of L. A failed cell has h ΔL>4r. For T=WV/(4r), depth j has at most min(2ʲ,T/2ʲ) failures since disjoint cells share total variation V. If T≤1 the root suffices. Otherwise depth is at most ⌈log₂ T⌉. Let A be the largest power of two at most √T. Summing the geometric bounds through 2ʲ=A and then above A gives at most (2A−1)+T/A failures. The leaf count is at most 2A+T/A ≤ 3√T since A≤√T<2A. Each split costs one extra paired evaluation with derivatives.

A second acceptance test uses the row chord slopes σₛ. The supporting endpoint tangents bound each vertical row error between zero and

    ηₛ = h (σₛ−dₛL)(dₛR−σₛ)/(dₛR−dₛL),

with zero for a zero denominator. The bound is the height where the two tangent deficits meet. Their difference is controlled by maxₛ ηₛ,
so accept if maxₛ ηₛ ≤ (1−|s|)r. All comparisons above concern exact
inputs. With enclosed samples, use outward bounds on the inequalities and charge sample perturbations separately. For example, if a stored leaf difference has a uniform perturbation εᵢ and all evaluation paths stay in range, add at most Σᵢ εᵢ to the exact interpolation radius by the 1-Lipschitz property of the unperturbed chords. This assumes exact merging of the perturbed tables and still requires checking their monotonicity.

`python3 -BS checks.py` samples both signs of the exponential example with 80-digit decimal arithmetic. Exact rational checks cover three quadratic pairs at three radii, the unequal derivative weights above, and a smooth Bellman cell where only the tangent test accepts.
