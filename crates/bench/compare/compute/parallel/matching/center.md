# A Centered Contrast for Two Actions

**Use the observed slope for a fixed threshold test.** It needs only the two model scores on each sampled record and a constant number of sums. Its unnormalized score has the right expected sign. Its ratio has a small, generally nonzero bias. Neither property orders probabilities of selecting the better action.

## Design and Quantities

At one fixed state draw m ≥ 1 independent records from each of A and B, all N = 2m draws mutually independent. The conditional response law given a record z is the same under either source. Let f(z) be its mean. For the finite bias bound assume independent record-response pairs and responses in a common interval of length L. The initial mean calculations need only integrability and a conditional mean of f(zᵢ) given the complete record design. The following calculations concern a single contrast.

Write M = (A+B)/2, δ = (A−B)/(A+B), r = E_M δ² and Δ = E_A Y − E_B Y. The densities are relative to any common dominating measure. Ignore points with A+B = 0. Let δᵢ = δ(zᵢ), xᵢ = δᵢ − mean(δ), and define

~~~text
S = 2 Σ xᵢ Yᵢ
D = N−1+r                    T = S/D
H = N−1+Σ δᵢ²/N             U = S/H
Q = H−D
~~~

Here H is the observed slope magnitude, often written D̂. It lies between N−1 and N. Evaluating T requires the overlap integral r. Evaluating U and the score S−CH for a known cost difference C requires only the sampled δ values. The exact decision U > C is equivalent to S−CH > 0, with a tie going to B. Compute the centered sum in linear work, for example by accumulating sample covariance. Shifting all Y by a common constant leaves S unchanged.

Since A = (1+δ)M and B = (1−δ)M, E_A δ = r, E_B δ = −r, and Δ = 2 E_M[δ f]. Consequently E ΣδᵢYᵢ = NΔ/2. In the expansion of E[(Σδᵢ)(ΣYᵢ)], the off-diagonal terms sum to −mrΔ because the two quotas agree. Hence

~~~text
E S = (N−1+r) Δ              E H = D
E T = Δ                     E[S−CH] = D(Δ−C).
~~~

This sign identity holds for fixed C. A random threshold adds −Cov(C,H) to D(Δ−E C). Conditioning on a selection event can also change the expected contrast.

Holding the records fixed, the slopes of T and U in Yᵢ are 2xᵢ/D and 2xᵢ/H. The score has slope 2xᵢ in Yᵢ, −H in C, and 2(Yᵢ−mean(Y)−Cδᵢ/N) in δᵢ. These are derivatives on a fixed sample. Differentiating a model that also generated the sample requires accounting for its law.

## Range and Support

Let v = Σδᵢ²/N. Center Y at the midpoint of its interval. By Cauchy-Schwarz,

~~~text
|S| ≤ L Σ|xᵢ| ≤ LN√v ≤ LH,
H − N√v = (1−√v)(N−1−√v) ≥ 0.
~~~

Thus |U| ≤ L and |T| ≤ LN/D. Both bounds are attained on the batch consisting only of the two exclusive outcomes when A = (e,0,1−e), B = (0,e,1−e), 0 < e ≤ 1, and f = (L,0,0) deterministically. This batch has probability eᴺ, r = e, S = NL, and H = N. At e = 1/2 and m = 1, T reaches 4L/3. If r = 0, both contrasts vanish. If r = 1, supports are disjoint and both give the ordinary difference of sample means. More generally H is constant whenever δ² is constant within each source, so U = T in this case.

Bounding the difference does not give nonnegative weights for each action. With A = (19/20,1/20), B = (1/20,19/20), take m = 2 and a batch with one δ = −9/10 and three δ = 9/10. In mean(Y) + U/2 the coefficient of the first record is 1/4 − 1.35/3.81 = −53/508. A recursive monotonicity argument that needs nonnegative action weights cannot rely on the contrast bound.

## A Finite Bias Bound

Let a be the essential range length of δ under M. For b take the larger of the essential range lengths of δ² under A and under B. Using its range under M also works. If only the general bounds a ≤ 2 and b ≤ 1 are available, the last inequality below needs no integrals.

~~~text
|E U − Δ| ≤ L[2(N−1)ab + b²]/(4ND²)
          ≤ L(1−3/(4N))/D²
          ≤ L(1−3/(4N))/(N−1)².
~~~

**Proof.** The exact identity D²U = DS − SQ + UQ² yields

~~~text
D²(E U − Δ) = −Cov(S,H) + E[UQ²].
~~~

The second term has magnitude at most L Var(H) ≤ Lb²/(4N) by independence. To bound the first term, use

~~~text
S = (2/N) Σ_{i<j} (δᵢ−δⱼ)(Yᵢ−Yⱼ).
~~~

Fix all pairs except i. For a fixed j, the range of the product involving i has length at most aL. To see this, write the endpoints of the two differences as [−u,v] and [−s,t] with all four lengths nonnegative. The extrema on the rectangle occur at corners. The range length is max(us,vt) + max(ut,vs) ≤ (u+v)(s+t) ≤ aL. Thus S has conditional range length at most 2(N−1)aL/N.

The conditional expectation of δᵢ² given the other pairs is constant. Therefore Cov(S,δᵢ²) equals the average conditional covariance. By Cauchy-Schwarz and the range bound on variance, its magnitude is at most a quarter of the product of the two conditional range lengths. Averaging over i bounds |Cov(S,H)| by (N−1)abL/(2N), proving the result.

This bounds a signed mean error in absolute value. A small mean error does not protect a close decision, control the error in an individual batch, or survive conditioning on a selected action.

## The Sharp Order on Two Outcomes

Use A = (3/4,1/4), B = (1/2,1/2), and deterministic f = (1,0). Then Δ = 1/4, δ = (1/5,−1/3), r = 1/15. With m = 1 the records differ with probability 1/2. On that event S = 8/15, H = 242/225, T = 1/2, and U = 60/121. Otherwise S = 0. Consequently

- E U = 30/121, with bias −1/484. With a single possible outcome both contrasts are zero.
- At C = 1/4, E[S−CH] = 0 but E[max(S−CH,0)] = 119/900. Conditional on selecting A, E[T] = 1/2.
- Reusing T as the threshold gives E[S−TH] = −1/450 despite E T = Δ.
- Reusing a common uniform variable for the two Bernoulli draws gives mismatch probability 1/4 and E T = 1/8. Independence matters.

For any m let K count first outcomes. It is the sum of independent binomials with m trials at 3/4 and 1/2. Then

~~~text
S = (16/15) K(1−K/N)          H = N−1+1/9−16K/(225N)
E K = 5N/8                    Var(K) = 7N/32
E[(K−E K)³] = −3N/64
Cov(K−K²/N,K) = (1−2 E K/N) Var(K) − E[(K−E K)³]/N = (6−7N)/128
Cov(S,H) = (14−12/N)/3375     Var(H) = 56/(50625N).
~~~

Here 0 ≤ U ≤ 1. Hence 0 ≤ E[UQ²] ≤ Var(H) < Cov(S,H), so the bias is strictly negative for every m. Since D/N tends to one,

~~~text
lim N²(E U−1/4) = −14/3375.
~~~

The order in the finite bound is sharp even on fixed, strictly positive, two-outcome laws. The argument does not claim optimal universal constants.

## What the Known Slope Minimizes

Let c depend on the records, known laws, source labels or auxiliary randomization, with fixed construction across response functions. Assume square integrability and Σcᵢ = 0 on each batch. The conditional means given all design information must still be f(zᵢ). Suppose c·Y is unbiased for Δ for every f. No symmetry restriction is needed.

The single test function f = δ gives E[c·x] = 2r. The shifted and scaled function (1+δ)/2 also suffices if responses must lie in [0,1]. The identity for S at f = δ gives E‖x‖² = rD. Thus for c* = 2x/D,

~~~text
E‖c‖² = 4r/D + E‖c−c*‖².
~~~

In fact the one moment E[c·x] = 2r is enough for this norm identity. If the conditional covariance of Y projected onto the zero-sum subspace equals σ² times the identity there, expected conditional noise variance equals σ² E‖c‖². Independent common-variance residuals suffice, and a shared additive noise can cancel. For constant σ² > 0 the minimizer is unique up to null sets. At σ² = 0 the noise criterion cannot distinguish estimators. Dropping batch centering admits the unbiased coefficients 2δᵢ/N with smaller expected squared norm 4r/N when 0 < r < 1.

**Limits of the claim.** Take m = 1, A = (1/2,1/3,1/6) and B = (1/6,1/3,1/2), indexing outcomes from zero. Let G use only unordered pair {0,2}, which has probability 5/18. On that pair G = (6/5)(Y at 0 − Y at 2), and elsewhere G = 0. This symmetric, centered contrast is unbiased for every f. Its expected squared coefficient norm is 4/5, versus 4/7 for T. Yet it has zero conditional noise on pairs {0,1} and {1,2}. Three consequences follow.

1. For f = (0,1,0) and independent fair noise ±1/4, total variances are 23/196 for T and 1/20 for G. Variation in the conditional means matters.
2. If conditional noise variances by outcome are (1/16,1,1/16), expected conditional noise variances are 11/98 for T and 1/20 for G.
3. Choosing whichever has smaller squared coefficient norm after seeing the batch gives expectation 5/21 for f = (1,0,0), whereas Δ = 1/3. Selection based only on the records can still violate the required moment.

## Independent Checks

From this directory run the following using only Python's standard library.

~~~sh
python3 -BS check.py
python3 -BS bounds.py
~~~

The first script checks three response basis functions on 200 designs, plus the two- and three-outcome examples. The second checks 1,800 design-response combinations, including equal and disjoint laws, a separate random continuation example, and the two-outcome convolution through N = 1,024. All probability calculations and inequalities use exact fractions. Only the printed decimal summaries are rounded. The largest observed fraction of the support-specific bias bound on the finite grid was 80/243. These finite checks support the algebra and do not replace the proof.
