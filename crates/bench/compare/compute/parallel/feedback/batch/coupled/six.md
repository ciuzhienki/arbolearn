# A finite certificate to test for two signed coordinates

Use the [proof search plan](plan.md). This is a sufficient test. Failure of a coefficient test by itself would leave the underlying inequality open. All identities are in real arithmetic. For u positive on a finite menu let t be the positive teacher to student score ratio, M its u-mean and `π_i=u_i t_i/M`. Put `w_ij=(t_i−t_j)/(t_i+t_j)`, `W_ij=|w_ij|`. Use A, B and C for the mean of W² under u×u, u×π and π×π respectively. D denotes the mean product `W_il W_kj` for two independent coupled lists (i,j), (k,l). We want `(B+D)/2 ≤ KL(π ‖ u)`.

## Lower bounding the divergence

Put `L=t/M` and `P=(2u+π)/3`. Taylor's integral formula and Jensen applied with density `2(1−x)` on [0,1] give

```text
L log L − L + 1 = (L−1)² ∫ (1−x)/(1+x(L−1)) dx
                ≥ 3(L−1)² / [2(L+2)].
```

Completing the square bounds the last expression below by `(L−1)y − (L+2)y²/6`. Use `y_i=2 Σ_j P_j w_ij`. Antisymmetry gives `Σ_i u_i(L_i−1)y_i=2B` since `(L_i−1)(2+L_j)−(L_j−1)(2+L_i)=3(L_i−L_j)`. Thus for independent i,j,k drawn from P,

```text
KL(π ‖ u) ≥ 2B − 2 E_P (E_P[w_ij | i])²
           = 2B − E_P W_ij² + E_P (w_ij+w_jk+w_ki)²/3 .
```

The last equality follows by expanding the square. The cyclic sum equals `−w_ij w_jk w_ki` by the addition law for these fractions. Let R and S be the expectations of its square for independent indices with laws (u,u,π) and (u,π,π). Discard only the terms with three equal laws in the mixture. Subtract `(B+D)/2` and multiply by 54. It suffices to prove

```text
57B − 24A − 6C − 27D + 8R + 4S ≥ 0.
```

### Six independent indices

For a common coupling threshold r>0 define

```text
h_i=max(r,t_i),  s_i=min(r,t_i),  H=E_u h_i,
q_ijk=(r−t_i)₊ t_j + (t_j−r)₊ t_k.
```

The acceptance law is `J_ij = (1{i=j} u_i s_i + u_i u_j E_k q_ijk / M) / H` with k drawn from u. In particular r=1 gives the actual score coupling. Multiply the proposed inequality by `H² M²`. It is the expectation over six iid indices a,b,c,d,e,f drawn from u of

```text
 (57 t_b t_d − 24 t_c t_d − 6 t_a t_b) h_e h_f W_ab²
+(8 t_c t_d + 4 t_b t_c) h_e h_f W_ab² W_ac² W_bc²
−27 s_a s_b t_e t_f W_ab²
−54 s_a q_bcd t_f W_ac W_ba
−27 q_abe q_cdf W_ad W_cb.
```

For example, the second to last line uses one diagonal and one residual part of J. Their product leaves a factor M supplied by f. The last uses two residuals, with e and f supplying the normalizers inside q. Take the sum over all 720 permutations of the six **positions**, even with repeated labels. A pointwise proof for this sum would imply the expectation bound. Without the second line some six-tuples gave a negative sum in exploration.

### Check before accepting

Sort the six scores and use the six nonnegative gaps, including the smallest score as the first gap. For fixed scores, the three arrays h, s, q are affine in r between consecutive knots 0 and the six scores. Their values are convex combinations of their values at the endpoints. Beyond the largest score use the last value plus a nonnegative multiple of the ray `(h_i,s_i,q_ijk)=(t_max,0,t_max t_j)`. All five lines are quadratic in these arrays. Test all eight squares and the seven symmetrized cross terms of adjacent knots, including the last ray. Multiply by `∏_(i<j) (t_i+t_j)²`. Each result is homogeneous of degree 34 in the gaps. Use exact integers, checked arithmetic and the full 575,757 coefficients per polynomial. Accept this certificate only if every coefficient is nonnegative. On failure keep the violating case and evaluate its meaning. Check the expansion independently, including the signs, moments and normalization on actual menus.
