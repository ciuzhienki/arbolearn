# Repair the raw variance calculation

The [first exact comparison](flat-plan.md) stopped after 100 menus. At counts (1,31,1024,32768) and a=s=1/50 the predicted raw variance minus ordered variance was **negative** on the first axis, about −3.29e−6. Conditioning cannot have this effect. The first checker had SHA-256 `21f53d0a1bfb9304c9d2ada972cb0f6373563abaa461e0eaa7468bf65be9c4fc`. Retain the failed calculation as a negative control.

An independent derivation identified the same defect. Write `d=δ−E_pδ`, `σ²=E_p d²`, `c=‖p⊙d‖²`, and `τ=σ²−c`. The variance of one edge's projection on an endpoint is not in general τ/4. The term `d_i p/2` must remain in that projection. For p=(0.8,0.1,0.1) and δ=(0,1,−1), the correct variance is 0.068 while τ/4 is 0.045.

Compute the exact projection directly by averaging the two-point kernel conditional on each possible label. Verify it against `[(1+‖p‖²)σ²−3c]/4`. Check the resulting raw variance, the intermediate inequality replacing the projection variance by τ/2, and the original target. The two-sample orthogonal decomposition supports this inequality without the erroneous equality. Retain the same registered inputs, all identities and all principal minors. This consumes the one correction. No change to the estimator or to the stated bound.
