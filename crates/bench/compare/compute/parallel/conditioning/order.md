# Average over Discovery Times

[Conditioning on the paid set](positive.md) takes exponential work. Keeping one more piece of information admits a quadratic algorithm. Concatenate the K lists and retain the distinct labels in order of first appearance. Call this sequence C and number its entries from 1 to d. A packet with a million repeats can have d = 1. The [reference](order.py) does not need to know the number of repeats.

## Probability of a Prefix

Use the [same notation](positive.md) on the first h labels. Let Z_j(h) be the probability that the discovery sequence of j complete lists is exactly the first h labels. For h > 0 the last ticket either starts a list or continues one. It either repeats a label already present or discovers h. Hence

```text
G_h Z_j(h) = s B_h Z_(j−1)(h) + s p_h Z_(j−1)(h−1) + ν p_h Z_j(h−1).
```

Cancel factors common to every path by writing

```text
Z_j(h) = (s/(νG_d))^j (product over i ≤ h of νp_i/G_i) z_j(h)
z_j(h) = z_j(h−1) + G_d z_(j−1)(h−1) + νG_d B_h z_(j−1)(h)/G_h.
```

Set `z_0(0) = 1`. Other values with j = 0 or h = 0 are zero. Let h be the number of labels in the first K−1 lists. Given C, the pilot must be its first h labels. Unroll the last recurrence for `z_K(d)` using `1+νB_h/G_h = 1/G_h`. The unnormalized probabilities of the possible h are

```text
z_(K−1)(h) G_d/G_h    for 1 ≤ h < d
z_(K−1)(d) ν B_d      for h = d.
```

For h = d return the pilot mean `a_h = sum_{j≤h} p_j x_j Q_j / A_h`. For the remaining cases compute one **ordered** anchor fold with the last list held out. Do not average its permutations first. Such permutations could change C.

## Integrate Repeated Labels

After removing pilot hits, the first outside occurrence must be h+1. With m labels discovered, a repeat j in (h,m] next has conditional probability `νp_j/G_h`. This event preserves the state, so the probability of completing C cancels from numerator and denominator. The remaining probability `G_m/G_h` must discover m+1, or end when m = d. All probabilities here concern the integrated sequence outside the pilot.

The ordered [anchor](../gradients/bounded/proof.md) assigns a release at j the value `v_j`, retaining fraction `r_j` unless that occurrence is the last. Write

```text
r_j = G_h (1−x_j)/(νM_h)
v_j = a_h + G_h x_j (Q_j−a_h)/(A_h + D_h x_j)
f_j = (1−r_j) v_j + [m=d] r_j (G_d/G_h) v_j.
```

The last term compensates for releasing everything on termination. It applies to the new occurrence **and every repeat in the final stage**. In stage m the expected fraction passed through a repeat is `sum_{h<j≤m} p_j (1−x_j)/M_h = 1−M_m/M_h`. The geometric sum over repeat counts is therefore M_h/M_m. Multiply by the entry retention `r_m` to obtain

```text
stage payoff   f_m + ((1−x_m)/M_m) sum_{h<j≤m} p_j f_j
mass passed    G_m (1−x_m)/(νM_m)    for m < d, else zero.
```

Start each pilot with its probability, accumulate the stage payoffs times incoming mass and pass the remainder to the next stage. For a fixed h, keep separate running sums of the two terms in f. Counting the original scan of N tickets, time is `O(N+Kd+d²)` and scratch space is `O(d)`. The probability of C can be extremely small. The scalar uses scaled weights throughout. Only the rational verification needs the final probability.

## Symmetry and Limits

Reversing the concatenated word reverses both the list order and each list. Starting at a different list boundary permutes independent lists. Both transformations preserve the law and S. Any fixed average of the resulting conditional estimates is unbiased, remains within the paid scores and has the same conditional mean given S as the full set method. Each transformed estimate has variance at most that of a single ordered holdout. This argument provides no ordering against the anchor integrated over all its own folds and permutations.

For [exact checks](test_order.py), sum over all discovery orders on a small paid set and compare to the independent conditional law. Keep draw order and acceptance heights unchanged when playing. The [development results](../../../../measurements/samples.md) (`order_screen.tsv`) show why the distinction between one fold and an integrated anchor matters.
