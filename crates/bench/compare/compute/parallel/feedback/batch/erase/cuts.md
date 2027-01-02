# Integrating the Missing List Boundaries

Use the definitions in [Order](order.md). Fix the support of the K terminals and the concatenated sequence of J later discoveries. The length J can be zero. For r discoveries already made let `S_r` include those labels and the terminal support. Put

```text
G_r = 1−v Σ_(i in S_r) p_i     w_r = s/G_r.
```

Until the next visible event, repeats of known labels have total mass `1−G_r` per ticket. The next visible event is either a list stop with probability `w_r`, or a particular new label j with probability `v p_j/G_r`. A stop leaves the prefix unchanged. The very last event must be a stop. Therefore the probability of the specified nonterminal sequence is

```text
w_J h_(K−1)(w₀,…,w_J) ∏_(r=0 to J−1) v p_(next r)/G_r.
```

The h polynomial sums the allocations of the K−1 other stops among the J+1 gaps. Its suffix table suffices to sample or integrate the boundaries. At gap r with n lists complete, let k=K−1−n and `F(r,k)=h_k(w_r,…,w_J)`. Before the last gap the conditional chance of a stop is `w_r F(r,k−1)/F(r,k)` (zero for k=0). The discovery probability is `F(r+1,k)/F(r,k)`. In the last gap only stops are possible. If s=1 then J=0.

## One Role at a Time

Use an extra coordinate * for the current terminal response. Consider one list and one role f, still waiting. Each transition from gap r first traverses the hidden repeats. With `a_i=p_i(f_i−s)` and `B=G_r+Σ_(i in S_r) a_i`, add `a_i/B` for every known i. Add the following contribution at the visible event.

* On a stop add `G_r/B` to *.
* On discovering j add `(G_r/B)(f_j−s)/v` to j. The role remains waiting with probability `z_f=(G_r/B)(1−f_j)/v`.

Call the resulting vector of probabilities of **new** answers `e_f`. The hidden-repeat law is unchanged by later transitions given their visible event, by the [gap calculation](../gradient.md). Stop and discovery are the only cases. A terminal response is filled in later from the [terminal moments](order.md).

### Ordered Cross Terms

Process the student m on the earlier list and the teacher x on the later list. Each state (r,n) carries the following sums over paths reaching it, weighted by their conditional path probabilities.

* P is path mass. R is survival of m in the current list.
* U is the vector sum of m responses so far, including any in the current list.
* V is the sum of m responses from **completed** lists multiplied by x survival in the current list.

Initially P=R=1 and U=V=0. Multiply every outgoing contribution by its transition probability. Add `V ⊗ e_x` to a shared result, then form `U′=U+R e_m`. At a stop pass `(P,P,U′,U′)` to the next list if there is one. At a discovery pass `(P,R z_m,U′,V z_x)` to the next gap. Add incoming paths componentwise. These formulas follow by keeping a completed earlier response until the second response appears. The two acceptances are on distinct lists so they use independent gaps given the path. No role can mark its own list twice.

Run the other direction with m and x exchanged. Transpose that result and add it to the first. Replace one or both * coordinates with the corresponding terminal probabilities. The filled matrix W sums to K(K−1) and gives the conditional expected counts for all ordered pairs of different lists. Weight edge (i,j) in the [gradient](../gradient.md) by `W_ij/[K(K−1)]`.

### Complexity

[The scan](cuts.py) never forms a matrix at every transition. Direct visible events affect one column. For the hidden contribution add the vector V divided by B, weighted by transition probability, into a buffer at gap r. For each column j a single suffix sum beginning at the discovery of j, multiplied by `a_j`, gives the complete contribution. All terminal labels begin at gap zero. The work is O(K D²) per initial support, using O(D²+KD) space for the rolling rows, coefficients, and suffix table. These are arithmetic costs. The exact reference can use much larger integers.
