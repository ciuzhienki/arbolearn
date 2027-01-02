# Projecting Score Histories on a Line

This is a finite development screen. Freeze it before computing any entry. No problem records, withheld data, neural training, or hardware benchmarks enter. The aim is to test one principle of combining checkpoint functions, including a lower bound against a continuum of weight averages.

Each of T disjoint batches observes H independent capacities C from an unknown fixed distribution. Its checkpoint is the exact H-unit ReLU function f(x) = mean of (x − C)₊ over that batch. The neuron order is observation order, with incoming weight one and outgoing weight 1/H. There is no artificial rescaling or permutation. A new load x and outside price z are independent uniform draws on [0, 1]. Choose between paying z or paying a local cost. In the individual contract the expected local cost is 1/4 + E[(x − C)₊] / 2. In the pooled contract it is 1/4 + (x − E[C])₊ / 2. Given a score g, pay locally when z exceeds 1/4 + g(x) / 2. Report exact expected decision regret to the correct contract as the primary metric. The two interpretations use identical capacity histories. The rule must know which contract to serve.

Cross H in {2, 3}, T in {1, 4, 9}, and four capacity laws.

- Wide uses equal masses at 1/4 and 3/4.
- Smooth uses equal masses at j/6 for j = 1 through 5.
- Skew uses the same five values with masses proportional to 1, 1, 2, 4, 8 in that order.
- Point puts all probability at 5/12. This is a no-noise failure check for a fixed grid.

Project keeps the continuous uniform least-squares fit of the mean checkpoint function in the space of linear splines on H equal cells. The basis, stream order, and uniform weights need no validation labels. Compare these controls.

1. Raw and Sorted average checkpoint parameters on all fixed suffix lengths from one through T. Report full histories and the best suffix for each method and cell. Give every deterministic convex time-weight rule, with any within-checkpoint permutations, a common analytical lower bound on regret for the individual contract.
2. Grid interpolates scores at H + 1 equally spaced knots. Cell groups the observed capacities in H equal bins and retains each occupied bin's mass and mean as one weighted hinge. Use half-open bins with the final endpoint in the last bin.
3. Mean uses the pooled average capacity as its single hinge. All uses the uncompressed empirical score. Both use the same HT observations. All can be implemented by a histogram on this small support. The law itself is available only to the scorer.
4. An oracle fixed-basis spline knows the population for the individual contract. Use its approximation error to separate finite variance reduction from permanent bias.

For the individual contract, compare the candidate primarily at T = 9 on Smooth and Skew at both widths. Wide tests what simple exact compression can buy. Point and the pooled interpretation are explicit failure cases. A mechanism exists if Project beats the analytical lower bound in at least one primary cell. Practical interest requires beating both Grid and Cell in all four primary cells and matching or beating All in at least one. Otherwise stop before training. These gates are for this construction only. They do not justify changing a learning default. The first bound excludes arbitrary neuron rescalings, input-dependent weights, and changing the loss or information.

Compute with finite distributions by discrete convolution, exact polynomial identities, or deterministic sums. Check a small two-batch case separately by enumerating the ordered observations and integrating the actual decisions. Require agreement within 1e−10. Report the arithmetic and state needed to update and deploy the model. Do not count the cost of calculating the whole reference table as a learner's runtime.
