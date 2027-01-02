# What the Signed Pair Borrows

## Two Accepted Samples

[Corenflos and Särkkä, Algorithm 1 and Proposition 1](https://arxiv.org/pdf/2201.09585) couple two proposals and use one acceptance uniform. When only one side accepts, complete the other marginal. The [authors' code](https://github.com/AdrienCorenflos/coupled_rejection_sampling/blob/8f71992c4210f8ec021e342000845be0b4ccf5f9/coupled_rejection_sampling/coupled_rejection_sampler.py#L60-L112) shares a log uniform across tests. Here the proposals coincide and the unobserved continuation supplies the remaining draw. The [gap calculation](joint.md) works after a different observation, the compressed record of a whole batch planned before seeing either score. Sharing the uniform is important to the joint law in the [certificate](certificate.md).

### Sampling a Signed Gradient

[Zhang and Li, Distillation with Errors](https://arxiv.org/pdf/2611.27131) use the two signs of an available full logit gradient, sampling one index from each in §3.1, then considering geometry and stratification in §3.2. Appendix B.3 studies on-policy distillation. The signed pair idea is already useful when the full forward pass is affordable. Here neither normalization constant is available. A single paid record may omit almost every score. The [crossed pair](endpoints.md) is unbiased over records. Its conditional mean on a given record will usually differ from the full gradient. The training gains in that paper do not transfer automatically.

[Efficient Unbiased Sparsification](https://arxiv.org/pdf/2402.14925), Theorems 1 and 2, analyzes preservative sparsification for nonnegative inputs. The separate positive and negative budgets allow direct use of the heavy and light rule on each part. Our short second-moment argument allows signed competitors even on a coordinate with fixed conditional sign. One-dimensional systematic sampling realizes the required inclusion probabilities. The coupling between the two signs can still affect the feature risk.

### Which Queries Cost Money

[Lin, Liu and Lin, Theorem 3.1, Corollary 3.3 and Appendix E](https://papers.neurips.cc/paper_files/paper/2025/file/42b7c2f6d320d1fe1afa899a6319d6d7-Paper-Conference.pdf) give an obstruction for estimating the full softmax with a fixed smaller sample under their information assumptions. Here K limits lists. The random number of queried slots can reach the entire support, even for K=2. A known positive floor and finite ceiling are necessary for the stated planner. A hard cap on forward calls would need a different analysis.

[Bendada, Two-Level Softmax Sampling Done Right](https://arxiv.org/pdf/2610.10483) uses additional structure. The [reference implementation](https://github.com/bendadaw/neurips-2ls/blob/main/ivf_softmax.py) (blob `2f3bf37771f7cd0195e7fdaa93b242618c3327e6`) uses clusters of output vectors and corrections for their sizes and dispersion. An index and its refresh cost matter when comparing with a bounded score oracle. Neither an index nor embeddings of unqueried slots are inputs to the joint algorithm.
