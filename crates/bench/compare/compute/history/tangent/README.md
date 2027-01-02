# A Directional Step with One Observation per Action

A full gradient step scaled by the local output curvature and followed by uniform parameter averaging (UM) cleared **five of six** return checks. On Reserve, it missed the margin against the row projections (K). The [frozen rule](protocol.md) closed the study before validation and blind evaluation. Keep the existing defaults. The results identify a sample benefit of averaging on two familiar tasks and a reason to investigate the cost of K.

## Policy Returns

Each task has 12 development histories and 24 fresh screening histories. A history binds the common initialization, outcome stream, and permutation for related fits. A pass draws one outcome for each of the 90 training pairs. The primary ReLU network has one hidden layer of width 32 and uses the full pass per update. The table gives mean discounted returns at 96 and 768 passes on 24 held-out starts under the nominal law.

| Procedure | Dispatch 96 | Dispatch 768 | Reserve 96 | Reserve 768 |
| --- | ---: | ---: | ---: | ---: |
| UM (squared loss and mean) | 0.789411 | 0.798531 | 0.292714 | 0.299208 |
| U (same fits and last weights) | 0.751652 | 0.737408 | 0.277217 | 0.273362 |
| K (scaled row projections and mean) | 0.790320 | 0.798429 | 0.294280 | 0.299712 |
| H (Huber gradient and mean) | 0.788357 | 0.801105 | 0.292517 | 0.299318 |
| A, selected Adam | 0.787169 | 0.798780 | 0.286680 | 0.292706 |
| G, fixed Adam | 0.786440 | 0.797279 | 0.292233 | 0.298002 |
| P, empirical planning | 0.785808 | 0.800613 | 0.295909 | 0.303826 |

UM takes a step along the negative gradient of half the mean squared residual, holding the successor targets fixed. Its multiplier divides the squared gradient norm by the mean squared directional derivative. The targets use the current model. Each post-update model enters one running sum. Only the mean is needed at inference. There is no rate choice, second outcome, target copy, or optimizer moment. The [update](optimizer.rs) requires a directional derivative. Changing an Adam learning rate alone would preserve its moments and would produce a different step.

The [development grid](../../../../measurements/samples.md) (`selection.tsv`) shares 16 fits across 32 choices. It scores two dates with independent labels at training positions. Both primary winners used mean weights and a target period of 14 updates. Dispatch selected squared loss and 0.016. Reserve selected Huber and 0.032. G used Huber and 0.016 with periods 14 and one respectively. The [empirical planner](tape.rs) exploits known position order to interpolate observations between adjacent anchors. It won both long comparisons against UM and cost much less here. Its applicability depends on this extra structure.

## Decision and Failure Cases

For each history, subtract the control return from UM at both stops and average the differences. The standard error uses 24 paired histories. Worst reports the smallest single difference. The [primary decision](../../../../measurements/samples.md) (`decision.tsv`) required a mean of at least −0.0005, both stop means of at least −0.002, at most two severe histories per comparison, and separate time and price checks.

| Task | Control | Early | Late | Mean | Standard Error | Worst |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Dispatch | A | +0.002241 | −0.000249 | +0.000996 | 0.001162 | −0.01951 |
| Dispatch | G | +0.002971 | +0.001253 | +0.002112 | 0.001645 | −0.02320 |
| Dispatch | K | −0.000910 | +0.000102 | −0.000404 | 0.000676 | −0.01733 |
| Reserve | A | +0.006034 | +0.006502 | +0.006268 | 0.001029 | −0.01865 |
| Reserve | G | +0.000481 | +0.001206 | +0.000844 | 0.000860 | −0.01817 |
| Reserve | K | −0.001566 | −0.000504 | **−0.001035** | 0.000597 | −0.01794 |

No primary comparison lost 0.025 or more at either stop in any history. Even zero of 24 gives a one-sided 95% binomial upper bound of 11.7% per comparison. The controls and stops share histories. These screening tolerances establish neither significance nor equivalence. Under the [changed outcome probabilities](../../../../measurements/samples.md) (`paired.tsv`), UM gained 0.009184 and 0.003846 on average against A but suffered two and three severe losses respectively. This change affected evaluation only. Both task families were familiar.

The [policy matrix](../../../../measurements/samples.md) (`policies.tsv`) separates training starts, intermediate positions, and shifted dynamics. Action agreement need not predict return. At 768 passes on Dispatch, UM hit the optimal action 80.9% of the time versus 76.7% for A, yet returned slightly less. The [maximum gap](../../../../measurements/samples.md) (`rates.tsv`) on 20 successor states compares taking the maximum before and after averaging scores across histories. For Dispatch at 768 it fell from 0.08947 on the online models to 0.00228 on the mean models. This measures dispersion across histories. It cannot identify target bias.

### Group Size and Clocks

On the two-layer network, UM gained 0.004874 and 0.000817 against separately selected Adam settings at equal samples. In six shuffled batches of 15 per pass the changes were +0.003126 and −0.008242. Both small-batch comparisons had one severe loss. Matching update counts in the small batches instead used 16 and 128 passes. The [Reserve differences](../../../../measurements/samples.md) (`contrasts.tsv`) against A then changed sign from +0.015643 to −0.006207 across the two stops. Reducing the batch size changes the amount of data per update and the target age in observations.

The [fixed-network check](../../../../measurements/samples.md) (`groups.tsv`) held the model, training rows, and labels constant. At the late stop, the root mean squared deviations of the six group gradients from the full gradient were 0.239 and 0.137. Splitting also changed the mean decrement. The norms of the contributions from changing the mean rate and from its covariance with gradient fluctuations were 0.091 and 0.090 on Dispatch, and 0.060 and 0.060 on Reserve. The **vectors** add. Their sums had norms 0.135 and 0.086. These probes isolate one update and cannot explain the entire fitted path.

### What the Row Projections Cost

K divides each row contribution by its squared derivative norm before pooling. It uses the same local quadratic bound along that new direction. No screening fit rejected a direction. The [tests](tests.rs) include a case where the projection points uphill and a single-row example where averaging the exact projection converges to the wrong action.

A post hoc comparison using the same [paired histories](../../../../measurements/samples.md) (`paired.tsv`) gives K minus A means of +0.001400 and +0.007303 on the primary tasks. With batches of 15 those become −0.003835 and −0.007352. To recover each mean subtract the UM versus K column from UM versus A in the same design and region. The position of K as a strong full-batch control warrants a separate efficiency check. Its present implementation forms the raw gradient again for a dot product. The same numerator in real arithmetic is the average of the products of each residual with its directional derivative. Reusing that derivative could save work. The step still requires a directional derivative for every row, so this identity alone cannot guarantee the cost of an ordinary gradient. Any change of summation order needs a separate test of numerical and decision agreement.

## Cost of Avoiding Selection

[Training costs](../../../../measurements/samples.md) (`costs.tsv`) are medians in milliseconds at 768 passes, including observation generation, initialization, training, requested mean maintenance, and export. Score queries are separate. Each neural readout uses one model and took about 7.3 microseconds for 54 starts.

| Task | UM | K | A | G | P | Adam Grid Floor in Seconds | Break-Even Fits for UM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dispatch | 10.881 | 18.320 | 9.538 | 9.549 | 0.758 | 1.689 | 1,258 |
| Reserve | 11.095 | 18.922 | 9.543 | 9.470 | 0.842 | 1.693 | 1,091 |

UM cost 14.1% and 16.3% more than A per training run. Its [1,000-run cost](../../../../measurements/samples.md) (`price.tsv`) fell below A plus one grid search on each task. Reusing G was cheaper than UM. The grid floor counts only the 192 primary Adam fits with mean maintenance. Each task used 933,120 extra draws across the development histories, including the selection labels. Shared sampling, model initialization, exports, inference, and Python selection are outside the floor. The selection timer covers all three designs. K cost 1.92 and 1.98 times A. At these prices even one fresh grid offsets the K premium for only about 192 and 181 runs.

The [time windows](../../../../measurements/samples.md) (`windows.tsv`) use the last six-pass prefixes within the smaller development median of UM and A. UM ran 72 and 672 passes on Dispatch and 78 and 654 on Reserve. A kept both original stops. The mean UM gains were 0.000106 and 0.005434. Matching excluded final export and was approximate. Realized late totals including export were 9.578 versus 9.538 ms and 9.503 versus 9.543 ms. One early Dispatch history now lost 0.02531.

The running sum adds 1,816 bytes on the primary model and 3,096 on the deeper model, plus a count. Adam uses two further vectors and period 14 caches 720 bytes of training scores. P uses 1,080 bytes of counts and sums plus a 1,296-byte score table. These figures omit scratch storage. The [resource ledger](../../../../measurements/samples.md) (`resources.tsv`) covers 2,088 fits, 4,276,224 updates, and 4,976,640 unique outcomes plus 207,360 independent tuning outcomes. The two-worker AArch64 collection took 69.24 seconds including verification. Rust used 43.665 CPU seconds and 99.9% of its own summed worker wall time. The child memory field is a cumulative high-water mark per parent process. It cannot be added across jobs. A separate single-worker review matched all tables in 92.22 seconds. It checked 67,776 updates and 436 forecast arrays with maximum absolute error below 1.13 × 10⁻¹⁴.

## Independent Checks

The [source and worker lock](../../../../measurements/samples.md) (`lock.tsv`) predates fitting. The development and screening phases have [fresh stream keys](../../../../measurements/samples.md) (`seeds.tsv`). Independent Python code reconstructs the reward bits, successors, permutations, and every empirical table. The [scalar replay](../../../../measurements/samples.md) (`witness.tsv`) checks the first history per task and phase, including all 16 Adam fits during development. It deliberately uses explicit row gradients to check the fast squared norms. The ordinary [tests](tests.rs) also check interrupted training on both architectures. They save an unfinished permutation by its key and cursor, both Adam moments, the target cache, the online weights, and the parameter sums. This private test record does not change the public checkpoint format.

The package uses the [measured source tree](../../../../measurements/README.md). The original worker used Rust 1.101.0 with Zig 0.17.1 for linking and AArch64 Linux with Python 3.14.4. Ordinary tests need no data or external crates.

```sh
set -euo pipefail
g=crates/bench/compare/compute/history/tangent
mkdir -p archives/lab
w=$(mktemp -d "$PWD/archives/lab/tangent-repeat.XXXXXXXX")
rustc --edition=2024 --test -Dwarnings "$g/worker.rs" -o "$w/check"
"$w/check" --test-threads=1
python3 -BS "$g/test_tangent.py"
```

For full verification restore the 11 [archive files](records.sha256) under `records/`. The reviewer fails on a missing file and checks the original choices, trajectories, summaries, and clocks. Use one worker on a smaller host.

```sh
python3 -BS "$g/review.py" --records "$g/records" --workers 2
```

For new training without archived data, retain the source files, stream keys, and summary tables. Use the original time windows for deterministic comparisons. Fresh fitting checks [observation hashes](observations.sha256) and the resulting decisions on the same prefixes. Other floating-point reductions can fail the check. Retraining does not validate historical timings or archive identity.

```sh
rustc --edition=2024 -O -Ccodegen-units=1 -Dwarnings "$g/worker.rs" -o "$w/worker"
python3 -BS "$g/review.py" --worker "$w/worker" --records "$w/fresh" --workers 2 --retrained
```
