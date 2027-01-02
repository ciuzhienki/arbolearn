# Resident Signed Targets and a Student Step

This experiment starts after the [four lists](../../drawset/draw.py) and their paid scores exist. The client wants the [signed gradient and value estimate](../protocol.md) from exactly those observations. Both GPU schedules with parallel writes and the serial control use the same paid actions. The estimator never chooses a move.

## Parallel Reduction

Each warp handles one list. It reduces the distinct observations from the other three lists to obtain their mean multiplier c, their weighted mean score d, the normalizer Z, and the surrogate value V. For each occurrence j of action i, let A be its [mean prefix product](../identities.md). Only actions exclusive to this list need a correction. Define three quantities per list.

```text
W = sum over exclusive occurrences of A (xᵢ − c)
J = sum over exclusive occurrences of A (xᵢ Qᵢ − c d)
F = (1 − W) / (4 Z)
```

The dense coefficient from this list is `pᵢ Mᵢ F`. The extra contribution at an exclusive action is its own part of W divided by four. The list contributes `((1 − W) V + J) / 4` to the scalar. These formulas follow by collecting the coefficients of the same surrogate in the [original corrections](../protocol.md). Summing the four contributions requires one dense write per action. Only one list can write a given sparse correction. All threads in a block meet at a barrier before reading these corrections.

At each integration point the [kernel](target.cu) multiplies a factor for every ticket. All factors are positive inside the open interval. Dividing by one factor excludes exactly one occurrence. Repeated labels have identical excluded products, so one term with their multiplicity suffices. The [host reference](packets.py) instead computes the mean over subset sizes using normalized elementary symmetric polynomials. Each update of degree j after seeing n factors retains the previous mean with weight `(n − j) / n` and adds the previous mean of degree j − 1 times the new factor with weight `j / n`. These are the two cases for whether a uniformly chosen subset includes the new position.

## Long Lists

The [initial layout](protocol.md) reserves 64 slots per list. The [follow-up](capacity.md) lets all four lists share the same 256 slots and divides only the integration points into groups. It keeps the original sequence of every ticket and the same 19,840 input and output bytes per root. The common quadrature table grows from 8,448 to 130,048 bytes. A list can now span 253 tickets because each of its three neighbors requires at least one.

Let s be 6171993 divided by 45605201. In the initial layout the probability of at least one overflow is `1 − (1 − (1 − s)^64)^4` per root. With pooled slots it is the probability that the first 256 Bernoulli trials at rate s contain at most three stops. The [calculation](review.py) gives about 0.0003633 and 7.79 × 10⁻¹³ per root, or 8.88% and 1.99 × 10⁻¹⁰ per independent batch of 256. These are model probabilities under the common bounds. Neither design guarantees a finite maximum request length.

The implementation computes both the complete target and the updated parameters on the host for any overflow. The resident timer covers the other roots only. The [page table](../../../../../measurements/samples.md) (`pages.tsv`) reports the time for the host fallback separately. For a real resident service one would also need a plan to move any missing replies, restore the full batch on the device, and deal with the tail latency.

## What Ran on the GPU

On [HW4](../../../../../measurements/hardware.md) the parallel reduction passed the [single-root screen](../../../../../measurements/samples.md) (`decision.tsv`). The original 256-root screen failed. Two pages needed a host fallback and only four remained fully resident. The extra CPU work on the two pages took 21.43 and 7.31 ms. With pooled slots, both known pages and three new pages stayed entirely on the device. The new pages took 17.1%, 24.5%, and 27.5% of the faster device control's time for the student step. The [second screen](capacity.md) passed. The first screen retains its failure.

The table gives [median individual times](../../../../../measurements/samples.md) (`latency.tsv`) in microseconds per request, including synchronization. Row assigns a thread to a root. Fold assigns a thread to each list and parallelizes the dense output. Warp parallelizes the fits and integrals as well. The three methods use one kernel for the target and the same second kernel for the student update. The host column is a single compiled thread. Transfers include both directions.

| Workload | Host | Row | Fold | Warp | Warp with Transfers |
|---|---:|---:|---:|---:|---:|
| Single root, fixed slots, update | 5.04 | 312.84 | 112.25 | 48.89 | 65.98 |
| 256 roots, fixed slots, update, four complete pages | 1,197 | 2,217 | 868 | 241 | 898 |
| 256 roots, pooled slots, update, two known pages | 1,340 | 3,246 | 1,807 | 344 | 976 |
| 256 roots, pooled slots, target only, three new pages | 526 | 2,281 | 987 | 215 | N/A |
| 256 roots, pooled slots, update, three new pages | 1,240 | 2,388 | 1,024 | 253 | 914 |

The [protocol](protocol.md) pairs the medians within each of six orders before summarizing a page. A ratio of the pooled times above can differ. The two layouts used separate sessions with different requests. Compare the three schedules within a session. The [hardware samples](../../../../../measurements/samples.md) (`device.tsv`) span the full timing windows including transfers and host checks. Busy time averaged 54.1% and 59.9%. Both sessions sampled up to 108 MiB across the device. A 200 ms sensor interval can miss short peaks. The logical buffer count includes inputs, outputs, and the quadrature table.

## Limits for the Learner

The [agreement checks](../../../../../measurements/samples.md) (`agreement.tsv`) found absolute discrepancies below 7 × 10⁻¹⁵ across the requested target, backup, mass, and updated parameters. Twenty-six of 48 validation roots from the fixed Go network had at least one negative coordinate. The deliberately long boundary examples also gave values outside the original score interval. These outputs require a learner accepting signed gradients. They cannot directly serve as probabilities or as new bounded model replies.

Use these results for prepared inputs. The single-root CPU step remained much faster than even resident Warp. On the three new pages, forming the full layout with the Python harness took 69 to 75 ms, far longer than either native step. The measurements exclude paid inference, model training, and any effect on playing strength. They support an engineering study of delivering already available scores to a batched learner. No change to a search or training default follows.

The [delivery comparison](delivery/README.md) includes layout construction and a four-thread CPU control. It also measures continuous requests and reuse of a stored target. See [reproduction and offline checks](reproduce.md) for the original resident experiment.
