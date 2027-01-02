# Four Scored Actions and a Bounded Mean

## Claim

Given positive integer priors and a fixed deterministic score in [−1, 1] per slot, draw four times with replacement from weights `prior × multiplier`. Return every original score and a separate estimate of the raw posterior mean. Commit to one set of model requests before any replies. A positive prior sum must fit in a 64-bit unsigned integer. Bounds satisfy `0 < low < high`. The [endpoint proof](oracle/README.md) concerns the integer law under independent uniform words. The [backup proof](discovery/README.md) concerns means in real arithmetic.

Test whether bounded storage and a linear pass over discoveries can provide this service at a competitive cost. Retain the exact scored-action contract throughout. A dense mean has no sampling error. A mean of the selected scores can have much more error. Neither sampled frequency nor normalization on the paid subset supplies a behavior probability. This study cannot change the semantics of tree search.

## Candidate and Controls

The [example](../../../../../../examples/posterior/main.rs) tries up to one literal ticket per menu slot when the expected list length does not exceed the menu size. This is a limit on total prefix length. On overflow append the endpoints of a fresh suffix. For a wider envelope generate endpoints from the start. Retain the first and last occurrences of each label across the combined list. Resolve the omitted intervals at acceptance. Estimate the mean with the second recurrence in the backup proof, averaging the discovery orders in both directions from all four list boundaries.

The [worker](measure/worker.rs) runs eleven methods. For the planner paths use one `ActionValues` model, `Measured` and the standard initial and recurrent checks. The direct paths start with an already validated menu. They pay for scoring and use no planner. Every row includes generation and acceptance of the four samples.

| Planner | Direct | Lists | Mean |
| --- | --- | --- | --- |
| Teacher | Direct | Endpoints | Growing pilot |
| Growing | Linear | Literal | Growing pilot |
| Literal | Raw | Literal | [Fixed pilot](../conditioning/order.md) |
| None | Previous | Endpoints | Fixed pilot |
| Dense | Full | Complete scoring and integer cumulative weights | Exact up to arithmetic |
| None | Cache | Prepare the full teacher once per input | Reuse the dense answer and draw fresh samples |
| None | Lazy | Sequential rejection, caching each queried score within the decision | Average of four winner scores |

Literal uses the same integer range reduction as the candidate. Omit the old comparison adapter's extra anchor. Lazy has immediate access to individual answers. Count every first request as a separate dependent call. Its inclusion probabilities can be below the single-batch bound. Cache pays to read every slot once when building its table. Show this cost separately and include it at the measured reuse count.

Require all selected labels, scores and multipliers to match the dense model lookup. Check exact agreement across planner and direct implementations of the same method, across passes, and for draws under both means on the same lists. Check the endpoint count bound and verify the score range. Invalid packets, incomplete jobs, and unexplained disagreements invalidate the run. Retain all observed errors and slow blocks.

## Evaluation Inputs

Freeze the [commitments](commitments.sha256), protocol, source inventory, and analysis before collection. Use SHA-256 of each 32-byte key followed by an ASCII purpose string. Read the first eight bytes in big-endian order. Keep one validation block for correctness alone. Collect A and B before opening either result. Each has 24 blocks. Each block uses a distinct Stations map with the high byte `0x73` and the low 24 bits of the map draw. Check for collisions. The development map was 1974.

- **Online.** Use the [frozen Stations network](../neural/training.md) on 128 different starting pairs, each with four new requests. Use [the original rewards and priors](../waves/world.md#stations). The score is half the sum of the immediate reward in units of 32 ticks and the model's prediction at the successor. Each query runs the 96 by 128 hidden layer on CPU. Multiply the exponential of the score by 2²⁴ and round to nearest integer with ties to even. Check every action against [6,171,993, 45,605,201]. The target is the resulting integer law.
- **Lookup.** Repeat the same decisions with scores and multipliers in memory. Check agreement with online inference.
- **Loose.** Take the first 32 Stations starts once each. Keep the same stored answers. Multiply only the declared upper bound by 256. The generic single-batch algorithm receives this loose envelope. The pointwise maximum need not be attainable by this network.
- **Boards.** Use all positions of the previous [discovery panels](../conditioning/protocol.md) as lookups, twice per block. Use the original integer multipliers. Match the panel names. These are new random tapes on opened positions, with no new game or network inference.

The pilot, validation, and test streams have separate keys or seeds. Do not reuse independent random draws as separate evidence about a game or map. The held-out maps test new dynamics on the same task. No playing strength or cross-task gain is at issue.

## Clocks and Accounting

Use one pinned CPU thread and optimized Rust with overflow checks. Exclude process startup, loading, feature preparation, dense oracle construction, request seeds, the separate endpoint audit, and statistical scoring. Time the synchronous loop from RNG initialization through consumption of the output vector. Time Cache construction separately once per pass. Repeat the same method order backwards with the same inputs. Use the first such pair for warmup. Analyze only the second pair. Sum opposing times and divide by twice the number of calls. These are block means, not individual latency percentiles. Report elapsed time per call, initial and successor rows, successor batches, list lengths, worst payoff error, squared payoff error and first-sample score. Keep setup costs visible.

Use paired ratios within each block. The following are the six primary upper thresholds in each panel.

| Task | Numerator | Denominator | Threshold |
| --- | --- | --- | ---: |
| Online | Teacher | Dense | 0.85 |
| Online | Direct | Full | 0.85 |
| Online | Teacher | Growing | 1.15 |
| Online | Direct | Linear | 1.15 |
| Lookup | Direct | Previous | 0.90 |
| Loose | Direct | Linear | 0.50 |

For each comparison count strict wins below the stated threshold. Count ties as losses. Report the exact upper binomial tail at one half multiplied by 12 and capped at one. Use a family error rate of 0.05 and report distribution-free median intervals from the same 24 signs with two-sided Bonferroni coverage. The timing model assumes independent block signs. Reversal addresses order effects. Sustained clock drift and shared-host load can still correlate blocks.

The first two tests concern savings over dense service. The next two test an acceptable premium for bounded lists against the tuned literal control. Evaluate the last two mechanism tests separately. No intersection of unrelated controls determines mathematical validity. Report the mean loss ratio against Previous on identical endpoints and against Raw on identical literal lists. Review any increase above 10% per panel and input family where the reference mean squared error exceeds 10⁻¹². Report worst absolute errors even on a favorable mean. Give descriptive paired bootstrap intervals for mean loss differences with 8,192 draws of 24 blocks and seed 20261231. Quantiles have zero-based ranks 204 and 7987. No confirmatory test claims lower variance. A favorable result can support an experimental option for expensive one-batch scoring. It cannot establish a universal default or a reason to replace a prepared teacher.

With 24 blocks, a single test requires at least 19 wins. Use the fifth and twentieth order statistics for the two-sided intervals. A one-sided success can coexist with an upper interval endpoint above the threshold. Report ratio of total times and the worst block separately to expose slow maps. A 1.15 threshold tests tolerance for overhead. Report the largest total variation and payoff changes from replacing a real exponential at the supplied scores by the integer target, subject to rounding. Do not attribute the effect of rounding published inputs or predicting successors to this conversion.
