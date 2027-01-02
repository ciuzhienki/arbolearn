# Scored Posterior Draws with One Batch

## Decision

Keep the faster [visit index](../../../../../../src/root/_visits.rs) inside `VisitSampler`. Calls to `draw`, `select`, and [prioritized replay](../../../../../../src/rl/training/_priority.rs) keep their exact rank mapping and random stream. Callers do not set a threshold or opt in to this change. The index adds 16 bytes per sampler for a sum of squares. Storage per action stays the same.

Use [`VisitSampler::posterior`](../../../../../../crates/sampling/src/posterior.rs) when the desired output is a small number of scored draws with probability proportional to `pᵢ mᵢ`. The prior counts `p` are available and the multipliers `m` are expensive. Supply fixed positive integer bounds on the multipliers. The [ordered subset operation](../../../../../../src/rl/planning/_one_step/selected.rs) lets different roots request different slots while sharing model calls. It still validates each complete observation. Both operations are explicit.

Neither operation changes how the default tree searches, chooses a move, or produces training targets. For equal prior counts, scores of −1 and +1, and multipliers 1 and 3, greedy play always chooses the second action. The posterior chooses the first one a quarter of the time. The time savings below concern the same specified sampling law. We measured no change in game return.

## Using the Operation

1. Build the index once from counts in observation order. Give excluded actions zero mass. Plan the desired number of draws with `posterior`. The prior is restored before the model runs.
2. Send `slots()` to `OneStep::values_at` together with the original observation. The slots refer to the menu before exclusions. Returned values follow request order. The action type must implement `Ord`. A model must give the same score independently of the other requests in its batch.
3. Compute the bounded integer multipliers at those slots. Call `finish` with the replies and fresh random words. It returns original slot indices, with possible repetitions. See the runnable examples on both methods. The result gives neither the full policy nor the probability of the chosen action.

### Why One Batch Suffices

Take `K` independent rejection lists. Equivalently, generate each list up to the first ticket whose uniform height is below the known lower bound. Plan all terminal labels first. Continue by drawing just the ends and discoveries outside the shared set of labels. After observing the replies, integrate all hidden rejected tickets. Sample the first hidden acceptance before testing a visible discovery. Keep updating the shared set even after the current list has a winner.

The [proof](oracle/proof.md) gives the full joint law. On two equally weighted labels with multipliers 9 and 1, two independent prior proposals followed by one weighted choice give the first label probability 0.70. The [exact calculation](oracle/check.py) for this operation gives ordered pair probabilities 0.81, 0.09, 0.09, and 0.01. Conditional on the requested set, the outputs need not follow the unconditional law.

With an indexed prior of size `n`, `d` distinct replies, and `K` winners, planning takes `O((d + K) log(n + 1))` work apart from random word retries and `O(d + K)` auxiliary space. A literal ticket list can be arbitrarily long. The compressed plan can still require the whole support. The product of total prior count and the upper multiplier must fit in `u128`. Rounding real-valued likelihoods changes the target.

For a fixed group of mass `b` among `P` prior counts, the minimum probability of paying for any member of that group is

```text
1 − [ (P − b)L / ((P − b)L + bH) ]^K.
```

The sampler reaches this lower bound simultaneously for every group. It minimizes expected nonnegative additive charges for touching groups, even when they overlap. This result requires one batch before replies, independently possible endpoint values, and a score query for every returned label. It gives no universal ordering of tail costs. The [three-label counterexample](oracle/proof.md#group-bounds-do-not-order-all-costs) keeps optimal singleton hit rates while reducing the chance of full coverage. A signed training label has a different contract. See [the training comparison](../centering/README.md).

## Paired Results

[The frozen design](protocol.md) covers 28 index tests on two CPUs and 32 service tests on **x86-64 only**. All ratios below are medians of paired block times, candidate over reference. Lower is faster. The two numbers within each cell give panels A and B. The [full comparison matrix](../../../../measurements/samples.md) (`tables/comparisons.tsv`) includes adjusted sign tests, simultaneous median intervals, ratios of sums, and worst blocks.

| Index Case | Intel A / B | AArch64 A / B |
| --- | ---: | ---: |
| 32 slots | 0.406 / 0.403 | 0.999 / 1.001 |
| 256 slots | 0.399 / 0.399 | 0.992 / 0.984 |
| 4,096 slots | 0.436 / 0.438 | 0.984 / 0.984 |
| 65,536 slots | 0.764 / 0.763 | 0.988 / 0.993 |
| Concentrated | 0.942 / 0.941 | 0.841 / 0.847 |
| Wide integers | 0.957 / 0.959 | 1.047 / 1.051 |
| Replay updates | 0.795 / 0.792 | 1.022 / 1.022 |

The [index](../../../../measurements/samples.md) (`tables/index.tsv`) passes the internal adoption rule. All three ordinary widths on x86-64 passed the 0.90 bound on both panels. No ordinary width on AArch64 did. The largest upper median limit was 1.058, below the 1.10 guard on every case. Two individual ratios exceeded 1.10 on A. The concentrated x86-64 block 4 reached 1.112 and AArch64 block 2 with 4,096 slots reached 1.126. The median guard does not bound individual latency.

A [separate build check](../../../../measurements/samples.md) (`release.tsv`) after opening the panels used the same x86-64 inputs with Cargo's ordinary release profile. The three ordinary ratios were between 0.451 and 0.484 and replay took a ratio of 0.793 to 0.794. Wide and concentrated inputs were close to parity. This descriptive check adds no independent panel or test to the frozen family.

| Service Comparison | Stations A / B | Stored Go A / B |
| --- | ---: | ---: |
| Shared vs masking, one root | 0.878 / 0.876 | 0.066 / 0.067 |
| Shared vs ordered dense, one root | 0.434 / 0.440 | 0.862 / 0.867 |
| Shared vs ordered dense, 32 roots | 0.427 / 0.436 | 0.775 / 0.782 |
| Shared vs literal tickets, one root | 1.043 / 1.059 | 1.412 / 1.392 |
| Shared vs literal tickets, 32 roots | 1.033 / 1.050 | 1.400 / 1.403 |
| Shared vs independent lists, one root | 0.983 / 0.999 | 1.101 / 1.145 |
| Shared vs independent lists, 32 roots | 0.947 / 0.968 | 1.020 / 1.068 |
| Ordered vs ordinary dense, one root | 0.964 / 0.966 | 0.101 / 0.102 |

Both tasks support ordered subset requests. On Stations the shared plan met the 1.15 limit against literal tickets while taking 3% to 6% longer at the median. Its advantage over the earlier independent lists passed only with 32 roots. There was insufficient evidence of a single-root speedup. On Go both other planners were faster. The Go positions were reused with fresh streams. Stations used fresh maps of an existing task with one frozen network.

### Choose According to the Cost You Pay

- **Expensive, uncached scores in one batch.** The shared plan paid about 11 of 32 actions on Stations. Per four-draw request one root took 16.69 / 17.03 µs including model evaluation and index construction. The ordered dense path took 38.01 / 38.82 µs. The same requests in groups of 32 roots took 192 recurrent calls per panel, down from 6,144. The number of scored rows stayed fixed.
- **Four requests with unchanged scores.** Caching a full ordered result cost 9.67 / 9.75 µs per Stations request including its initial build. Only reuse when the model, action order, and weights are identical.
- **Cheap sequential access.** Immediate rejection with a local memo used 5.11 / 5.20 fresh scores per Stations request at 6.52 / 6.74 µs, with that many dependent score requests. It does not satisfy the single-batch constraint.
- **Scores already in memory.** On Go direct dense drawing took 1.77 / 1.80 µs, or 0.95 / 0.96 µs with reuse. The full model interface and the shared plan took 6.91 / 6.96 µs despite paying only 9.22 / 9.58 actions on average. The [expected minima](../../../../measurements/samples.md) (`tables/bounds.tsv`) are expectations over planning randomness. Sample means can fall below them.

See [all 19 service paths](../../../../measurements/samples.md) (`tables/service.tsv`) for times, work, and average centered scores. These are measurements of fixed CPU workloads. The clocks exclude construction of the task and loading the model. The tests assume independent blocks. Shared machine state can correlate signs even with randomized and reversed execution orders.

## Verification

The [two CPU receipts](../../../../measurements/samples.md) (`tables/portable.tsv`) agree on all 256 synthetic requests. An independent linear sampler reproduces the exact output. The worker compares full answers and replay fields in memory. The raw files retain compact output signatures, work counts, and times. To inspect individual draws use [the source replay](reproduce.md).

Independent recalculation checked 3,100 fields in 224 rows across the five frozen tables. All 60 sign decisions agreed. Of those, 44 met their own thresholds. The distribution was 14 of 14 on x86-64, 8 of 14 on AArch64, 14 of 16 on Stations, and 8 of 16 on Go. The sign tests and median intervals have separate family error controls. The two panels share the same hardware.
