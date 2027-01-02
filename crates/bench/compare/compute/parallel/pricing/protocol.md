# CPU Screen for Delivery Quote Updates

This registration covers a prospective CPU experiment. The [model](README.md) has exact integer arithmetic on a deliberately limited price grid. The [work bounds](bounds.md) distinguish a dense input from a certified list of changes. The target is the cost of delivering all requested results after each update, including any validation, cache maintenance, and output copying. The study has no training, learned-model calls, accelerator execution, or release decision.

## Registration

Version two replaces the first registration in full before any campaign jobs. The previous source list had SHA-256 `62343d888652c08ebfd9ac6d9128209c16c8fd28fe5b8c7d66596b2c9bc8a992`. The [revised work bounds](bounds.md) now give a separate sparse adversary. Review identified two missing controls. The current plan adds exact running totals with winner checks, repairs each affected parent once in a batch, and tests an adverse sequence of price rises. It preserves the two primary service thresholds and strengthens the sparse reference. This also replaces the earlier process counts and calibration allowance. Development uses a disjoint public key and checks every role. There is no blind test or tuning on the campaign streams.

Before generating campaign inputs, a review of version two (source digest `3f0f5f8c14c38a3a201342eae8faddc16e06f45e3e497b623b453a3ff43d8b40`) prompted a clock amendment. The public Arm development run on shape 1 produced some zero input-generation and validation times. Each of the 70 solver processes had an empty median of 80 nanoseconds. Every service time was positive. Version 2.1 retains zero component readings and strengthens the resolution check below. It also verifies the sparse input length at the decoder boundary and tests the final parent in the widest legal tree.

## Questions

1. On dense incoming prices, does computing three rules in one scan reduce delivery time relative to using three separate scans with the same compressed static plan?
2. When the sender supplies a complete list with one change per order, does repairing a tournament cost less than the best scan or update of running totals? Does concentrating the same number of changes in fewer orders reduce this advantage?
3. When a caller needs only the maximum, how far can a specialized one-rule service reduce cost? What happens when a sender can certify an unchanged book?

The first two questions have primary thresholds. The third and all start-up comparisons are descriptive controls. No claim extends to learned rewards, arbitrary temperatures, or a producer that already has updated data on a GPU.

## Inputs

Use five ordered shapes of orders × lanes per order.

| Index | Orders × Width | Purpose |
| --- | --- | --- |
| 0 | 1 × 65 | Small-call overhead |
| 1 | 64 × 257 | Smaller wide menus |
| 2 | 1,024 × 257 | Primary wide menus |
| 3 | 4,096 × 65 | Primary narrow menus with similar slot count |
| 4 | 4,096 × 257 | Storage and bandwidth stress |

Use four public keys. For i in 0 through 3, take the first eight digest bytes of SHA-256 of the ASCII string `arbolearn/pricing/cpu/v1/i` with the final i replaced by its decimal numeral. Interpret the bytes as an unsigned big-endian integer. These keys define independent starts for engineering comparisons. They are public and supply no blind confirmation. The same key drives all methods, sizes, and feeds. Shapes can overlap. The development run uses only `4d7eac81db625029`, shape 1, and the seven feeds. The test suite also contains unrelated small examples. A small synthetic timing table checks the decision rules without opening any campaign keys.

The [stream generator](stream.rs) constructs eight fixed hub types and an ordered network. Its word function supplies one deterministic draw per tick and stream index. At tick zero the two hub identifiers, prior, and initial price use disjoint bit ranges in the same word. Except in Raise, a replacement adds an integer from 1 to 15 modulo 16. Every selected lane changes. Start a new stream for each shape, key, feed, and method. Advance ten times. Pass the solver only the current message. It must retain everything needed to serve a later arbitrary valid change list. No solver may read a generator word or future change before receiving a request.

| Index | Feed | Supplied Information | Actual Change |
| --- | --- | --- | --- |
| 0 | Refresh | Complete price vector | Every price changes |
| 1 | Hidden | Complete price vector | One slot per order |
| 2 | Spread | Sorted change list | The same replacements as Hidden |
| 3 | Cluster | Sorted change list | As many changes as Spread, consecutive from a row boundary |
| 4 | Repeat | Complete price vector | None |
| 5 | Hold | Authoritative unchanged message | None |
| 6 | Raise | Sorted change list | Raise the current max winner's price by one in every order |

Raise starts from zero prices on the same network. Over ten updates no price exceeds ten. Its generator scans all lanes to force the max winner to fall. The service receives only the actual list. This test measures exposure to the worst case for the winner cache and gives no estimate of its frequency.

The dense solver gets no side information about the pattern. Hidden and Spread have identical complete prices after every tick. So do Repeat and Hold. Cluster uses the same count of changed entries as Spread. Quote values and changed slots can differ. It tests sensitivity to update locality, including the number of affected roots. The single-order example has no locality contrast.

## Fixed Implementations

All implementations preprocess the same static continuation once. Public names below refer to the [reduction](reduce.rs) and the [maintenance policy](service.rs). Use the exact fixed order for registration.

| Index | Reduction | Maintenance | Output |
| --- | --- | --- | --- |
| 0 | Separate | Scan | Three rules in three passes |
| 1 | Together | Scan | Three rules in one pass |
| 2 | Separate | Compare | Three rules in three passes on changed rows |
| 3 | Together | Compare | Three rules in one pass on changed rows |
| 4 | Together | Tournament | Three rules with the indexed reduction |
| 5 | Maximum | Scan | Max only |
| 6 | Maximum | Compare | Max only on changed rows |
| 7 | Maximum | Tournament | Max only with the indexed reduction |
| 8 | Together | Update | Three rules with exact running totals and cached winners |
| 9 | Maximum | Update | Max only with a cached winner |

The [scheduler](plan.py) names these methods `separate`, `joint`, `skip3`, `skip`, `tree`, `max`, `skipmax`, `maxtree`, `update`, and `maxupdate`. Separate makes three passes within each order. All loops rely on the compiler for vectorization. The scans recalculate the static prior mode when rebuilding a row. Max uses its own one-byte score intercept and two-byte ranked key but preserves the common reply format. Further specialization, such as a shorter reply, sorted bounds, several accumulators, or factoring out the static prior sum, could change the comparison.

For an explicit list all scanning methods already skip unaffected rows. For a dense vector, Compare first compares complete rows, and both Tournament and Update rebuild a row if any of its prices changed. All methods accept the trusted unchanged message and can copy their saved answers. For sparse input, Tournament updates the distinct paths in a row together. Update deducts all old contributions before adding the new ones. An uncertified winner makes it scan the row once. Both methods rebuild a completely replaced row directly. Give every method the full initial quote book and the same information about updates. Prepare the flat host reply in advance for every order. These services deliver a vector, including unchanged orders, after each request.

## Process and Cost Controls

Run the primary experiment on one fixed `Neoverse N1` logical CPU in a Linux virtual machine, pinned at nice 15. No other study shares the guest during collection. Record the CPU part, core, architecture, and interpreter. Cache state, frequency, and possible host contention remain uncontrolled. Use a fresh process per stream, a single worker thread, and one [Rust binary](worker.rs) including the direct oracle. Register the exact compiler, source list, build flags, binary digest, and sequence digest. Use these compiler options for the primary binary.

```text
--edition=2024 -Copt-level=3 -Ccodegen-units=1 -Clto=off
-Coverflow-checks=no -Cstrip=symbols -Dwarnings
--target=aarch64-unknown-linux-gnu -Ctarget-cpu=neoverse-n1
```

For cross compilation [the builder](plan.py) uses Zig as a C linker with a GNU C library target of 2.31. It maps both source and compiler paths. The native x86-64 build uses the same optimization settings with the native CPU target for a development check of integer outputs. No timings transfer between architectures.

Visit keys in order. Within each key visit shapes 2, 3, 0, 1, and 4. Visit feeds in index order. For shape index g and feed index f rotate the ten methods left by `(g + f + 2 floor(i/2)) mod 10`. Reverse that rotated list on odd keys. The direct oracle always precedes them. Do not change the order or configuration after seeing results. Four keys, five shapes, seven feeds, and ten methods give 1,400 measured streams plus 140 references. Each process handles ten consecutive requests after initialization.

- Time shared network and price generation separately. Charge the service for preparing the static terms, initial book, complete answers, optional index, and a full host output including the first copy. Record logical storage and process peak memory. Forcing a large tree into cache may also affect later processes.
- Generate each new request before its service clock. Charge validation, comparisons, accepting the book, maintenance, counters, and the full output copy. Read the clock once within each measured service immediately after validation. Zero readings are possible for a service, an empty interval, and any component duration at this resolution. Fence the input and complete output against compiler removal. Measure message encoding, answer encoding, file writing, and audit work separately. Quote generation and audit are outside service latency. This producer has just written the message, which can favor cache hits.
- Retain all ten clocks. First delivery includes initial network generation, preparation, first request generation, and first service. Report the first service, the next two warm calls, and the median of calls four through ten. Seven calls describe one evolving stream in one process. They supply no independent replications.
- For each process time 1,001 empty intervals with one interior clock read. Preserve zero readings. Require positive elapsed time in the process and the sum of disjoint measured work. Mark a comparison unresolved if either empty median is zero, any retained service is zero, or either retained service median is below twenty times its own empty median. Omit first-delivery ratios with a zero total. Suppress amortization if either initialization total or any of the first three services is zero. Process time includes the calibration, scheduling, and unclassified work. Compare the equivalent paths 0 to 2, 1 to 3, and 5 to 6 on sparse feeds and Hold. Report the larger of each ratio and its reciprocal where both resolve. These checks describe measurement variation. They have no veto and cannot establish a timing effect.
- Count incoming bytes, changed slots, affected orders, comparisons, rebuilt and patched rows, winner failures, logical reductions, parent merges, and published root records. Count each of the six three-rule methods separately from the four max services. Both return the same fields per rule.
- Project amortization from initial network generation, preparation, the first three measured services, and the retained median per extra use. This projection treats quote production as common. For each comparison give the full range of use counts from three where the candidate is no slower, including a possible lead only at the start. A fixed median beyond ten updates is an illustrative extrapolation. Give actual elapsed campaign and audit costs separately.

## Acceptance

Require exact equality of the four [decision fields](README.md) per rule and order at every tick. Use the [direct expansion](oracle.rs) with the model inputs, independent of the stored intercepts. Reconstruct the complete post-update prices from the incoming records. Compare every single max reply with the max component of the three-rule oracle. Require the paired Hidden and Spread answers to agree, and likewise Repeat and Hold. While the deterministic bytes exist, [reconstruct](ledger.py) the original prices, explicit changes, paid comparisons, distinct ancestor sets, and fallback decisions using the previous full oracle reply and expanded lane attributes. Compare the full byte sequence by SHA-256, including initial replies, every message, and every updated reply. Persist the digests of the oracle and its max projection, counts, the ordered raw clocks, and each worker status. The [offline reader](review.py) checks all roles against that evidence. It can recheck the exact Cluster merge count from shape alone. Exact sparse paths and winner certificates on random inputs require regenerating the arrays for a second direct computation. A current answer alone cannot certify that an earlier feed was complete.

For each primary shape and key use the retained process medians. The following fixed comparisons use integer cross-products on raw nanoseconds.

- For **dense fusion**, divide method 1 on Refresh by the faster of 0 and 2 on the same input. Require at most 0.90 on all four keys. This tests the organization of dense scans. Also give the isolated comparison between 1 and 0 and report the fastest method in the three-rule group.
- For **sparse repair**, divide method 4 by the fastest of 0, 1, 2, 3, and 8 on Spread. Require at most 0.80 on all four keys. As a separate locality check, require the corresponding Cluster ratio divided by the Spread ratio to reach at least 1.25 on all four keys. Judge the service and locality thresholds separately. A failure of this extra check leaves the locality mechanism unresolved even if the service improved.
- Give each hypothesis its own decision on each shape. Call a reduction a candidate when every numerical prerequisite and its service threshold pass. Report no observed advantage if all four service ratios are at least one. Otherwise leave it unresolved. Publish each ratio and the worst regression. The per-key fastest comparator gives competitors the benefit of hindsight and cannot be deployed without a selection policy.

Report the best observed median for every case in each contract, breaking ties by method index. Leave an unresolved median marked even if it is the smallest. A primary threshold against selected competitors does not establish the fastest service. Compare Update to scans, the single-rule tournament to the faster of the scans and the single-rule winner cache, and each stress case separately. Treat these comparisons as diagnostics.

There is no predictor calibration or parameter tuning. Prior optimization of the compiler and standard library is unknown. The ten fixed methods use the same information within each service. Four public keys give no population confidence claim. Keep the full case matrix, including losses and no-change controls. A candidate motivates independent confirmation with unused inputs. No parameter or public algorithm changes follow from this screen.

## Resources and Failures

Use up to ten minutes for collection including oracles and verification, with a 512 MiB worker RSS limit and 30 seconds per process. Before collection permit one Arm development trajectory per role on shape 1 and native instrument checks with at most 64 orders on the public development key. After timer review, add just two Arm trajectories on the same development key for Hold on shape 0 using methods 1 and 5, plus 10,001 host clock reads. These 79 development processes check precision and correctness. Exclude them from all campaign comparisons. Store unique raw records under `archives/lab/`. Retain the public generator and input identities, ordered raw clocks, exact output digests, per-request work, worst cases, and enough information to regenerate the integer decisions. Keep the deterministic bytes of one process at a time in a private directory. At most 17,440,784 bytes are needed per file. Verify them and flush the journal before removing that reproducible file. Preserve and verify the unique timing records with an independent backup before removing the remote copy.

Stop on a missing method, overlap, budget failure, invalid feed, changed input, digest error, or unresolved numerical disagreement. Preserve the incomplete attempt separately. Never replay timing outliers. Permit one documented correction of a reproducible implementation fault on development inputs. Record new hashes and unused keys for a new test if the fault is found during collection. A change based on a result makes those inputs development material.

Only consider a separate device study after identifying a host bottleneck, checking the literal transfer bounds against the fastest CPU method in the same contract, and freezing a new plan for resident updates. A transfer lower bound above the latency target rules out that representation. A smaller bound establishes no performance advantage.
