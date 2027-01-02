# Evaluating Batches of Inventory Decisions

This is an engineering screen for the [level evaluator](../levels/README.md). No timings or release decisions follow from the development checks. The primary question is whether one launch per level helps three concurrent rules on the same evidence. Further questions concern repaying the one-time graph costs, losing accuracy in binary32, and serving a request for maximization alone. The environment is deliberately cheap. No result estimates the cost of an expensive learned model.

## Mechanism and Controls

Use all 16 combinations of 1, 64, 1,024, or 4,096 root requests, 65 or 257 root actions, and 1 or 8 selling days. The requests can share future states. Run three additional controls for each of two cases with eight selling days. These cases have 64 roots with 257 actions and 1,024 roots with 65 actions. Thus each instance has 22 graphs.

- **Shift** reflects the prior forecast around half of capacity at every decision state. No reward, transition, or action changes. The optimal return must stay fixed.
- **Mirror** reverses each action menu and its outcomes as a block per action. Compare the original target quantities. Keep the first maximum in each physical order. At an exact tie two correct actions can differ.
- **Split** partitions each decision level with n states into consecutive chunks of size `ceil(n / 4)`, keeping any short last chunk. Every model row, action order, and dependency stays fixed. The launch count, number of blocks, and occupancy can change. Retain the original number of roots even when their level splits.

Use public instance keys `0x5e8a8429934ac6d1` and `0xbd10a4f01e3c6857` in the [generator](model.rs). For each key run the six GPU methods and four CPU methods below once per graph, in fresh processes and on the same host. All methods see the same parameters. All graph methods receive the same ordered rows. A single visible CUDA device and a single pinned worker thread serve one process at a time. Pin monitoring and supervision to another core. Use a host monotonic clock with nominal nanosecond resolution. Both host threads use a nice value of 15. A pair of keys cannot establish statistical significance.

The root grids share prefixes and widths reuse the same underlying random words. The graph cells are dependent. Later levels each have at most 8 × (9 + 8 + 7 + 6 + 5 + 4 + 3 + 2) = 352 actions. At the largest root width and count, all seven later days together have less than 0.24% as many slots as the first day. Report actual layer sizes and launch counts. The screen tests a wide first level with a small shared tail. It gives no general result about deep graphs with many states at every level. The Split comparison probes this particular reshaping of the shared tail and root.

## Finite Model

Capacity C is one less than the root width. One inventory unit U equals C/8. A root starts empty and chooses an integer target y from 0 through C. Later stores have stock in `{0, U, …, 7U}` and can order up to any multiple of U from their stock to C. Each later day has at most 64 reachable states, indexed by eight demand regimes and eight stock amounts. Different roots need not repeat the same prices or demand. The graph contains only reachable states and one shared leaf. Each child belongs to the next day.

A store reports one or two demands D with probabilities k/4 for positive integer k. Sell `s = min(y, D)`, pay for replenishment, and charge for leftover and unmet demand. In units of `1 / (16 C)` the reward is

```text
price × s − cost × (y − stock) − (y − s) − 2 × (D − s).
```

Price ranges from 9 to 12 and cost from 3 to 6. Each event specifies a next regime independent of y. Carry over the integer part of `(y − s) / U` in inventory units. Discount by 7/8 except on the last day, when the episode ends with zero continuation. Decision states have zero prediction votes. The leaf value is zero. The forecast f is expected demand rounded to the nearest integer with halves up. The raw action weight is `1 + max(0, C − 4 |y − f|)`. Shift uses `C − f` instead. The penalty is 1/8. Each rule propagates its own expected payoff before penalties.

## Two Services

Use the [corrected kernel](../levels/terms/README.md) for every CUDA path. The primary service returns the value, first best slot, and first modal slot for every root under prior evaluation, max, and forward KL. Compare the following five methods.

1. Serial packed CPU in binary64 with three solves and one graph.
2. CUDA binary64 with separate passes.
3. CUDA binary64 with a joint pass.
4. CUDA binary32 with separate passes.
5. CUDA binary32 with a joint pass.

The second service requests only max. Compare serial packed CPU, one CUDA max pass in each precision, and two versions of the [direct CPU solver](direct.rs). Charge any idle device workspace retained by the max pass. No method can reuse the answer from an earlier request. The direct solvers exploit known inventory dynamics and avoid materializing the graph. Their model access differs from that of a generic graph consumer. Compare their costs within the second service only.

The direct methods precompute the same reachable state identities. They keep one array of continuations and one of selected slots. One scans every possible target. The other scans all later menus but uses at most 32 distinct targets per root. Include both endpoints, both demand amounts when present, and the integers immediately before and at each reachable boundary `D + j U` for j from 1 to 7. With one day left only demand and capacity endpoints matter. Between successive breakpoints each continuation is constant and the immediate reward is affine. Its maximum is attained at an endpoint, including the first maximizing target in either direction on a flat interval.

For h remaining days the exact integer denominator is `16 C × 2^(5h − 3)`. Scale each immediate reward numerator by `2^(5(h − 1))`, add seven times the successor numerator when h exceeds one, multiply by k, and sum the branches. This follows from the factor of 32 between consecutive denominators. Each discounted total has magnitude below four for these horizons. A denominator no larger than `2^49` leaves all integer numerators within signed 64-bit range. The full direct scan supplies the exact max oracle independently of graph serialization and normalization.

## Accounting

List the primary grid in increasing root count, width, then horizon. Append the controls in the order above, first for 64 roots and then for 1,024. After method 5 the order is packed max, CUDA max in binary64, CUDA max in binary32, direct full scan, then direct breakpoints. Rotate the ten methods to the left by the zero-based graph index.

Run the two primary comparisons first on each key. For 64 roots and then 1,024, extract four adjacent processes from that list in this order on the first key. Use binary64 separate on base, joint on base, joint on Split, then separate on Split. Run the same eight processes on the second key in reverse order. Then finish the remaining list on the first key in order and on the second key in reverse order. This counters simple order effects within each group. A difference between keys can still reflect frequency changes, resource contention, or order. The [schedule](panels.py) specifies every process.

Use one shared driver cache and leave the runtime compiler cache alone. Before opening the two panels, prime each of the six CUDA methods with a fresh development process on 7 roots of width 65 for 3 days using key `0x135724681234abcd`. Use the same request sequence as for the screen. Retain the calibration separately. The first service in a new process includes any compilation that still occurs inside that service. Initialization in setup and the first reset kernel have their own clocks. A fresh process may still reuse compiled code and driver state.

Record process order, hardware, precision, compiler and source identities, caller wall time, process CPU time, peak resident memory, and sampled GPU memory. The upper budget is 270 CUDA and 176 CPU processes including priming. Limit an individual worker to 120 seconds and collection to 900 seconds. Count failed starts and calibration against both limits. Keep unfinished records and report unresolved comparisons on exhaustion. No extra timing trial may fill a missing cell under this registration.

For every process, time model construction and reachability, materialization, normalization, packing, allocation, upload, and the first completed service. Then issue two more warm requests and seven retained requests. Each request recomputes the solution with the same parameters. Its service clock starts immediately before calling the solver and stops when all root vectors are available on the host.

- Both CUDA schedules submit every requested level to the same client. Separate finishes each rule in order on that queue without a host wait between rules. Joint uses one launch per level. Both call two paired waits after the final solve launch, then invoke one root collection kernel and make two more paired waits. Include both root array reads, conversion to the common host format, and release of their temporary host vectors. Record the solve, collection, and readback intervals. Setup includes uploading the two input arrays and four initialized workspace and root arrays. Count each kernel dispatch in the worker, including collection. Verify the number of states assigned to those launches.
- CPU services include root collection and integer conversion where applicable. Direct methods avoid forecast and prior construction. Record state, action, and outcome counts, including different candidate counts. The slot and branch counts describe logical contributions per service, counting each requested rule. Repeated loops over scores during normalization are part of the service time. There are no learned predictor calls.
- Invalidate state values and decisions and the root transfer buffers between calls. Use one extra CUDA kernel and two paired waits for each of the nine resets. Time these resets separately. During collection scan all requested state values and decisions for the sentinels. CPU methods perform corresponding checks. Compare all roots after every request. Check cold and final full fields bit for bit outside the root service. Direct solvers store only values and slots. Interior calls do not independently validate every policy and score. The full cold copy and the resets can affect caches.
- Keep the costs of verification copies, comparisons, audit solves, writes, and file hashing outside service latency. Full GPU checks read both work arrays twice, including unused planes for max. The worker records the time to write its input, roots, and full results before testing them against the independent scan. The parent records bytes and hashing time separately. The elapsed campaign includes process startup, polling, and cleanup.

Report setup, cold service, both warm costs, the median of the seven retained service latencies, and single-batch roots per second. Keep the nine post-cold calls together as one process history. The two warm entries remain distinct in the journal. Each break-even calculation uses measured setup and the first three services, then the retained median for each additional use. The cost table reports the inclusive range of uses from three for which the candidate costs at most as much. A method can lead only through a finite number of uses when it starts cheaper but runs more slowly. This describes forced recomputation on one fixed graph. A system could cache identical answers or need new predictions and uploads when conditions change. No break-even formula here predicts either deployment.

## Decision Rules

The two primary cases are the base graphs with eight selling days and either 64 roots with 257 actions or 1,024 roots with 65 actions. Compare binary64 joint to binary64 separate. Within an instance use the ratio of the two retained medians. Require a root service ratio at most 0.90 and a pure solve ratio at most 0.95. For the third criterion divide the separate Split-to-base solve ratio by the joint Split-to-base solve ratio. Require the result to be at least 1.05. Equal proportional drift in both schedules yields one. Also report each signed solve increment divided by its extra launch count. This is a deliberately conservative interaction test. A threefold speedup from launches alone in both shapes gives one and misses the cutoff. Failure does not rule out a large service benefit. This test cannot isolate dispatch latency from occupancy or cache effects.

A primary case is a candidate when each key independently meets all three conditions and all associated numerical checks pass. It has no signal when neither key reaches a 10% service reduction. All other outcomes are unresolved. Missing work, reduced geometry, or a failed prerequisite leaves the screen unresolved. In that case review rejects the record before generating any verdict table. Require both primary cases to qualify before claiming a mechanism worth confirming across both regimes. Show the other comparisons descriptively. The primary CPU baseline covers a single thread consuming a generic graph. The direct methods address a different service. None of these comparisons establishes a general GPU recommendation.

A future independent confirmation would use 16 fresh keys and four fresh process pairs per key, twice in each order. In each primary case at least 13 key medians of paired service ratios must be at most 0.90 and none may exceed 1.05. The one-sided sign probability for at least 13 successes in 16 fair trials is 697/65,536. Multiplying by two covers the two primary cases under independent keys. This screen authorizes no confirmation run or default change.

## Correctness and Storage

Require byte equality of root vectors on all calls, of complete reports on the first and last calls, and of all retained fields across the two CUDA schedules in the same precision. The max report must match its counterpart from the simultaneous solve at that precision. Split must preserve all reports and Shift must preserve max. Verify shapes, finite values, normalized policies, and first maxima. Require both direct methods to agree exactly on all optimal values and slots. Check every binary64 max score, value, one-hot policy, and readout against exact integer arithmetic. These claims use power-of-two capacity and at most eight days. They do not cover arbitrary weights or severe cancellation.

Use the [factor tolerance](../factor/protocol.md) against serial packed binary64 for prior and forward KL. Before collecting, check all fields of the serial packed solver and host simulation on 12 [small examples](examples.rs) against the [independent reference](../factor/reference.py). This can expose common normalization errors on these examples. Other comparisons can still miss a shared implementation error. Binary32 reports approximation errors, never equivalence.

Compare each best slot with the first highest reference score under that rule. For prior and forward KL compare the policy mode with the first highest reference probability. For max both comparisons use the exact integer score gap. The best and mode columns ending in `all_states` count changes over decision states, including the roots once and excluding the leaf. The `changed_roots`, ties, strict losses, mean loss, and worst loss use the roots alone. Divide sums by the full root count, including unchanged roots. Use the selected modal target with optimal future play for a separate root-only comparison with optimal play. This last comparison mixes objective and numerical effects. A different continuation objective cannot serve as a precision error. Do not combine policy mode errors with expected policy value.

Report maximum errors separately for values including action scores and for probabilities. Divide absolute errors by the larger of one and the magnitude of the reference. Require finite fields, valid probabilities, and policy mass error at most 2e−12 for binary64 and 2e−5 for binary32. On the other binary64 rules allow 2e−12 per field, a corresponding best gap of 4e−12 in those units, and a probability gap of 4e−12. Require a one-hot first maximum in both precisions on max. The worker checks the score-dependent bound at every state. Saved summaries support the absolute root bound of 1.6e−11 from the value range and the root probability bound. Record all binary32 disagreements under these structural checks.

The journal stores raw worker summaries, clocks, counts, input and output sizes, and SHA-256 digests. Retain the first eight roots or the whole set if smaller, and the first root attaining each largest strict loss. The [serializer](evidence.rs) commits the original graph rows and level boundaries, including rows reconstructed after service for direct methods. Root and numeric reports use canonical little-endian fields with any binary32 outputs widened to binary64. This records numerical results independently of device padding. Matching the exact device digests can require the same runtime and hardware.

These arrays are regenerated by the executable and public keys. Perform in-process verification and a complete first-to-last comparison. Check sizes and digests, sync the journal, and cross-check available matching records before releasing temporary numeric files. Keep the failed request directory on any discrepancy. Paths and exception text remain private. No raw clock or unique result is discarded. Across the planned 446 processes the graph and numeric arrays written for hashing total at most 7,946,714,320 bytes. At most 135,726,808 bytes are staged for one successful process.

Use analytical upper bounds before constructing an instance. Given N roots, width W, and horizon H, allow S = N + 64(H − 1) + 1 states, A = NW + 576(H − 1) actions, and E = 2A outcomes. Count the binary64 level input I and work arrays O from the [layout](../levels/README.md). Budget `64S + 40A + 64E + I + 6O + 96N` bytes for graph rows, the normalized graph, input arrays, verification copies, and root transfer on the host. Budget `I + O + 48N` on the device. Reserve another 1 GiB on each side for the runtime, allocator, and small arrays. These estimates reach about 1,562 MiB on the host and 1,150 MiB on the device at the largest geometry. Check actual use separately.

Use a 2 GiB worker limit and a 3 GiB device limit. Before a run, substitute the largest lower power-of-two root count satisfying both estimates if a geometry cannot fit. Keep the same root prefix and reuse duplicate cases. Here all 22 shapes fit and the frozen schedule requires 446 entries. The tighter bound of 352 later slots per day gives at most 131,378,900 bytes of explicit device arrays. Use array sizes in the program, worker peak RSS from the operating system at exit, and whole-device samples every 200 milliseconds to check the allowances. Samples may miss transient peaks. RSS is a retrospective check and can include memory inherited from the supervisor on small workloads. Neither measurement enforces a hardware allocation ceiling.

An unexpected overrun, missing worker, partial output, or numerical disagreement stops the run. Preserve the failure record, completed entries, and any pending worker files. Incomplete runs fail offline review. Missing or reduced cases supply no evidence about the original geometry. Diagnose defects on development cases first. Allow one versioned correction for an identified defect and register the new sources before any repeat. Preserve the earlier attempt. Clock outliers alone never trigger another run. No new performance decision follows until independent inputs confirm any promising signal.

## Development Checks

Use the [small tests](test_model.rs) with a separate fixed key and multiples of 64 from 0 to 1,984. The spacing keeps the five root identifiers in disjoint sets across keys. Include a hand-computed two-day case, a flat optimal interval, and both widths and action orders. No test here constructs more than 64 roots.

```sh
d=crates/bench/compare/compute/parallel/batches
mkdir -p archives/lab
w=$(mktemp -d "$PWD/archives/lab/batches.XXXXXXXX")
rustc --edition=2024 -Dwarnings -O --test "$d/test_model.rs" -o "$w/tests"
"$w/tests" --test-threads=1
rustc --edition=2024 -Dwarnings -O "$d/examples.rs" -o "$w/examples"
python3 -BS "$d/../levels/terms/build.py" --work "$w/host"
python3 -BS "$d/prior_check.py" --examples "$w/examples" --worker "$w/host/levels"
python3 -BS "$d/test_screen.py"
```

See the [reproduction instructions](reproduce.md) for collection, offline review, and regeneration.
