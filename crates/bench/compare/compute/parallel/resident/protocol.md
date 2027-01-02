# Keeping the Same Tree on the GPU

## Question

Can a trained evaluator run on the search stream without a wait at every expansion, save at least 10% of request time, and preserve the search? Test the difference between **queue** and **capture** first. They use the same captured inference graph. Compare **capture** with **eager** to measure the effect of graph replay. Compare **queue** with **host** to decide whether to replace the complete host scheduling and arithmetic path. Break down the total cost ratio with an additional descriptive eager to host comparison. These are three separate contrasts per service and budget. The [worker contract](schema.md) defines each schedule.

A fast result against a slower device baseline does not justify moving a CPU tree. Do not select a new search algorithm, fit a network, or open any new game labels in this study. The test of the [parallel approximations](../endplay/README.md) used different arithmetic. It supplies inputs and exact labels only.

## Same Requests

Use the [archived weights](../endplay/training/README.md) and all 128 positions in the second development panel in both services. They have all been evaluated before. The 128 occupied-board pairs are distinct even under rotations and reflections. An engineering check used the first position and first batch of the same panel, once per schedule and budget plus trace replay, for an additional 42,768 model rows. It checked execution and outputs without comparing speeds. The two services are individual requests and batches of 32 consecutive positions. The batch service has four distinct inputs. Each service runs T16 at 32 and 128 visits with the same Winograd implementation on one card, new tree storage, no noise, and one CPU thread. Require the original input digests. Only the scoring program can read the labels.

Count the root and every expansion wave. A request with `n` roots and `B` visits pays for `n(B+1)` network rows in `B+1` calls on all four schedules. Include rows that hit terminal positions and rows used as padding. The host control pads its last waves too. Report executed and logical batch sizes, expansions, terminal, and padding counts separately. This is a comparison at equal network shape. An implementation that skips expensive terminal calls could have a different cost.

Measure from root encoding through the return of every output column. Report the time for root inference, preparation of the tree, and the remainder. Count model loading, plan preparation, graph capture, first use of each shape, and process costs separately. Record the [workspace estimates](schema.md#replies) and sampled board usage separately. Report explicit wait boundaries at the inference interface. Host uses one blocking prediction at the root and another at each wave. Eager and capture also wait at each wave. Queue pays for the blocking root and a queue completion check. Exclude common final column transfers from these boundary counts. They do not measure driver calls, internal synchronizations, or kernel launches.

## Registration and Checks

Bind sources, worker, board, two input files, the exact label transcript, and SHA-256 commitments to two independent 256-bit scheduling keys. Use an exclusive claim for the registered attempt. A failed run keeps its data. Record a failure before retrying any changed protocol as a new experiment. Never repeat the original draw. A fresh replication uses separate output and cannot replace it.

Run a separate audit process before timing. Each request there runs twice, without and then with a trace. Compare all six output columns. The Rust checker verifies each logged child against the CPU board rules and checks the corresponding device predictions for legality and perspective. Independently replay the recorded parent and action pairs in Python. Check legal moves, terminal flags, reachable parents, and reported root visits. Unlabelled transpositions can obscure the identity of an internal node. Keep separate counts for differences in actions, visits, expansion events, and real values. Preserve signed zero when comparing floating-point outputs. A host discrepancy is an outcome. Never switch arithmetic or drop the case in response.

Require identical output columns within each schedule for every repeated request. Stop the experiment on a malformed response, an unstable schedule, a changed input, or an execution failure. Keep timing results for stable schedules with differences between them, clearly marked. Compare final regret, optimal moves including ties, severe errors (wins turned into losses), paired improvements and regressions, worst loss, and optimal target mass on all positions. Count each position once per schedule regardless of repetitions. Also compare a position served alone with the same position in a batch.

## Timing Order

After audit, start two groups of four fresh processes, one at a time. Pin every worker to the same logical CPU with a shared kernel cache. Pin the sampler to another physical core. Warm up each schedule, budget, and shape once per process. Each process then measures every position at each budget, shape, and schedule once. Draw a separate case permutation per process. For each request in a group of four processes, permute the four schedules once and assign each process a different row of this balanced order.

```text
0 1 3 2
1 2 0 3
2 3 1 0
3 0 2 1
```

Within each group, for a given input, each schedule appears once at each position and immediately follows each other schedule once. A single process need not balance all positions. Keys and domain labels in [the ordering code](order.py) fix the permutations. Each process includes 16 warm requests and 1,056 measured requests. The audit comprises 1,056 double executions. Charge every invocation. Collect CPU time and memory and sample device load, memory, power and clock once per 100 ms over each process. Keep only complete device sample lines. Report any incomplete final line. These process measurements combine schedules. Never apportion board energy or peak memory to individual methods. Inspect timing summaries after completing all processes.

## Engineering Screen

For individual requests report each schedule's median and nearest-rank 95th percentile over all positions and processes. Compare paired request times by the median of their ratios within each process. For batches use total time ratios within each process. Also report total throughput and every process ratio. Report the 95th percentile of paired ratios and of input medians as diagnostics. For four distinct batches the latter is their maximum. Give the range across processes. Repeated measurements share boards, code, and a physical machine. Treat this as a descriptive engineering screen without an independence or family error claim.

Per contrast, service, and budget require the following.

- **Decisions.** Require identical actions, visits, expansion traces, and executed and logical work on all positions. Report the maximum absolute difference in each real column. A schedule that changes any such value can qualify only as a match on the observed decisions. For both comparisons within resident execution require exact agreement of all columns. The trace compares active events by row and visit. Timed calls have no trace. Agreement cannot establish identical hidden logits.
- **Speed.** Require the median process ratio, candidate over comparator, at most 0.90, with every process below 1.00. Also apply these limits to total times by process. Require a ratio of at most 0.90 for the sum over all processes. Require the pooled 95th percentile request time at most 1.05 times its comparator. Against the host also apply all limits after subtracting the time for any entire padding waves added after search finished. This is a one-sided sensitivity check favoring the host. Never subtract individual padding rows.
- **Cost.** For a scheduling gain report the additional one-time graph or queue setup and the number of requests to recover it, using observed mean savings. The estimate covers preparation and capture alone. Report first use separately. If preparation costs cannot be separated, report an upper bound on that component or leave recovery unresolved.

A comparison clearing both budgets warrants an independent test on a new workload for that service. If the host tree still wins, keep the current execution recommendation there. No outcome here establishes training gains, identical internal arithmetic, or a general GPU recommendation.
