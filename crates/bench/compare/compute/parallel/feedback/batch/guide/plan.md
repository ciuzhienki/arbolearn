# Integer inversion with a changing prefix

### Questions and decisions

Can we invert the *same integer draws* in the [posterior operation](../../../discoveries/README.md) in less time? For the prior, measure a static alternative to the production Fenwick search for a batch taken before any edits. For scored replies, test whether a single index over all requested actions can also serve partially revealed prefixes. The proposed bound is expected O(D + K) after the replies arrive. It says nothing about the cost of discovering D actions or scoring them. Also check a harder contract requiring fast queries conditional on each prefix hit. Develop a separate solution for this contract. No new public interface is assumed.

Check the exact returned slot, discovery order, prior restoration and RNG state. A single mismatch stops performance acceptance. Require exhaustive small integer intervals, zero widths, all legal word lengths, repeated end points, concentrated and heavy-tailed weights, nearly maximal counts and products, forced hits in very short prefixes, and a deterministic adversary against one table for arbitrary prefix sampling. Check work counts by enumerating integers, independently of timers. Cross-check the coupled student and teacher variant with small exact laws before using it in any training experiment.

### Development

Use fixed seeds starting at 41. Compare the production mutable index, a static cumulative array with binary search, a shifted guide over the whole mass and a guide per bit length. Include ordinary fixed-width and wide draws, sparse and concentrated counts, and long plateaus. Use a mature floating point table on representable cases to check the algorithm and costs of the weaker contract. Include index construction, additional bytes, cold use and repeated use. Do not use a floating point inversion, alias method or rejection sampler as an exact same-stream comparator.

Try one initial implementation and up to two targeted revisions addressing measured bottlenecks or adverse cases. Allow repairs to arithmetic, instrumentation or build errors with the original inputs. Cap preliminary timing at 60 CPU minutes per architecture. Freeze the actual candidate and its selection rule before validation. Include a full operation comparison, including matched input, output and storage costs, for changes proposed for shipment. Keep the mutable path available for dynamic counts. Do not infer a benefit for greedy play or training from these clocks.

### Independent panels for the full operation

The same inputs go to each CPU. Use the [prior index cases](../../../discoveries/protocol.md) Short, Menu, Large, Buffer, Peak and Wide. Set counts to random words modulo 31. For Peak set the central count to 2^46. Wide uses the top half of u64. Use [1,8] with replies from the low three bits plus one. Randomize the rest of the seed with a private 32-byte panel value. Use the following primary workloads.

| Case | Prior | Draws |
| --- | --- | ---: |
| Short | 32 | 16,384 |
| Menu | 256 | 16,384 |
| Large | 4,096 | 16,384 |
| Peak | 4,096 | 16,384 |
| Wide | 255 | 16,384 |

Keep Buffer (65,536 with 16,384 draws), four draws from Menu and Large, 256 draws from Menu, 4,096 draws from Large, Large at constant low replies, and a sharp floor of 1/65,536 on Menu with four draws as risk controls. Keep the same public API and model contract. The operation starts with the prepared prior and includes requesting, looking up multipliers, finishing and releasing the temporary plan. Report planning and finishing separately. Report one-off prior setup separately. Evidence for a public model service would also require actual scoring and I/O. Here the primary target is the sampling call with scores already in memory.

Take 12 validation seeds. Proceed if exact on both CPUs, the median of the per-seed geometric mean candidate / production latency across the five primary workloads is below 0.90 on each CPU, and no risk cell median exceeds 1.15 for operations of at least 10 μs. Then take two untouched panels of 40 seeds each. Alternate run order across seeds, counterbalance within seed and hold CPU affinity fixed. Use at least one warm pair for every case, then take the median over paired repetitions, with enough calls per repetition for at least 1 ms in development for each arm. Do not drop outliers. Allow a retry of the full affected panel only for a verified interruption, clock error or unrelated machine workload. Keep incomplete records.

For each CPU and panel require a one-sided simultaneous upper sign bound below 0.90 for the primary median, exact outputs and no risk median above 1.15 for operations of at least 10 μs. The 28th ordered ratio out of 40 misses the population median on its upper side with probability at most 0.0083 under independent draws. Use a union bound over four. Report all medians, tails, absolute differences on short calls and the fraction of individual ratios above 1.10. The uncertainty reflects new inputs within these sessions. It does not capture host-to-host or version variation. A timing failure with clear mechanism evidence can justify a separate, predeclared investigation. No retuning on confirmation inputs.

Commitments in order validation, A and B

```text
78fc8d9e0a883e82d1f952848d49dbeee9e2909517210fc4e4422cd7ca597a02
ffcdf8eb941e35daf862072e7124c30501db022c720f1b0d8389d4c9724a9cc3
95ca94208f367729d2e0026bf6e1c4127b6966ef9e7fc7418021d526fc03ec54
```
