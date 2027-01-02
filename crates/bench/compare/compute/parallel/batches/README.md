# Batch Size, Shared Continuations, and Delivery Cost

The [registered screen](protocol.md) found a steady-state benefit from running three rules together on a resident graph. Only one of two primary cases met every mechanism criterion. For a request that only needs an optimal inventory action, the direct CPU solver usually finished first. **Keep existing defaults.** A system receiving the same model repeatedly can cache the completed policy and values.

## Serving Three Rules

The service returns the value, first best action, and first most probable action under each of the prior, max, and forward KL rules. Each pair of numbers below follows the [registered key order](panels.py). Each entry is the median of seven calls in one process, after setup, a first service, and two warm calls. All rows use eight days and binary64. Service times are in milliseconds.

| Roots × Width | Packed CPU | Separate CUDA | Joint CUDA | Service Ratio | Split Interaction | Decision |
| --- | --- | --- | --- | --- | --- | --- |
| 64 × 257 | 0.959 / 0.904 | 0.667 / 0.630 | 0.427 / 0.403 | 0.641 / 0.640 | 0.9515 / 1.05005 | Unresolved |
| 1,024 × 65 | 3.521 / 3.679 | 1.120 / 1.079 | 0.853 / 0.866 | 0.761 / 0.803 | 1.1273 / 1.2628 | Candidate |

Both primary cases met the service and pure solve thresholds on both keys. The first key at 64 roots missed the interaction threshold of 1.05. This threshold tests how the relative cost changes when the same states run in smaller groups. For example, a threefold improvement on both shapes gives an interaction of one. The unresolved result still contains an observed latency reduction. Geometry also changes occupancy and block count. See the [four comparisons](../../../../measurements/samples.md) (`primary.tsv`) and [case decisions](../../../../measurements/samples.md) (`gates.tsv`).

The [base grid](../../../../measurements/samples.md) (`services.tsv`) has 16 shapes with two keys each. Joint CUDA in binary64 finished sooner than separate CUDA on 31 of 32 steady comparisons. Its slowest relative result was a 0.42% increase at 4,096 roots, width 65, and one day. It beat the packed CPU on 22 steady comparisons. It lost all 32 comparisons with that CPU on first delivery including setup. Keys share a schedule and shapes share roots and future states. These counts are descriptive.

First delivery for the 64-root primary case took 250 and 255 ms on joint CUDA. The packed CPU took 2.74 and 2.65 ms. Relative to the CPU, the joint service broke even after 466 and 505 modeled uses. The corresponding counts at 1,024 roots and width 65 were 99 and 94. At 4,096 roots and width 257 the counts fell to eight and seven. These estimates force fresh computation on every use. They omit the cost of revising graph inputs and the opportunity to reuse final outputs. Do not treat them as deployment thresholds.

## Serving Only Max

For this service, compare the generic packed CPU and CUDA paths with two integer CPU methods. The [full scan and breakpoint solver](direct.rs) both use inventory equations directly and exploit the same compact representation of reachable states. The second also uses the known locations where a demand or a stock bin can change the score. Both agreed exactly. Across the base grid the full scan beat the packed CPU in all 32 steady comparisons and the breakpoint solver beat the full scan in 31. The one slower breakpoint case had one root, width 257, and eight days.

Binary64 CUDA beat the packed CPU in 19 steady comparisons, the full scan in 15, and the breakpoint solver in two. It lost all 32 first deliveries to each of these three CPU solvers.

The following service times are in milliseconds for the eight-day horizon.

| Roots × Width | Full Scan | Breakpoints | CUDA Max | Uses Until CUDA Breaks Even |
| --- | --- | --- | --- | --- |
| 4,096 × 65 | 2.240 / 2.334 | 0.813 / 0.812 | 0.769 / 0.780 | 6,667 / 9,721 |
| 4,096 × 257 | 8.546 / 8.692 | 0.816 / 0.885 | 1.737 / 1.715 | Never on either key |

At width 257 the breakpoint method examined 76,290 and 76,082 actions versus 1,054,900 and 1,054,912 for the full scans. At width 65 the counts were 72,900 and 72,648 versus 268,504 and 268,494. The narrower menus left less work to remove. When the structure is available, first check how much enumeration is necessary.

## Accuracy and Scope

The [error summary](../../../../measurements/samples.md) (`errors.tsv`) uses the joint report once per rule and precision. Separate reports had identical bytes at the same precision. Every binary64 max value, action score, one-hot probability, and readout matched the integer reference. On the 41,480 base root requests, all three rules in both precisions matched their own serial binary64 reference choices. The entire screen including the controls had no within-rule best or modal changes. Binary32 still had field errors up to about 1.95e−7 for returns and 3.80e−7 for probabilities. The [earlier boundary cases](../levels/terms/README.md) show that precision can change decisions elsewhere.

Reference agreement differs from maximizing payoff. On the base grid the prior mode incurred a strict loss on 37,159 root requests with optimal future play. Forward KL reduced the count to 36,250. The largest gaps were 0.1715 and 0.1593 respectively. Reflecting forecasts at the primary shapes raised the worst gaps there to 0.4036 and 0.3743. These comparisons use modal actions. They do not estimate a return from sampling either policy. The error table keeps each control separate and counts repeated roots across shapes.

## Costs and Evidence

The [registration](../../../../measurements/samples.md) (`freeze.json`) binds the source, worker, and process order. The system was [HW4](../../../../measurements/hardware.md) with driver 620.85.02. Logical CPU 6 ran the worker and CPU 7 handled supervision. The screen completed all 446 processes once on 30 December 2026, including six CUDA calibration processes. The recorded campaign lasted 169.156 seconds. The outer command took 169.40 seconds. No independent confirmation ran.

- All ten calls per process together accounted for 1,381,354,580 logical action evaluations and 2,597,061,660 outcome contributions. GPU calls issued 41,100 solve and collection launches plus 2,430 verification resets.
- Setup uploaded 4,086,022,356 bytes including initialized workspaces. Timed calls returned 94,109,400 root bytes. The separate full-report checks downloaded 3,155,979,960 bytes. The largest set of explicit device arrays occupied 127,894,820 bytes. Max retained the unused planes in those workspaces.
- Peak worker RSS was 713,892 KiB. There were 822 whole-device memory readings with a sampled peak of 234 MiB. A local permission restriction prevented the optional line-buffering helper from loading. The median interval between observed samples was 202 ms and the longest was 454 ms. Some samples arrived together. These readings can miss transient peaks.
- File hashing covered 7,657,267,680 bytes and took 15.274 seconds. The three retained archive records total 1,393,088 bytes. The largest staged set of numerical files occupied 131,746,696 bytes. The public source and keys regenerate the numerical files. Raw clocks remain in the archive.

Follow the [reproduction guide](reproduce.md) for the input generator, worker, complete matrices, and numerical digests. The [compact reader](brief.py) was written after collection. It also checks the three gate inequalities directly from the raw calls using integer arithmetic. The registered [full review](review.py) remains the authority for the declared decisions.
