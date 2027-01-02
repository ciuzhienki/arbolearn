# Faster Forecasts Can Miss the Requested Policy

**Keep the serial reference.** Both parallel schedules passed the [latency screen](protocol.md) on one long forecast. Each missed its own quality target. A [second study](../bitwise/README.md) uses the parallel estimate as a prediction and corrects its boundaries before delivery.

These are known two-state models with two actions per state. Each row gives rewards, transition probabilities, and a prior. Work backward over a fixed horizon H. Improve a policy using reverse KL and propagate its expected raw payoff. The result includes two state values, two action gaps, and two probabilities at every step. A device thread can solve one chain at a time. The [block solver](kernel/blocks.cu) predicts later values so that threads can work on different sections of the same chain at once.

## Speed Depends on the Number of Independent Forecasts

The entries below are [paired median latency ratios](../../../../measurements/samples.md) (`tables/ratios.tsv`) to full serial GPU delivery. Both endpoints use the same chronological layout in device memory. The ratios include the extra packing and unpacking launches for both block methods. Lower is faster. B counts independent chains in a request.

| H | Update | B = 1 | B = 32 | B = 256 | B = 1,024 |
| ---: | --- | ---: | ---: | ---: | ---: |
| 2,048 | Newton | 0.083 | 0.165 | 0.844 | 2.989 |
| 2,048 | Jacobi | 0.178 | 0.365 | 1.854 | 6.577 |
| 512 | Newton | 0.120 | 0.187 | 0.888 | 2.901 |
| 512 | Jacobi | 0.670 | 0.772 | 2.645 | 7.938 |
| 128 | Newton | 0.406 | 0.447 | 1.463 | 5.134 |
| 128 | Jacobi | 2.410 | 2.656 | 8.461 | 29.854 |

Only the first two single-chain entries were speed tests. The `primary_pass` column in the ratio table refers solely to speed. Both passed on all six pages and in both relative orders. Newton uses eight-step sections and four corrections. Jacobi uses 64-step sections and six corrections. We kept the [earlier choices](../horizons/README.md) even at H = 128 where five Jacobi rounds are redundant.

For H = 2,048 the [individual call medians](../../../../measurements/samples.md) (`tables/times.tsv`) were 3,793 µs for one serial table, 313 µs for Newton, and 675 µs for Jacobi. At B = 1,024 serial delivered 220,462 chains per second against 74,285 for Newton. Full serial costs one paired evaluation per layer. Newton costs five plus initial predictions, derivatives, and scans. Its large launch footprint matters when the batch already provides parallel work. Returning only the root took 2,505 µs for one request. It omits 2,047 steps of policy output.

## What Went Wrong?

Use all 1,024 labels with six settings per label and horizon. A single failure anywhere in a label counts. The `policy` target in the tables is the [return test](../horizons/protocol.md). It requires measured error and a separate upper bound at most H / 10,000 for a policy sampled at each step. These were unused inputs from an already public list, in familiar task families. The [one-sided limits](../../../../measurements/samples.md) (`tables/limits.tsv`) cover all 18 failure rates together at 95% under the specified label model. A zero count still allows 0.5732%.

| Primary comparison at H = 2,048 | Failed Labels | Measured | Proof Only | Upper Limit |
| --- | ---: | ---: | ---: | ---: |
| Serial GPU, strict | 0 | 0 | 0 | 0.5732% |
| Newton, strict | 3 | 3 | 0 | 1.1426% |
| Serial GPU, return | 0 | 0 | 0 | 0.5732% |
| Jacobi, return | 2 | 0 | 2 | 0.9724% |

- **Newton** preserved all greedy actions. Three [paths](../../../../measurements/samples.md) (`tables/exceptions.tsv`) in family 1 at inverse price 64 exceeded the probability tolerance. The largest probability error was 0.000640. That same path also exceeded the value tolerance. The largest absolute difference in executed return over all states was 0.0000252 or less. The paired change at the initial distribution averaged +2.87 × 10⁻⁹ with a descriptive standard error of 2.76 × 10⁻⁹ across label means. Agreement at the initial state alone would hide these mistakes.
- **Jacobi** had three insufficient return proofs across two labels in family 0. Index 423 failed at both prices. No measured difference exceeded the allowed 0.2048, including those cases. The largest measured conditional loss was 0.01226. Across 6,144 paths there were 26 changed greedy decisions, all outside the near-tie band. Initial loss exceeded 0.0001 on 742 paths. On the secondary strict test Jacobi failed all 1,024 labels at this horizon, with 1,016 measured misses and eight additional proof failures. The [constructed failures](limits.md) show why observing small losses here cannot ensure a reliable long-horizon policy.
- **Shorter chains** met the respective Newton strict and Jacobi return targets. Jacobi still missed strict accuracy on 628 labels at H = 512. The scope of a successful test depends on the output requested.

The [full results](../../../../measurements/samples.md) (`tables/quality.tsv`) distinguish sampling from taking the most likely action or the best immediate continuation under the estimated values. See the [family and price splits](../../../../measurements/samples.md) (`tables/settings.tsv`), [worst cases](../../../../measurements/samples.md) (`tables/cases.tsv`), and [nested batch results](../../../../measurements/samples.md) (`tables/prefixes.tsv`). All smaller batches matched corresponding output prefixes in bits. The [controls](../../../../measurements/samples.md) (`tables/controls.tsv`) include prior, immediate, one-step improvement, recursive policy, and optimal returns without regularization. The last solves a different objective. The serial GPU and four-chain CPU matched the Rust scalar reference across the complete tables.

## Delivery and Resource Costs

One long host request took 363 µs through Newton against 83.6 µs for [fresh scalar CPU delivery](../../../../measurements/samples.md) (`tables/host.tsv`) and 27.0 µs with a prepared native plan. Including packing changed the prepared single-chain CPU time to 34.3 µs. At B = 1,024 the prepared four-chain CPU took 38.32 ms in its native layout and 73.64 ms including packing. At this size serial GPU delivery including transfers took 39.33 ms and Newton took 47.51 ms. None of these figures includes training or obtaining new model predictions. See [generation and validation](../../../../measurements/samples.md) (`tables/work.tsv`) for those separate CPU stages. Independent full-table replay with error bounds cost about four seconds per method on a 1,024-chain page. It ran outside the solver timers.

The [memory ledger](../../../../measurements/samples.md) (`tables/device.tsv`) records 543,186,944 buffer bytes for the largest Newton request including both layouts, against 268,460,032 for serial. Native Newton storage alone took 274,751,488. The [device samples](../../../../measurements/samples.md) (`tables/telemetry.tsv`) peaked at 618 MiB including context overhead. Average reported utilization was 23.0% over the session and 32.7% during device measurement windows, with a peak of 59%. These sampled readings cannot resolve an individual launch.

The [reproduction instructions](reproduce.md) explain the CPU-only audit, optional hardware runs, timing units, and source checks. This is an engineering result on [HW4](../../../../measurements/hardware.md). It establishes neither a default change nor an equal-memory speedup.
