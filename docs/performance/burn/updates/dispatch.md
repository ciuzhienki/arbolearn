# Running a Fit on the CUDA Service Thread

The [GPU gap measurements](gaps.md) led to several temporary probes. **Moving the worker onto the service thread shortened all 24 training medians, but no pair passed the clock check.** Batching Adam reduced launches without a consistent training gain. [Shorter service calls](#shorter-service-calls) left substantial variation in CPU scheduling.

## Paired Fits

Each fit started with fresh learner state, ran 37 Double DQN updates on resident batches of 23 rows, and waited for losses and final writes. Both sides used `--engine gradient --boundary fit`, 53 hidden units, seed 41, and a target copy every eight updates. [HW5](../../../../crates/bench/measurements/hardware.md) and two logical CPUs ran one worker at a time. The first two trials used eight fresh process pairs per task with balanced order and 37 timed fits per worker.

* `servicePair` used the same executable (`7329dec33c9a`) for both workers. The candidate wrapper (`074a1d31d5cd`) ran the entire session inside `client.exclusive`. This included setup and waiting for requests. Only the fit ran inside the timer. The reference used the ordinary caller thread. The order seed was 95312 and each worker warmed up for at least 1,540 ms.
* `adamPair` compared a temporary optimizer queue (`c288f00446cf`) with ordinary per-parameter submission (`d5756ab37257`). Both used the caller thread. The order seed was 95390 and warmup lasted at least 1,800 ms.

The [training archive](../../../../crates/bench/measurements/index.md#burn-cuda-updates) retains all clock mismatches across these 48 pairs and the 12 from the follow-up trials. The [exporter](../../../../crates/bench/compare/cubecl/conditions.py) labels the candidate `rust` and the reference `peer`. Times are medians of worker medians in milliseconds. To reproduce a ratio, divide the candidate median or nearest-rank P95 by its reference within each pair. Take the median of those eight ratios.

| Trial | Task | Candidate | Reference | Median Ratio | P95 Ratio | Clock Matches |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `servicePair` | Lake | 13.405 | 22.554 | 0.583 | 0.660 | 0/8 |
| `servicePair` | Cliff | 13.648 | 22.725 | 0.638 | 0.628 | 0/8 |
| `servicePair` | Inventory | 14.338 | 21.813 | 0.650 | 0.665 | 0/8 |
| `adamPair` | Lake | 26.616 | 22.067 | 1.233 | 1.220 | 8/8 |
| `adamPair` | Cliff | 23.068 | 23.824 | 0.979 | 0.892 | 8/8 |
| `adamPair` | Inventory | 24.908 | 22.435 | 1.021 | 1.052 | 7/8 |

The [clock check](../../regression/pairs.md#check-coverage-before-interpreting-latency) allows 5% spread across four SM readings bracketing the two worker requests. In 23 of 24 service pairs, both candidate readings exceeded both reference readings. Clock mismatches made both timing gates inconclusive. All reported losses, Q values, greedy actions, and separately verified online and target weights agreed within each comparison.

## Which Operations Moved?

A separate lake diagnostic timed host stages within each fit. Each shape ran four processes in order. Labels 0 and 3 used the caller thread. Labels 1 and 2 used the service thread. Each process warmed up for ten fits and timed 24. These are **unpaired arithmetic means** over 48 fits per row, in milliseconds. This run had no clock samples. Stage logging was off during the paired comparisons above.

| Rows × Hidden × Updates | Thread | Total | Targets | Prepare | Refresh | Submit | Adam | Read | Other |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 23 × 53 × 37 | Caller | 21.658 | 11.208 | 0.786 | 1.026 | 4.117 | 3.977 | 0.292 | 0.251 |
| 23 × 53 × 37 | Service | 13.643 | 4.709 | 0.755 | 1.566 | 0.644 | 5.573 | 0.153 | 0.244 |
| 1 × 7 × 35 | Caller | 22.225 | 9.993 | 0.789 | 1.089 | 5.510 | 4.077 | 0.403 | 0.364 |
| 1 × 7 × 35 | Service | 13.570 | 3.784 | 0.880 | 1.767 | 0.609 | 6.002 | 0.181 | 0.347 |
| 127 × 91 × 35 | Caller | 20.837 | 10.777 | 0.755 | 0.984 | 3.975 | 3.809 | 0.288 | 0.250 |
| 127 × 91 × 35 | Service | 12.325 | 4.332 | 0.706 | 1.375 | 0.579 | 4.958 | 0.146 | 0.228 |

Targets covers successor evaluation and selection. Prepare binds the current inputs and gradients. Refresh queues the copies. Submit checks those writes and launches the graph. Adam includes periodic graph cleanup. Read checks outputs and waits for losses. Other includes learner setup within the fit, bookkeeping, logging, and final synchronization.

Target evaluation and submission took less host time on the service thread. Refresh and Adam took more. Asynchronous work can shift waiting to a later stage. These intervals cannot isolate kernel duration or the cost of a single thread handoff. Keeping the service thread through the entire session also prevents it from serving other callers while the worker waits for input.

## Fewer Adam Launches

The candidate collected the four parameter updates from each recorded backward pass. It checked gradient allocation identities and drained the queue before returning the new model. The live optimizer retained its moments and step counters. The [fixed fit](adam.md) can instead use a private queue for the entire recording.

Separate lake traces covered three fits of 37 updates each. The [earlier captures](../../../../crates/bench/measurements/samples.md) (`gaps.csv`) used a different executable (`ef62d20c2989`) from the timing reference. The dispatch check expected 444 Adam kernels and rejected both candidate traces. Recounting the saved node events found **111 grouped Adam kernels** in each, with no individual Adam kernels. Total kernels fell from 2,908 to 2,575 at the fit boundary and from 2,938 to 2,605 at the step boundary. These unpaired counts describe the change in work.

In the paired timings, only cliff favored batching on both metrics. On lake all clocks matched, but four candidate workers spent over 30% of thread demand [waiting to run](README.md#check-the-service-and-the-clocks), compared with zero reference workers. Scheduling and queue overhead remain possible explanations. The counts alone cannot establish a latency gain.

## Shorter Service Calls

Two follow-ups kept the fit on the caller thread. Both used the same executable (`0095fd854d8d`) and reference wrapper (`3928f73d188f`). The reference already checked input writes and submitted the graph in one service call. `briefTry1` moved successor evaluation and root selection into a separate service call when no host projection was needed. `briefTry2` moved input refresh into the call that checks writes and submits the graph. Neither change shipped.

Each trial used the same three workloads, two fresh process pairs per task, at least 2,100 ms of warmup, and 37 timed fits per worker. The candidate ran first in pair 1 and second in pair 2. The ranges cover all six training pairs in each trial. Both trials checked numerical traces without running a timing gate.

| Trial | Candidate Wrapper | Order Seed | Median Ratios | P95 Ratios | Clock Matches |
| --- | --- | ---: | ---: | ---: | ---: |
| `briefTry1` | `e899078a9174` | 76210 | 0.612 to 1.456 | 0.553 to 1.574 | 5/6 |
| `briefTry2` | `8ab69ef5f8ab` | 76211 | 0.659 to 1.400 | 0.636 to 1.618 | 6/6 |

In seven pairs, one worker spent over 30% of thread demand waiting to run. That worker had the higher median and P95 in all seven. On cliff, all four pairs matched clocks, yet the median ratio went from 1.220 to 0.651 in `briefTry1` and from 0.659 to 1.400 in `briefTry2`. The sample is too small to separate the effect of service calls from scheduling. Reported losses, Q values, greedy actions, and final online and target weights agreed in every comparison.

Code review also found a risk in `briefTry1`. A caller can record a graph on a plain MLP and then supply a different learner of the same type. With a live successor, [target evaluation](../../../../crates/burn/src/dqn/_batch.rs) precedes [parameter inspection](../../../../crates/burn/src/_capture/gradient.rs). Burn 0.22.1 preserves custom parameter transformations in `valid()` and invokes them in `Param::val()`. The probe could therefore run a user callback on the CUDA service thread before rejecting the learner. Waiting there for a host thread that needs the same service could deadlock. The callback regression test has yet to run. These measurements did not demonstrate a deadlock.
