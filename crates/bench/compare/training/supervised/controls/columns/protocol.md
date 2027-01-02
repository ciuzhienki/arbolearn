# Replay Layout Protocol

## Question

Can fewer input refresh calls lower the cost of training with changing inputs? The primary comparison changes the layout of the inputs for four groups of eight updates. The secondary comparison uses a single group of 32 updates that can bind all its examples once. This second change also affects the graph size and the number of replays. Assess the two questions separately.

## Fixed Conditions

Use one A16, one release executable with `profile-rolling,cube-blas`, and a single pair of workers at a time. Leave the device free of other test and profiling work. Record executable and script hashes, runtime versions, driver, affinity, and observed clocks. Keep every seed irrespective of the clocks. Use f32, checked gradients, the original Adam schedules, and rate 0.004. Keep XLA flags empty and `XLA_PYTHON_CLIENT_PREALLOCATE=false`. Remove environment overrides for eager JAX, launch blocking, and tracing.

Run the following [variants](../../variants.py) with the same executable in both positions and `--cuda --pairs 12 --repeat 31 --seed 7711`.

| Pair | First Argument | Second Argument | Additional Flags |
| --- | --- | --- | --- |
| Primary | Packed by field | Separate tensors | `--rolling 8 --columns` |
| Secondary | Bound inputs | Packed by field | `--rolling 32 --reference-rolling 8 --reference-columns` |

Use hard classification on the irregular shape, regression on the wide shape, and soft classification on the tiny shape. Each case uses seeds 7711 through 7722. Randomize case order within each seed and balance worker order within each case. Count the twelve pairs as the observations for each case. Keep all 31 repetitions within their original processes.

Also run the [JAX panel](../../panel.py) separately for each of the three layouts and cases with `--cuda --group --seed 41 --pairs 12 --repeat 31`. The JAX worker compiles a scan. These repetitions measure process variability on a fixed fixture. Use each layout's own paired JAX results. Do not use ratios from separate panels to estimate the effect of the layout.

## Boundary and Checks

Stage one prefix batch and 32 subsequent batches on the device. The schedule can revisit the same data. Logical counts match even when a layout needs additional device storage for padding or copies. Create a fresh student and execute one prefix update before each timed interval. Warm up both programs. Time the next 32 updates through the final loss read and completion. Measure setup and the first request separately. The first request includes communication, lazy compilation or recording, and three complete fits. This comparison does not estimate the cost of streaming new data from a host on every update.

Keep the [existing checks](../../_review.py) at 0, 1, 33, and 129 updates. Include the losses, parameters, held-out predictions, and quality results. If any pair fails a numerical check, withhold timing conclusions for the entire comparison on that case. Preserve failed records and report operational errors separately. Inspect device samples and peak host RSS separately. Neither measures peak live device buffers.

For each eligible case report paired P50 and P95 latency ratios, counts below one, and throughput. Use the median of within-pair ratios. A ratio below one favors the first argument for latency. Assess startup and memory tradeoffs even when latency improves. Keep the layout optional. Run the [Nsight Systems traces](../../profiling/columns/README.md) outside the timed comparisons. Distinguish direct kernel launches from work inside a graph.
