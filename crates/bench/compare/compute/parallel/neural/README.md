# Batching a Learned Value Function

On Stations, a [recursive search](../segments/README.md) can build its entire tree before calling a learned value function. At 1,024 roots and 128 visits, evaluating each reached state once cut the median batch time from 10.658 to 8.260 ms on [HW4](../../../../measurements/hardware.md). **The saved computation preserved the decisions. The learned value itself did not beat the tuned search.**

The [protocol](protocol.md) fixes the prior, transitions, credit assignment, and model. Scheduling would change the search if a pending evaluation could influence which node to expand next. Equal states must imply equal predictions, including any history or player features. Deduplicate the prediction only. Incoming rewards and tree statistics remain separate.

## Model and Cost

The [training run](training.md) used 128 maps, 65,536 samples, and 4,096 Adam steps. The separate CPU cost was 1.459 s, including 33,554,432 transitions for exact labels and 2,097,152 for training features. The network has 96 inputs, 128 rectified hidden units, and a scalar output. Each row needs 12,416 multiply-accumulates. The parameter file occupies 50,180 bytes.

On a new map, preparing all features requires 262,144 local transitions and 3,146,112 bytes. The median [host](../../../../measurements/samples.md) (`host.tsv`) times for building those features and solving the resident map exactly were 3.05 and 0.78 ms, respectively. The map construction itself took about 4.84 ms. The exact solve is a strong alternative when the complete model fits. The first network setup took 299 ms including device startup. Its upload is already part of setup.

These [resident clocks](../../../../measurements/samples.md) (`clocks.tsv`) include a synchronous action transfer per call. Each recursive batch uses 131,072 transitions. The table shows 1,024 roots at the larger budget. Bellman decisions use only 32 transitions per root, regardless of the label on the budget row.

| Schedule | Model Rows | Model Launches | Milliseconds |
| --- | ---: | ---: | ---: |
| One model call per slot (Credit) | 132,096 | 129 | 11.801 |
| One per level (Depth) | 132,096 | 6 | 10.957 |
| One per tree batch (Tree) | 132,096 | 1 | 10.658 |
| Once per reached state (Unique) | 3,809.5 | 1 | 8.260 |
| Refresh the table | 8,192 | 1 | 8.228 |
| Reuse the table | 0 | 0 | 8.074 |
| Bellman, independent predictions | 32,768 | 1 | 0.708 |
| Bellman, distinct successors | 1,024 | 1 | 0.095 |
| Bellman, reuse the table | 0 | 0 | 0.073 |

The fractional count averages the [distinct states](../../../../measurements/samples.md) (`shape.tsv`) on two maps, 3,829 and 3,790. A synchronized refresh adds 0.209 ms to the last row. Its cost per batch [including setup](../../../../measurements/samples.md) (`reuse.tsv`) is 0.282, 0.094, or 0.075 ms for one, ten, or 100 reuses. Reuse needs the same inputs and weights. The single-step and recursive workspaces reserve 6,776,600 and 14,251,936 bytes, respectively. T16 reserves 66,814,940. These sums exclude driver pools.

## Timing Checks

Each contrast had six [paired comparisons](../../../../measurements/samples.md) (`paired.tsv`). Tree passed four against Credit. It passed none against Depth. Unique passed twice against Tree, both at 1,024 roots. At 32 visits it reduced latency from 2.987 to 2.419 ms. At 128 visits the paired ratio was 0.775 with ordered endpoints 0.770 and 0.780. The upper endpoint at 64 roots was 0.900743, missing the strict 0.90 cutoff. At one root, changing Credit to Tree reduced 32-visit latency from 516 to 251 microseconds. Unique had no reliable further gain there.

Successors passed five of six contrasts against One. These repeat three shapes in two orders. At a single root all 32 successors were distinct. The kernels also differ in work distribution, so the speed difference there cannot come from fewer rows.

In [sustained runs](../../../../measurements/samples.md) (`load.tsv`) with 1,024 roots, Unique returned 122,017 decisions per second at 93.9% board utilization. Tree returned 92,950 at 88.0%. Both saw a sampled peak of 126 MiB. Board measurements include other activity, and polling can miss the peak. Neither result estimates a cloud bill.

## Decision Quality

The 12 cells use prefixes on only two new maps. They contain 4,356 root observations but 2,048 distinct starts. The [independent reader](oracle.py) checked all 60,984 device actions and all 139,392 one-step estimates. No action changed. The largest reported root discrepancy against the CPU was below `1e-14`.

Here are [mean regrets](../../../../measurements/samples.md) (`decisions.tsv`) in ticks with optimal continuation. One tick is 1/32 of a value unit. The final columns use 128 visits and count every optimal tie and every loss of at least four ticks against optimal play.

| Decision | 32 Visits | 128 Visits | Hits | Large Losses |
| --- | ---: | ---: | ---: | ---: |
| Direct prior | 0.569 | 0.569 | 1,436 | 35 |
| Recursive, local | 0.358 | 0.256 | 1,702 | 1 |
| Recursive, network | 0.308 | 0.303 | 1,653 | 10 |
| T16 | 0.466 | 0.295 | 1,639 | 0 |
| T4 | 0.264 | 0.252 | 1,680 | 0 |
| Bellman, network | 0.352 | 0.352 | 1,593 | 16 |
| Exact solve | 0 | 0 | 2,048 | 0 |

At 128 visits the recursive candidate set included an optimal action at every start. The network still lost at least four ticks against T4 on seven starts, with a worst loss of five. Improving absolute value accuracy can leave the relative order of siblings worse. See the [larger comparison](../forecast/README.md) and the [action gap study](../gapnet/README.md). Retain batching as an experimental execution choice for this dependency structure.

## Reproduction

Use `scripts/test/compute neural` with the `compute-neural` archive. The reader uses Python 3.11 or later and needs no GPU. For the independent full replay, set `r` to the restored records. The replay computes the reference values again.

```sh
d=crates/bench/compare/compute/parallel/neural
python3 -BS "$d/capture.py" cells |
  python3 -BS "$d/oracle.py" - "$r/stations.f32" "$r/paired.txt.gz" --samples 0
```

For new timings, follow [training](training.md#reproduction), then use the same `work` directory and a compatible CUDA toolchain with the locked dependencies cached.

```sh
python3 -BS "$d/build.py" --work "$work/gpu" --cuda --avx2
python3 -BS "$d/capture.py" run "$work/gpu/network" "$work/records" "$work/fresh"
python3 -BS "$d/review.py" --records "$work/fresh" --fresh --out "$work/tables"
```
