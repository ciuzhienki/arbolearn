# Additional Comparisons Using the Same Fits

These analyses followed inspection of the [screen](../README.md). They use existing observations with no further training or selection. They do not authorize a test on unseen states.

## Training Length and Inference

Holding the clock and uniform readout rule fixed, 672 updates beat 336 in [mean return](../../../../../measurements/samples.md) (`history.tsv`) for all five available clocks on both tasks. Gains ranged from 0.00235 to 0.00307 on Recovery and 0.00371 to 0.00467 on Throughput. Every comparison also had two to five falls of at least 0.025 among 128 fits. The worst fall approached 0.058. The longer budget doubles training work and shifts all nine readout dates. These measurements cannot separate changes due to timing from the extra optimization.

At the same clock and budget, the independently selected readout beat uniform in ten of 16 cells, tied exactly in two where it selected uniform, and lost in four. Under S at 336 updates the same final-seven mean gained 0.000319 on Recovery and lost 0.001154 on Throughput. The worst fall across all readout comparisons was 0.0633. No low-cost readout improvement is consistently visible across these conditions. Each difference is paired by fit. The columns follow the [main comparisons](../../../../../measurements/samples.md) (`../screen.tsv`), including each consecutive half and the worst seven changes. The fixed column names the budget or the clock and readout held constant.

## Where Huber Changes a Derivative

The [probe](../../../../../measurements/samples.md) (`probe.tsv`) uses only the first fit of each task in each of development and screening. It replays the observed batch after each retained online model. The early slice follows steps 14, 21, 28, 35, and 42. The later slice follows the 14 distinct readout dates before the final step. For each task these give 2 × 7 × 5 × 30 and 2 × 7 × 14 × 30 correlated rows. Only two independent seed pairs contribute per task.

On Recovery the actual absolute TD error exceeded one on 261 of 2,100 early rows and 113 of 5,880 later rows. The corresponding Throughput counts were zero and three. Replacing the frozen network with the same online weights for just that next calculation gives 363 and 109 on Recovery. Throughput gives zero and five. It does not give trajectories trained without a frozen network.

At the first shared replacement all clocks under comparison still have identical online weights. Over the 40 live rows following step 28, absolute differences of the rounded TD residuals between S and M averaged 0.01009 on Recovery and 0.01624 on Throughput. Between E and M they averaged 0.01512 and 0.02438. This isolates one backup on a shared trajectory. Curvature, shared endpoints, and later changes to the optimizer and greedy action limit the interpretation.

## Reproduce

The [script](follow.py) checks the original worker digest during [archive review](../README.md#reproduce). After the independent training and review commands on that page, use the same `g` and `w` to check both follow-up tables.

```sh
python3 -BS "$g/post/follow.py" --records "$w/records" --retrained
```

This option allows a new worker digest. Both panels must use the same worker. The script checks each packet and recomputes the [observation digests](../observations.sha256) from the uncompressed rows. Both [paired returns](../../../../../measurements/samples.md) (`history.tsv`) and [prediction errors](../../../../../measurements/samples.md) (`probe.tsv`) must match exactly.
