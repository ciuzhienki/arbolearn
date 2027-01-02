# What Amplifies Residual Q Errors

In the [B panels](accuracy_results.md) four inputs met the [diagnostic criteria](branch.md). All eight [prefix replays](../prefix.py) matched the measured endpoints and intermediate losses. On these inputs computing the last forward pass in f64 from the exported f32 weights changed reported legal scores by at most 6.0e−6. Most of the large error was already present in the weights.

## Counterfactual Reference Trajectories

At each update [reconstruct](../sensitivity.py) both activation signs and legal successor choices from the two sets of parameters in f64. In the oracle replay change only the first differing ReLU derivative for all occurrences of that state and unit at that update. Keep subsequent updates free. Measure the Euclidean norm of the residual score difference divided by the norm before intervention, evaluating all final weights in f64. Step numbers start at one. State and unit indices start at zero.

| Input and Arithmetic | First Gate at Step, State, Unit | Maximum Weight Error Just Before → After | Residual | Maximum Reported Q Error |
| --- | --- | --- | ---: | ---: |
| CPU 01-04 old | 26, 32, 11 | 4.59e−7 → 9.50e−4 | 3.41% | 0.003048 |
| CPU 01-04 widened | 26, 32, 11 | 1.14e−7 → 9.50e−4 | 0.27% | 0.003043 |
| CPU 02-04 old | 60, 29, 30 | 1.32e−6 → 7.11e−5 | 4.47% | 0.005074 |
| CPU 02-04 widened | none | | | 0.000005 |
| CPU 17-10 old | 80, 31, 43 | 1.71e−6 → 5.79e−4 | 5.32% | 0.001679 |
| CPU 17-10 widened | none | | | 0.001683 |
| CUDA 10-04 old | 29, 3, 92 | 5.18e−7 → 3.86e−4 | 2.32% | 0.003560 |
| CUDA 10-04 widened | 86, 21, 86 | 2.26e−7 → 6.38e−4 | 0.12% | 0.003422 |

CPU 02-04 included the changed final action. Both CPU modes went from slot 3 to the reference slot 2 on row 1. The prefix study used the eager worker. In CUDA 10-04 the first differing successor choice in both arms came at update 94 in state 28. Changing just that choice instead left 61.6% and 61.3% of the score gap. The widened gate at update 86 had pre-activations +8.87e−8 and −6.09e−8 when reconstructed. These are sensitivity results. A fused product may round differently inside the worker.

### One Intervention on the CPU Worker

The widened returns fit 17-10 exposed that limitation directly. The f64 reconstruction found **zero** sign differences throughout. The first weight discrepancy over 0.0001 was still at step 80. An [instrumented f32 build](../probe.py) reproduced the untouched fit and measured positive zero at state 31, unit 43. Setting that single gate to the least positive normal f32 opened its derivative. This preserved the first 80 losses exactly and reduced the final maximum Q error from 0.00168331 to 0.00000168. Maximum online and target weight errors fell from 0.00439 each to 3.96e−7 and 4.04e−7. Greedy choices and mean and start returns stayed unchanged.

These cases motivate keeping activation and successor margins in numerical diagnostics. They provide no calibrated activation threshold or justification for changing the model's derivative at zero. A threshold chosen on these cases could perturb many correct decisions.

### Cost

Prefix collection took about 167 seconds on the host and 435 seconds for the device runs. The separate instrumented build and fit took 120 seconds. The archived paths and both gate outputs are checked by [precision.py](../precision.py). The full review recomputes the counterfactual trajectories without a compiler or GPU.
