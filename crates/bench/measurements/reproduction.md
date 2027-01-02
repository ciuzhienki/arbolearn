# Repeating the Measurements

Start with the [source and test inputs](README.md#test-data). Use the repository root. Have the Cargo cache ready before going offline. Keep the checkout still while the exporter copies and verifies files. Every collector prints the path of its new working directory under `archives/lab/`. Keep successful runs separate from partial attempts and from the published records.

| Question | Starting Point |
|---|---|
| Why did five decision panels differ? | [Fixed jobs and one library change at a time](../compare/compute/width/revisions/README.md) |
| Which local workloads can I repeat? | [CPU](#local-cpu) and [GPU](#local-gpu) |
| How can I use a second CPU? | [Arm and x86-64](paired.md) |
| What can I check without the original accelerators? | [Burn and learning records](learning.md) |
| How do I verify the complete archive? | [Choose a check](README.md#choose-a-check) |

The starting inventory had 99 successes, 63 problems, and 134 untried groups. Seven of the problem IDs were already absent from this checkout. The current count includes the separate test inputs. The 134 comprised 52 outside the library interface, 51 timing studies, 27 overlaps, and four unclassified groups. The [learning review](learning.md) reaches all four. None of these categories warrants deleting a record. A review of stored inputs, a new run with historical source, and a comparison against the current library answer different questions. Elapsed seconds here include preparation and other work on [HW4](hardware.md). They help plan a repeat. Use each protocol's paired observations to compare algorithms.

## Local CPU

The [repeat command](../../../scripts/measurement/repeat.py) accepts reviewed commands by digest. Inspect a recipe before executing it. Pick a CPU through process affinity. The wrapper sets both spellings of the CPU variable, gives the study its own target directory and restores the measured sources in the copy. Verification still rejects a changed recipe, input, or mapped source. Run one study at a time.

```sh
python3 -BS scripts/measurements.py repeat execution --show
python3 -BS scripts/measurements.py repeat execution
scripts/bench/compute risk
scripts/bench/settled-sweeps
```

| Entry | Seconds | Scope of the New Check |
|---|---:|---|
| `repeat defaults`, `recommend`, `siblings`, `barriers`, `backups` | [By study](../compare/compute/width/revisions/README.md#fixed-jobs) | Original readers and independent comparisons with the archived jobs fixed |
| `repeat amortized`, `incumbent` | 33, 33 | Original [source checks](../compare/compute/width/revisions/README.md#other-failures) passed. The earlier reruns also agree in every non-clock field of 4,296 and 9,072 rows |
| `repeat execution` | 421 | Trajectories, balanced timing blocks, dispatch, and policy |
| `repeat units` | 85 | 128 development maps only |
| `repeat agreement` | 103 | Neither set of timings selected a family for validation |
| `repeat compact`, `scoped`, `menus` | 222, 222, 230 | 34 stable cases apiece, seven, six, and six qualified |
| `scripts/bench/compute risk`, `width`, `transfer`, `stream` | 585, 666, 284, 2,726 | Original source checks and comparisons, including stream ties and guard |
| [Settled sweeps](../../../scripts/bench/settled-sweeps) | 448 | 7,680 cases, the original 29 fields, and nine comparison tables |

The probes in the settled sweeps assumed one evaluator call per requested visit. At width one the recommendation can stop after the first slot. One case made one call where the probe expected 33. The collector updates only the assertion in the disposable copies, after applying the original vote patch.

For `representation-tabular`, `scripts/bench/tabular --audit --fetch` gets the three [UCI inputs](../compare/representation/tabular/protocol.md) and verifies the files before fitting. Replace `--fetch` with a local directory containing `bezdekIris.data`, `wine.data` and `airfoil_self_noise.dat` to stay offline. The optional independent fit requires NumPy and SciPy. With 9 s to fetch and 12 s to fit and check, the result file matched the archived SHA-256. The independent calculation checked 96 scores and 12 cluster accuracy counts.

### Local GPU

Use the individual `repeat` names below. Confirm the required input groups are in the cache. The collectors use Linux CPU numbers and CUDA. Here the host driver was 620.85.02. The CUDA 13 jobs used the 13.4 toolkit with cuBLAS 13.8.0.4 and cuDNN 9.24 on the library path. `blocks` also needed NVRTC 12.8.93. Check the recipe and the study's toolchain before starting. A successful collection need not qualify a candidate.

| Name | Seconds | Observations and Constraints |
|---|---:|---|
| `hostgraph` | 1,491 | 24 workers and 864 prediction triplets |
| `sessions` | 1,524 | 64 workers, 208 sessions and 19,712 consecutive requests |
| `tailbatch` | 95 | Reused the release build. G cleared warm speed only. Neither route passed the short test |
| `tracking` | 1,422 | 60 test and 36 control cells |
| `warp` | 804 | 36 cells, 78 full and 78 finish comparisons, 22 profiles |
| `propagation` | 1,107 | CPUs 3 to 5. The joint signal check failed |
| `blocks` | 1,707 | CPU 5. 72 ratios and six exceptions |
| `affinity` | 1,728 | At least three physical cores. Eight tables, four schedules, and eight pairs |

For the first three, put the verified `compute-endplay` group in the cache and expose two physical cores. `tailbatch` uses the released seed in `compute-tailbatch`. For `sessions` or `tailbatch` the optional `RELEASE_LOG` points to the build's `network/build.jsonl` with the original artifacts still present. The default builds from source. The three telemetry processes completed with 228, 726, and 174 samples. Their line buffering helper could not load on this host. Treat sensor timing with caution. `affinity` reads the three inputs from `compute-affinity`. The scripts keep the original replies separate from the new measurements.
