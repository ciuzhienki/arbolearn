# Checking the Learning Records Offline

To populate the cache, choose the first command for `burn` or the second for `learning`. Both include the [test package](README.md#test-data). The second also downloads `learning-replay`, which has its own reader in the full review.

```sh
python3 -EsB scripts/data fetch --topic execution/burn --requires
python3 -EsB scripts/data fetch --topic execution/cubecl --topic learning/supervised --topic learning/values --requires
```

Once cached, these reviews run offline without a GPU. They verify the packages, extract disposable copies, and run the [family readers](../../../scripts/measurement/panels.py). They never execute shell fragments from a catalog entry.

```sh
python3 -BS scripts/measurements.py panels burn
python3 -BS scripts/measurements.py panels learning
```

The two reviews took 114 and 426 seconds respectively on [HW4](hardware.md). They check observations already available. Original machine setup, raw trainer logs, historical wall time and fresh training on HW12 cannot be reconstructed from the tables alone. For new T4 comparisons see the [Turing study](../compare/training/turing/README.md).

## Burn

The first command covers 24 groups, including the 21 with missing shell variables or unavailable accelerator logs in the earlier collection attempt. The [table reader](../../../scripts/measurement/burn_tables.py) selects the 93 catalogued CSV files from these groups. Test fixtures can live under the same directory. A first pass that selected every CSV in the directory mixed an ablation fixture into the panel. Synthetic checks now exercise group selection, paired arithmetic, expected blanks, missing values, changed actions, and duplicate entries.

| What Can Be Checked | Findings |
|---|---|
| Table structure | 20,240 rows. Equal column counts, unique headers, and complete panels |
| Paired ratios | 1,482 medians rebuilt from the block values including order and drift checks where recorded |
| Timing distributions | 19,538 positive median and p95 pairs in order, plus the paired block checks |
| Cross-file joins | 1,436 pairs checked for balance, 288 summary ratios recomputed from other tables |
| Startup | 420 ready-time identities, 237 finite crossover counts |
| Update and projection timing | 442 update ratios and 32 turn ratios recomputed |
| Returns and output | 2,995 pairs with zero recorded start and mean return deltas. Training and inference agreed across all 770 rows |
| Projection | 286 flips across 400 rows with the training and successor partitions reconciled |
| Training graphs | 48 pairs with zero recorded maximum weight and loss differences |
| Precision | Ten changed states in eight of 1,176 fits. Matched by trial, task, method, and seed |

For the paired medians, divide the two measurements **inside** each block before taking the median. Count the first fit when computing recovery. With ready-time difference d positive and warm savings t positive the crossover is `1 + ceil(d/t)`. For the other 183 rows the peer could never recover under the constant warm-time model. Fractional arithmetic keeps the ceiling exact even with scientific notation.

Two examples of cross-file joins are the [static study](../../../docs/performance/burn/profiling/a16-static/README.md) and [live Adam](../../../docs/performance/burn/profiling/a16-live-adam/README.md) on HW12. These ratios have different denominators.

| Training Time Ratio | Blocks per Task | Lake | Cliff | Inventory |
|---|---:|---:|---:|---:|
| Static Rust / JAX | 4 | 0.717403 | 0.790876 | 0.724128 |
| Live / base | 12 | 0.992283 | 0.977167 | 0.968531 |

Additional readers check the JSON records, the gradient roots, launcher reuse, workspace, layouts, prediction prefixes, and the continuous training studies. The published optimizer comparison must reproduce its [Cliff rejection](../../../docs/performance/burn/profiling/a16-live-groups/published/README.md). A generic process failure does not count. The [checkpoint comparison](../../../docs/performance/burn/cpu/stability/acceptance/README.md) regenerates decisions from the stripped trajectories of 768 fits in a fresh directory and checks the original checksums.

### Other Learning Records

The second command covers 17 groups with 24 reader invocations. These include the four previously unclassified groups `cubecl-activation`, `cubecl-optimizer`, `q-learning` and `supervised-controls`. Scope varies. The native activation check exercises saved cases, the timing study reconstructs the selection and comparisons, and the supervised and Q-learning readers check the retained training panels. A [publication check](../../../scripts/measurement/publication.py) restores the single historical fixture link in a temporary copy after verifying the whole document. It verifies the resulting bytes against the recorded protocol digest. All other edits fail the check.
