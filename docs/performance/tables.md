# Rust and JAX from Python

The [paired benchmark](../../crates/device/bench/tables.py) compares two ways to search finite models from Python. The optional [Rust extension](../design/device.md#call-rust-from-python) runs the same table on CPU or CUDA. The [JAX backend](../design/accelerator.md) runs either a table lookup or a recurrent function. These measurements cover host callers that need all six outputs after every search.

The [rebuild experiment](#rebuild-a-model-on-each-call) measures fresh arrays. The first two comparisons use an earlier baseline with nested lists. The [current comparison](planners.md) includes direct array output, independent Mctx runs, a depth limit of one, and a network exported from Burn.

## Protocol

- Use Python 3.12, a release wheel built with Rust 1.100.1, and JAX 0.12.1. Each container requests four CPU cores and 8 GiB of memory. The GPU run adds [HW6](../../crates/bench/measurements/hardware.md). Both implementations in a comparison run in the same process on the same device.
- Prepare both models before timing. Keep the CUDA model resident across calls. Supply JAX with ready input arrays and Rust with host lists. Each Rust call includes parsing the roots, preparing the batch, and converting all returned lists to NumPy arrays. Each JAX call includes `jax.device_get` on the full result. Timings exclude model construction and compilation of the wheel.
- Run a first call per shape, then rotate call order for seven repetitions and report the median in milliseconds. All calls start with empty trees. The first call may compile kernels. On the first 32-root table the initial HW6 calls took 882 ms in Rust and 2,077 ms in JAX. Subsequent shapes can reuse already compiled code.
- Match the choices and visit counts exactly. Compare values, improved policies, policy values, and completed action values at absolute tolerance `2e-6` and zero relative tolerance. Reject mismatches before reporting times. These comparisons use double precision, tracking, and zero noise. They do not establish equivalence between random number generators.
- The [independent oracle](../../crates/bench/compare/examples/device_oracle.rs) uses Rust `ModelSearch` with one visit at a time. Both implementations matched all six fields on 5,760 rows on CPU and on HW6. This covers chance, exclusions, adaptive candidates, variable budgets, three allocation rules, and both value transforms.

## Identical Transition Tables

The take-away table uses 128 visits per root. The second table includes cycles, terminals, forced moves, and chance nodes. It uses a limit of 37 visits. Mixed batches also supply one budget and one exclusion mask per root. Rust uses one CPU thread by default. The four-thread column includes the cost of starting workers. JAX uses its own CPU scheduling.

| Workload | Roots | Visits | Rust CPU | Rust CPU, 4 Threads | JAX CPU | Rust HW6 | JAX HW6 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Take-away | 32 | 4,096 | 2.777 | 2.139 | 3.290 | 7.302 | 46.332 |
| Take-away | 256 | 32,768 | 21.219 | 8.280 | 18.049 | 8.858 | 55.024 |
| Take-away | 1,024 | 131,072 | 83.194 | 25.061 | 70.652 | 13.635 | 56.034 |
| Chance | 48 | 1,480 | 1.518 | 1.933 | 2.745 | 5.207 | 19.228 |
| Chance, mixed | 48 | 542 | 1.047 | 1.555 | 2.595 | 4.113 | 18.536 |
| Chance | 384 | 11,840 | 9.454 | 5.566 | 20.929 | 8.917 | 19.328 |
| Chance, mixed | 384 | 4,336 | 7.337 | 6.782 | 20.402 | 8.039 | 19.216 |

For the seven shared tables, JAX latency divided by Rust latency ranged from 2.17 to 6.34 on HW6. Four CPU threads helped on the larger take-away batches. A single Rust thread was faster on the smaller chance batches and slower than JAX on the larger take-away batches. These are within-run medians on shared hardware. Benchmark the actual batch distribution before choosing a worker limit.

## Replacing a Recurrent Function with a Table

The take-away rules fit into 32 states. The following comparison keeps the [JAX recurrent function](../../examples/accelerator/take_away.py) and substitutes a precomputed table for the Rust call. The 129-root case uses all budgets from zero through 128. This changes the implementation of the model as well as the search engine.

| Roots | Visits | Rust CPU | Rust CPU, 4 Threads | JAX CPU | Rust HW6 | JAX HW6 |
|---|---:|---:|---:|---:|---:|---:|
| 32 | 4,096 | 2.887 | 2.146 | 2.633 | 7.370 | 50.252 |
| 256 | 32,768 | 21.534 | 8.344 | 19.441 | 9.431 | 55.932 |
| 1,024 | 131,072 | 85.291 | 24.947 | 69.014 | 13.951 | 55.292 |
| 129 | 8,256 | 5.913 | 2.898 | 8.584 | 8.410 | 56.973 |

Changing JAX from double to single precision on the 32-root example kept every action and root visit count but changed a root value by up to 0.007752 on both devices. This exceeds the agreement tolerance. Use `--backend jax --precision f32` to retain the original JAX arithmetic. The example now defaults to double precision and prefers the extension when available. A caller can always select a backend explicitly.

These runs do not measure large learned transition functions, device-only training, peak memory, or transfer of a newly fitted model on every call. For trained weights shared between implementations, see the [neural comparison](standard.md#device-search).

## Single-Precision Trees

The [CUDA measurements](regression/tilt.md) cover rounding at tiny prior probabilities and the cost of preserving their relative weights.

These [take-away runs](../../crates/device/bench/tables.py) use one CPU worker on an Arm host. Each time is the median of seven calls after warmup. The same two-player model serves every row. The 1,024 roots repeat the eight positions at a fixed budget of 128. The 129-root batch cycles through the same positions with one budget each from 0 to 128. Both return all six fields to Python. The table compares each variant against native double precision.

| Roots | Tree Arithmetic | Milliseconds | Changed Actions | Changed Visit Entries | Largest Value Error |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1,024 | Double | 34.827 | 0 | 0 | 0 |
| 1,024 | Single | 33.078 | 0 | 0 | 0.007752 |
| 1,024 | Single with compensation | 37.372 | 0 | 0 | 1.02e-8 |
| 129 | Double | 2.100 | 0 | 0 | 0 |
| 129 | Single | 1.997 | 3 | 6 | 0.015152 |
| 129 | Single with compensation | 2.223 | 0 | 0 | 1.62e-8 |

Equal final visit counts can hide a different path deeper in the tree. The [precision probe](planners.md#precision-and-ties) checks each prefix. Compensation costs one extra single-precision field per node and player in deterministic trees deeper than one step. It also uses double precision when combining samples. It remains optional.

```sh
PYTHONPATH=examples/accelerator:crates/bench/compare/python python3 crates/device/bench/tables.py --native-only --compare-f32 --workers 2 --repeat 7
```

On [HW5](../../crates/bench/measurements/hardware.md) the 1,024-root case took 6.228 ms in Rust double precision, 2.830 ms in single precision, and 4.893 ms with compensation. Maximum absolute value error fell from 0.007752 to `1.02e-8` with compensation. JAX 0.11.1 took 77.520 ms in double precision and 72.935 ms in single precision. These are medians of seven warm calls returning all six fields to Python. Rust reuses the packed model. JAX computes each transition in a compiled function. Both solve the same problem. The timing excludes setup and compilation.

## Build a Single-Precision Table

The [packing benchmark](../../crates/device/bench/packing.py) measures the peak resident memory of a Python process on an Arm CPU. Each build starts a new process with the same one-player model. The peak includes Python, the NumPy inputs, the immutable byte snapshots, and the packed model. Time covers construction from those arrays, including conversion where needed. After measuring, search three roots at 13 visits and check all six result fields for exact equality. These are medians of seven runs in alternating order.

| Input | States | Actions | Convert Peak (MiB) | Direct Peak (MiB) | Convert (Milliseconds) | Direct (Milliseconds) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Float32 | 16,384 | 4 | 37.0 | 34.8 | 3.162 | 1.503 |
| Float64 | 16,384 | 4 | 37.2 | 36.3 | 2.877 | 2.030 |
| Float32 | 65,536 | 32 | 188.8 | 133.2 | 57.615 | 36.635 |
| Float64 | 65,536 | 32 | 205.8 | 181.6 | 59.045 | 42.319 |
| Float32 | 16,384 | 256 | 328.1 | 232.4 | 108.634 | 63.660 |
| Float64 | 16,384 | 256 | 377.1 | 328.3 | 96.820 | 73.430 |

`Table.from_columns(**data).to_f32()` builds a complete double-precision table before conversion. [Direct construction](../design/accelerator.md#choose-table-precision) skips that table. With single-precision input it also halves the width of the real columns in the immutable snapshot. At 32 actions that saved 55.6 MiB at the peak. The size of the final model is the same either way.

```sh
python3 crates/device/bench/packing.py --rows 65536 --width 32 --repeat 7
```

### Enumerate a Callback in Single Precision

Use [`materialize_f32`](../design/device.md#enumerate-a-finite-callback) to discover the same graph from a single start. The benchmark returns one batch of double-precision predictions at a time. It verifies every search field after measuring the build. Both paths now normalize callback priors in place. The direct path also stores each new reward and discount in single precision from the start.

| States | Actions | Batch Limit | Convert Peak (MiB) | Direct Peak (MiB) | Convert (Milliseconds) | Direct (Milliseconds) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 65,536 | 8 | 1,024 | 58.6 | 54.4 | 253.27 | 242.85 |
| 65,536 | 32 | 1,024 | 115.1 | 83.6 | 1,439.37 | 1,420.95 |
| 4,096 | 8 | 1 | 34.0 | 33.6 | 1,012.57 | 1,000.93 |

The main gain from direct construction was memory. With 32 actions the process peak fell by 27%. Each process already used about 32 MiB at the start. To isolate the cost of validation, the same runs included a build that packed each batch into a temporary table. On the direct path with 32 actions that took 1,581.40 ms. In-place normalization was faster in all seven pairs. With one request per call, timing differences were small. Python must still return every edge.

```sh
for width in 8 32; do
  python3 crates/device/bench/packing.py --source callback --dtype float64 \
    --rows 65536 --width "$width" --batch-limit 1024 --repeat 7
done
python3 crates/device/bench/packing.py --source callback --dtype float64 \
  --rows 4096 --width 8 --batch-limit 1 --repeat 5
```

## Rebuild a Model on Each Call

A changing critic can make model preparation more expensive than the search itself. The [paired benchmark](../../crates/device/bench/build_table.py) alternates the exact and perturbed values of the [cyclic model](budget/chance.md#check-a-batch-on-cpu-and-cuda). Start with NumPy arrays for 1,024 decision states, 3,072 afterstates, and 1,024 distinct roots. Build the model, search, and return all six arrays to the host in each timed call. Check actions and visits exactly and all other coordinates to an absolute tolerance of `1e-11`. Inputs use double precision. One transition can have 4 or 16 outcomes.

- **JAX separate** transfers arrays and gathers root predictions before calling the compiled search.
- **JAX compiled** passes the host arrays to a single compiled function that includes root lookup and search.
- **Rows** converts the arrays to nested lists, then calls `Table.from_columns`. This reproduces the original conversion of each numeric input to a Python object.
- **Columns** passes plain NumPy arrays to the same API. The [wrapper](../../crates/device/python/python/arbolearn_native/_table.py) takes an immutable snapshot of each input column. Rust releases the interpreter and [packs](../../crates/device/src/table/pack.rs) the model in its final layout. The returned table owns all its storage.

Each method gets two warmups and 16 timed calls. The order rotates after each pair of inputs. The CUDA runs include the model upload with no extra synchronization before the search. The CPU runs use four pinned cores. Keep a table between searches when its predictions and dynamics have not changed. The [retained table measurements](budget/chance.md#check-a-batch-on-cpu-and-cuda) separate that case.

These are median times in milliseconds. Column setup is part of the Columns time. The setup timer stops when the constructor returns. A pending upload can still affect the search.

| Backend | Outcomes | Visits | JAX Separate | JAX Compiled | Rows | Columns | Column Setup |
|---|---:|---:|---:|---:|---:|---:|---:|
| CPU | 4 | 6 | 8.183 | 4.105 | 29.769 | 1.715 | 0.607 |
| CPU | 4 | 48 | 90.139 | 79.759 | 37.566 | 6.945 | 0.634 |
| CPU | 16 | 6 | 20.000 | 14.907 | 111.739 | 3.380 | 1.814 |
| CPU | 16 | 48 | 127.781 | 123.746 | 100.744 | 10.200 | 1.361 |
| HW6 | 4 | 6 | 15.551 | 3.113 | 38.236 | 1.734 | 0.853 |
| HW6 | 4 | 48 | 29.644 | 17.423 | 42.457 | 3.190 | 0.861 |
| HW6 | 16 | 6 | 16.606 | 3.725 | 171.718 | 4.764 | 2.511 |
| HW6 | 16 | 48 | 28.818 | 15.829 | 173.409 | 6.370 | 2.466 |

On HW6 with 16 outcomes and six visits, compiling root lookup with search cut the JAX median from 16.606 to 3.725 ms. This beat a fresh Rust table at 4.764 ms. At 48 visits the same setup cost had less influence and Rust took 6.370 ms against 15.829 ms for compiled JAX.

### Isolate Preparation at Six Visits

Repeat the short searches with four warmups and 56 timed calls per method. Rotate seven methods after each pair of inputs. The four complete searches below start from either NumPy arrays or a ready model. Ready JAX also keeps the root indices on the device and still gathers their predictions. Snapshot copies the input fields into immutable bytes. Pack validates those bytes and constructs a CPU table without uploading it. One more method starts a full Rust call from those bytes. Each column is an independent median in milliseconds. The times do not add up to a single call.

| Backend | Outcomes | Fresh Rust | Ready Rust | Fresh JAX | Ready JAX | Snapshot | Pack |
|---|---:|---:|---:|---:|---:|---:|---:|
| CPU | 4 | 1.6589 | 1.2562 | 4.2797 | 3.9668 | 0.1910 | 0.5450 |
| CPU | 16 | 3.1072 | 1.6085 | 16.7847 | 15.7301 | 0.6230 | 1.1597 |
| HW6 | 4 | 1.6765 | 0.7188 | 3.6692 | 2.8040 | 0.1552 | 0.4957 |
| HW6 | 16 | 3.6965 | 1.0279 | 4.8947 | 3.3305 | 0.5058 | 1.4390 |

With 16 outcomes, each input model occupied 1,953,792 bytes. Starting the HW6 call from those bytes took 3.0763 ms. Reusing the table avoided both packing and upload. The 95th percentiles were 4.4810 ms for fresh Rust and 5.2294 ms for fresh JAX, falling to 1.1327 and 3.6944 ms with ready models. The fresh model ranking reversed between runs. The two mixes of timed work give no consistent winner for that short search. Measure the full update cycle when the model changes often.

## Update Only the Critic

An update to state predictions leaves all edge fields unchanged. [`Table::with_values`](../../crates/device/src/table/values.rs) validates one new value per state and player and shares the masks, links, rewards, discounts, priors, and candidate order. [`CudaTable::with_values`](../../crates/device/src/cuda.rs) shares the static transition buffers on the device and the candidate order on the host. In Python call `updated = table.with_values(value)` with a matrix of shape `[states, players]`. Existing tables, searches, and saved trees keep their original predictions.

The `--refresh` experiment uses four warmups and 36 timed calls per method. Each pair alternates the exact and perturbed inputs. The six methods rotate after each pair. The update starts from the other model and replaces all 4,096 predictions, including the afterstates. For an update both engines take these 32,768 bytes and the root indices from the host. Compiled JAX keeps the other inputs on the device. A full rebuild takes every field from the host. The ready model already has the desired predictions. Ready JAX also retains the root indices on the device. All times are medians in milliseconds and include search and the six result arrays on the host.

| Backend | Outcomes | Visits | Rust Rebuild | Rust Update | Rust Ready | JAX Rebuild | JAX Update | JAX Ready |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CPU | 4 | 6 | 2.2818 | 1.4366 | 1.4538 | 4.9632 | 4.4313 | 4.4816 |
| CPU | 4 | 48 | 7.4693 | 6.5636 | 6.4607 | 95.1633 | 96.7835 | 92.5562 |
| CPU | 16 | 6 | 3.9379 | 1.6998 | 1.6265 | 16.5752 | 15.9123 | 15.6531 |
| CPU | 16 | 48 | 11.4483 | 9.2720 | 9.1087 | 145.4739 | 139.8773 | 137.9443 |
| HW6 | 4 | 6 | 1.6526 | 0.7552 | 0.7013 | 3.3908 | 2.7284 | 2.4973 |
| HW6 | 4 | 48 | 3.3415 | 2.2806 | 2.2014 | 18.1382 | 17.3914 | 17.2130 |
| HW6 | 16 | 6 | 3.9904 | 1.0919 | 0.9981 | 4.8399 | 3.4037 | 3.2166 |
| HW6 | 16 | 48 | 6.4313 | 3.5164 | 3.4431 | 15.9979 | 14.7987 | 14.6416 |

At 16 outcomes and six visits on HW6, transferring just the new predictions reduced the Rust median from 3.9904 to 1.0919 ms. The 95th percentile fell from 5.0980 to 1.2224 ms. Compiled JAX took 3.4037 ms at the median and 3.9047 ms at the 95th percentile for the same update. At 48 visits, saving the transfer had less effect on the full cost. This comparison assumes the caller already has the afterstate predictions.

For an MDP with a critic on decision states alone, [`FiniteModel::update_values`](../design/planning.md#update-the-critic) computes the afterstate predictions first. The [Rust benchmark](../../crates/device/src/mdp/tests.rs) includes this pass on the AArch64 CPU. It alternates two critics over four warmups and 24 timed updates, reversing method order after each pair. Rebuild includes compiling the transition graph and packing it. Update runs the expectation pass and creates a matching table snapshot. The two paths agree on every state value. Both stop before search. These medians use milliseconds and the same tasks as the next section.

| Outcomes | Rebuild from MDP | Update |
|---:|---:|---:|
| 1 | 0.13132 | 0.00326 |
| 4 | 0.41168 | 0.03132 |
| 16 | 1.07405 | 0.07048 |

## Update the Actor and Critic

A [table](../../crates/device/src/table/values.rs) stores the transition indices, rewards and discounts separately from the prior weights. `table.with_predictions(&values, &priors)?` replaces both heads. `with_logits` masks illegal slots before subtracting the maximum. Each dense value row contains one finite number per player. Each actor row has one slot per action. Only legal decision slots supply actor weights. Keep those weights finite and nonnegative. Legal logits may also be negative infinity. A legal row with zero weight everywhere falls back to uniform. Chance probabilities, masks, and old snapshots stay unchanged. The [CUDA version](../../crates/device/src/cuda/table.rs) reuses the device handles of the fixed columns.

In Python use `table.with_predictions(values, priors)` or `table.with_predictions(values, logits=logits)` with matrices in the same order as the input table. For a sparse `FiniteModel` use the [synchronous update](../design/planning.md#refresh-both-heads). Rebuild the table for a change to the underlying dynamics.

The [benchmark](../../crates/device/bench/build_table.py) rotates the order for 36 warm measurements, varies the policy and values, and compares all six returned fields. Each batch starts from 1,024 roots. With 16 action slots the actor and critic occupy 557,056 bytes in place of a 1,953,792-byte model transfer. These medians in milliseconds include search and the full host result. The retained Rust column omits preparation. JAX 0.12.1 also retains the static columns in the update column.

| Backend | Slots | Visits | Rust Rebuild | Rust Update | Rust Retained | JAX Update |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU, four workers | 4 | 48 | 6.994 | 6.446 | 6.230 | 82.165 |
| CPU, four workers | 16 | 6 | 3.613 | 2.135 | 1.711 | 16.132 |
| CPU, four workers | 16 | 48 | 10.840 | 9.664 | 9.095 | 128.530 |
| HW6 | 4 | 48 | 3.459 | 2.611 | 2.332 | 18.263 |
| HW6 | 16 | 6 | 4.022 | 1.544 | 1.061 | 3.842 |
| HW6 | 16 | 48 | 6.257 | 4.035 | 3.390 | 15.637 |

Run `python3 crates/device/bench/build_table.py --actor --repeat 36`, adding `--cuda 0` on GPU or `--native-only` to compare Rust paths with no JAX installed.

## Pack an Existing Finite Model

In pure Rust, [`Table::from_finite`](../../crates/device/src/table/pack.rs) reads the legal actions once in slot order. When a row needs normalization, it updates only the priors in the output buffer. Each scalar reward is a borrowed slice of length one. This avoids building a temporary `Vec<State>` with a separate heap allocation for every legal reward. The same packing loop validates the input and fills the output buffers for all constructors. It writes one row at a time into fixed slices, keeping predictions separate from the edges.

The [paired ARM64 test](../../crates/device/src/mdp/tests.rs) uses 1,024 live states and a terminal. At each decision, three of six slots are legal. Two have the number of outcomes in the first column. The other move ends the episode. The table width grows to fit the widest row. These are median conversion times in milliseconds on the AArch64 CPU over 23 alternating rounds after three warmups. The two constructors produce identical integer and floating-point planes.

| Outcomes | Model Nodes | Row Conversion | Direct |
|---:|---:|---:|---:|
| 1 | 1,025 | 0.3502 | 0.0349 |
| 4 | 3,073 | 1.3802 | 0.1051 |
| 16 | 3,073 | 3.5296 | 0.3451 |

## Reproduce

Build the [Rust extension](../design/device.md#call-rust-from-python). Install JAX for the target device in the comparison environment. The oracle and benchmark can use the same exported reference file.

```sh
cargo test --release --manifest-path crates/device/Cargo.toml --lib -- compare_finite_packing --ignored --nocapture --test-threads=1
export PYTHONPATH=research/jax:crates/bench/compare/python
JAX_PLATFORMS=cpu taskset -c 0-3 python crates/device/bench/build_table.py
JAX_PLATFORMS=cpu taskset -c 0-3 python crates/device/bench/build_table.py --breakdown --budget 6 --repeat 56
JAX_PLATFORMS=cpu taskset -c 0-3 python crates/device/bench/build_table.py --refresh --repeat 36
JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false python crates/device/bench/build_table.py --cuda 0
JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false python crates/device/bench/build_table.py --cuda 0 --breakdown --budget 6 --repeat 56
JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false python crates/device/bench/build_table.py --cuda 0 --refresh --repeat 36

mkdir -p target
cargo run --quiet --manifest-path crates/bench/compare/Cargo.toml --example device_oracle > target/trees.jsonl
export PYTHONPATH=research/jax:examples/accelerator:crates/bench/compare/python
python3 crates/bench/compare/python/device_oracle.py --reference target/trees.jsonl --backend native
JAX_PLATFORMS=cpu python3 crates/bench/compare/python/device_oracle.py --reference target/trees.jsonl --backend jax
JAX_PLATFORMS=cpu python3 crates/device/bench/tables.py --reference target/trees.jsonl --workers 4 --compare-f32
```

With the CUDA wheel and GPU build of JAX, use the same reference.

```sh
export XLA_PYTHON_CLIENT_PREALLOCATE=false
python3 crates/bench/compare/python/device_oracle.py --reference target/trees.jsonl --backend native --cuda 0
JAX_PLATFORMS=cuda python3 crates/bench/compare/python/device_oracle.py --reference target/trees.jsonl --backend jax
JAX_PLATFORMS=cuda python3 crates/device/bench/tables.py --reference target/trees.jsonl --cuda 0 --compare-f32
```
