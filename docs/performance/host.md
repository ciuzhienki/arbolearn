# Rust Trees with Neural Evaluation

The [host benchmark](../design/accelerator.md#rust-trees-with-a-device-evaluator) compares two placements of the search on single [HW6](../../crates/bench/measurements/hardware.md). One uses `arbolearn_jax` for the whole decision. The measurements below use its original name, `mcts_jax`. The other runs `ModelSearch` in Rust on the CPU and sends parent indices and actions to a JAX evaluator. Both use Pgx for the exact game dynamics and the same fitted network for the policy and value. This tests the handle protocol and prediction workload. Learning to predict the next state remains a separate question.

We used Rust 1.100.1, JAX 0.12.1, Pgx 2.6.0, 128 trees, and 128 visits per decision. We trained one fresh network with the [same split and training settings](../performance.md#neural-search-on-hw6). It picked an optimal move on 167 of the 256 test positions. The CUDA timer warned during training. We used synchronized wall times after compilation and warm-up. Each pair alternated order over ten batches, five passes through the holdout. Timed calls include root inference, both directions of each transfer, and the return of choices and visit counts to the host. With ten batches, the nearest-rank 95th percentile is the slowest batch.

## Timing and Choices

| Pair | Search | Packet | Max Recurrent Rows | Decisions per Second | Median `ms` | 95th Percentile `ms` | Optimal / 256 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `mcts_jax` | 1 | 128 | 890.28 | 144.37 | 149.27 | 180 |
| 1 | `ModelSearch` | 1 | 128 | 355.51 | 362.17 | 399.03 | 180 |
| 2 | `mcts_jax` | 1 | 128 | 858.33 | 149.73 | 152.68 | 180 |
| 2 | `ModelSearch` | 4 | 512 | 738.14 | 172.35 | 193.43 | 183 |

**All 256 actions and all root visit counts matched** at packet size one. Four visits per packet more than doubled host throughput. The choice changed on 29 positions and the visit counts on 20. Even identical counts can yield different moves since the scores break ties. Larger packets change the order in which estimates become available. The difference of three optimal moves on a single fit does not establish a strength advantage.

## Batching and Storage

| Packet | Recurrent Calls | Actual Rows | Fill | Time in Evaluator | State Pool Bytes | Recurrent Temporary Bytes |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1,280 | 163,805 | 99.98% | 66.2% | 7,853,608 | 6,997,824 |
| 4 | 345 | 163,815 | 92.74% | 53.6% | 8,034,856 | 34,270,528 |

Fill divides actual requests by calls times row capacity. A visit can end at a cached terminal without a request. Evaluator time covers root and recurrent inference, state access, synchronization, and device transfers. The remainder includes pipes, routing, and backup. The pool stores 472 bytes per slot including padding. Temporary bytes are the compiler estimates for one recurrent call. For the full device search the corresponding estimate for a complete decision batch was 22,066,496 bytes. Neither estimate includes the input arrays, network weights, or runtime overhead. The [commands](../design/accelerator.md#run-on-modal) reproduce both configurations.

## Serve a Training Record with NumPy

The [NumPy evaluator](../../crates/bench/compare/training/host_numpy.py) uses the same Rust process, handle protocol, and limits on the size of each batch. The only Python dependency for this path is NumPy. Use the [training example](training.md#reproduce-the-experiment) to write `fit.json`, then run these commands from the repository root.

```sh
cargo build --release -p arbolearn-bench --bin recurrent
OPENBLAS_NUM_THREADS=1 python3 crates/bench/compare/python/host_bench.py --record fit.json \
  --binary target/release/recurrent --batches 64 256 --packets 1 4 \
  --budget 8 --rows 63 --repeats 2 \
  --compare-rust crates/burn/target/release/examples/othello
```

The example reads the final weights and the held-out positions, checks the histories and features, and runs prediction in the mover's coordinates. The pipe always carries a value for Black. An illegal slot has weight −1. A legal slot can have weight zero. The pool checks every parent and action in a batch before adding any children.

For `--compare-rust`, build [the CPU runner](training.md#reproduce-the-experiment) with `cpu-fast` first. Omit the flag for the standalone NumPy version. The extra process runs `--trace-training RECORD BATCH BUDGET PACKET ROWS` outside the timed region. It uses the same search and the Rust evaluator. Compare each decision and all 65 counts on every board. The report counts differences even when the two policies have the same win rate.

With the width 16 child fit, all four configurations matched the Rust actions and visit vectors on every board. Each chose 167 optimal moves on the same 256 positions. Each repeated its own actions and visit counts exactly. With packet one the 64-tree configuration made 128 recurrent calls over two passes, filling 50.8% of the available rows. Using 256 trees took 80 calls and filled 81.3%. About 95% of elapsed time went to NumPy evaluation, including the board rules. The main use of this path is to test the protocol independently of JAX. To measure an accelerator-resident network, use the JAX runner above.

## Use the Same Rust Evaluator

For a Rust-only comparison, run the [Othello example](../../crates/burn/examples/othello/decisions/recurrent.rs) with `--benchmark-recurrent`. It uses the [child-supervised fit](residual.md#which-values-to-teach), a separate workload from the host process benchmark above. Use Pgx terminal rules, the standardized transform, zero noise, no proofs or shared states, and the same Winograd evaluator. Direct search plays moves in `Game`. [`GameModel`](../design/planning.md#use-rules-as-a-recurrent-model) plays the identical game in the recurrent driver. The benchmark checks all action statistics, recommendations, target policies and values before alternating 11 timed batches. It also checks the repeated decisions and evaluation workload.

```sh
RAYON_NUM_THREADS=4 cargo run --release --manifest-path crates/burn/Cargo.toml --features cpu-fast --example othello -- --benchmark-recurrent
```

One four-CPU run gave these medians for 128 held-out boards. The evaluator columns count live positions, including the roots. Time includes search initialization and conversion to decisions.

| Visits | Packet | Calls | Evaluated | Direct `ms` | Recurrent `ms` | Optimal / 128 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 1 | 9 | 1,152 | 10.37 | 10.80 | 78 |
| 32 | 1 | 33 | 4,073 | 37.40 | 39.29 | 82 |
| 128 | 1 | 129 | 11,603 | 131.53 | 137.56 | 93 |
| 128 | 4 | 39 | 11,708 | 98.97 | 101.30 | 90 |

**Why terminal capacity matters.** An exact game knows a newly created terminal immediately. If that branch gets four visits in a packet, all four can finish. A model initially admits just one visit for the new transition. Its result can only be reused after the reply. With `Config::limit_new_terminals = true`, the direct driver also accepts one visit on discovery and returns the surplus according to the spill rule. A cached terminal still absorbs all assigned visits. Full struct literals for `Config` need the new field or `..Config::default()`. The default preserves immediate settlement.

With packets of four, changing this setting alone changed 101 of the 128 sets of root statistics. Visit vectors changed on only two boards. Recommendations changed on six, and optimal choices went from 89 to 90. With the limit enabled, both drivers agreed exactly on every board. This control isolates the capacity of a newly reached terminal. It does not synchronize arbitrary model errors, timing-dependent evaluators, path-dependent rejections or proof propagation. A packet of one removes this specific difference. For larger packets `Planner::act` now uses the same rounds as `reanalyze`. A caller using the low-level `driver::single` directly may refill the unused part of a packet before returning control. Use `driver::lockstep` for the comparison even with one tree. The [matched JAX comparison](residual.md#end-to-end-time) also uses a packet of one.

### Recurrent Inference on HW6

Build the same example with `--no-default-features --features cuda-fast,search` and run `--benchmark-recurrent` with cuDNN 9. One HW6 run with four host CPUs used a fresh GPU fit. The two drivers again agreed on every root, including all action statistics. These measurements use [cached exact shapes](residual.md#vary-the-number-of-live-rows).

| Visits | Packet | Calls | Evaluated | Direct `ms` | Recurrent `ms` | Optimal / 128 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 1 | 9 | 1,152 | 4.90 | 5.48 | 77 |
| 32 | 1 | 33 | 4,077 | 17.91 | 19.84 | 83 |
| 128 | 1 | 129 | 11,559 | 72.21 | 79.04 | 89 |
| 128 | 4 | 40 | 11,620 | 46.68 | 49.58 | 90 |

Before the cache change, the same 128-visit workload took 105.58 and 112.40 ms with a packet of one and 66.01 and 68.72 ms with a packet of four. At packet size four on this fit, settling new terminals immediately changed 122 sets of statistics, one visit vector, and eleven moves. The optimal count fell to 88. Results depend on the fit and the packet semantics.

## Keep Observations and Predictions on the Device

The [resident example](../../crates/burn/examples/othello/training/resident.rs) runs a fresh batch of Othello trees for each decision. Pack each state as three `u64` words for the two bitboards, player, and pass count. The [expansion callback](../../crates/burn/examples/othello/training/resident/kernel.rs) applies the move, encodes the observation, runs the residual network and decodes the legal actions and both heads. Only the final actions return to the host in the timed path. Run the model either on the search stream or on a separate synchronized stream.

Use the record and Rust weights from [schedule S](smoothing.md#compare-two-training-schedules), initialization 6500, and the first independent panel from [the outcome experiment](outcomes.md#compare-on-fresh-positions). Keep the network at width 64 with two residual blocks. The shape pairs are batch size and visits per decision. A [separate JAX run](../../crates/bench/compare/python/othello_fit/resident.py) checks the same roots from their move histories. It uses Pgx, the same float32 weights and the project's JAX tree. The Rust experiment can run alone.

```sh
cargo build --release --locked --manifest-path crates/burn/Cargo.toml \
  --example othello --no-default-features --features cuda-fast,resident
"$compare" positions out/panel 1024 3259931
for shape in "32 8" "128 32" "512 32" "1024 32" "256 64"; do
  set -- $shape
  "$runner" --resident-search "$record" "$1" "$2" 55 out/s-rust.json \
    --math winograd --positions out/panel/endgames-14.json > "out/search-$1-$2.json"
done
PYTHONPATH=crates/bench/compare/python:research/jax python3 -m othello_fit.resident \
  --strict out/search-*.json
```

The run uses [HW5](../../crates/bench/measurements/hardware.md) with cuDNN 9, JAX 0.12.2, and Pgx 2.6.0. Both timers start with weights and root predictions in place. Preparation, compilation, warmup, the separate full policy check and scoring are excluded. Each cell gives median / p95 milliseconds for 55 calls. Queued submits a CUDA graph in the search stream. Graph synchronizes the same graph at each expansion. Eager submits network operations individually. Host keeps the trees on CPU with the same CUDA network. Rotate the order of the four Rust measurements, then time JAX in a separate process. Panels share positions when one batch is a prefix of another.

| Roots | Visits | Queued | Graph | Eager | Host | JAX | Optimal | Regret |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 8 | 3.60 / 7.35 | 4.05 / 8.00 | 7.25 / 9.95 | 5.96 / 6.75 | 8.68 / 9.70 | 21 | 19 |
| 128 | 32 | 37.69 / 38.50 | 41.05 / 44.05 | 59.02 / 66.22 | 83.35 / 91.71 | 36.42 / 41.78 | 93 | 58 |
| 256 | 64 | 137.21 / 139.13 | 146.54 / 154.81 | 167.93 / 180.39 | 353.18 / 387.07 | 144.39 / 155.30 | 198 | 92 |
| 512 | 32 | 99.61 / 100.76 | 103.27 / 106.79 | 111.05 / 115.17 | 296.60 / 318.42 | 101.46 / 114.52 | 418 | 152 |
| 1,024 | 32 | 179.81 / 181.90 | 182.56 / 186.37 | 186.97 / 192.48 | 490.16 / 634.43 | 187.26 / 193.00 | 841 | 291 |

All actions and visit rows agree. The largest absolute discrepancies between the queued graph and JAX are 1.55e−6 in policy and 2.99e−7 in policy value. The synchronous and queued graphs return identical columns. `--strict` requires identical visit rows and actions and absolute error at most 2e-5 on the policy and policy value.

Queueing lowered the Rust median at every shape. JAX had a lower median at 128 roots, and the queued graph had a lower p95 at all five shapes. The crossover varies between runs. In a separate 39-repeat run, the queued graph and JAX medians were 36.05 and 49.07 ms at 128 roots, and 135.05 and 133.44 ms at 256 roots. Separate processes can see different load and clock speeds.

### Alternate the Engines on One GPU

With `--math winograd` the [Rust network](../../crates/burn/src/_residual/cuda/cache.rs) combines convolution and ReLU. The second convolution also adds the skip input in place. Each residual block needs the skip input and one inner grid. A network without residual blocks needs only the stem grid. Keep the activations on the search stream and reuse a graph. The following command checks a new binary against the same files.

```sh
XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH=crates/bench/compare/python:research/jax \
  python3 -m othello_fit.resident --paired-runner "$runner" \
  --pairs 24 --block-size 5 --memory --require-no-larger --require-no-slower \
  out/search-*.json
```

The [paired driver](../../crates/bench/compare/python/othello_fit/paired.py) keeps both processes warm. Each process times five synchronized action calls locally. Reverse the order after each pair, keeping all 120 times per engine in the report. The table gives median / p95 milliseconds, then a 95% interval for the mean of the differences between block medians (Rust minus JAX, in milliseconds). Draw 4,096 bootstrap samples of adjacent pairs to retain both orders. These intervals describe variation within the HW5 run with fixed weights and positions.

| Roots | Visits | Queued Rust | JAX | Difference Interval | Rust MiB | JAX MiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 8 | 2.38 / 5.15 | 6.44 / 9.70 | −4.25 to −4.02 | 4.09 | 5.87 |
| 128 | 32 | 27.49 / 29.47 | 39.79 / 53.89 | −18.17 to −12.90 | 16.44 | 19.88 |
| 256 | 64 | 105.14 / 107.87 | 149.30 / 157.80 | −44.04 to −31.65 | 36.97 | 45.65 |
| 512 | 32 | 84.69 / 86.73 | 109.90 / 120.27 | −29.43 to −24.19 | 64.07 | 76.09 |
| 1,024 | 32 | 151.29 / 154.07 | 188.11 / 192.10 | −37.18 to −35.00 | 127.58 | 151.04 |

Rust had the lower median in all 24 pairs at each shape. A preceding run with separate ReLU calls on the same HW5 measured 171.11 / 174.85 ms at 1,024 roots. JAX measured 186.20 / 191.11 ms in that run. The table uses fresh measurements for both engines. Both timing gates use the queued method. The memory columns estimate working buffers with inputs and weights already present. For Rust add the [search and network allocations](../design/cuda.md#expand-a-tree-with-a-resident-network) and four bytes per action result. For JAX use [compiled temporary plus output bytes less aliases](https://docs.jax.dev/en/latest/201/memory-spaces.html). Neither estimate measures peak GPU usage. Driver allocations, graph metadata, and allocator caches can change that peak.

All 1,952 decisions agreed on the chosen action and every visit count. Pgx assigns player IDs at reset. Match the player to move before comparing the two value columns, keeping the action order fixed. This swapped the last axis on 521 of the 1,024 roots in the largest batch. Maximum absolute errors across all shapes were 1.55e−6 in policy, 1.50e−7 in value, 2.69e−7 in action value and 2.99e−7 in policy value. Either gate also requires all four columns, finite entries and agreement within 2e−5.

### Allocate GPU Work across Independent Trees

The [batched traversal](../../crates/device/src/cuda/batched.rs) assigns one thread to each tree. Threads in a block run on the same streaming multiprocessor. For a small batch, reducing the block size can put more processors to work. At large batches the idle lanes in each partially filled warp can cost more than this saves. Only the independent traversal can use sub-warp blocks. Keep whole warps for kernels that exchange data between lanes.

```sh
cargo test --release --locked --manifest-path crates/device/Cargo.toml \
  --features cuda --lib -- compare_traversal_blocks --ignored \
  --test-threads=1 --nocapture
```

Use the [synthetic dynamics](../../crates/device/src/cuda/batched/profile.rs) to measure traversal with the same predictions and to compare the result columns across launch sizes. On HW5 with 40 multiprocessors, run 35 measured rounds rotating block sizes from 1 to 64 in powers of two. The following medians in milliseconds include the callbacks. The visits per root are 32 for 65 actions and 16 for four actions.

| Actions | Trees | 1 Thread | 4 | 32 | 64 | Chosen |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 65 | 32 | 7.24 | 8.68 | 10.45 | 10.53 | 1 |
| 65 | 128 | 9.05 | 8.19 | 10.50 | 10.90 | 4 |
| 65 | 256 | 9.60 | 10.17 | 10.49 | 11.00 | 4 |
| 65 | 512 | 12.31 | 11.92 | 12.58 | 13.41 | 4 |
| 65 | 1,024 | 18.98 | 13.34 | 13.87 | 15.72 | 4 |
| 65 | 4,096 | 56.07 | 33.84 | 19.66 | 20.97 | 32 |
| 4 | 64 | 0.62 | 0.65 | 0.67 | 0.68 | 1 |
| 4 | 512 | 0.84 | 0.67 | 0.68 | 0.69 | 32 |
| 4 | 8,192 | 7.53 | 3.07 | 1.23 | 1.27 | 32 |

Divide the tree count by the hardware multiprocessor count, rounding up. For wide rows choose one thread through two trees per processor and four through 32. For up to 16 actions use thresholds four and eight. Above the second threshold choose 32 threads. This heuristic trades a few local losses for fewer distinct launch sizes. For example, at 256 wide trees a single thread was faster. Recheck on other GPUs and with the actual model.
