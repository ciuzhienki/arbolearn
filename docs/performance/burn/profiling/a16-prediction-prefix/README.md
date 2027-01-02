# Captured Prediction Transfers on the A16

**For the two small MLP panels, the public Burn transaction plus short uploads reduced seven of eight paired median latencies and all eight P95 values.** Their family intervals lie below 1. The four residual cases had median ratios of 1.009 to 1.025 against the padded reference. All four intervals include 1. The same change can cost time on a busier graph, so these results do not support replacing all Burn reads.

## What One Call Does

[Two Rust test builds](../../../../../crates/bench/compare/cubecl/prediction-prefix/README.md) compared host transfers for frozen Burn models on an NVIDIA A16. Each process shares the same weights, CUDA graph, and initialized private input storage across paths. A request with `m` live rows uses a capacity of `n`. Requests of `n + 1` rows make one full call and one single-row call. Every replay computes all `n` rows.

| Path | Rows Uploaded | Rows Downloaded | Host Access |
| --- | ---: | ---: | --- |
| `dense` | n | n | Repeat live rows on the host and materialize with Burn |
| `write` | m | n | Write live rows and use the same Burn read |
| `prefix` | m | m | Read a checked CubeCL descriptor for a partial batch |
| `transaction` | m | n | Register one complete output with Burn and call `Transaction::try_execute` |

At full capacity the first three paths use ordinary Burn reads. Only the last changes that read. The ordinary synchronous path in Burn CubeCL 0.22.1 calls `read_lazy_async`, which submits a service check. Accessing the bytes later submits the read. The transaction submits the tensor read directly. The CUDA server checks the source in either case. A transaction also constructs result containers, so the same-byte comparison measures the whole change in host work. CUDA API traces cannot count Rust service messages.

The short write requires row independence. The [MLP](../../../../../crates/burn/src/_network.rs) acts on each row. The [residual network](../../../../../crates/burn/src/_residual.rs) mixes spatial coordinates within an image and joins output columns. Other models keep the old padding by default. The tests include a model that sums across rows, a rejected stream change, a failed upload, and a stale suffix with an infinite output. The second build checks a pitched slice with nonzero offsets at both ends. Its descriptor validates the complete underlying matrix before reducing the row count. This bounds the byte pitch even for a one-row read. Unsupported layouts use ordinary materialization.

## Workloads and Timing

| Panel | Model | Capacity | Live Requests |
| --- | --- | ---: | --- |
| Lake | MLP, 16 inputs, width 31, 4 outputs | 17 | 1, 8, 17, 18 |
| Cliff | MLP, 48 inputs, width 127, 4 outputs | 128 | 1, 64, 128, 129 |
| Residual | One block of width 7 on a 3 × 5 × 2 input with 5 policy and 2 value outputs | 17 | 1, 8, 17, 18 |

The probe uses deterministic synthetic features at these dimensions. Seven inputs cycle 43 times in each block. Timing includes shape checks, padding or splitting, copies within a split request, upload, replay, download, and validation of the returned scores. Feature generation and environment steps stay outside this interval. The probe compares every score with the padded result outside each timed call. Training, game quality, and JAX are outside this measurement.

The [pilot](../../../../../crates/bench/measurements/samples.md) (`paired.csv`) used ten fresh processes with alternating order. Each path received at least 250 ms of warmup and 301 measured calls per case. Both Cliff partial batches favored the prefix for all ten pairs. Their median ratios were 0.697 and 0.785. Full-batch Lake used the same path on both sides, yet individual median ratios ranged from 0.780 to 1.490. For eight Lake rows the paired median ratio was 0.821 while pooled medians went from 42.66 to 47.94 µs. These discrepancies motivated the second design.

The second test cycles through four orders for every case in each of twelve new processes. Each path occupies each position once, and every ordered pair of distinct paths occurs once in adjacent positions within the four rounds. Every path warms up for at least 75 ms before each block. The [block table](../../../../../crates/bench/measurements/index.md#burn-a16-prediction-prefix) pools four blocks into one median and one nearest-rank P95 per process and path. A process contributes one ratio to each comparison.

[Paired results](../../../../../crates/bench/measurements/samples.md) (`paired.csv`) divide left by right. Lower ratios favor the left path. Each study uses its own one-sided Holm tests for slowdown and separate two-sided 95% Bonferroni sign intervals. The pilot has 24 tests and the second study has 72. At these sample counts each finite family interval spans the observed extremes. A wide interval leaves both benefits and regressions possible. [Pooled results](../../../../../crates/bench/measurements/samples.md) (`pooled.csv`) compute throughput from live rows and the pooled median across calls.

## Four-Arm Results

Each cell lists the median ratio followed by the P95 ratio. Write / Dense is a descriptive check from the matched quantiles. The other three columns cover the 72 tests specified in the timing driver.

| Model | Rows | Write / Dense | Transaction / Write | Transaction / Dense | Prefix / Transaction |
| --- | ---: | ---: | ---: | ---: | ---: |
| Lake | 1 | 0.965 / 0.966 | 0.835 / 0.864 | 0.808 / 0.819 | 0.985 / 0.986 |
| Lake | 8 | 0.993 / 0.995 | 0.844 / 0.863 | 0.832 / 0.858 | 0.974 / 0.974 |
| Lake | 17 | 1.005 / 1.017 | 0.833 / 0.829 | 0.835 / 0.838 | 1.196 / 1.186 |
| Lake | 18 | 0.974 / 0.956 | 0.840 / 0.852 | 0.818 / 0.823 | 1.089 / 1.083 |
| Cliff | 1 | 0.844 / 0.824 | 0.994 / 0.905 | 0.841 / 0.749 | 0.974 / 0.969 |
| Cliff | 64 | 0.925 / 0.919 | 1.003 / 0.919 | 0.924 / 0.849 | 0.977 / 0.988 |
| Cliff | 128 | 0.995 / 1.003 | 0.981 / 0.939 | 0.984 / 0.928 | 1.010 / 1.065 |
| Cliff | 129 | 0.927 / 0.912 | 0.989 / 0.925 | 0.920 / 0.864 | 1.005 / 1.051 |
| Residual | 1 | 0.981 / 0.972 | 1.027 / 1.013 | 1.009 / 0.990 | 0.981 / 0.976 |
| Residual | 8 | 0.993 / 0.994 | 1.028 / 1.006 | 1.023 / 1.003 | 0.982 / 0.983 |
| Residual | 17 | 0.998 / 1.006 | 1.026 / 1.005 | 1.025 / 1.006 | 0.974 / 0.982 |
| Residual | 18 | 0.991 / 0.989 | 1.027 / 1.020 | 1.017 / 1.005 | 0.981 / 0.987 |

For one Cliff row, the padded, short-write, and transaction paths had pooled medians of 48.61, 40.61, and 40.45 µs. Avoiding repeated input rows accounted for much of the improvement. At full Lake capacity the two ordinary paths took 41.07 and 41.41 µs. The transaction took 34.32 µs with the same transfers. At full capacity the write / dense paired medians stayed between 0.995 and 1.005 across all three panels.

The Holm test flagged four cases where the prefix path took longer than the transaction, each with adjusted probability 0.0176. These were both metrics for 17 Lake rows, the median for 18 Lake rows, and P95 for 128 Cliff rows. When the request fills the graph, the prefix path still uses the ordinary read. Paired median intervals favored the prefix for 1 and 64 Cliff rows and 1 and 8 residual rows. Its point estimates for those four gains ranged from 1.8% to 2.6%.

[Clock records](../../../../../crates/bench/measurements/index.md#burn-a16-prediction-prefix) cover all 240 pilot windows and 2,302 of 2,304 follow-up windows. All in-window samples read 1,755 MHz. Two exceeded the 10 ms gap limit. Process 3, Cliff 129, transaction had a 10.452 ms gap. Process 6, residual 18, prefix had a 14.483 ms gap. Both remain in the tables. Separately omitting each affected process for its case moved any of the six ratios by at most 0.0033.

## CUDA Traces

[The trace table](../../../../../crates/bench/measurements/samples.md) (`traces.csv`) records separate profiling runs with seven requests per shape. Each model and path has 28 requests and 35 graph launches. The byte counts reflect physical copies for the entire range. The cumulative CUDA times are in nanoseconds. `graph_span_ns` includes gaps between kernels within each replay. The before and after columns cover the gaps between the copies and those kernels. `between_ns` sums the 34 intervals from a completed download to the next upload. The latency results come from separate runs with the profiler disabled.

| Panel | Dense Upload Bytes | Short Upload Bytes | Full Download Bytes | Prefix Download Bytes | Kernels per Replay |
| --- | ---: | ---: | ---: | ---: | ---: |
| Lake | 38,080 | 19,712 | 9,520 | 4,928 | 3 |
| Cliff | 860,160 | 432,768 | 71,680 | 36,064 | 3 |
| Residual | 71,400 | 36,960 | 16,660 | 8,624 | 18 |

All 18 traces had one stream, 35 uploads, 35 downloads, 35 event waits, and one context synchronization. The four-arm profiles took about 7.4, 15.1, and 35.7 µs of kernel time per replay, respectively. For identical upload and download sizes, switching from write to transaction changed the average gap from the last kernel to the start of the download from 15.62 to 7.83 µs on Lake, 7.13 to 5.30 µs on Cliff, and 6.23 to 3.12 µs on the residual model. A shorter gap in the profile did not guarantee a faster call. The residual transaction median exceeded the ordinary short-write median in 10 or 11 of 12 processes at every request size.

### When the Host Check Overlaps GPU Work

[The queue table](../../../../../crates/bench/measurements/samples.md) (`queue.csv`) pairs each GPU activity with its host CUDA call using the CUPTI correlation ID. The submission gap runs from the return of `cuGraphLaunch` to the start of the asynchronous download call. A positive `copy_lead_ns` means that call returned before the final kernel ended. The table counts how often this happened and how often the host entered `cuEventSynchronize` before the graph finished. Time columns are medians in nanoseconds. `after_download_ns` ends when the event wait returns.

| Model | Submission Gap in Microseconds | Copies Queued Before Graph End | Event Wait in Microseconds |
| --- | ---: | ---: | ---: |
| Lake | 18.62 → 11.47 | 0 → 0 | 2.16 → 2.13 |
| Cliff | 18.13 → 11.55 | 0 → 29 | 2.13 → 6.88 |
| Residual | 18.36 → 11.69 | 31 → 34 | 15.95 → 22.72 |

Arrows compare write with transaction over 35 replays each. The residual graph was still running when most ordinary reads entered the queue. Earlier submission mostly moved time into the event wait. On Lake, both paths submitted the download after the GPU finished, so removing host work could shorten the critical path. These are medians from separate profiled runs. They explain the different opportunities for overlap without measuring the precise cost of one service request.

## Scope of the Decision

An eager transaction is a reasonable candidate when a caller immediately consumes all scores, the graph has little computation to overlap the host check, and measurements cover both full requests and tails. It keeps shape handling inside Burn. Avoid selecting a read path by model name or a hardcoded width. A large output head could make even a short upload expensive if the caller still downloads a complete matrix. The [wider head study](wide/README.md) tests that condition separately.

The [inference path](../../../../../crates/burn/src/_inference.rs) now uses short transfers only for the final partial block of a private graph with independent rows. It uploads the live prefix and [reads the matching rows](window/) with Burn's `narrow` and `Transaction`. The entire storage starts initialized. Unused rows can retain stale values, including NaNs, so only the returned rows enter the finite check. Full blocks keep the previous read. Models that can mix rows repeat valid input rows as before. Public `Predictor::predict` still requires the complete recorded shape. Any future reduction to legal columns alone would also need to preserve the original error checks, tie order, and action mapping. A lazy read remains useful for deferred consumption, including checkpoint exports.
