# Online Averages at Unannounced Stops

**Keep the current defaults.** Both streaming candidates improved late Throughput against the previously selected fixed average. Both missed the [development screen](../../../../measurements/samples.md) (`summary.tsv`) on each task when early stops and severe losses also counted. The result supports testing cheap readouts separately by task and training length. It gives no guarantee on unseen states.

## What a Learner Needs

[Triangle](running.rs) starts with the initial model and moves its average toward each new parameter vector by a fraction `2/(k+2)`, where k counts updates since initialization. Copy takes the same step only after each 14th optimizer update, counting those events alone. Mean is the ordinary running average. Each rule can produce a single inference model immediately, without a stopping date, ranking probes, or validation labels. The optimizer and frozen network remain independent. The [protocol](protocol.md) holds Adam, Huber loss, and hard target copies fixed.

The experiment used two familiar tasks, 224 fresh trajectories each, and 30 observed starts per fit. Every state supplied one fixed action for training. Deployment and Double DQN backups kept all three actions. Each trajectory stopped once at a random update from 252 through 335, resumed, and stopped again from 504 through 671. The [fits](../../../../measurements/samples.md) (`fits.tsv`) show the actual mean stop, steps since the last copy, cumulative Huber loss per row, and fraction of live backups choosing an unobserved action. The planner and neural [policy metrics](../../../../measurements/samples.md) (`policies.tsv`) include exact mean discounted return and unsupported deployment. Neural rows also provide optimal action regret, hit rate, pairwise order agreement, and absolute top gap error.

## Reference Policies and Results

U uniformly averages nine snapshots with exactly the same mean input date as Triangle. Point and Best use the [previous independent development results](../../../../measurements/samples.md) (`../instant/development.tsv`) for this training method. Point chooses among nine single models and Best among those models and seven averages. The controls know the deadline. The earlier tuning used 336 or 672 updates and all its reads were on target boundaries. Transferring ranks to different phases could affect performance. The original 64 fits per task shared 7,741,440 additional balanced evaluation observations across objectives, readouts, and clocks. No new tuning data entered this screen.

| Task | Stop | Final | Point | U | Best | Mean | Triangle | Copy |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Recovery | Early | 0.98471 | 0.98471 | 0.98585 | 0.98843 | 0.98342 | 0.98622 | 0.98571 |
| Recovery | Late | 0.99111 | 0.98874 | 0.99258 | 0.99388 | 0.98853 | 0.99228 | 0.99197 |
| Throughput | Early | 0.10166 | 0.10220 | 0.11005 | 0.11023 | 0.10544 | 0.11016 | 0.11006 |
| Throughput | Late | 0.10349 | 0.10349 | 0.11249 | 0.11254 | 0.11248 | 0.11495 | 0.11511 |

Best used an exponential average with incoming weight 1/4 on early Recovery and late Throughput. It averaged the final five of nine checkpoints elsewhere. The quadratic empirical planner returned 0.99128 on early Recovery, above every neural mean. Its Throughput returns stayed below 0.074. Those table methods use the observed replay only.

Each [paired change](../../../../measurements/samples.md) (`pairs.tsv`) below subtracts Best. A severe loss is a decrease of at least 0.025. Each count has denominator 224. The early and late rows share histories.

| Task | Stop | Triangle Change | Severe | Worst | Copy Change | Severe | Worst |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Recovery | Early | −0.002214 | 9 | −0.05492 | −0.002721 | 9 | −0.08117 |
| Recovery | Late | −0.001603 | 12 | −0.06552 | −0.001910 | 12 | −0.06552 |
| Throughput | Early | −0.000065 | 9 | −0.04225 | −0.000167 | 7 | −0.04140 |
| Throughput | Late | +0.002404 | 1 | −0.02679 | +0.002569 | 1 | −0.02679 |

At Recovery offset 145, Copy used history through step 252 at a stop of 259. It chose four different actions from Best across the 30 states. Return fell from 0.91031 to 0.82914. Triangle and Copy both fell from 0.97137 to 0.90585 at step 528 of Recovery offset 41. Across [either stop](../../../../measurements/samples.md) (`joint.tsv`), Triangle had severe losses against Best on 19 Recovery fits and 10 Throughput fits. Copy had 20 and 8. In early Throughput, the second half alone averaged −0.000824 and −0.000956 against Best. Both missed the −0.0005 tolerance before considering tail risk.

Late Throughput shows why the screen needs two budgets. Against Best, approximate two-sided 95% family intervals were [0.00034, 0.00447] for Triangle and [0.00034, 0.00479] for Copy. The Bonferroni family includes all 32 comparisons, retaining duplicates when Point equals Final. Rare large losses limit the normal approximation. Both candidates also gained against U, including [away from copy boundaries](../../../../measurements/samples.md) (`phase.tsv`). Only 14 late Throughput fits stopped exactly on a boundary. The one-standard-error screen and count limits are exploratory. No blind panel followed.

## Arithmetic and Cost

- [Higher precision](../../../../measurements/samples.md) (`precision.tsv`) changed 68,618 of 80,640 Triangle scores by at most 0.00000191. All 26,880 greedy actions agreed. The return check uses the same 1e−10 tolerance as the main analysis. This arithmetic check supplies no general bound on near ties.
- [Cumulative work](../../../../measurements/samples.md) (`traffic.tsv`) reached 261,520 optimizer steps and 18,469 copies on 7,845,600 sampled rows. The two stop columns share each prefix. The 5,230,400 live backups each evaluated three actions under both networks. No extra samples went to the averages.
- One deployed average holds 227 single-precision values (908 bytes), its counter, and rule. Across all trajectories, Triangle or Mean would move 713,194,048 logical bytes through the average update. Copy would move 51,123,124. These figures count reads and writes through the late stop, excluding allocation, checkpointing, forecasting, and cache effects.
- The study evaluated all 16 reference models, three streaming models, and one precision check per stop. That required 17,920 predictions on batches of 30 states, including 896 precision checks. A deployed rule uses one batch per stop. The reference grids shared 8,007 distinct exports across fits, including some long-grid exports before the early stop. A known single horizon needs nine exports for U.
- The two [uninterrupted checks](mod.rs) added 1,120 updates on the same observations, 79 copies, and 80 predictions. Their full online traces, decisions, and recorded losses matched recovery after steps 330 and 270, inside the copy cycle. The [independent reconstruction](inspect_triangle.py) verified the two traces, backup choices, and all readouts at both stops. It also regenerated the outcomes and checked planner policies, backup counts, and copy clocks on every fit. A separate forward occupancy calculation reproduced the policy means and all paired summaries. The checks used prepared replay and in-memory checkpoints. Disk and cross-process recovery remain untested here.

The [timings](../../../../measurements/samples.md) (`costs.tsv`) are instrumented elapsed times. Entries below are per-fit medians in microseconds through the late stop. Optimizer time includes starting the training run and advancing it. Average time includes initialization and updates. Prediction includes conversion for the online average and one batch of 30 states.

| Task | Optimizer | Copies | Triangle | Copy | Triangle Prediction | Copy Prediction | Precision Updates |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Recovery | 5,516 | 1.73 | 37.23 | 2.96 | 2.89 | 2.87 | 56.05 |
| Throughput | 5,397 | 1.68 | 36.98 | 2.81 | 2.84 | 2.83 | 54.48 |

The lower traffic saved about 34 microseconds per fit in this loop. Streaming updates and forecasts rotated order, initialization used a fixed order, and timers can affect short operations. Shared replay setup includes all sampling, counting, and table planning. Optimizer plan preparation, checkpoint recovery, and audit work are separate. Reference average and prediction timers cover their respective grids, while exports and streaming updates are cumulative. No isolated end-to-end training speedup was measured.

Four single-threaded workers shared the virtual host [HW2](../../../../measurements/hardware.md) on Linux x86-64, glibc 2.39, Python 3.12.3. The one-minute host load began at 2.90. Collection including compression took 2.714 seconds with 8.783 child CPU seconds and 1.568 coordinator CPU seconds, about 165 fits per second. The largest child used 39,500 KiB at peak. CPU utilization was about 95% during collection and 2.5% amortized over 103.9 seconds from successful provisioning request through shutdown. Startup took 4.2 seconds, the upload 23.7 seconds, and retrieval about 9.1 seconds. A local Python 3.15.3 audit took 20.79 seconds including 2.03 seconds of scoring.

## Reproduce

Ordinary checks need no archives. For the original run, use the [measured source snapshot](../../../../measurements/README.md) and restore all three [record files](records.sha256) under the study directory. The [lock](../../../../measurements/samples.md) (`lock.tsv`) binds the worker, seeds, and source before collection.

```sh
g=crates/bench/compare/compute/history/triangle
python3 -BS "$g/test_triangle.py"
python3 -BS "$g/study_triangle.py" --records "$g/records" | diff -u "$g/summary.tsv" -
```

For independent retraining, start at the root of the same source snapshot with a populated offline Cargo cache. The Rust 1.101.0 release build used one job, cached dependencies, and the `cpu-fast` and `mlp-plan` features. The final private build took 144 seconds. Local diagnostic paths in the original binary were replaced with neutral equal-length identifiers. The fresh worker may have a different digest and timings. The [uncompressed observation digest](observations.sha256) and all deterministic tables must match.

```sh
g=crates/bench/compare/compute/history/triangle
mkdir -p archives/lab
w=$(mktemp -d "$PWD/archives/lab/triangle-repeat.XXXXXXXX")
export CARGO_TARGET_DIR="$w/target" CARGO_BUILD_JOBS=1 CARGO_NET_OFFLINE=true
python3 -BS "$g/make_worker.py" "$w/build"
"$w/build/worker" lag:: --test-threads=1
python3 -BS "$g/study_triangle.py" --build "$w/build" --workers 4 \
  --records "$w/records" --retrained
```
