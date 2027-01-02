# Continuing CUDA Graph Training with Published Burn

On an NVIDIA A16, switching to the published Burn 0.22.1 optimizer API preserved both training trajectories **without a clear change in group latency**. JAX had lower median latency on Lake. On Cliff, 9 of 12 JAX processes failed the numerical check.

## What the Workers Measured

The [frozen protocol](../../../../../../crates/bench/compare/cubecl/optimizer-state/published/protocol.md) ran all six orders twice per panel, totaling 108 fresh processes on CUDA 13. The Rust workers shared the [projection layout](../layouts/README.md). `alias` patched Burn and `published` used a [state adapter](../../../../../../crates/bench/compare/cubecl/optimizer-state/published/README.md#state-and-ownership). `jax4` used JAX 0.12.2, default XLA, and scan unroll four. Both [joint variants](../../../../../../crates/bench/compare/cubecl/optimizer-state/published/joint/README.md) combined current and successor rows. `vjp` restricted backward products to current rows. `naive` used automatic differentiation.

Two ordinary steps preceded eight warmup and 64 timed groups, followed by one ordinary step. Lake used 35 Double DQN updates per group, batch 17, seed 41. Cliff used eight DQN updates, batch 128, seed 9109. [Group timing](../README.md#starting-with-a-trained-learner) includes controls, loss checks, metadata rebinding, and publication. **One-time** synchronized Adam adoption cost 0.357 ms on Lake and 0.439 ms on Cliff at the median, with maxima of 0.559 and 0.583 ms respectively.

| Panel | Worker | P50 in Milliseconds | P95 in Milliseconds | Updates per Second | Peak Host RSS MiB |
| --- | --- | ---: | ---: | ---: | ---: |
| [Lake](../../../../../../crates/bench/measurements/index.md#burn-a16-live-published) | `alias` | 1.6428 | 1.6874 | 21,254 | 504.4 |
| Lake | `published` | 1.6553 | 1.6962 | 21,029 | 504.9 |
| Lake | `jax4` | 1.5396 | 1.6128 | 22,650 | 1,104.8 |
| [Cliff](../../../../../../crates/bench/measurements/index.md#burn-a16-live-published) | `alias` | 0.7670 | 0.8075 | 10,268 | 480.3 |
| Cliff | `published` | 0.7576 | 0.8067 | 10,493 | 480.7 |
| [Lake joint](../../../../../../crates/bench/measurements/index.md#burn-a16-live-published) | `jax4` | 1.5306 | 1.6275 | 22,698 | 1,102.7 |
| Lake joint | `vjp` | 1.5304 | 1.5971 | 22,741 | 1,105.0 |
| Lake joint | `naive` | 1.5185 | 1.7002 | 22,693 | 1,113.2 |

Entries are medians across 12 processes. Throughput uses all timed updates and their total duration. RSS includes startup and compilation.

## Paired Latency Ratios

Ratios below one favor the numerator. [Pairing](../../../../../../crates/bench/compare/cubecl/optimizer-state/live/summary.py) divides within blocks before taking the median. On Cliff, dividing the P50 entries above gives 0.988. Pairing gives **1.024**, with `published` slower in eight blocks. Brackets show individual 95% sign intervals, unadjusted for multiple comparisons.

| Panel | Numerator / Denominator | P50 | P95 |
| --- | --- | ---: | ---: |
| Lake | `published` / `alias` | 1.009 [0.996, 1.033] | 1.013 [0.985, 1.048] |
| Lake | `jax4` / `alias` | 0.940 [0.931, 0.952] | 0.965 [0.940, 1.012] |
| Lake | `jax4` / `published` | 0.925 [0.884, 0.941] | 0.961 [0.893, 1.013] |
| Cliff | `published` / `alias` | 1.024 [0.966, 1.074] | 1.031 [0.959, 1.130] |
| Lake joint | `vjp` / `jax4` | 0.979 [0.946, 1.022] | 0.975 [0.888, 1.067] |
| Lake joint | `naive` / `jax4` | 0.988 [0.966, 1.017] | 1.051 [0.946, 1.127] |
| Lake joint | `naive` / `vjp` | 1.001 [0.984, 1.051] | 1.043 [0.997, 1.174] |

Lake `jax4` beat both Rust workers on P50 in all 12 blocks. P95 remained uncertain. Neither joint variant showed a reliable speedup. The independent Lake controls measured 1.5396 and 1.5306 ms at P50. Pairing stays within panels.

## Trajectories and Policy Quality

Rust reference files were byte-identical per task. Every Rust fit matched all recorded losses and parameter snapshots bitwise through update 2,523 on Lake or 579 on Cliff. JAX required `abs(Rust − JAX) ≤ 5e−6 + 5e−5 × abs(JAX)` against both gradient and graph references.

All 48 Lake JAX fits passed. Each `jax4` panel produced eight trajectory fingerprints, five shared. [CPU scoring](../../../../../../crates/bench/compare/cubecl/optimizer-state/live/pairs.py) used f64 projections and the original legal order. Greedy actions matched on all 11 live states for online, target, and post-handoff online snapshots. Online returns were 0.105832 at reset and 0.217703 averaged across live states.

**All Cliff JAX timings are excluded.** The nine failures first exceeded tolerance at loss 390. Maximum absolute gaps against graph replay reached 0.000431 in loss, 0.01876 in weights, and 0.01416 in Q. At step 578 the online action changed at state 17 in blocks 1, 2, and 12. All 37 target and post-handoff actions matched. Online returns stayed at −19.999960 at reset and −9.151614 on average. These results cover one seed per task.

## Whole-Device Memory in Separate Runs

The [memory observations](../../../../../../crates/bench/measurements/index.md#burn-a16-live-published) cover 54 fresh processes on one exclusive A16, six per worker in each panel. We subtracted the NVML whole-card usage immediately before launch from the highest reading during each process, including startup and compilation. All before and after readings were 393.5 MiB.

All six sampled increases agreed within each group. Both Rust workers measured **104 MiB on Lake and 98 MiB on Cliff** above baseline. Every JAX variant measured **592 MiB** above baseline. The Cliff JAX measurements include three numerical failures in runs 3, 5, and 6. Treat them as diagnostics.

The [sampler](../../../../../../crates/bench/compare/cubecl/optimizer-state/published/README.md#sample-gpu-memory-separately) waited 10 ms between polls and recorded 46,958 observations during the runs. The longest gap was 38.6 ms. These sampled increases can miss brief peaks and include device use outside training. No timings from the sampled runs enter the speed comparisons.

## Replay the Review

Run from the repository root with Python 3.11 or later. The Cliff command prints diagnostics and exits with status 1. Its archive retains every trial.

```sh
study=crates/bench/compare/cubecl/optimizer-state/published
data=docs/performance/burn/profiling/a16-live-groups/published
python3 -BS "$study/review.py" summary "$data/pair.jsonl"
python3 -BS "$study/review.py" summary "$data/joint.jsonl"
python3 -BS "$study/residency.py" summary "$data/census.jsonl"
python3 -BS "$study/review.py" summary "$data/cliff.jsonl"
```

For a new run follow the [worker and export instructions](../../../../../../crates/bench/compare/cubecl/optimizer-state/published/README.md#audit-balanced-gpu-panels). The timing panels used the [runner](../../../../../../crates/bench/compare/cubecl/optimizer-state/live/layouts/run.py) with SHA-256 `dac0a88b3be1d6c208b44209b2e070b35985d2185a0042a3760ad1de838eb1b1`. The subsequent one-line fix changed `elif arm != "jax4" and not code:` to `elif not jax and not code:` and produced SHA-256 `c42fdab8c39712edb742f50de013ba83380726a6adca116c689b741b702b586e`. It rejects a zero-exit joint worker with missing JSON before Rust log parsing. Every measured worker produced its result file.
