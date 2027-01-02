# Graph Reuse inside Othello Search

**Keep unrestricted direct prediction as the default.** Neither graph route cleared the [registered decision](../../../../measurements/samples.md) (`decision.tsv`) on [HW4](../../../../measurements/hardware.md). The unrestricted graph saved 10.1% summed over four second searches, but lost one comparison by 23.5%. Splitting callbacks after 32 requests eliminated most of that aggregate gain against unrestricted direct prediction.

The [protocol](protocol.md) and [pre-collection amendment](amendment.md) cover one frozen model, 132 six-empty positions, 128 visits per root and sequential halving with up to 16 candidates. Each of 16 fresh processes made two searches on different sets of 33 roots using the same model. The four pair orders were AB, BA, CD, and DC. Each panel occurred once per phase and route. The first response includes model loading. The second can still encounter previously unseen input sizes.

## Search Latency

The table gives mean milliseconds over four [matched processes](../../../../measurements/samples.md) (`processes.tsv`) per route. Every root prediction used the ordinary 33-row path. Graphs served eligible recurrent calls with exact live sizes. The first eligible request allocated a private slot and ran eagerly. Its second call paid to capture and replay. Every search returned all six training columns on the host.

| Route | Callback Limit | Graph Sizes | First Response | First Service Excluding Load | Second Service | Both with Close | Whole Process |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| U | Unlimited | None | 1026.31 | 327.44 | 91.72 | 1125.55 | 1425.19 |
| D | 32 | None | 766.52 | 287.37 | 114.27 | 896.69 | 1171.46 |
| G | Unlimited | 33 and 1 | 786.76 | 261.59 | 82.49 | 876.51 | 1133.00 |
| S | 32 | 32 and 1 | 831.04 | 283.54 | 90.92 | 929.05 | 1194.49 |

[Paired ratios](../../../../measurements/samples.md) (`ratios.tsv`) divide candidate time by control time. The primary clock covers the second search. A pass requires a summed and median ratio at most 0.90, four strictly faster pairs and a worst leave-one-out ratio at most 0.95. The short-session rule also requires passing with both searches and closing included.

| Comparison | Second Summed | Median | Worst | Worst Leave-One-Out | Both with Close, Summed |
| --- | ---: | ---: | ---: | ---: | ---: |
| G / U | 0.899 | 0.891 | 1.235 | 0.980 | 0.779 |
| S / D | 0.796 | 0.773 | 1.164 | 0.865 | 1.036 |
| S / U | 0.991 | 1.010 | 1.364 | 1.108 | 0.825 |
| S / G | 1.102 | 1.097 | 1.416 | 1.186 | 1.060 |
| D / U | 1.246 | 1.242 | 1.675 | 1.353 | 0.797 |

**Startup varies enough to mask the intervention.** G / U passed only for first service excluding model load. Across the four first searches U spent 101.30 ms of 1309.75 ms on eligible callbacks. Even eliminating those calls would save just 7.7% with everything else fixed. The common direct root stage alone took 850.17 ms on U against 612.05 ms on G, accounting for 238.12 ms of the 263.40 ms service difference. The first process, U on AB, also spent 1280 ms loading the model. The other three U loads took 477 to 523 ms. Closed G / U ratios were 0.666 for AB and BA combined and 0.951 for CD and DC. Only two distinct panel pairs contributed to closed times.

During second service U spent 79.40 ms on eligible calls and 287.46 ms on everything else. G spent 40.23 ms and 289.72 ms respectively. This decomposition locates the observed aggregate saving. The four paired measurements provide little information on its repeatability.

## What the Callbacks Did

Each [phase per route](../../../../measurements/samples.md) (`work.tsv`) included 16,896 root visits, 10,764 new edges, 1,054 newly resolved terminals and 9,842 network rows including roots. All routes skipped 11 callbacks containing only terminal children. The unrestricted routes made 486 predictions in batches. The capped routes made 592. Of 106 split callbacks, 87 became a true live 32+1. In S both halves ran on graphs for 83 of those in the first phase and all 87 in the second. An additional 33 singletons per phase arose outside the split tail.

All [captures](../../../../measurements/samples.md) (`shapes.tsv`) occurred during first service. Second service still encountered nine new direct shapes across the four unrestricted processes and eight across the capped ones. Each worker retained 5,235,976 bytes of direct grids and scratch. G added 7,039,248 bytes and S added 5,826,056 bytes. These counts exclude graph executables, other model allocations, and the driver.

**The graph preserved the recorded outputs at a given cap.** Every score bit, oriented expansion, chosen action, visit and training column matched its same-limit control and its repeated panel in the opposite phase. Across caps, the [changes](../../../../measurements/samples.md) (`changes.tsv`) affected floating targets only. Of 132 roots, 7 changed the root value, 75 the improved distribution, 23 the policy value, and 59 the Q array. The largest absolute difference was 9.24 × 10⁻⁷ in the improved distribution. Splitting therefore failed the bitwise training-label requirement. No decision, visit, search trajectory, or exact game outcome changed. Each route chose an optimal action on 129 roots, with total win/draw/loss regret 4 and one win-to-loss choice. These counts refer to unique positions.

## Audit and Reproduction

The recorded [collection](../../../../measurements/samples.md) (`collection.tsv`) took 23.059 s plus 1.507 s for mandatory CPU search replay from all saved scores. Child processes used 16.057 CPU seconds in total. Peak child RSS was 709,620 KiB. CPUs 10 and 11 handled the worker and monitor at nice 15 while archive checks were restricted to CPUs 1, 2, 3, and 9. The monitor received 189 valid readings, including 173 during child intervals and 8 to 19 per child. The optional line-buffer preload lacked sandbox read access. Sample times are receipt times, the longest gap was 183 ms and the highest observed memory use was 176 MiB. Short peaks may be missing. The worker used a separate environment. Device checks before, between and after workers found no other compute process at those boundaries.

From the project root with Python 3.11 or newer run

```sh
d=crates/bench/compare/compute/parallel/tailbatch
python3 -BS "$d/test_tail.py"
```

The ordinary tests need no attachments or accelerator. To verify the [archived evidence](records.sha256), use the measured library snapshot, the extracted `tailbatch` records, and the frozen endplay model. Only the model file `final.f32` is read from the endplay input directory.

```sh
python3 -BS "$d/verify.py" --records "$d/records" --input "$d/../endplay/records/input"
```

The reader regenerates the committed openings, checks exact work and training labels, computes independent optimal outcomes and verifies the complete CPU replay receipt. It also compares 47 [independent spatial predictions](../../../../measurements/samples.md) (`anchors.tsv`), including the first 33 root rows. Maximum absolute error was 1.79 × 10⁻⁶. Each worker has one JSON file and one little-endian score stream with per-call byte offsets and lengths. With a locally built [worker](../../../../measurements/samples.md) (`worker.json`), add `--replay /path/to/worker` to run every search again on CPU. Passing `--worker /path/to/worker` to the test script exercises the same callbacks using a synthetic model and an unrelated opening seed.
