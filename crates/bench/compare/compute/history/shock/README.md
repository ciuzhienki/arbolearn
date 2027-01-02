# Training Three Orders on the Same Demand Draw

**Keep the existing defaults.** Sharing a demand draw reduced terminal action-gap variance for most pairs. It cleared none of the eight return checks for the trained network. The [decision](../../../../measurements/samples.md) (`decision.tsv`) stops at screening with no validation or blind panel. The empirical planner benefited from shared samples, even when the order of those samples differed between actions.

## What Changed

The [protocol](protocol.md) uses one new inventory family with two reward settings. Stock, orders, demand, and spoilage determine four periods of returns. The clinic also pays for unmet demand. The network trains on all 32 states. Evaluation uses the exact uniform distribution over eight initial states. A shift to higher demand changes the evaluation dynamics only. Neither condition tests unseen state support.

Every pass calls the simulator 96 times, including once per action when the same random ticket supplies all three orders. A history shares initial weights and ticket sources between methods. The [sampler](task.rs) uses five schedules.

| Schedule | Within a State | Across a Block of 16 Passes |
| --- | --- | --- |
| I | Independent draws | Fresh per pass |
| C | Common draw from one rotating anchor action | Fresh per pass |
| S | Same tickets as C, shuffled separately for each other action | Same multiset as C per action |
| B | Common draw from a stratified block | One ticket from each of 16 strata |
| F | Same tickets as B, shuffled separately for each other action | Same multiset as B per action |

For fixed predictions the expected row gradient under C equals that under I. The gap variance changes by negative twice the covariance. This result concerns fresh menus. S preserves one sixteenth of the contemporaneous covariance under independent blocks, and observing one action can reveal information about another action later in the block. Adam applies a nonlinear function to its gradient history. The [exact terminal check](../../../../measurements/samples.md) (`variance.tsv`) covers the three pairs in each of eight final states. Sharing reduced variance in 20 shop pairs and left four unchanged. It decreased variance in 18 clinic pairs but increased it in six.

## Paired Policy Returns

G uses the best independent schedule's mean configuration for both methods. A [selects](../../../../measurements/samples.md) (`selection.tsv`) each schedule separately from 32 Adam choices on eight development histories. Each choice uses the same empirical evaluation labels, drawn independently from training. The candidate C and control I always deploy one network.

The table gives C minus I on 48 new histories per condition, with an approximate lower mean bound and the exact one-sided probability for a sign test. The [eight primary comparisons](../../../../measurements/samples.md) (`contrasts.tsv`) each use 0.05/8 for the sign test and the separate lower bound. Wins exclude ties within 1e−10. The two dates share histories. Each date had to pass separately. The sign test targets consistency among non-tied histories. It cannot certify the mean.

| Setting | Control | Passes | Mean | Lower Bound | Wins / Ties / Losses | Sign Test | Worst |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Shop | G | 32 | −0.001617 | −0.015162 | 20 / 0 / 28 | 0.903 | −0.10130 |
| Shop | G | 256 | +0.005431 | −0.001918 | 25 / 5 / 18 | 0.180 | −0.03302 |
| Shop | A | 32 | +0.002548 | −0.021790 | 25 / 0 / 23 | 0.443 | −0.20140 |
| Shop | A | 256 | +0.002382 | −0.005539 | 24 / 0 / 24 | 0.557 | −0.04348 |
| Clinic | G | 32 | +0.006412 | −0.000240 | 29 / 1 / 18 | 0.072 | −0.03448 |
| Clinic | G | 256 | +0.000166 | −0.002273 | 24 / 5 / 19 | 0.271 | −0.01699 |
| Clinic | A | 32 | +0.004358 | −0.006956 | 27 / 0 / 21 | 0.235 | −0.06356 |
| Clinic | A | 256 | −0.008217 | −0.014492 | 16 / 0 / 32 | 0.993 | −0.07931 |

A [severe loss](../../../../measurements/samples.md) (`risks.tsv`) is a return drop of at least 0.025 at either stop. With G the shop and clinic lost severely on 12 and one of 48 histories. With A they did so on 11 and ten. The respective one-sided upper bounds, at error 0.05/4 each, were 41.6% and 12.6% for G and 39.3% and 37.0% for A. In the clinic under A, the seven early and five late severe losses overlap on two histories. Against tuned F, tuned C had 20 severe losses in the shop and 11 in the clinic. Under higher demand, tuned C gained 0.003406 and 0.003174 against tuned I in the shop. It lost 0.001309 and 0.006639 in the clinic.

### Why Order Alone Gives an Incomplete Explanation

For a fixed control the C minus I difference splits into S minus I and C minus S. At 256 shop passes under G, sharing a block gave +0.006612 and aligning it pass by pass gave −0.001181. The total was +0.005431. At 32 clinic passes the same terms gave +0.004555 and +0.001857. The B minus F differences under G were +0.000701 and −0.000398 in the shop and +0.001870 and −0.000039 in the clinic. Synchronizing the order did not consistently help.

The symmetric X control fixes the mean configuration selected on C. Under X the late C minus I difference in the shop changed to −0.003797. In the clinic it reached +0.001454. Separately tuned comparisons can also reflect a change of loss, rate, target period, or readout. For example, the clinic selected squared loss at 0.032 for C and Huber at 0.016 for I. The [development differences](../../../../measurements/samples.md) (`change.tsv`) for these two choices were +0.005991 and +0.004357. These mix selection effects, different histories, and empirical label noise.

### An Empirical Table Uses the Same Data Differently

The empirical planner P sums the rewards and counts the successors, then solves backward. The review verifies exact equality of the training ticket multisets within every matched block, totals in each cell, and the two sets of planner scores. In consequence C and S share one table at each stop. B and F share another. This descriptive comparison uses the known stage order and complete finite support.

| Setting | Schedule | P at 32 | P at 256 | Selected Network at 32 | Selected Network at 256 |
| --- | --- | ---: | ---: | ---: | ---: |
| Shop | I | 0.805645 | 0.817579 | 0.740876 | 0.798726 |
| Shop | C | 0.814764 | 0.818746 | 0.743425 | 0.801108 |
| Shop | B | 0.819250 | 0.819478 | 0.729413 | 0.811056 |
| Clinic | I | 0.661141 | 0.672482 | 0.632125 | 0.664769 |
| Clinic | C | 0.667631 | 0.674224 | 0.636483 | 0.656552 |
| Clinic | B | 0.674303 | 0.674319 | 0.631879 | 0.658618 |

Against I, C improved mean planning return at all four stops without a severe loss. B improved the nominal planning means again. Under high demand, the shop at 256 passes returned 0.897941 for B and 0.898415 for I. The [full matrix](../../../../measurements/samples.md) (`policies.tsv`) also reports initial-state regret, mean action regret at all 32 states, optimal hits, pair ordering, and mean absolute pair-gap error. Order comparisons break equal scores in favor of the lower action index.

## Cost

The [median cost ratios](../../../../measurements/samples.md) (`price.tsv`) for tuned C versus tuned I were 0.952 and 0.959 in the shop and 0.987 and 0.964 in the clinic. Both clocks passed the 1.20 screen. The selected optimizers can differ between schedules. The [costs](../../../../measurements/samples.md) (`costs.tsv`) include ticket generation, each simulated action, setup, updates, and requested mean maintenance and export. Reading all 32 states took about 4.3 microseconds for a neural model. This is separate from training. The planner includes counts and the backward solve. At 256 passes, the stratified planner B took 0.270 and 0.279 milliseconds, compared with 3.173 and 3.185 milliseconds for tuned C training. These timings depend on this host and simulator.

Streaming C needs only one current ticket per menu. The [worker](worker.rs) materializes the input once for identical replay across settings. It reserves space for 256 passes at the start. Each mean needs another 227 doubles plus a count. Adam uses two additional vectors and a delayed target uses a cache of 96 scores. One inference model needs 1,816 bytes of parameters. The planner uses 3,840 bytes of reward sums and counts and can deploy its 768-byte score table.

The [ledger](../../../../measurements/samples.md) (`ledger.tsv`) counts 13,762,560 simulated training transitions across the five schedules. Each development condition also used 49,152 independent evaluation calls. Including 1,280 development fits, the run completed 2,432 fits and 622,592 updates. The [resource totals](../../../../measurements/samples.md) (`resources.tsv`) include the shared setup and the full verification and selection work. Two AArch64 workers collected the records and checked them in 16.73 seconds. Their Rust processes used 7.858 CPU seconds across 7.887 summed worker wall seconds. Child memory is the cumulative high-water mark observed by each parent. Do not add it across jobs.

A single-worker archive check agreed in 24.02 seconds. Python reconstructed every ticket stream, solved every empirical table, and [replayed](../../../../measurements/samples.md) (`witness.tsv`) all 24 distinct fits on the first screening history of each setting across schedules and configurations. Those 6,144 updates gave zero measured discrepancy in the forecast arrays and identical decisions on 3,072 actions.

## Reproduction

Use the [measured source tree](../../../../measurements/README.md) and the [source hashes](source.sha256). The [lock](../../../../measurements/samples.md) (`lock.tsv`) binds the source, stream keys, and original executable before fitting. The original host ran AArch64 Linux and Python 3.14.4. Rust 1.101.0 with Zig 0.17.1 linked the worker. Python 3.11 or newer can check the archive without compiling the worker.

Ordinary tests run without archived observations or external packages.

```sh
set -euo pipefail
g=crates/bench/compare/compute/history/shock
mkdir -p archives/lab
w=$(mktemp -d "$PWD/archives/lab/shock-repeat.XXXXXXXX")
rustc --edition=2024 --test -Dwarnings "$g/worker.rs" -o "$w/check"
"$w/check" --test-threads=1
python3 -BS "$g/test_shock.py"
```

For full verification restore the nine [archive files](records.sha256) in `records/`. The reviewer checks the complete inventory, hashes, development choices, trajectories, and historical bills. A missing record is an error. One worker suffices on smaller machines.

```sh
python3 -BS "$g/review.py" --records "$g/records" --workers 2
```

For fresh fitting use the original [seeds](../../../../measurements/samples.md) (`seeds.tsv`) and summary tables. The reviewer regenerates the observations without reading an archive and checks the [deterministic fingerprints](observations.sha256), decisions, and policy statistics. It compares fresh results at the original sample counts. It cannot authenticate historical timings or archive bytes. Changes to floating-point reductions can fail a strict fingerprint check.

```sh
rustc --edition=2024 -O -Ccodegen-units=1 -Dwarnings "$g/worker.rs" -o "$w/worker"
python3 -BS "$g/review.py" --worker "$w/worker" --records "$w/fresh" --workers 2 --retrained
```
