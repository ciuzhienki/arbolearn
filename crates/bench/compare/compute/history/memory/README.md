# When to Forget Transition History

The [development screen](protocol.md) passed its [advancement rule](../../../../measurements/samples.md) (`decision.tsv`). The main signal was retaining useful observations in a **stable** environment when a change was possible. The study gave little evidence of an improvement *after* a jump over a well-tuned fixed memory. After a jump, Reserve lost 0.001196 on average against that control. At full coverage and 672 updates, median training time was about twice that of the cumulative baseline. The gate compares equal observations and model calls without adjusting for this added compute. It supports independent testing and keeps the library defaults unchanged.

## Paired Returns

A used past binary successors to weight eight histories while learning. F chose one half-life and readout over equally frequent stable and changed environments. K chose separately with the regime known. M averaged all histories equally. C accumulated all observations. Each comparison uses its own development choice of a final or averaged network. The [48 choices](../../../../measurements/samples.md) (`selected.tsv`) used 32 development seeds per task. F and K searched 64 combinations, so selection noise may affect them more than the eight-way choices. If development picks the wrong fixed rule, this alone could produce a positive screening difference. The [screen](../../../../measurements/samples.md) (`overall.tsv`) used another 32 seeds per task. Parentheses give descriptive paired standard errors accounting for repeated conditions within each seed.

| A Minus | Balanced Mixture | Stable | One Jump |
| --- | ---: | ---: | ---: |
| F | +0.001732 (0.000363) | +0.003179 (0.000388) | +0.000285 (0.000637) |
| M | +0.002823 (0.000376) | +0.002757 (0.000372) | +0.002889 (0.000674) |
| C | +0.007532 (0.000542) | −0.000023 (0.000230) | +0.015088 (0.001091) |
| K | +0.000025 (0.000358) | +0.000475 (0.000209) | −0.000425 (0.000683) |

The `tasks_F` gate reports the smaller task mean, from Reserve. All eight [mixed cells](../../../../measurements/samples.md) (`mixed.tsv`) gained over 0.0005 against F. Only four of eight jump cells had positive means, including just one of four at 336 updates. Reserve with two actions observed lost 0.00331 against F after a jump at that budget. The changed window lasts 37--168 observations per visible action at 336 updates and 373--504 at 672. The method uses 40 binary successors at reduced coverage and 60 at full coverage per update. The jump moves each probability 40% toward 0.5. After 28 affected observations, the [mean weight](../../../../measurements/samples.md) (`evidence.tsv`) on half-lives up to 32 reached 0.291 and 0.372 in Dispatch, and 0.763 and 0.883 in Reserve, at reduced and full coverage respectively. It fell below 0.007 for each by 672. Shorter memory alone does not guarantee better actions.

The [failure table](../../../../measurements/samples.md) (`results.tsv`) counts each seed and condition once. Against F, A declined 67/256 times under stable dynamics and 127/256 times after the jump. The worst loss was 0.02455, close to the 0.025 threshold. The same case, Dispatch index 20 with two visible actions at 336 updates and a jump at update 261, lost 0.04662 against K. A had three severe losses against K after jumps and one against C under stable dynamics. No severe loss occurred against F or M. The 512 outcomes per comparison share 64 independent seeds, with the shorter budget nested in the longer trajectory and the two coverage levels sharing observations. These small samples cannot establish safety. This screen tests the original training starts and synchronized change only. A change confined to terminal rewards could leave all the predictive evidence unchanged. A local change could be hard to detect when unaffected states dominate.

## Work and Checks

The [training times](../../../../measurements/samples.md) (`costs.tsv`) cover 5,120 fits of 672 updates, with the shorter budget inside each fit. For each update the learner computes 30 online predictions and handles 60 or 90 labels, including rewards at the ten states without successors. Only the 20 states with successors contribute the 40 or 60 binary observations for the evidence. It caches 20 target predictions initially and after each of 24 copies. Across both panels this costs 103,219,200 online predictions, 2,560,000 target predictions, and 258,048,000 label uses. The [sampler](../../../../measurements/samples.md) (`sampling.tsv`) generated 256 tapes of 60,480 observations and shared each tape across masks and methods. Both budgets each add seven averages of nine checkpoints and eight evaluations on 30 starts. Total evaluation work was 2,457,600 predictions. Deployment needs one prediction per decision.

A and M each use 17,536 bytes for eight tables of 90 cells and four scalars per table, compared with 2,192 bytes for a single history. A also computes a predictive likelihood per observed successor per table. At 672 updates with full coverage the screen medians were 23.70 ms for A, 15.66 ms for M, and 11.73 ms for C. With two visible actions they were 18.86, 13.52, and 11.13 ms. These measurements are descriptive on a shared x86-64 host. Each worker ran stable then jump, full then reduced coverage, fixed rules in increasing order of half-life, then M and A. Order and thermal effects could influence the timing ratios. Training clocks include diagnostic traces. The separate readout clocks cover the parameter updates and network evaluations. Reading the averaged weights, choosing actions, and writing data count only toward workflow time. Across workers the cumulative long fits took 82.23 seconds, averages 0.36 seconds, and evaluation 0.49 seconds.

The workflow used two workers, Rust 1.101.0, and Python 3.15.3. It took 54.00 seconds including 2.59 seconds to prepare and build, 21.03 to collect development data, 3.97 to check and select, 22.20 to collect the screen, and 4.13 to check it. Clocks can vary and require sufficient timer resolution. The [archive digest list](records.sha256) covers the clocks and all four files. The [deterministic hashes](payload.sha256) exclude clocks. A clean source run under Python 3.11.18 reproduced both exact payloads and all decisions.

The trainer uses the upper 53 random bits divided by 2^53. It scores each binary outcome before decaying its counts, adds the current observation, and updates weights for the next batch in log space. Rust tests compare this with direct replay and check the cumulative gradient against the [previous learner](../retarget/margin.rs). The archive checker verifies every policy by forward and backward evaluation. It independently reconstructs the evidence using direct products for index zero of each task, panel, coverage level, and environment, covering 16 of 512 adaptive trajectories. The direct method is specific to these small batches. Clocks and the random order of worker completion do not affect the fitted models.

## Reproduce

From the repository root use Python 3.11 or newer and Rust 1.95 or newer. The ordinary tests work offline without records.

```sh
study=crates/bench/compare/compute/history/memory
(cd "$study/.." && sha256sum --quiet -c memory/source.sha256)
python3 -BS "$study/test_memory.py"
python3 -BS "$study/memory.py" --test
```

To verify the archive, set `records` to its restored directory. Missing, extra, and corrupted files fail the review.

```sh
python3 -BS "$study/review.py" --records "$records"
```

To retrain from source alone, use a fresh directory.

```sh
mkdir -p archives/lab
fresh=$(mktemp -d "$PWD/archives/lab/memory.XXXXXXXX")
python3 -BS "$study/run.py" --records "$fresh"
python3 -BS "$study/review.py" --records "$fresh" --retrained
```
