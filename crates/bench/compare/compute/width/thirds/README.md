# Choosing a Wide Menu Under a Pull Limit

**Keep the existing play rule while testing wider candidate sets on new tasks.** In this screen our reading of [`Box Thirding`](https://proceedings.mlr.press/v306/hwang26c.html) (B3) beat deterministic 16 candidate halving (T16) in mean payoff at 512 pulls. It lost to the independently tuned cap at **both** budgets. No comparison passed the full [decision rule](protocol.md#decision-and-checks).

Each family supplied two new panels of 128 menus. Each menu had 144 to 576 slots in random order with a uniform prior. Stock and Dispatch charge two simulated steps for a binding pair of commands. Spike and Dense pay one noisy observation. We score the selected slot by its exact expected payoff. An evaluation uses fresh observations from that slot. The task laws and permutations stay hidden. No trained model, internal tree planning problem, or clock deadline is in this test.

## Main Test

Differences below are normalized B3 payoff minus the named method, averaged over 1,024 paired menus at each budget. The approximate intervals split an error budget of 0.025 over ten means. Positive differences favor B3. The two budgets share menus and observations. The comparison with the [anytime rule](https://arxiv.org/abs/2411.07171) (ASH) at 64 doubles as a check against the simple scan. No family finishes the first pass at 64.

| Reference | 64 Pulls | 512 Pulls |
| --- | ---: | ---: |
| T16 | −.00376 [−.00791, .00038] | +.01853 [.01274, .02432] |
| Tuned | −.01013 [−.01470, −.00557] | −.01369 [−.01817, −.00921] |
| Adaptive | −.00376 [−.00791, .00038] | −.00804 [−.01240, −.00368] |
| ASH | +.00444 [−.00206, .01094] | +.01820 [.01334, .02307] |
| Resume | −.00376 [−.00791, .00038] | +.01328 [.00777, .01879] |

At 64, T16, Adaptive, and Resume coincide. We kept every planned test. At 512, Adaptive uses 73 candidates. Resume keeps the first T16 search and spends 448 more visits with Tracking. B3 cleared the .005 mean gain threshold against T16, ASH, and Resume at 512. It failed all three risk checks. The largest one sided upper bounds for a loss over .10 were .158, .212, and .212. Each of the 80 bounds uses a separate 128 menu cell and tail probability .025 / 80. Two observed losses pass the .10 limit. Three fail. This can reject a useful rule. Mean intervals rely on a normal approximation. Sparse differences, especially on Spike, give little precision.

On Dispatch at 512, B3 lost over .10 to T16 on 14 of 256 menus and won by that much on 60. Against Tuned the counts were 36 and **one**. On panel b, menu 116, it picked slot 39 and lost .29804 to slot 44. The mean Dispatch deficit to Tuned was .02061 at 64 and .02926 at 512. Both exceed the .02 family limit. See [every test](../../../../measurements/samples.md) (`screen.tsv`) and [paired counts, upper limits, and worst cases](../../../../measurements/samples.md) (`pairs.tsv`). For other controls the same columns are descriptive. A tie compares expected values. Different slots can tie.

## What the Schedules Leave Out

B3 and Matched sampled the same 26 or 140 slots. B3 had lower mean payoff in all eight family and budget combinations. Its pooled differences were −.00570 and −.01205. Matched knows the budget, so this comparison describes allocation and recommendation given the same visited set. It cannot identify an effect of one elimination step.

[Quality by task](../../../../measurements/samples.md) (`quality.tsv`) splits regret into the best legal value less the best visited value (`omitted`) and the latter less the chosen value (`within`). At 512, B3 reduced mean omitted regret from T16's .09585 to .03303. Within the sampled set its regret rose from .00287 to .04716. On Spike, ASH saw the best slot on 256 of 256 menus and recommended it on **zero**. With many tied wins, the displayed order matters even when randomized across menus. On Stock, 512 draws still cover less than one pass.

A [post hoc check](influence.py) gives a structural reason to distinguish sampling from eligibility. At each comparison, propagate every possible identity and every input observation along both surviving branches. Add new samples only to the promoted branch. At each studied limit the highest eligible box has **one** member. Its identity was settled by the comparison before its last promotion. Its new samples cannot affect its identity. These are upper bounds on possible influence. Some rankings cannot occur under a given reward law.

| Pulls | Visited Slots | Slot Bound | Draw Bound | Last Possible Input |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 26 | First 21 | 48 | 49 |
| 512 | 140 | First 93 | 327 | 333 |

As a check, replace every observation outside the bound by the farther endpoint of the unit interval and allow later queries to change. All 2,048 recommendations stayed fixed. This intervention tests the computation. Some replacements lie outside the original reward law. On Dispatch at 512 the best expected value among visited slots exceeded the best value among the first 93 slots on 86 menus. Of 35 severe losses to Matched, 26 involved Matched choosing a later slot and nine an earlier one. The [structural breakdown](../../../../measurements/samples.md) (`reach.tsv`) splits within set regret into the gap already implied by the slot bound and the remaining gap. These accounting identities cannot predict the benefit of changing the recommendation rule.

## A Direct Width Check

The [fixed cap search](../../../../measurements/samples.md) (`selection.tsv`) used 64 development and 64 validation menus per family, including every draw used to pick a cap. At 64 pulls it chose 16 for Stock and Spike and 32 for Dispatch and Dense. At 512 it chose 128 for all four families. Choices can be unstable. For example, Stock at 512 ranked 73 first in development. The intervals condition on these selections.

The [direct comparisons](../../../../measurements/samples.md) (`widths.tsv`) are exploratory. They use the same library path and differ in the width. We chose these contrasts after the main screen. The descriptive normal intervals split .05 over all 30 rows, including repeats. That adjustment cannot remove the effect of choosing a question after seeing outcomes. Counts below use 1,024 menus. The time ratio divides mean decision times.

| Pulls | Rule and Reference | Difference | Losses over .10 | Reverse | Time Ratio |
| ---: | --- | ---: | ---: | ---: | ---: |
| 64 | Tuned versus T16 | +.00637 [.00181, .01093] | 22 | 45 | 1.12 |
| 512 | Adaptive versus T16 | +.02657 [.02079, .03235] | 6 | 102 | 1.18 |
| 512 | Tuned versus T16 | +.03222 [.02600, .03844] | 6 | 133 | 1.44 |
| 512 | Tuned versus Adaptive | +.00565 [.00128, .01001] | 10 | 32 | 1.22 |

All 22 short budget losses arose on Dispatch. At 512 the extra gain of 128 over 73 was largest on Dispatch (+.01460). Stock averaged −.00030. The next practical question is how the existing adaptive width and 128 compare to T16 at a common time limit, including the cost of real evaluations.

### Matching Mean Time

The recorded times also give a limited feasibility check. Before each decision, randomly choose Tuned at 512 with probability `p` and Tuned at 64 otherwise. In [quality](../../../../measurements/samples.md) (`quality.tsv`), average `mean_ns` equally over the four families. Write the long and short Tuned times as `L` and `S` and the Adaptive time at 512 as `A`. If each pull adds a common cost `c`, matching the mean time of Adaptive gives `p = (A − S + 448c) / (L − S + 448c)`. This assumes a constant cost with no batching.

At zero extra cost, `p` is .80652. The resulting weighted mean return is **.00198 below Adaptive**. To match its payoff requires an added .79 microseconds per pull. To gain .005 requires an added 24.36 microseconds per pull. These are estimates from the observed means. The records time decisions as a whole. They cannot establish an advantage for an intermediate pull budget or a hard deadline.

## Work and Time

[Costs](../../../../measurements/samples.md) (`costs.tsv`) include 1,605,632 pulls for tuning and 5,308,416 for the two final panels. Each native decision used one initial row and one further row per pull. A flat rule used the same observations directly. The 23,360 decisions used 6,946,816 dynamic steps and 473,088 exact action labels across the menus. Exact scores were computed after all the decisions on each menu. Worker time includes generation, permutation, decisions, scoring, and writing to the parent process. Preparing input, compression, and ranking are separate. The two ranking passes took .142 seconds together.

Measured on an otherwise reserved Linux virtual machine with two virtual CPUs and 4 GiB of memory. It exposed [HW8](../../../../measurements/hardware.md). Ubuntu 24.04.5 on x86_64, glibc 2.39, GCC 13.3.0, Rust 1.101.0, and Python 3.12.3 were used. Each worker ran in one thread with shuffled decision order. No peak memory measurement. Mean decision times at 64 and 512 pulls were 8.7 and 47.7 microseconds for B3, 79.5 and 768.9 for T16, and 89.3 and 1,104.8 for Tuned. These include the recorder and recommendation. Native searches pay for a forced continuation and construction of the candidate menu. Flat schedules skip that machinery. This comparison cannot estimate the latency of a native B3 implementation.

Building the tests and worker took 12.67 seconds together with a shared library already built. The development and validation command took 4.562 seconds. The final command took 10.629 seconds including a second check of the selections. The independent audit took 69.59 seconds on that machine. The repeat of the short native decisions took 1.68 seconds. These wall times exclude transfers and the initial library build.

## Reproduction and Limits

The [protocol](protocol.md) specifies the interpretation of the papers. In particular, the [conference paper](https://raw.githubusercontent.com/mlresearch/v306/main/assets/hwang26c/hwang26c.pdf) discusses the extra samples at the source level and its example spends two on the first promotion. We used the destination level to follow the example. The main schedule agrees with the [earlier version](https://arxiv.org/abs/2602.18186v1), with the changing scan ranges clarified in Remark 3.1. We checked the [authors' halving code](https://github.com/dominic-sagers/Anytime-Sequential-Halving/blob/main/MAB/SequentialHalvingMAB.py) and the [sequence in `mctx`](https://github.com/google-deepmind/mctx/blob/main/mctx/_src/seq_halving.py). The comparison runs the local library and two specified readings of paper algorithms. The implementation targets just the two studied budgets. The B3 implementation has a fixed box array. Both stops land on completed operations before exhausting the fresh arms.

The [source inventory](source.sha256) includes the seed file, collection inputs, and all 292 files read to build the library. It comes from the compiler dependency list. The compiler reads the library directly with no Cargo resolution. The worker digest was recorded before development. The winning caps were locked before either final panel. These local commitments use public seeds. They offer no external timestamp or secret blinding. The [separate check](integrity.sha256) was fixed after tuning and before opening either panel. The collector's completion marker only records file hashes. Acceptance requires the external audit. Both panels finished before the first audit of their contents. Both that audit and the review after transfer checked every row. All 11 files (14,165,944 bytes) matched a second copy.

The Python audit reconstructs the task laws, order, reward tapes, exact expectations, flat policies, candidate sets, prefixes, and validation choices. For native searches it checks the recorded outcomes and repeats of coincident rules without implementing the search engine again. A [separate replay](replay.py) repeated all 6,144 native short decisions in a different work list. It also checked one long B3 trajectory per menu. The short action and observation digest was `870131ab3e6372c23c61c7274f93515520f93ca978b930d2dc9bd8359bdd46ca`. No repeat of every long native decision was required.

From the measured source root, set `records` to the restored directory containing `frozen.json`. The ordinary fixtures need no archive. The full review checks [record hashes](records.sha256) and regenerates all seven tables in memory. Allow about half a minute locally.

```sh
d=crates/bench/compare/compute/width/thirds
python3 -BS "$d/test_thirds.py"
python3 -BS "$d/review.py" --records "$records"
```

To repeat from the same source without any archive, use the same toolchain. The following commands create a fresh output directory. Each phase refuses to overwrite existing records. The fresh check compares every result except machine times and ratios derived from them.

```sh
d=crates/bench/compare/compute/width/thirds
out=$(mktemp -d)
lib="$out/libarbolearn.rlib"
sha256sum --check --quiet "$d/source.sha256"
rustc --crate-type rlib --edition=2024 --crate-name arbolearn \
  --cfg 'feature="default"' --cfg 'feature="rl"' --cfg 'feature="learning"' \
  --cfg 'feature="search"' -C opt-level=3 src/lib.rs -o "$lib"
rustc --test --edition=2024 -Dwarnings -C opt-level=3 \
  --extern arbolearn="$lib" "$d/worker.rs" -o "$out/checks"
"$out/checks" --test-threads=1
rustc --edition=2024 -Dwarnings -C opt-level=3 \
  --extern arbolearn="$lib" "$d/worker.rs" -o "$out/worker"
python3 -BS "$d/collect.py" dev "$out/records" --worker "$out/worker" --library "$lib"
python3 -BS "$d/integrity.py" --dev --records "$out/records"
python3 -BS "$d/collect.py" blind "$out/records" --worker "$out/worker" --library "$lib"
python3 -BS "$d/review.py" --fresh --records "$out/records"
python3 -BS "$d/replay.py" --records "$out/records" --worker "$out/worker"
```
