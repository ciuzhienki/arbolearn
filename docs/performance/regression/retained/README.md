# Reading Retained Root Policies

Discrete and sampled trees now share the checks, projection, and pricing of a retained policy. Each keeps its own way to gather branches. The [change](../../../../crates/bench/compare/settled/retained/retained.patch) also shares visit normalization and reuses a prior column when a free, unconstrained update can consume its inputs. The reverse KL solver still needs the original tiny priors for its logarithmic fallback. It stores them temporarily in the gap buffer.

## Results

The table reports candidate time divided by control time. **Lower is faster.** This ratio runs in the opposite direction from the [earlier collection study](../readout/README.md). Each entry is the geometric mean of the per-case median ratios. The second build changes only the consumer to one code generation unit (CGU).

| Cases | Default P50 | Default P95 | One CGU P50 | One CGU P95 |
| --- | ---: | ---: | ---: | ---: |
| All 52 | 0.849 | 0.843 | 0.887 | 0.886 |
| Owned branches | 0.853 | 0.842 | 0.862 | 0.858 |
| Discrete tree | 0.843 | 0.843 | 0.935 | 0.938 |
| Sampled report | 0.854 | 0.843 | 0.855 | 0.850 |
| Visits | 0.653 | 0.631 | 0.696 | 0.681 |
| Forward KL | 0.875 | 0.882 | 0.902 | 0.916 |
| Reverse KL | 0.932 | 0.932 | 0.975 | 0.981 |
| Charged | 0.977 | 0.973 | 1.012 | 1.005 |

Of 104 comparisons, 70 were significantly faster and 3 slower by default, with 57 faster and 8 slower at one CGU. Both builds agreed on 53 improvements and two slowdowns. All detected slowdowns involved charged P50. The two that repeated were owned width 257 (+1.80% and +0.95%) and sampled width 2 (+2.33% and +3.00%). The driver lists the others. Failure to detect a slowdown gives no bound on its size.

The [test probe](../../../../crates/bench/compare/settled/retained/probe.rs) recorded identical labels, visits, floating-point bits, charges, and errors across 4,860 cases (6,106,599 bytes). These include zero support, extreme priors, repeated proposals, invalid inputs, masks, reused Othello trees, chance nodes, and 1,152 extra reverse KL cases. Allocation requests fell from 4,418 to 4,144 and requested bytes from 6,912,912 to 6,540,312. No case increased either count. The counter covers allocation and reallocation on the calling thread, excluding input preparation. It does not measure peak memory. The candidate passed 705 tests including the probe, with 51 ignored and 946 filtered out. It passed `cargo clippy` with default features, `search` alone, and `rl` alone.

## Method and Limits

The [Rust consumer](../../../../crates/bench/compare/settled/retained/bench.rs) repeatedly reads a fixed synthetic menu with 2, 17, 65, or 257 visited slots. Discrete search also reads 97 of 4,096 actions. Timing includes cloning owned inputs. Charged updates use transfer for the discrete tree and soft value for the other readers. The study excludes tree construction, inference, and training. It covers one shared x86-64 Linux host and makes no GPU or JAX comparison.

Each of 24 blocks starts fresh control workers A and A2 and candidate workers B and B2. They run serially on one logical CPU in all 24 orders, rotating cases by seven places per block. Two warmup calls precede 31 timed loops per worker and case. P50 and P95 are ranks 16 and 30 of the loop means. Each [paired series](../../../../crates/bench/measurements/index.md#regression-retained) stores 24 values of `sqrt((B/A) × (B2/A2))` at ten significant digits. Individual timings are omitted. Exact one-sided sign tests discard ties and use Holm correction at 5% across 104 comparisons per direction and build. The tests assume independent blocks. Host contention and reuse of the development cases limit generalization.

## Earlier Attempts

These exploratory runs informed the design. Only the final comparison has replay inputs here.

- An early shortcut skipped a final finiteness check. We dropped it despite matching the original 3,708 cases.
- Combining branch and prior collection slowed 31 of 104 comparisons against a single control and 27 against the geometric mean of two controls. Owned visits at width two took 28.3% longer. Sharing pricing while keeping that collector left nine slowdowns in both builds, five in sampled reports.
- Persistent copies of one binary sometimes disagreed substantially. We switched to fresh workers and two copies per build. Keeping the original collectors left seven repeated slowdowns. Changing visit normalization alone left nine, all outside visits. A separate count probe found none across 80 visit comparisons, but one Boltzmann control slowed 0.4%.
- Combining those changes left five repeated slowdowns at reverse KL widths 2 and 17. Reusing the reverse solver's scratch space left the charged cases described above.

## Recompute or Replay

Run from the project root with Python 3.10 or newer. The first command verifies the input checksums in the [run record](../../../../crates/bench/measurements/samples.md) (`evidence.json`) and recomputes both panels using the project's paired statistics. The second needs Linux, GNU patch, Rust with `clippy`, and locally available locked dependencies. The recorded run used Rust 1.100.1. Only the allocator safety comment changed in the archived probe. The record includes both hashes.

```sh
driver=crates/bench/compare/settled/retained/run.py
python3 -BS "$driver"
work=$(mktemp -d)
python3 -BS "$driver" --replay "$work/study"
```

Add `--prepare-only` to the second command to check the sources without compiling. The [driver](../../../../crates/bench/compare/settled/retained/run.py) reverses and reapplies only the seven-file change in scratch copies with zero fuzz, then checks the round trip byte for byte. Both copies include subsequent work outside the change, including the move of inline tests into `src/root/_prior/tests.rs`. For timing, choose an idle allowed CPU with `--cpu N` or use the lowest allowed CPU. The work directory retains both builds, probe records, and fresh ratios.
