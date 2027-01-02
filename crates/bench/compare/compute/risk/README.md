# More Simulations Left Less Evidence for the Shared Model

**Keep the defaults.** At the same number of primitive calls, the uncertainty rule lost return and completion to a fixed probe allocation in three of four comparisons. The fourth showed no clear advantage. The rule spent most calls on UCT. The shared model saw only the first command in each accepted simulation. A [separate experiment](reuse/README.md) tests whether using later observations closes the gap.

## Two Ways to Get Stuck

The [historical audit](../../../measurements/samples.md) (`prior.tsv`) reconstructed the old restrictions from four archived panels. All 144 losses of Variation at intermediate motion probabilities used 96 calls and replaced Left with Up at reset. Left cannot fall immediately there. Up can slip right. Each switch had one observed clean exit and no recorded fall on Left. Across the losses, mean return across starts fell by 7.925 and the chance of a fall from reset rose by 24.52 percentage points.

All 76 severe outcomes retained by Fall used Down at reset with 70% intended motion. Down always returns to reset and falls with probability 0.15 each step. Its expected 64-step return is `−64 − 99 × 64 × 0.15 = −1014.4`. In 67 cases, the observations missed that hazard despite a unique clean alternative. In the other nine cases the system had seen a fall. Six lacked any observed clean exit and three had two. The rule needed exactly one.

## Blind Comparisons

The [protocol](protocol.md) fixed two tasks, four continuous bands of noise, and two caps. Each paired comparison averages two bands within each of 768 independent draws from two panels. The fixed controls went through [development and validation](../../../measurements/samples.md) (`selection.tsv`) before the blind panels. All rows below use Joint and report Uncertain minus the fixed return winner. Brackets give two-sided normal intervals with 95% family coverage across eight contrasts. Completion changes use percentage points.

| Task | Calls per State | Fixed Probe Share | Reset Return Change | Completion Change |
|---|---:|---:|---:|---:|
| CliffWalking | 96 | 75% | −24.57 [−27.29, −21.85] | −5.80 [−6.40, −5.20] |
| CliffWalking | 768 | 75% | −11.55 [−12.77, −10.32] | −3.94 [−4.36, −3.52] |
| Bridge | 96 | 75% | −55.31 [−59.58, −51.05] | −11.09 [−12.06, −10.13] |
| Bridge | 768 | 25% | −0.121 [−0.250, +0.009] | −0.0043 [−0.0109, +0.0022] |

The [paired bootstrap](../../../measurements/samples.md) (`primary.tsv`) agreed on the first three comparisons. Both bootstrap intervals were negative for Bridge at 768 calls, where both normal intervals crossed zero. No primary pair passed both tests. A band can pass its descriptive veto with identical results, as in the rare failures on Bridge at 96 calls.

On the noisy cliff at 96 calls, Guard retained 12 severe outcomes, Fall retained two, and Variation retained none. All three completed about 0.9% of episodes from reset. The shared model with 75% uniform probes completed 86.7% with either terminal preference. Joint added a planning bonus of 64 for reaching the goal. All reported returns exclude that bonus. The similar scores of Plain and Joint give little reason to credit the bonus for this difference.

Uncertain lost 731 of the 768 paired reset returns on this noisy band. Its worst loss was 312.51 at draw 2152. Its bottom 5% mean fell to −203.65 from −72.26. Across all bands, neither of the two primary policies crossed the severe threshold. The threshold of −1,000 cannot detect severe outcomes on Bridge. Each fall requires at least 16 steps from reset, so the lowest possible return is −460. The follow-up uses −200 there.

## Cost and Scope

Each CliffWalking policy paid 4,736 or 29,600 calls including calibration. Bridge paid 2,160 or 14,256. Matching random streams and allocations allowed the collector to share actual work. Each study used 550,533,120 distinct primitive calls. Budgets include discarded samples. At 96 calls on Bridge with delayed falls, Uncertain spent 12.76 calls per state on independent probes, compared with 68.22 for the fixed winner. It observed 0.685 late falls per state across direct skills and accepted first commands, compared with 3.447. The discarded suffix consumed another 13.03 calls versus 9.58. The probability of a fall rose from 13.72% to 59.24%.

The heuristic excludes calibration from its allocation scores. After one 24-step simulation, an unobserved primitive scores about 32, a possible 18-step skill about 7.5, and another simulation about 14.3. This favors short probes. The posterior changes the immediate penalty but keeps empirical successor frequencies. A skill with no observed falls can still receive full credit for reaching the goal while paying a small penalty. Neither uncertainty estimates nor finite clean samples guarantee safety.

The measurements used [HW4](../../../measurements/hardware.md) on `x86-64` Linux, Rust `1.101.0`, and Python `3.15.3`. The [collector](sample.py) invokes `rustc` with the search feature, edition 2024, optimization level 3, and one code generation unit. Each search runs serially. Compression and unrelated CPU work could contend. The four timing files record elapsed nanoseconds for each allocation and the paired Plain and Joint backups. The last row records calibration and exact evaluation. Across 7,680 cases, mean collection cost ranged from 0.519 to 1.078 ms per allocation. The two backups together added 0.115 to 0.147 ms. These totals exclude output and compression.

## Reading and Replaying the Records

The offline Rust control compared four pilot IDs starting at 10000 with seed 999. The complete 291,768-byte policy and ledger stream matched on the original CPU and on [HW1](../../../measurements/hardware.md). The latter used the same Rust compiler with target `aarch64-unknown-linux-gnu` and Zig `0.17.1` as the linker. The SHA-256 digest was `481aa64cae93b39c5b10e09055cb311350bab5cc1cee4f519be886c01b58dd34`. This check covered 768 policies outside the study.

The [matrix](../../../measurements/samples.md) (`matrix.tsv`) lists all policies by band, panel, and budget. Suffixes `0`, `25`, `50`, and `75` identify uniform shares, `a` identifies Adaptive, and `u` identifies Uncertain. The `local` family uses posterior selection. The [ledger](../../../measurements/samples.md) (`costs.tsv`) reports mean calls per root, including calibration under `setup`. The [registration](../../../measurements/samples.md) (`registration.tsv`) and [replay fingerprint](../../../measurements/samples.md) (`sources.tsv`) differ only in two documentation strings in `design.py`. Both versions reproduced the tables. Seed commitments were local. The [revealed seeds](../../../measurements/samples.md) (`seeds.tsv`) permit replay without the archives.

Run from the repository root. Set `records` to the risk records directory and `filters` to the historical archive directory containing the two earlier panels and `gap/`. The ordinary tests need only Python 3.11 or later. The small Rust controls and the full check also need Rust 1.91 or later. The full check independently propagates outcome probabilities. It checks the SHA-256 digests of uncompressed CSV streams. This first batch stores policies and ledgers. The follow-up also reconstructs decisions from the evidence.

```sh
set -e -o pipefail
d=crates/bench/compare/compute/risk
python3 -BS "$d/test_review.py"
python3 -BS "$d/smoke.py"
python3 -BS "$d/prior.py" --records "$filters" | diff -u "$d/prior.tsv" -
python3 -BS "$d/review.py" --records "$records" --forward
```

To collect fresh copies and verify them separately, use a new directory.

```sh
work=$(mktemp -d)
python3 -BS "$d/sample.py" --records "$work/risk"
python3 -BS "$d/review.py" --records "$work/risk" --forward
```
