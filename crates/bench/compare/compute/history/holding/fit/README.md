# Learning on a Lake with Self Transitions

**Stop at development.** Solving for the best continuation on a return to the same state reduced the [number of synchronous sweeps](../README.md) in the exact lake model. Its restored one-step target G failed both [learning screens](../../../../../measurements/samples.md) (`decision.tsv`). At eight outcomes per action it suffered large losses. At 64 outcomes ordinary learning with fewer updates produced identical decisions. Keep the current defaults and the independent screen key closed.

## Decisions

Use the same eight histories at both sample sizes. Every history has 44 legal state and action pairs. Each short bank contains the first eight outcomes in each row of the larger one. Policies earn the expected discounted return from reset under the true law. The [uniform policy earns 0.01236](../../../../../measurements/samples.md) (`opportunity.tsv`) and the optimum earns 0.54203. P solves the empirical model directly. Both sizes left P more than one percent of that difference in mean regret, so both qualified for fitting.

The [selected policies](../../../../../measurements/samples.md) (`policies.tsv`) give these mean returns. G uses one 32-unit hidden layer, rate 0.016 and the last weights throughout. F selects a conventional method at the same length. F+ may shorten or lengthen both runs by one fixed factor. Ft selects separately at each stop. D2 backs up the empirical model twice per update. S learns its solved action values. The [protocol](protocol.md) specifies the controls and costs.

| Outcomes | Updates | P | G | F | F+ | Ft | D2 | S |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 192 | .29914 | .34576 | .31609 | .32605 | .33898 | .32541 | .29914 |
| 8 | 768 | .29914 | .28323 | .29914 | .35264 | .36259 | .32726 | .29914 |
| 64 | 192 | .52232 | .52986 | .52232 | .52986 | .52986 | .52232 | .52232 |
| 64 | 768 | .52232 | .52232 | .52232 | .52232 | .52232 | .52232 | .52232 |

The [paired table](../../../../../measurements/samples.md) (`paired.tsv`) divides differences by optimal minus uniform return. With eight outcomes G gained .03722 against F+ early and lost .13103 late. F+ used individual Huber gradients and nine-point parameter averaging at 1.5 times the updates. Six of eight histories lost at least .05 on one or more of the fourteen primary comparisons. Each history counts once. At 64 outcomes the severe count was zero. F+ used grouped one-step targets D with 144 and 576 updates. Its complete policies matched G on all 16 paired readouts. The early gain of .01424 against P came from a single history.

The same development returns determined admission, [selection](../../../../../measurements/samples.md) (`selection.tsv`), and the comparisons. Reusing them can favor G over P, which had no tuning, or favor F and F+ with 24 and 96 choices over the six for G. When each history was excluded from selecting G, its mean early gain against P fell from .08802 to .00093 at eight outcomes and from .01424 to zero at 64. The selections overlap and share the same admission test. Treat the standard errors as descriptive. No independent validation or blind tests ran.

## One Missed Hazard

The [retrospective check](failure.py) finds the worst early loss to F+ at eight outcomes. On history 4 only square 4 differs. Both indices start at zero. A right action can go up, down, or into a hole on the right. The eight samples missed the hole every time. G scored right above left by .00257 and agreed with empirical planning on the entire policy. F+ favored left by .00266. Changing just this action changes the true return from .12528 to .48169. The scaled loss is .67289. This explains one decision reversal. It gives no estimate of how often sampling hides a hazard.

## Cost

[Median standalone costs](../../../../../measurements/samples.md) (`costs.tsv`) include bank construction, fitting or solving, any requested average, projection, and queries at all 11 live states. Timings are for the standalone Rust reference in double precision. They do not measure Burn. Component medians need not sum to the median total. P uses microseconds here. All other columns with times use milliseconds.

| Outcomes | P | G Short | G Long | F+ Short | F+ Long |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 7.24 | 2.42 | 9.51 | 3.64 | 14.18 |
| 64 | 9.18 | 2.42 | 9.49 | 1.80 | 7.10 |

G cost [263 to 1,314 times as much as P](../../../../../measurements/samples.md) (`direct.tsv`). All [extra update checks](../../../../../measurements/samples.md) (`allowance.tsv`) passed. This establishes a work allowance only. Input generation, serialization, grid scheduling, label checks, and selection are separate. Each fixed bank uses bounded memory for this finite support. A fitted model has 676 double precision parameters or 5,408 bytes. Adam keeps two additional vectors. One requested running mean adds one vector. The research worker allocates space for eight possible means. A delayed or solved cache needs 44 scores. P can answer with 11 action IDs alone.

The [research ledger](../../../../../measurements/samples.md) (`ledger.tsv`) covers 384 fits, 368,640 updates, and 3,840 exported neural policies. The 22,528 distinct outcomes give 25,344 observations across the nested banks, processed once in each phase. The logical count of individual Huber residuals includes outcome multiplicity. Only distinct outcomes require arithmetic. Across all settings at eight outcomes, I clipped 41,207 of 9,732,096 residuals and G clipped three of 811,008. D clipped none. At 64 outcomes I clipped 6,748 of 77,856,768 and G clipped none. D and I often give similar decisions. Diagnostics are included in the timed updates.

On one [HW1](../../../../../measurements/hardware.md) core the full run used 30.681 s elapsed and 30.679 s of CPU time. The [fit child](../../../../../measurements/samples.md) (`resources.tsv`) used 4.541 s elapsed. The 25.737 s spent checking fits includes independent Python trajectories at rate .004 on history zero. All [160 checked readouts](../../../../../measurements/samples.md) (`witness.tsv`) matched exactly. The verifier recomputed every exported action and evaluated every policy under the true law. The child memory field is the high water mark across completed children so far. Never add the two readings. A separate archive check took 26.155 s elapsed on that core.

## Reproduction

Ordinary synthetic tests require no records. The [source manifest](source.sha256) and [lock](../../../../../measurements/samples.md) (`lock.tsv`) bind the development protocol and worker. The [screen commitment](reserve.sha256) contains only a digest. No key is needed here.

```sh
g=crates/bench/compare/compute/history/holding/fit
mkdir -p archives/lab
w=$(mktemp -d "$PWD/archives/lab/holding-repeat.XXXXXXXX")
python3 -BS "$g/test_fit.py"
rustc --edition=2024 --test -Dwarnings "$g/worker.rs" -o "$w/check"
"$w/check" --test-threads=1
```

For an independent fresh fit, continue without any archived observations. The original run used Rust 1.101.0 and Python 3.14.4. [Exact fingerprints](observations.sha256) may detect differences in arithmetic across compilers and systems. New timing decisions are printed separately.

```sh
rustc --edition=2024 -O -Ccodegen-units=1 -Dwarnings "$g/worker.rs" -o "$w/worker"
python3 -BS "$g/review.py" --worker "$w/worker" --records "$w/fresh" --retrained
```

To verify the original observations, use the restored measurement tree. Python 3.11 or later suffices. The full check requires the four [archived files](records.sha256). Run the failure example after that check. It reads the selected methods from the original run and has no part in selection.

```sh
g=crates/bench/compare/compute/history/holding/fit
python3 -BS "$g/review.py" --records "$g/records" | diff -u "$g/decision.tsv" -
python3 -BS "$g/failure.py" --records "$g/records"
```
