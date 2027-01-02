# Learning Backward on Unseen Combinations

**Stop at the development screen.** One backward sweep of ridge regression improved mean return against the tuned planner in high-budget Maintenance. It missed the low-budget target in both tasks, and six Maintenance fits lost at least 0.025. Keep the defaults. We opened no confirmation panel and made no comparison with neural training speed.

## What a Single Sweep Buys

[Regression R](worker.rs) uses the existing [streaming QR solver](../../../../../../src/learning/linear.rs). At each stage it learns the observed payoff plus the maximum fitted value at the next stage. Each stage uses an already fitted continuation. This works with a log grouped by stage and action in reverse time, without an optimizer, target clock, or validation call. It does require the stage order. Changing a continuation after a fit can invalidate its targets.

[The protocol](protocol.md) assigns each of two four-period tasks a different meaning for the same grid of two external attributes and four local statuses. We withheld four complete combinations of attributes from training, tuning, and process checks. Both individual attributes had appeared at every level. Within a trajectory, the combination stays fixed. Only the scorekeeper knew the transition laws.

[Development](../../../../measurements/samples.md) (`selected.tsv`) used 24 original laws per task and exact returns on temporary exclusions to freeze a planner per task and budget. T chose among five empirical tables. C could also choose M, which fits reward and outcome masses by ridge regression. P simply pools all observed contexts at each stage, action, and status. K4 uses at least four nearest contexts when a cell is missing. P and M also work without tuning. Eight independent laws then checked the procedure. No validation or screening return changed the selection.

## Returns under Changed Dynamics

The [screen](../../../../measurements/samples.md) (`decision.tsv`) used 64 new paired fits per row. Each fit averaged exact expected return over all 16 withheld stage-zero starts. The reward range has width one. A severe decline means R minus C at or below −0.025. The approximate simultaneous intervals use 2.58 paired standard errors for four means. Two budgets share draws.

| Task | Transitions | C | R | C Return | R Minus C | Interval | Severe | Worst Difference |
| --- | ---: | --- | ---: | ---: | ---: | --- | ---: | ---: |
| Maintenance | 256 | P | 0.54992 | 0.55174 | −0.00182 | −0.00751 to +0.00388 | 6 | −0.05075 |
| Maintenance | 1,024 | K4 | 0.56825 | 0.56231 | +0.00594 | +0.00313 to +0.00874 | 0 | −0.01374 |
| Sale | 256 | M | 0.51487 | 0.51433 | +0.00055 | −0.00118 to +0.00228 | 0 | −0.01084 |
| Sale | 1,024 | K4 | 0.52295 | 0.52373 | −0.00078 | −0.00225 to +0.00069 | 0 | −0.01002 |

At 256 observations, the [full comparison](../../../../measurements/samples.md) (`matrix.tsv`) puts R below P by 0.00357 on Sale, even though it beat C by 0.00055 and T by 0.00206. At 1,024 observations on Maintenance, the lead falls to 0.00361 against P and 0.00091 against M. The change in support from six to eight observed contexts alters neighbor ties and the relative penalty strength. A development winner need not remain the strongest planner under a shift.

We required a low-budget gain of at least 0.005 exceeding two standard errors, no loss against T, P, or M there, and no reversal at the higher budget. Only the higher-budget Maintenance row met both its return and risk checks. The separate simultaneous one-sided binomial upper limits on severe fractions reach 20.81% with six events and 6.62% with zero. Even perfect observed counts would leave substantial uncertainty. These are development decisions.

## What the Mean Hides

The [worst cases](../../../../measurements/samples.md) (`cases.tsv`) show how averaging across starts can hide large losses. In Maintenance at 256 transitions, removing the single worst fit leaves a mean change of −0.00104. At its worst start, R ran a worn machine while P serviced it. R lost 0.28272 in expected return.

In Sale at 256 transitions, no fit lost 0.025 on average. Yet R lost 0.32325 at one start in law 28, context 7, status 3. This post hoc reading of the archived scores helps explain why. R estimated 0.85600 for accepting the largest offer and 0.87857 for waiting. The largest possible payout was 0.875. R used the shared upper bound of one. M estimated 0.76273 for waiting and accepted. For this example, read zero-based records 2,590 and 2,591 in the uncompressed screen output, containing M and R respectively. Use the [binary record layout](world.py) and zero-based Q indices 31 and 79 after the method byte. This case motivates testing known payoff constraints in a separate design.

R also shrinks the intercept. Even with constant labels of one, the low-budget design predicts 0.93473 to 1.00633 before clipping. The [unit tests](test_backward.py) reproduce this variation without experimental data. M keeps the current context and normalizes its fitted outcome masses. It changes several assumptions together. This comparison cannot isolate a single mechanism.

## Direct Transfer

Here we trained at the original dynamics and deployed the unchanged policies after the shift. At the small and large budgets, R minus C was −0.00348 and +0.00777 on Maintenance and +0.00516 and +0.00132 on Sale. Against P, the small-budget Sale difference was −0.00004. These descriptive results use the same law offsets and uniform draws as the refitting comparison.

The [overlap check](../../../../measurements/samples.md) (`laws.tsv`) found one repeated pair among 24 Sale development draws and one overlap with development among 64 original Sale screening laws. Each used fresh observation noise. Neither family had a repeated effective law or an overlap with development or validation after the change. Both tasks appeared in development. These results apply to new combinations, draws, and dynamics within those families.

## Computation and Storage

[Operation counts and timings](../../../../measurements/samples.md) (`costs.tsv`) cover all seven methods. Developing C evaluated 576 policies on temporary exclusions, with T sharing those evaluations. Each such exact evaluation visited 32 withheld state rows. Checking the remaining contexts and R cost extra. Deployment of any fixed policy uses one lookup per decision.

| Phase | Transition Samples | Training Reads | Fits | QR Solves | Exact Policy Lookups |
| --- | ---: | ---: | ---: | ---: | ---: |
| Development | 36,864 | 322,560 | 672 | 1,536 | 86,016 |
| Validation | 12,288 | 107,520 | 224 | 512 | 28,672 |
| Original, transfer, and refit | 262,144 | 2,293,760 | 3,584 | 8,192 | 1,032,192 |
| Total | 311,296 | 2,723,840 | 4,480 | 10,240 | 1,146,880 |

We counted each transition once across nested budgets and all methods. The two dynamics cost separate observations even with shared random numbers. Each fit reads its entire budget, computes 384 scores, and stores 192 decisions. Transfer reuses the original fit. Screening time per fit below averages 256 fits per method and budget across both tasks and training laws. We rotated the starting method and summed preparation, scoring, and policy extraction clocks. These microseconds exclude input generation, serialization, and exact evaluation. P repeatedly sums the same pooled cells across contexts, which a specialized implementation could avoid.

| Observations | R | K1 | K2 | K4 | P | S | M |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 23.06 | 6.52 | 7.10 | 8.20 | 20.70 | 24.15 | 42.82 |
| 1,024 | 76.90 | 10.66 | 11.28 | 12.53 | 24.57 | 29.13 | 134.54 |

Every output policy takes 192 bytes. Working arrays for scores and next values take 3,072 and 480 bytes. Each empirical block uses 1,152 bytes of counts and rewards. During screening R and M use 512 bytes for the triangular factor in full storage, 64 or 384 bytes for coefficients, and 2,304 or 3,584 bytes for [QR panels](../../../../../../src/learning/linear/_factor/curvature.rs), respectively. These element counts exclude stack temporaries, container overhead, and the shared input and output buffers. The collector holds the whole phase log and outputs for verification.

One low-priority thread on a shared Linux [HW4](../../../../measurements/hardware.md) took 14.18 seconds after setup and compilation, including 13.68 seconds of numerical and policy checks. Parent and worker processes used 14.06 CPU seconds. The native worker subprocesses took 0.163 seconds of wall time including pipes, about 27,500 fits per second for this mixed workload. These are descriptive measurements. The archive includes architecture, toolchain, flags, CPU and wall clocks, and synchronization details.

## Reproduce or Check

We used Rust 1.101.0 with the learning feature alone and Python 3.15.3. Use the measured [source inventory](source.sha256), including the matching library description. The [commitment](commitment.sha256) binds three [released roots](../../../../measurements/samples.md) (`seeds.tsv`) without an external timestamp. Run the small tests from the project root without archives.

```sh
f=crates/bench/compare/compute/history/backward
python3 -BS "$f/test_backward.py"
```

To collect fresh records from scratch on Linux, use a matching Rust compiler and standard-library Python 3.11 or later.

```sh
mkdir -p archives/lab
d=$(mktemp -d "$PWD/archives/lab/backward-repeat.XXXXXXXX")
python3 -BS "$f/run.py" --records "$d/new"
python3 -BS "$f/review.py" --records "$d/new" --retrained
```

To review the original eight files, set `r` to the restored records directory.

```sh
python3 -BS "$f/review.py" --records "$r"
```

The [reviewer](review.py) checks [archive hashes](records.sha256) and the full [payload](../../../../measurements/samples.md) (`payload.tsv`) excluding clocks. Retraining permits different timings and compressed bytes. The [audit](audit.py) uses rational elimination on the design matrix, predicts signed masses for full successor states, and recomputes the decisions. Its largest absolute difference from Rust across 1,720,320 scores was below 1.0e−15. All 860,160 decisions agreed. The audit shares the sample generator and expected-return evaluator with collection. Separate tests compare the sampler with integer transition masses. Python 3.12.12 also reproduced the archive tables in 9.2 seconds.
