# The Cost of a Few More Fixed Visits

The protected allocator improved on 32 fixed visits per contract menu. **Only one of six registered tests passed.** The allocator beat 38 visits on time. Both fixed policies had lower observed mean regret. Both took longer. No conclusion about equal elapsed time follows. Keep the allocator experimental.

| Policy | Mean Regret | Model Rows per Pool | Mean Microseconds per Pool |
| --- | ---: | ---: | ---: |
| Fixed 32 | 0.110022 | 264 | 184.00 |
| Protected | 0.107763 | 264 | 209.57 |
| Fixed 36 | 0.106843 | 296 | 213.14 |
| Fixed 38 | 0.106843 | 312 | 225.70 |

## Three Reasons the Claim Failed

1. **Average quality.** Protection reduced mean regret by 0.002258 relative to 32 visits. Against each larger budget it raised regret by 0.000920 instead. The corrected lower bound on that reduction was −0.001599. The registered tests asked only whether protection helped.
2. **Severe regressions.** In 848 of 16,384 pools a protected decision lost more than 0.5 against the larger budgets. The observed 5.18% exceeded 5%, as did the simultaneous upper bound of 5.605%. At most 752 pools could pass. In blind panel B, pool 6,924, menu 3, protection chose offer 14 for an expected 6.171. Both controls chose offer 19 for 8.442.
3. **Time.** Protection was 3.58 microseconds faster than 36 visits and 16.13 faster than 38. That put it outside the intended interval. The corrected lower bounds on the two signed time gaps were −3.73 and 15.84 microseconds. The signs held at lag sixteen. Shared fitting averaged 3,879 microseconds, so the comparison concerns incremental search costs.

At the same number of visits, protection cost an extra 25.57 microseconds per pool, or 13.9%. Against 36 visits it was faster on 10,319 of 16,384 pools. The medians were 209.441 and 210.681 microseconds. These are descriptive comparisons.

## Which Choices Changed

A [post hoc check](diagnose.py) found that 36 and 38 visits made identical decisions on all 131,072 menus. These quality comparisons are completely dependent. We retained all six tests and the original correction. The worker ran both searches separately, recording 4,849,664 and 5,111,808 model rows respectively. Only three pairs of batch durations were exactly equal.

Moving from 32 to 36 visits changed 7,153 choices. In every change the previous winner had more successes in the critic fit and exactly as many fewer in the transition fit. The differences were one success on 6,471 menus, two on 639, three on 40, and four on three. Each fit had sixteen observations per offer.

Two candidates share visits evenly. Because each offer leads to a single-action chain, the implied depths are 16, 18, and 19. We infer depth from the model and measured visits. The records contain no separate depth field. The critic's weight in the backed-up value crosses one half, falling from 0.509 to 0.472 and then 0.455. In these cases the change reversed the ordering of the backed-up values. Final selection also depends on the prior and residual scale. This explanation concerns discrete fits on one generator.

## What the Worker Measures

The policies share each fitted model and use the same two candidates, priors, and interior rule. The protected allocator reuses the [recorded predictor](../../../../measurements/samples.md) (`../benefit/coefficients.tsv`) and [exact schedule](../floor/main.rs). It gives each menu 16, 32, or 64 visits, with 256 visits across eight menus. The other policies give every menu the same number. The earlier timing difference included both scheduling and deeper trees. The [protocol](protocol.md) specifies why we chose the nearby fixed budgets before measuring them.

The [cost table](../../../../measurements/samples.md) (`costs.tsv`) gives mean and median microseconds per eight-menu search. Each batch includes scheduling, setup, one initial prediction per menu, recurrent evaluations, and recommendations. It excludes fitting, truth evaluation, and writing. The four policies together made 524,288 decisions, 18,087,936 visits, and 18,612,224 model calls. Count the shared columns once for 201,326,592 Bernoulli draws. Timing covers one continuous synchronous run on one pinned [HW1](../../../../measurements/hardware.md) core. Compression followed collection. The rotation balances all positions and ordered predecessors within pools. Correlation across pools and longer hardware drift can remain.

Training the controller was a separate cost. The [earlier development run](../../../../measurements/samples.md) (`../benefit/costs.tsv`) used 512 contract menus, 786,432 fitting observations, and 687,016 model rows including all diagnostics. The four search levels that supplied labels for this specific controller used 59,392 of those rows. Three regressions supplied 21 double-precision coefficients. The earlier work did not separately time fitting these regressions. We reused the coefficients unchanged.

## Read the Evidence

- The [paired comparisons](../../../../measurements/samples.md) (`paired.tsv`) count wins, losses, and the worst loss for protected decisions relative to each fixed policy. Positive `reduction` means less regret for protection. The intervals there are marginal 95% normal intervals. Severe losses and large gains require a difference greater than 0.5 in magnitude. Each pool can contain both. `faster` counts batches where protection took less time.
- The [registered bounds](../../../../measurements/samples.md) (`tests.tsv`) use one-sided Bonferroni correction for six tests. `lcb` is the lower bound on mean regret reduction. `upper` bounds the probability of any severe loss among eight decisions relative to the named control. The time gap is protected minus 36 visits or 38 visits minus protected. Both lower time bounds must be positive. A zero in `adj_time_p` reflects numerical underflow. Both panels must also have the expected point directions. Only the pooled tests determine significance.
- The primary timing interval uses consecutive blocks of sixteen pools and Bartlett weights through lag four. `lag0_us` and `lag16_us` give alternative lower bounds. Disagreement at lag sixteen indicates timing instability. Regret measures a decision followed by optimal continuation on this generator. These results cannot establish optimality at equal elapsed time, performance at 37 visits, or absolute safety.

## Reproduce

Use Python 3.11 or later and start at the root of the [registered source copy](../../../../measurements/README.md). The [registration](../../../../measurements/samples.md) (`registration.json`) binds the [revealed salts](../../../../measurements/samples.md) (`seeds.json`), source fingerprint, and measured binary digest. It records the prior draft digest. Before collection, review expanded checking to all fitted inputs and added automatic verdict and block-length checks. The original budgets, thresholds, worker, and salt commitments stayed fixed. The build extracts the unchanged regression and scheduling functions from the earlier source. It verifies that file before compiling.

```sh
study=crates/bench/compare/compute/width/clock
mkdir -p archives/lab
work=$(mktemp -d archives/lab/clock.XXXXXXXX)
python3 -BS "$study/test_clock.py"
python3 -BS "$study/build.py" --work "$work" --check
python3 -BS "$study/build.py" --work "$work"
python3 -BS "$study/review.py" --jobs > "$work/jobs.tsv"
"$work/clock-run" < "$work/jobs.tsv" > "$work/panels.tsv"
gzip -n -5 "$work/panels.tsv"
python3 -BS "$study/review.py" --fresh "$work/panels.tsv.gz"
```

The tests need no archive. Building needs the locked Rust libraries in the local Cargo cache. Collection used Rust 1.101.0, release libraries, and `rustc -O`. The `--arm` build links `clock-arm` with Zig 0.17.1 for AArch64 Linux with glibc 2.31. No target-specific compiler flags were set. The build clears `RUSTFLAGS` and `CARGO_ENCODED_RUSTFLAGS`. Fresh measurements check the [decision digest](decisions.sha256), counts, and all quality measures while allowing clocks and timing conclusions to change.

For the historical audit, set `records` to the restored directory containing `panels.tsv.gz`. The first command checks the [original digest](records.sha256), all 201 million fitting draws, and every entry including clocks. The second reproduces the post hoc switch counts.

```sh
python3 -BS "$study/review.py" --records "$records"
python3 -BS "$study/diagnose.py" --records "$records"
```

The [independent action calculation](decision.py) reconstructs every transition and critic sample, enumerates all 589 feasible schedules, and checks every played action. With two candidates and an even number of visits, both branches reach depth `d` equal to half that number. Choosing an offer pays zero on the first step. Each later step pays the fitted amount `r`, giving a discounted value of `0.9 r / (1 - 0.9) = 9 r`. With initial forecast `q`, the mean after search is `c q + (1 - c) 9 r`, where `c = (1 - 0.9^d) / (0.1 d)`. The reader reconstructs the residual scale and stored prior ordering before comparing the two scores.
