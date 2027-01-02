# Can Two Gradients Choose a Step?

**Stop after development and retain the defaults.** Shrinking a step when two independent gradients disagreed raised mean return against the full step in all four settings. On Dispatch eight of 24 histories lost at least 0.025 against that control. The shrinkage rule lost mean return to the tuned Adam model at both stops on both tasks. Only one of four [required comparisons](../../../../measurements/samples.md) (`decision.tsv`) passed. We ran no validation or blind panel.

## Policies on New Positions

Each row reports exact mean discounted return over 24 unobserved starts and 24 fresh histories for a known task law. A history includes all states, actions, transitions, methods, and both stop dates. The second stop extends the first. [Detailed results](../../../../measurements/samples.md) (`policies.tsv`) also cover training starts, action regret, optimal hits, pair agreement, and gap errors.

| Task | Steps | S | U | F | A | P |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dispatch | 48 | 0.77236 | 0.74716 | 0.78087 | 0.77836 | 0.78588 |
| Dispatch | 192 | 0.75709 | 0.75618 | 0.77512 | 0.79471 | 0.79748 |
| Reserve | 48 | 0.28419 | 0.27706 | 0.28558 | 0.28574 | 0.29589 |
| Reserve | 192 | 0.28928 | 0.28127 | 0.29208 | 0.29477 | 0.30114 |

S divides the positive part of the two gradients' inner product by the mean squared directional derivative of the predictions. U uses the squared norm of the pooled gradient as numerator. The two approaches accumulate derivatives in different floating-point orders. F applies a [fixed multiplier](../../../../measurements/samples.md) (`calibration.tsv`) of 0.2763 or 0.2888 to U. It had higher mean return than S in all four rows. P interpolates an empirical transition table between ordered positions and solves the resulting model. It uses structure unavailable to a generic learner.

A is the [grid winner](../../../../measurements/samples.md) (`selection.tsv`) on 12 separate histories with independent selection labels. Both winners use unit Huber, a 0.016 learning rate, and a uniform mean of all post-update weights. The target period is 14 on Dispatch and one on Reserve. The period-one square loss with a tuned rate and the last weights gives a narrower comparison. Against that control S gained 0.00391 on Reserve across the two stops and lost 0.01339 on Dispatch.

The [screen](../../../../measurements/samples.md) (`screen.tsv`) averages the two paired changes within each history. Counts below cover the union of severe losses across both stops. The limit was two. Only the comparisons of S against U and A count toward the [protocol](protocol.md) decision.

| Task | Control | Mean Change | Paired SE | Severe | Worst Change |
| --- | --- | ---: | ---: | ---: | ---: |
| Dispatch | U | +0.01306 | 0.00569 | 8 | −0.07308 |
| Dispatch | A | −0.02181 | 0.00435 | 16 | −0.13430 |
| Reserve | U | +0.00757 | 0.00242 | 0 | −0.02082 |
| Reserve | A | −0.00352 | 0.00161 | 2 | −0.03724 |

S skipped 1,542 of 4,608 updates on Dispatch and 1,497 on Reserve. No [curvature](../../../../measurements/samples.md) (`signals.tsv`) was zero. U reached a step size of 13.07 on Dispatch. For the first history of each task and panel we found no pooled loss increase above 1e−12 on the current labels across 1,920 S, U, and F updates. This local check cannot establish that the next labels or final actions improved. The [offline tests](tests.rs) include a skewed distribution where the expected update moves away from the optimum and a nonlinear step that increases loss.

## A Follow-up on Uniform Averaging

We chose this question **after seeing the screen**. UM averages every post-update parameter vector of U. The [follow-up calculation](readout.py) makes 20 comparisons with the stored readouts without fitting new models. The table below shows eight against A with training times in milliseconds and differences computed as UM minus A. Both Adam winners already used the same averaging window. No test adjusts for this choice or for multiple comparisons. The two tasks give no estimate of success on a new task.

| Task | UM Steps | A Steps | Difference | Paired SE | Losses | Severe | UM Time | A Time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dispatch | 48 | 48 | +0.00838 | 0.00230 | 5 | 0 | 0.591 | 0.511 |
| Dispatch | 192 | 192 | +0.00090 | 0.00133 | 11 | 0 | 2.158 | 1.897 |
| Reserve | 48 | 48 | +0.00417 | 0.00158 | 8 | 0 | 0.572 | 0.499 |
| Reserve | 192 | 192 | +0.00369 | 0.00105 | 8 | 0 | 2.163 | 1.844 |
| Dispatch | 36 | 48 | +0.00417 | 0.00289 | 8 | 1 | 0.449 | 0.511 |
| Dispatch | 156 | 192 | +0.00031 | 0.00136 | 12 | 0 | 1.786 | 1.897 |
| Reserve | 36 | 48 | +0.00153 | 0.00166 | 10 | 0 | 0.434 | 0.499 |
| Reserve | 156 | 192 | +0.00200 | 0.00093 | 10 | 0 | 1.772 | 1.844 |

At equal samples the mean gains across stops were 0.00464 and 0.00393. Against P the changes were −0.00051 and −0.00433, with one severe loss per task. The last four rows reuse the [development time budgets](../../../../measurements/samples.md) (`windows.tsv`). Counting the extra work of the parameter mean left the same 12-step boundaries. Actual screening medians differed. The worst Dispatch loss against A at the shorter time budget was 0.04087. The severe unions against A were one of 24 and zero of 24 at these budgets. Zero in 24 still permits a one-sided 95% binomial upper limit of 11.7% for a fixed comparison.

UM needs a test with fresh histories and no duplicate observations. For a single scalar linear prediction θx and a nonzero x, U sets θ to y/x. This is a [projection onto one row](https://arxiv.org/abs/2411.19877). Sampling x uniformly from 0.5 and 1 with y = 0.5 makes the long-run mean 0.75. The population least-squares coefficient is 0.6. At x = 1, UM favors this action over a known payment of 0.65 and loses 0.15. Sampling probabilities matter even with an exact linear step.

## Costs and Limits

S, U, and F each use one online model and one directional derivative. S takes two backward passes where U needs one. [Training medians](../../../../measurements/samples.md) (`costs.tsv`) include sampling, shared initialization, update checks, and any required mean. Short timers and S's extra gradient norm calculation contribute overhead. At 192 steps S took 2.834 and 2.810 ms, versus 2.142 and 2.148 ms for U. Under the shorter S prefixes of 24 and 120 updates, S still lost to A across both [time comparisons](../../../../measurements/samples.md) (`contrasts.tsv`) on both tasks.

A deployed MLP has 227 f64 parameters. UM requires 1,816 bytes for running sums plus a count in addition to its online weights. Adam's two moments take 3,632 bytes. The delayed control caches 90 f64 target values in this fixed design. These figures exclude temporary gradients, saved activations, and the research tape. The harness also computes diagnostic means. The [Burn learner](../../../../../burn/src/dqn.rs) keeps Adam moments when changing rate. Replacing only the rate cannot reproduce U.

The 32 Adam options per task shared 16 physical fits per development history and 103,680 extra selection draws per task. S and U have no selection budget. The [resource table](../../../../measurements/samples.md) (`resources.tsv`) records 816 physical fits, 2,488,320 distinct training draws, and 207,360 extra selection draws. Each inference clock covers 54 states. The Python table reference spent 0.227 seconds counting and 0.020 solving across all histories and both stops. It has no separate single-policy Rust timing. The empty P time in the follow-up reflects that limit. Child memory gives the highest child peak so far in the parent process, in KiB. Do not sum those values.

On one AArch64 CPU the four worker calls took 1.532 seconds. The full collection including the scalar replay and compression took 18.444 seconds. A separate archive check took 16.359 seconds. [Independent reconstruction](../../../../measurements/samples.md) (`witness.tsv`) matched the recorded scores for every checked configuration and all checked step statistics exactly. It covers the first history in each task and panel. The draw checks cover all histories using a rolling checksum of reward bits and next states. The archive has separate SHA-256 hashes.

## Reproduction

Ordinary tests need no records. The run used Rust 1.101.0 with Zig 0.17.1 for linking to AArch64 Linux, and Python 3.14.4. The reviewer uses the Python standard library. For the complete check, restore the ten [archive files](records.sha256) under `records/` in the [measured source tree](../../../../measurements/README.md). Missing files fail the review. The later readout script stands outside the [original lock](../../../../measurements/samples.md) (`lock.tsv`).

```sh
set -euo pipefail
g=crates/bench/compare/compute/history/slope
mkdir -p archives/lab
w=$(mktemp -d "$PWD/archives/lab/slope-repeat.XXXXXXXX")
rustc --edition=2024 --test -Dwarnings "$g/worker.rs" -o "$w/check"
"$w/check"
python3 -BS "$g/test_slope.py"
python3 -BS "$g/review.py" --records "$g/records"
python3 -BS "$g/readout.py" --records "$g/records"
```

To fit without archives, keep the original [source files](source.sha256), seed openings, and summary tables. The following commands use the same `g` and `w`. Fresh fits reuse the original prefix dates. They must match the deterministic observation hashes and results. The executable, timings, and compressed bytes may differ. Floating-point differences can fail the strict check.

```sh
rustc --edition=2024 -O -Ccodegen-units=1 -Dwarnings "$g/worker.rs" -o "$w/worker"
python3 -BS "$g/review.py" --worker "$w/worker" --records "$w/fresh" --retrained
```
