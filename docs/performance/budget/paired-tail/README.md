# When a Fixed Validation Sample Settles Early

**Bounding unfinished returns saved simulator calls. It still accepted 186 harmful changes on the grids.** Keep the method experimental. The bound certifies the decision that a particular sample would give. A fresh sample can still prefer a policy with lower expected return.

Following the [chance study](../chance-cross/README.md), we froze the eight-visit (S) and 128-visit (L) policies on 1,536 new fits. On disagreements we compared 16 fresh paired trajectories under the true dynamics. Bounded spends at most 2,560 simulator calls per fit and switches to L only if its sampled advantage stays positive under every possible continuation. See the [fixed protocol](protocol.md).

## Policy Outcomes

J is mean discounted return under the exact transition law. All contrasts use 256 paired fits per row, including ties. Losses count accepted changes that hurt S. Misses count rejected changes that would have helped S.

| Task | Panel | J for S | J for L | J for Bounded | Bounded − S ± SE | Switches | Losses | Misses |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Lake | 9730 | 0.052953 | 0.050974 | 0.052899 | −0.000054 ± 0.000288 | 56 | 29 | 21 |
| Lake | 9731 | 0.054456 | 0.051528 | 0.053993 | −0.000463 ± 0.000351 | 60 | 34 | 16 |
| Cliff | 9730 | −9.957822 | −9.968207 | −9.960616 | −0.002793 ± 0.000361 | 71 | 68 | 8 |
| Cliff | 9731 | −9.958259 | −10.076125 | −9.959968 | −0.001709 ± 0.000265 | 61 | 55 | 8 |
| Contracts | 9730 | 7.850369 | 7.819404 | 7.904065 | +0.053697 ± 0.017141 | 15 | 0 | 0 |
| Contracts | 9731 | 7.879019 | 7.904832 | 7.942332 | +0.063313 ± 0.017033 | 20 | 0 | 0 |

**Point** used the same paid prefix and replaced unfinished tails with zero. It chose exactly as **Full** did after finishing every pair, even on all 28 unsettled Cliff fits. On those fits Bounded kept S. That prevented eight harmful switches in panel 9730 and four in 9731, improving on Point by +0.000249 ± 0.000094 and +0.000093 ± 0.000058. It changed no other decisions. This gain comes from abstaining at the cap.

On **Cliff 9730073** the entire interval after 2,450 calls was positive, from +0.00910 to +0.00962. Full gave +0.00945, but switching reduced J by 0.02966. The estimation error persisted after completing every tail. In the other direction, **Cliff 9731209** accounted for 27.55 of the loss in summed return from playing L. All four validation methods caught that outlier.

On Contracts, two complete pairs already chose the better of S and L on every disagreement in these panels. Both policies face the same uniform draw at each payment, so the higher rate always pays at least as much. On the grids a shared slip can favor either policy. This difference limits what the Contracts result predicts about other tasks.

## Simulator Work

647 fits had identical policies and skipped validation. Of the remaining 889, 743 settled early while 118 settled at completion. All 861 settled decisions agreed with Full. The last column below credits only calls saved by **settled** comparisons as a share of Full. Calls are per fit, including zeros.

| Task | Panel | Two | Bounded or Point | Full | Saved by Settling Early |
|---|---:|---:|---:|---:|---:|
| Lake | 9730 | 44.3 | 334.9 | 363.2 | 7.8% |
| Lake | 9731 | 48.9 | 333.0 | 370.8 | 10.2% |
| Cliff | 9730 | 304.2 | 2291.5 | 2483.0 | 6.2% |
| Cliff | 9731 | 316.7 | 2309.9 | 2518.1 | 6.9% |
| Contracts | 9730 | 376.0 | 244.0 | 3008.0 | 91.9% |
| Contracts | 9731 | 280.0 | 204.0 | 2240.0 | 90.9% |

Bounded used 1,463,633 calls against 2,811,671 for Full. Settling early saved 1,329,428 calls, with Contracts contributing 92.4% of those savings. Abstentions saved the remaining 18,610. The checks also used 2,534,817 interval backups and 4,169,294 point backups. Two used 350,739 calls. Keeping S alone avoids validation and the second search.

The comparison used 3,276,800 fitting observations, 614,400 pilot observations, 50,176 initial search rows and 3,247,324 recurrent rows. Search rows and simulator calls measure different work. These counts establish no wall-time speedup.

## Reproduction

Run from the project root. The [Rust experiment](../../../../crates/bench/compare/budget/paired_tail/mod.rs) is a private ignored test. The independent replay needs Python 3.13 or newer for `math.fma`.

```sh
cargo test --locked --release -p arbolearn --example budget pooled::paired_tail::tests -- --test-threads=1
cargo test --locked --release -p arbolearn --example budget pooled::paired_tail::reproduce -- --exact --ignored --nocapture --test-threads=1 > paired-tail.log
sed -n '/^panel,task,seed,key,/p;/^973[01],/p' paired-tail.log > paired-tail.csv
study=crates/bench/compare/budget/paired_tail
python3 -BS "$study/test_audit.py"
python3 -BS "$study/audit.py" paired-tail.csv
python3 -BS "$study/replay.py" paired-tail.csv
```

The [fit index](../../../../crates/bench/measurements/index.md#budget-paired-tail) retains both true scores, the decisions, costs and SHA-256 of each original LF-terminated row. The [summary](../../../../crates/bench/measurements/samples.md) (`summary.csv`) includes downside, standard errors, extrema, and contrasts with every comparator. The [work table](../../../../crates/bench/measurements/samples.md) (`work.csv`) separates call savings from stopping at the cap. The [audit](../../../../crates/bench/compare/budget/paired_tail/audit.py) checks all three files byte for byte. The [replay](../../../../crates/bench/compare/budget/paired_tail/replay.py) independently scores both policies and reconstructs every paid prefix and completed validation sample.
