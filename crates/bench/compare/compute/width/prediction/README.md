# What Survives the First Backup?

**Keep one initial prediction.** Removing it after the first visit made the eventual choice worse on all three tasks. Giving it four votes helped one game and lost too much on the other. The [screen](../../../../measurements/samples.md) (`gates.tsv`) stopped both ideas. The independent validation and confirmation seeds remain sealed.

## What the Search Chooses

The [private build](build.py) varied one contribution to the visit mean at internal decisions. It preserved the root summary rule. The [protocol](protocol.md) compared T (one vote), W (withdraw), and M (four votes). Every method had the same two priors, one or four continuations, and 64 or 256 visits. Each task used 32 instances for [selecting controls](../../../../measurements/samples.md) (`selected.tsv`) and 128 more for the screen. Each instance contributes eight dependent decisions.

The table reports [simple regret](../../../../measurements/samples.md) (`matrix.tsv`) with optimal continuation. Smaller is better. H is the mean regret of T16 on the separate selection set. The final two columns report the change in return relative to T16 in units of H. A negative change is a loss. All three methods here had a cap of 16.

| Task | H | T | W | M | W Gain in H | M Gain in H |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Othello | 0.04688 | 0.07031 | 0.08545 | 0.08301 | −32.29% | −27.08% |
| Dots and Boxes | 0.10938 | 0.11155 | 0.16037 | 0.10265 | −44.64% | +8.13% |
| Weighted tardiness | 0.00310 | 0.00329 | 0.00368 | 0.00346 | −12.42% | −5.37% |

The equal-weight [primary change](../../../../measurements/samples.md) (`primary.tsv`) was **−29.78% of H**. The approximate paired interval was [−47.42%, −12.15%] with 95% simultaneous coverage across the aggregate and three task comparisons, conditional on selection. Only the interval for Dots and Boxes excluded zero among individual tasks. Omitting any one task kept the mean negative. The two budgets gave −21.81% and −37.76%. Allowing both T and W to choose their own cap gave −30.60%. Against the separately selected fixed searches, tuned W gave −23.99%.

The [four-vote diagnostic](../../../../measurements/samples.md) (`multiple.tsv`) lost 8.11% of H overall. Only the gain in Dots and Boxes exceeded one paired standard error. Othello crossed the 10% loss limit. The results leave open what happens with a trained value network or new dynamics.

## Which Actions Were Lost?

All three methods at cap 16 visited every root action on the screen. Optimal choices fell from 942 to 923 on Othello, from 433 to 229 on Dots and Boxes, and from 414 to 399 on the schedules when W replaced T. Those changes occurred **after** admission. The [paired risks](../../../../measurements/samples.md) (`pairs.tsv`) include 97 severe losses against 15 severe gains over 3,072 decisions. Each of the [worst examples](../../../../measurements/samples.md) (`examples.tsv`) identifies the input and both choices.

A [post hoc count](../../../../measurements/samples.md) (`captures.tsv`) from the [independent reader](captures.py) localizes the largest change. In Dots and Boxes, 77 of 128 boards offered an immediate capture. W lost 466 boxes relative to T across the 616 decisions on these boards and gained 16 on the rest. In the 221 cases where only T chose a capture, W always did worse. This subset accounts for 66 of 71 severe losses in the game. M gained 82 boxes in total, with 84 gained under a uniform prior and two lost under the informed prior.

These subsets depend on the observed decisions. They do not establish a causal benefit from always capturing. Screen board 1 gives a counterexample. Taking edge 6 immediately closes a box and yields four at completion. Edge 17 yields five.

## Cost and Checks

W used 0.71% more model rows and 0.07% more simulation steps on average. All [timed pairs](../../../../measurements/samples.md) (`clocks.tsv`) count. The time increase averaged 4.92% across tasks. Omitting three pairs with either time above five milliseconds reduces the task ratios to 1.015, 1.013, and 0.999. These observations provide little evidence for a systematic difference in speed. Four pinned AArch64 workers used 3.03 CPU seconds in 0.88 seconds on selection and 12.19 in 3.63 seconds on screening. Transfer, startup, and cleanup brought elapsed times to 13.80 and 17.40 seconds.

The [reader](replay.py) uses the same [independent action solvers](../divisor/decode.py) as the earlier allocation study. Within this study the checks reject repeat Othello boards, Dots and Boxes edge sets, and unordered job lists. The [cross-study comparison](../../../../measurements/samples.md) (`overlap.tsv`) found no common Othello opening histories, edge sets, or job lists. Different openings can reach the same board. Independent recomputation from the eight saved shards agreed on the aggregate results, risks, costs, and both stopping decisions. The same synthetic input gave identical non-clock fields on x86-64 and AArch64.

## Reproduction

Use the [source export](../../../../measurements/README.md) for `compute-prediction`, Rust 1.101.0, and Python 3.11 or later. Ordinary checks need no recorded decisions.

~~~sh
d=crates/bench/compare/compute/width/prediction
python3 -BS "$d/test_prediction.py"
mkdir -p archives/lab
w=$(mktemp -d "$PWD/archives/lab/prediction.XXXXXXXX")
python3 -BS "$d/build.py" --work "$w/check" --check
~~~

Run `scripts/test/compute prediction` with the archive restored to review the original digests and tables. To regenerate the released panels from scratch, run the following in the same shell. The [decision checksums](decisions.sha256) omit timings. The new tables retain all measured times.

~~~sh
python3 -BS "$d/build.py" --work "$w/run"
python3 -BS "$d/replay.py" --worker "$w/run/worker" --threads 4 \
  --records "$w/replay" --fresh "$w/tables"
~~~
