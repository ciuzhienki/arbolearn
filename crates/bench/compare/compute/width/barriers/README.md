# Selection Stopped at a Proof

**No control selected. No screen opened.** The [original plan](protocol.md) said there were no proof bounds. The private worker used the ordinary game adapters. [Othello](../../../src/othello/state.rs) declares a utility range from −1 to 1. [Dots and Boxes](../../../../../../src/_testing/dots.rs) declares a range and a constant sum. The library can settle these positions early. An exact nominal visit check in [the reader](audit.py) correctly rejected the evidence for the experiment as written.

On Othello board 28 the solver ended [12 searches](../../../../measurements/samples.md) (`stops.tsv`) before their 256-visit limits. Those included four uses of the new schedules with 186 to 228 visits and four uses of the ordinary T schedule. The [work table](../../../../measurements/samples.md) (`costs.tsv`) includes all 9,984 decisions on 96 instances, including those that ended early. The four workers used 3.01 CPU seconds in 0.88 seconds on AArch64. Transfer, startup, and cleanup brought elapsed time to 13.40 seconds.

The [post hoc check](failure.py) reproduces the rejection and accounts for the original records. It deliberately exports no rankings or return contrasts. The check of all individual visit counts on synthetic menus without proofs still holds. The [new design](../rejects/protocol.md) separates planned from observed visits and starts with independent commitments.

Use the [measured source](../../../../measurements/README.md) for `compute-barriers`. The full archive command is `scripts/test/compute barriers`. The following commands exercise the arithmetic and reproduce the failed selection from its released salt. The last command reports fresh times and checks every other field.

~~~sh
d=crates/bench/compare/compute/width/barriers
mkdir -p archives/lab
w=$(mktemp -d "$PWD/archives/lab/barriers.XXXXXXXX")
python3 -BS "$d/test_barriers.py"
python3 -BS "$d/build.py" --work "$w/check" --check
python3 -BS "$d/test_barriers.py" --profiles "$w/check/tests"
python3 -BS "$d/build.py" --work "$w/run"
python3 -BS "$d/failure.py" --worker "$w/run/worker" --records "$w/again"
~~~
