# Should the Root Discard One Action at a Time?

**Keep sequential halving.** Two ways to concentrate visits on the last pair missed the [screen](protocol.md). Stop before validation. Both schedules retain the ordinary root ranking, internal Tracking allocation, and one prediction in each decision mean.

The [allocation rules](../barriers/protocol.md) use cumulative weights s/(s − 1)² for W and 1/s for M when s actions remain. The two methods share integer rounding and the last allocation of spare visits. M tests a reciprocal schedule. The original bandit results assume different sampling conditions. Here the depth and quality of each continuation can change with every visit.

## Results

Choose [controls and scales](../../../../measurements/samples.md) (`selected.tsv`) from 32 independent instances per task. Test 128 new instances per task. Each has two priors, two continuation counts, and two visit budgets. Compare W with the default T at a cap of 16. H is the mean regret of T on the selection set for each task. Positive changes recover part of H. The [paired intervals](../../../../measurements/samples.md) (`primary.tsv`) use a Bonferroni correction over four estimates and condition on the selected scales.

| Task | Change as % of H | Approximate 95% Family Interval | Optimal Choices with W and T | Severe Gains and Losses |
| --- | ---: | ---: | ---: | ---: |
| Othello | +7.02 | −1.03 to +15.06 | 975 and 967 | 13 and 5 |
| Dots and Boxes | −3.36 | −7.63 to +0.91 | 416 and 432 | 9 and 18 |
| Weighted tardiness | −4.85 | −15.88 to +6.18 | 415 and 419 | 0 and 0 |
| Equal task weight | −0.40 | −5.42 to +4.63 | 1,806 and 1,818 | 22 and 23 |

All three methods with a cap of 16 [tried an optimal action](../../../../measurements/samples.md) (`matrix.tsv`) in every case. The losses arose in the final choice. On Othello instance 4, W exchanged a win for a loss at 64 visits. In Dots and Boxes its [worst loss](../../../../measurements/samples.md) (`examples.tsv`) was four boxes. The severe loss frequency was 0.75%, with one more loss than gain across 3,072 decisions.

W passed the shared work and risk checks. It fell short on both [routes](../../../../measurements/samples.md) (`gates.tsv`). Mean gain was +0.15% of H at 64 visits and −0.94% at 256. The standard error of the pooled estimate was 1.98% of H, or 1.88% by summing independent task variances. Tuning both caps gave −0.45%. Against the strongest fixed controls chosen by task, the change was −2.73%. The [secondary schedule](../../../../measurements/samples.md) (`diagnostic.tsv`) M gave up 0.24% of H against T and used 4.23% more simulated moves. Neither result establishes equivalence. The [change of scale](../../../../measurements/samples.md) (`sensitivity.tsv`) using test regret increases the Othello estimate for W to +15.38%. Its selection regret was more than twice its test regret. That alternative scaling raises the pooled gain to +2.11%, still below the 3% threshold.

## Work and Proofs

W used 0.45% more model rows, 0.16% more moves and 2.64% more time. The largest [time ratio](../../../../measurements/samples.md) (`clocks.tsv`) was 1.088 in Dots and Boxes. Removing the two pairs with either call above five milliseconds lowers it to 1.024. The screen charges every pair. M took 3.18% less time, short of the 8% target. The two stages used 2.99 and 11.99 CPU seconds on a four-core AArch64 host.

The [earlier selection](../barriers/README.md) caught an incorrect assumption about terminal proofs. These new panels exclude every instance from that collection. The solver verified all [27 early choices](../../../../measurements/samples.md) (`stops.tsv`) as optimal. They saved 2,872 visits. This check has little power here. On board 7 both legal moves lose, and on board 52 all eleven win. These boards account for 26 and one early choices respectively. The worker asserts the reason for stopping. Its output retains visits, peak, and masks but omits the reason and detailed visit distribution. Only eight W or M searches deviated from the [planned peak](../../../../measurements/samples.md) (`schedule.tsv`). Each had two Othello candidates and an early proof. No early exit occurred on the scheduling task. Full-budget records cannot distinguish a proof at the limit from ordinary exhaustion.

## Reproduction

Use the [measured source](../../../../measurements/README.md) for `compute-rejects`. Run `scripts/test/compute rejects` with the archive restored. To regenerate from the released seeds, run the commands below. The last command checks the [decision digests](decisions.sha256) and writes fresh times and decisions about advancement separately.

~~~sh
d=crates/bench/compare/compute/width/rejects
b="$d/../barriers"
mkdir -p archives/lab
w=$(mktemp -d "$PWD/archives/lab/rejects.XXXXXXXX")
python3 -BS "$d/test_proofs.py"
python3 -BS "$b/test_barriers.py"
python3 -BS "$b/build.py" --work "$w/check" --check
python3 -BS "$b/test_barriers.py" --profiles "$w/check/tests"
python3 -BS "$b/build.py" --work "$w/run"
python3 -BS "$d/observe.py" --worker "$w/run/worker" --threads 4 \
  --records "$w/replay" --fresh "$w/tables"
~~~
