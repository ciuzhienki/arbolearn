# Paying for Independent Selection Data

**For returns inside the gap, keep all observations for training in these two tasks.** This recommendation concerns a permanent 25% split and the checkpoint schedule below. Reserving a quarter of the observations improved the ordering of averages over an equally small reused sample at the observed states. It lost on unseen states to all three full training controls and both empirical tables at both budgets. No default changes follow.

The [protocol](protocol.md) repeats the two nonlinear tasks from the [missing region study](../regions/README.md). Recovery rewards successful retries. Throughput trades production against availability. Each fit trains on five anchors and leaves the entire open interval from 1/4 to 3/4 unobserved. This study tests new random seeds and missing states in two familiar tasks. Both tasks now have their own [development fits](../../../../measurements/samples.md) (`development.tsv`).

## What Did Reserving Samples Buy?

One sweep draws 90 transitions. With a total of T sweeps, H trains on the first N = 3T/4 and ranks seven averages on an independent T/4. The full learner uses the same N followed by those reserved sweeps. The [development choices](../../../../measurements/samples.md) (`selected.tsv`) happened to agree across both training lengths and tasks. They use exponential averaging with incoming weight 0.25 at T = 336 and the last seven of nine checkpoints at T = 672.

Each cell contains 2,048 paired fits split evenly between two independent blind panels. H gives the mean discounted return over 96 unseen starts per fit. The next columns show the [decomposition](../../../../measurements/samples.md) (`balance.tsv`) against the fixed averages F. Positive net values would favor reservation.

| Task | T | H | H − F(N) | F(N) − F(T) | Net H − F(T) | Severe Declines / Gains |
|---|---:|---:|---:|---:|---:|---:|
| Recovery | 336 | 0.982652 | +0.000157 | −0.001551 | −0.001394 | 10 / 2 |
| Recovery | 672 | 0.985743 | +0.000129 | −0.001357 | −0.001228 | 5 / 1 |
| Throughput | 336 | 0.019884 | +0.000259 | −0.002517 | −0.002258 | 12 / 1 |
| Throughput | 672 | 0.025144 | +0.000107 | −0.001256 | −0.001149 | 4 / 0 |

The extra selection step recovered little of the return difference between training schedules. Changing training length also changes checkpoint spacing and the timing of reads relative to target copies. At N = 252 and 504, six and four of nine reads fell between copies. Every full read followed a copy. The comparison cannot isolate how much each withheld sample costs. Short and long budgets share training and reserved prefixes. Inference conditions on the fixed development choices.

In a descriptive check after collection, we subtracted the adjusted limits for H − F(N) from those for H − F(T). We used the wider endpoint in each direction and subtracted the opposite endpoint. This gives conservative ranges for F(N) − F(T) in table order, rounded outwards.

| Task | T | Lower | Upper | H − F(T) at Observed States |
|---|---:|---:|---:|---:|
| Recovery | 336 | −0.002418 | −0.000701 | −0.000359 |
| Recovery | 672 | −0.002169 | −0.000542 | +0.000064 |
| Throughput | 336 | −0.003248 | −0.001790 | +0.000040 |
| Throughput | 672 | −0.001871 | −0.000638 | +0.000359 |

The last column uses observed `truth` for H minus `fixed_truth` for full reuse in the [ranking table](../../../../measurements/samples.md) (`ranking.tsv`). It has no intervals. H was slightly ahead in three cases on observed states. It still trailed full reuse there in all four.

### Comparisons and Risk

The [36 paired comparisons](../../../../measurements/samples.md) (`contrasts.tsv`) yielded one useful gain, 20 losses, seven practical ties, two cases ruling out a useful gain, and six open cases. A useful gain requires both adjusted lower limits above 0.0005, positive differences in both panels, and a severe loss upper bound below 1%. A decline of at least 0.025 is severe. Losses use the reverse criteria. Practical parity requires both intervals within ±0.0005 and both risk limits below 1%. The adjustment covers two-sided normal intervals and exact one-sided binomial limits in both directions. We also require agreement with adjusted paired bootstrap intervals. Mean coverage is approximate.

- Against reuse of every third training sweep, H reached practical parity three times. Recovery at 336 remained open with an upper bootstrap endpoint of 0.000503. Against reuse of all N training sweeps, H had slightly lower mean returns in all cells. Two reached parity and two ruled out a useful gain.
- The sole useful gain came against reduced uniform averaging on Throughput at 336. The mean difference was +0.001672 and the more conservative lower endpoint was +0.001327. Replacing uniform with the tuned reduced average cut the difference to +0.000259. With all T samples even uniform won every cell.
- The three full neural controls and both tables account for all 20 losses. Local interpolation had the higher table mean on Recovery, and quadratic regression on Throughput. Their ordering is descriptive. Both tables improved stage-zero returns, optimal-action regret, and hit rates over H in every cell of the [matrix](../../../../measurements/samples.md) (`matrix.tsv`).

H had 51 to 219 severe declines per comparison against the tables. In the reverse direction there were none, giving a risk upper bound of 0.3882% for each table comparison. The descriptive thresholds at 2.5% of the best to worst policy range on the four common anchors were 0.007284 for Recovery and 0.007310 for Throughput. H incurred 300, 288, 354, and 184 declines of this size against F(T) in the order above. A post hoc count in the other direction gave 155, 124, 77, and 77 gains. The declines amount to 9.0% to 17.3% of fits per comparison. Even the sole useful gain uses the absolute loss criterion only. These relative diagnostics do not affect decisions. H did not meet the [joint requirements](protocol.md#inference-and-interpretation) for recommending independent ranking, reserving observations, or paying for neural inference.

## What Went Wrong?

The [ranking diagnostics](../../../../measurements/samples.md) (`ranking.tsv`) use exact returns at observed anchors. Pairwise agreement excludes true ties and awards half credit for estimated ties. The independent stream scored 66.7% to 76.2%, above equally sized reuse in every cell. Reusing all N training samples scored 71.9% to 83.1% and placed the best observed candidate first more often in every cell. The larger reused set contains three times as many samples.

Independence helped estimate a candidate chosen in advance. For F(N), the mean estimated return minus its true return on observed anchors ranged from +0.000031 to +0.000212 with independent data. After choosing the largest estimate among seven policies, the corresponding errors for H rose to +0.001858 through +0.007061. These descriptive errors concern the observed states. The [validation panel](../../../../measurements/samples.md) (`validation.tsv`) also used observed states only and changed no choices. Its `test_ties` field is empty because that panel never scores the withheld states. For example, in the 64 validation fits on Throughput at 336, H had more selection bias than matched reuse (+0.00477 versus +0.00296) and slightly lower observed return. Neither check guarantees the same policy ordering inside the gap.

A post hoc check of the [worst case](../../../../measurements/samples.md) (`cases.tsv`) illustrates both difficulties. On Recovery, panel A, fit 314, T = 336, H selected the last three checkpoints with an estimated return of 0.980433. This barely exceeded the 0.980341 estimate for exponential averaging with weight 0.5. The winner ranked last among the seven both on exact observed return (0.967292) and inside the gap (0.917698). Local interpolation scored 0.988779 there. Even the true anchor winner, uniform, scored only 0.922587 inside. The best reduced average in the gap used the last two checkpoints and scored 0.963582.

| Average | Estimated at Anchors | Exact at Anchors | Exact in Gap |
|---|---:|---:|---:|
| Uniform | 0.972557 | 0.976561 | 0.922587 |
| Exponential 0.25 | 0.971754 | 0.975911 | 0.932932 |
| Exponential 0.50 | 0.980341 | 0.974440 | 0.961516 |
| Last two | 0.960625 | 0.967385 | 0.963582 |
| Last three | 0.980433 | 0.967292 | 0.917698 |
| Last five | 0.972265 | 0.973105 | 0.931312 |
| Last seven | 0.971754 | 0.975911 | 0.926363 |

Even the best reduced average fell 0.025197 short of local interpolation. Choosing the last three cost another 0.045885 relative to that best average. This is a single selected failure.

This design tests one split and two smooth response laws. A change confined to the gap could leave the observations and all rankings unchanged. The data cannot identify an optimal split, prove a causal effect of the target phase, or predict the ordering on a new task. We did not test ranking reduced candidates with all T samples or retraining on all T after selection.

## Cost Accounting

The [standalone estimates](../../../../measurements/samples.md) (`costs.tsv`) charge each method for one fit and one deployed policy. All paired methods have access to 90T transitions. On its own, a reduced control can skip the reserved samples. The `training_draws` column counts examples consumed by gradient updates. Each table plans from all 90T transitions without gradient updates. Ranking counts reuse where applicable. Every per-fit selector spends another 210 forward passes and 210 policy backups on the observed states. A fixed rule needs neither. All neural methods then deploy one forward pass per state.

The [panel ledger](../../../../measurements/samples.md) (`panels.tsv`) counts shared work once. Across 4,352 jobs the two workers sampled 263,208,960 transitions, performed 3,290,112 updates, and probed 3,655,680 rows. The blind panels also evaluated every candidate and table on the withheld states, adding 11,010,048 neural and 1,572,864 table decisions. The four selectors share two sets of predictions at each budget. They use the same development results for tie breaking. The standalone columns exclude 7,741,440 shared development transitions across the two tasks. Uniform and the tables need no development runs.

Summing the measured fitting components gives 1.58 to 1.60 milliseconds for H and 2.01 to 2.03 milliseconds for F(T) at 336. At 672 the ranges are 3.12 to 3.14 and 4.00 to 4.03 milliseconds respectively. Holding out samples reduces training time at equal transition cost. The tables took 0.19 milliseconds at 336 and 0.37 to 0.38 at 672, including sampling.

| Method | Fit Bytes | Deployed Bytes | Mean Nanoseconds per State |
|---|---:|---:|---:|
| H | 22,642 | 1,816 | 60.3 to 61.2 |
| F(T) | 9,800 | 1,816 | 60.8 to 62.0 |
| Local | 2,400 | 288 | 4.0 to 4.2 |
| Quadratic | 2,832 | 432 | 3.9 to 4.0 |

The shared machine [HW4](../../../../measurements/hardware.md) ran Linux, Rust 1.101.0, and Python 3.15.3. Development, validation, A, and B took 0.385, 0.392, 6.267, and 6.231 seconds. Checking development and locking the choices added 0.657 seconds. The entire collection including compilation took 16.47 seconds. A clean run with Python 3.12 took 16.54 seconds. Exporting all review tables with replay and offline scoring took another 61.15 seconds. The original and clean reviews ran concurrently and each took 56 to 63 seconds.

Component means include contention and timer overhead. They exclude serialization. The short and long fits share the X prefix and the first half of V. The full branches follow different paths after the short training prefix. The worker rotates neural inference order and which table runs first. Each timing covers a batch of 96 greedy decisions. Neural times include checking for ties. This diagnostic makes a direct comparison with the table timers approximate.

The `fit_bytes` estimates count model and optimizer arrays, the target and its cache, running averages, required empirical tables, and arrays for ranking or planning. They exclude allocator overhead, gradients, temporary activations, instrumentation, and archives. They describe a standalone implementation with one empirical table where needed. The paired worker also stores split tables, additional averaging windows, a learner clone, and a cache of 168 reserved batches. Local deployment inside this gap needs only the neighboring rows. Quadratic keeps 54 coefficients.

## Reproduce

Use Python 3.11 or newer and Rust 1.91 or newer. Ordinary tests need no data files outside this source tree or network access.

```sh
study=crates/bench/compare/compute/history/holdout
mkdir -p archives/lab
work=$(mktemp -d "$PWD/archives/lab/holdout.XXXXXXXX")
(cd "$study/.." && sha256sum --quiet -c holdout/source.sha256)
(cd "$study" && sha256sum --quiet -c commitment.sha256)
python3 -BS "$study/test_holdout.py"
rustc --edition 2024 --test "$study/worker.rs" -o "$work/tests"
"$work/tests"
```

Set `records` to the folder containing the [six archived files](records.sha256). The [review](confirm.py) fails on missing or changed files. It needs no earlier archive.

```sh
python3 -BS "$study/confirm.py" --records "$records"
```

An [independent counter](recount.rs) regenerates every outcome count. Python checks the first job of each task in each panel directly and can count all samples if Rust is unavailable. Review reconstructs every empirical table, ranking, and decision to select an average. It checks the interpolation and quadratic policies with integer determinants and the withheld returns with both forward propagation and backward induction. It reconstructs neural scores and averages from checkpoint weights on the first job of each task and panel. Other jobs retain greedy actions and tie counts. Archive review does not repeat optimizer updates or target copies. Retraining reuses the original learner. The local commitments allow consistency checks without certifying when the seeds were fixed. Distinct seed values alone cannot prove that streams never overlap.

To regenerate all panels in an empty folder, use the committed roots. Retraining checks every uncompressed record against [the original payload digests](../../../../measurements/samples.md) (`payload.tsv`) and repeats the numerical review. It permits different timings and compression.

```sh
python3 -BS "$study/run.py" --records "$work/records"
python3 -BS "$study/confirm.py" --records "$work/records" --retrained
```

To reproduce the case analysis after the full review, print the reserved estimate, true observed return, and missing-region return for each average.

```sh
python3 -BS - "$study" "$records" <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import confirm as c
import design as d

records = Path(sys.argv[2])
roots = d.roots(d.HERE / "seeds.tsv")
fixed, _ = d.develop(records, roots["development"])
row = next(
    x
    for x in d.read(records, "a", roots["a"], fixed)
    if x.job.task == "recovery" and x.job.index == 314 and x.t == 336
)
for k, policy in enumerate(row.test[0]):
    print(
        d.FIXED[k],
        row.estimates[0][k],
        row.truth[0][k],
        c.evaluate("recovery", policy)[0],
    )
print("layout", row.job.support, "choices", row.choices)
for name, score in zip(c.ALL, c.decisions(row, fixed["recovery", 336]), strict=True):
    print(name, score[0])
PY
```
