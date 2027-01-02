# Tuned Transfer Falls Short of Its Primary Criterion

**Evidence passed six of eight required comparisons with Quarter.** At 12 stages after the reward moved, Evidence lost 0.028 points per stage under a steady guard, with the entire adjusted interval below zero. Under a changing guard the estimated loss was 0.010 and the interval included zero. At 48 stages Evidence won all four blind comparisons. Neither deployment setting met the [registered requirements](../../../../measurements/samples.md) (`decisions.tsv`). Keep adaptive trust experimental.

## Blind Results

The [protocol](protocol.md) gave each policy nine combinations of exploration bonus and guard memory per horizon. Quarter gives the source estimate a fixed 25% weight, as selected in the [earlier study](../trust/README.md). Evidence updates that weight after each outcome. Target learns only from target play. Practice gets extra attempts before play.

The original paying destinations are A and B. Moving the reward from B to E gives AE. Each return is per stage over 768 histories. Eight tapes per history share random draws across conditions at each horizon. The last two columns count histories with lower mean return and individual tapes with losses above 12 cumulative points against Quarter. Each row has 6,144 tapes.

| Stages | Rewards | Guard | Target | Quarter | Evidence | Practice | Evidence Minus Quarter | Histories Below Quarter | Severe Tapes |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 12 | Original | Steady | 0.046 | 0.519 | 0.513 | 0.750 | −0.006 [−0.018, 0.006] | 201 | 43 |
| 12 | Original | Changing | −0.021 | 0.443 | 0.439 | 0.307 | −0.004 [−0.014, 0.006] | 207 | 30 |
| 12 | Moved | Steady | 0.052 | 0.144 | 0.115 | 0.748 | −0.028 [−0.042, −0.015] | 357 | 85 |
| 12 | Moved | Changing | −0.016 | 0.107 | 0.097 | 0.306 | −0.010 [−0.022, 0.002] | 316 | 39 |
| 48 | Original | Steady | 0.578 | 0.733 | 0.768 | 0.819 | +0.035 [0.028, 0.042] | 182 | 105 |
| 48 | Original | Changing | 0.487 | 0.639 | 0.661 | 0.712 | +0.022 [0.017, 0.028] | 214 | 93 |
| 48 | Moved | Steady | 0.577 | 0.619 | 0.667 | 0.818 | +0.048 [0.039, 0.056] | 159 | 134 |
| 48 | Moved | Changing | 0.486 | 0.529 | 0.560 | 0.710 | +0.031 [0.024, 0.038] | 191 | 140 |

At 48 stages against the changing guard, the gains came mainly in the first two thirds. The [final third](../../../../measurements/samples.md) (`summary.tsv`) gave Evidence 0.285 against Quarter's 0.289 on AB and 0.284 against 0.283 on AE. Across each full AE game, Evidence delivered about 0.29 percentage points less often under either guard. Its unguarded delivery fraction rose by 1.69 and 1.13 points. An unguarded delivery pays 2, an interception pays −1, and a miss pays −2.

## Why the Pilot Results Matter

**The 48-stage ranking reversed between validation and blind testing.** On the [development grid](../../../../measurements/samples.md) (`grid.tsv`), Quarter averaged 0.5444 against Evidence's 0.5394. Validation gave Quarter 0.5494 against 0.5474. The descriptive pilot differences below use the [chosen configurations](../../../../measurements/samples.md) (`development.tsv`). Subtract Quarter from Evidence per stage in each map, with steady and changing guards in order.

| Split | Stages | AB | AD | BE |
|---|---:|---:|---:|---:|
| Development | 12 | +0.0078 / −0.0104 | −0.0124 / −0.0169 | +0.0218 / +0.0244 |
| Validation | 12 | −0.0149 / −0.0275 | +0.0061 / +0.0010 | +0.0132 / +0.0161 |
| Development | 48 | +0.0172 / +0.0269 | +0.0254 / +0.0326 | −0.0670 / −0.0650 |
| Validation | 48 | +0.0199 / +0.0424 | +0.0155 / +0.0321 | −0.0619 / −0.0601 |

Losses on BE outweighed the other four pilot gains at 48 stages. Both paying destinations on BE share a lane. AB and AE have one per lane. D has two entrances, giving AD three paying routes before slips. The blind panels omitted AD and BE. They raised slips from 5% to 9% and changed [guard behavior](../trust/protocol.md#paired-histories). The probability of protecting the highlighted lane rose from 70% to 78% for the steady guard. For the changing guard the three probabilities shifted from 80%, 20%, and 20% to 85%, 15%, and 60%. These changes affect difficulty together. The long-game gains apply to the tested AB and AE conditions.

At 12 stages, Target, Quarter, and Evidence chose the lower boundaries of one observation and zero bonus. Practice chose four observations and zero bonus. At 48 stages all four chose four observations. Target and Quarter chose zero bonus, Evidence chose 0.25, and Practice chose the upper boundary of 1. At zero bonus on development, 48-stage Evidence scored 0.4842 against Quarter's 0.5444. The blind comparison measures the complete tuned policies. It cannot isolate the contribution of revising source weights.

## Losses and Decisions

The [paired tests](../../../../measurements/samples.md) (`contrasts.tsv`) split a 5% family error budget between 32 stratified normal intervals and 64 exact severe loss bounds. Both instructor groups had positive variance in every comparison. Nonzero differences ranged from 454 to 768. The original 12-stage games against Quarter had 313 and 314 ties with median difference zero. Normal coverage remains approximate.

A severe history loses more than 12 cumulative points averaged over eight tapes. This corresponds to more than 1 point per stage at 12 stages and 0.25 at 48. No history crossed that threshold against Quarter. The resulting upper bound of 2.03% per instructor quality applies only to history averages. At 48 stages on AE, 134 and 140 individual tapes crossed the threshold, with worst losses of 55 and 52. One loss of 55 with seven ties would average just 6.875.

- Evidence passed all eight comparisons against Target. On AE it had one severe history under the steady guard at 12 stages and nine and four at 48 stages. All other counts were zero.
- The [validation selection](../../../../measurements/samples.md) (`selection.tsv`) chose Quarter twice. Reuse passed 20 of 24 checks including eight duplicates, or 14 of 16 distinct checks. All severe loss checks passed.
- Evidence beat Practice only at 12 stages on AB under a changing guard. Against Practice at 12 stages it had 41 severe histories on AE under the steady guard and zero elsewhere. At 48 stages the counts were four and three on AB and 99 and 82 on AE. From scratch, seven of 16 checks passed, including the six primary passes.

Test maps with both rewards in one lane and vary slips separately. Include a shared positive bonus and a separate limit on single-game losses before choosing a policy by horizon.

## Costs

The [ledger](../../../../measurements/samples.md) (`costs.tsv`) counts 829,440 development decisions, 276,480 validation decisions, and 1,474,560 blind decisions per policy. Each decision takes three primitive steps and scores eight routes. Evidence adds likelihood updates. Equal decision counts leave arithmetic costs unequal. We did not measure execution time.

Selected tried five fixed weights. It reused Target and Quarter and added 3,317,760 pilot decisions for the other three. Both choices matched Quarter, so no extra blind runs were needed. Each history shared 170 source steps, 98 target probes, and 168 practice steps. The [auditor](audit.py) checks these counts in every record. Across 896 histories we used 390,656 setup calls, 13,639,680 decisions, 40,919,040 play steps, and 109,117,440 route scores.

Quarter and Evidence need 98 setup steps with a complete source fit, 196 with demonstrations alone, or 268 from scratch. Target needs 98. Practice needs 266, including 56 unguarded attempts before play. Add 36 or 144 steps per live tape.

## Reproduce

One Rust worker and the Python compressor shared a logical core of [HW4](../../../../measurements/hardware.md). We used x86-64 Linux, Rust 1.101.0 with edition 2024, `-C opt-level=3`, `-C codegen-units=1`, and Python 3.12.12. The [source fingerprints](protocol.sha256) cover the [worker](../trust/worker.rs) and [menu](menu.rs). We froze the [development choices](development.sha256) before validation and the [selected weights](selection.sha256) before opening the [seed draws](../../../../measurements/samples.md) (`seeds.tsv`). No external custodian held them.

Run the [offline tests](test_audit.py) from the project root with Python 3.11 or later.

```sh
m=crates/bench/compare/compute/transfer/matched
python3 -BS "$m/test_audit.py"
```

Import the [compute-matched attachment](../../../../measurements/index.md#compute-matched) using the [offline instructions](../../../../measurements/README.md#import-and-use-records-offline). The catalog has no public URL. To review a local candidate, run

```sh
python3 -EsB scripts/data fetch --group compute-matched
scripts/test/compute matched
```

In an extracted review tree the four records are under `crates/bench/compare/compute/transfer/matched/records/`. Run `python3 -BS "$m/audit.py" --records "$m/records"` there. The Python replay reconstructs histories, choices, payments, and costs. It refits both selectors and checks every table and [stream digest](streams.sha256). A second audit used Python 3.15.3 on a verified backup.

To repeat training from source alone, export a measured source copy with the [measurement tool](../../../../../../scripts/measurements.py). The [runner](run.py) tests and builds the worker, then uses the frozen choices to regenerate the registered panels. The auditor fits those choices again from the new data.

```sh
mkdir -p archives/lab
work=$(mktemp -d archives/lab/matched.XXXXXXXX)
python3 -BS scripts/measurements.py sources --output "$work/source"
python3 -BS "$work/source/$m/run.py" --records "$work/records"
python3 -BS "$work/source/$m/audit.py" --records "$work/records"
```

The original collection used one compiled worker across three stages. We replayed and froze each pilot before continuing. To run these stages separately with the frozen tables, use

```sh
for stage in develop validate blind
do
  python3 -BS "$work/source/$m/run.py" --records "$work/staged" --stage "$stage"
done
python3 -BS "$work/source/$m/audit.py" --records "$work/staged"
```
