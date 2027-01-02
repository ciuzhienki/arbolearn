# Several Skills against a Hidden Guard

**A second skill helped more consistently than adaptive forecasting.** With the same adaptive predictor and exploration bonus, offering two slots improved mean return over one in five of six conditions. The sixth interval included zero. Changing the predictor alone helped against the stable guard and hurt against both changing guards. We keep both methods experimental.

## Decisions and Costs

The [protocol](protocol.md) tests one family of repeated games. A player commits to three local actions, then learns whether it delivered, met the guard, or missed. The player knows how to interpret these three payments. It must discover which routes pay and infer the guard's behavior. The [environment](world.rs) changes the guard's policy twice on the drift and shift panels. The player sees a public cue and gets feedback about the guard only on deliveries.

The [collector](worker.rs) reuses the core [skill discovery code](../../../../../src/rl/options/_skills.rs). The [policies](policy.rs) use the recovered commands as priors when ranking all eight action strings. The guard predictor either keeps a fixed window of evidence or averages forecasts from three windows by their predictive likelihood. The [validation choices](../../../measurements/samples.md) (`selection.tsv`) give Full a window of one and no exploration bonus at 12 stages. At 48 stages it gets a window of four and a bonus of 0.25. Adaptive policies share Full's bonus at each horizon.

The table shows blind mean return per stage across 512 training histories. Each history averages eight tapes. Terminal shares evidence by the observed destination on the target graph. Direct uses the source delivery frequency for each matched string. Full uses up to two learned skills including failed demonstrations in the fit. The last column gives the paired difference between adaptive and fixed Full with an approximate simultaneous 95% interval across 54 comparisons.

| Guard | Stages | Fixed Terminal | Fixed Direct | Fixed Full | Adaptive Full | Difference for Full |
|---|---:|---:|---:|---:|---:|---:|
| Stable | 12 | 0.136 | 0.659 | 0.627 | 0.705 | +0.078 [0.063, 0.094] |
| Stable | 48 | 0.681 | 0.832 | 0.816 | 0.900 | +0.084 [0.076, 0.091] |
| Drift | 12 | −0.172 | 0.377 | 0.382 | 0.248 | −0.134 [−0.146, −0.121] |
| Drift | 48 | 0.498 | 0.680 | 0.647 | 0.622 | −0.026 [−0.032, −0.020] |
| Shift | 12 | −0.033 | −0.117 | −0.092 | −0.135 | −0.043 [−0.055, −0.032] |
| Shift | 48 | 0.491 | 0.360 | 0.432 | 0.391 | −0.042 [−0.051, −0.033] |

Full and Direct each need 72 source steps and 196 probes. Terminal needs 98 target probes, raw transfer needs 72 source steps, and primitive plans need no setup. Each play costs another 36 or 144 steps. This gives transfer a substantial setup cost even when it improves return. Every player ranks eight strings per stage. Adaptive forecasting needs three estimates per stage. The experiment used 656 source histories and 1,824 target fits across all splits. Counting shared setup once gives 290,272 setup calls plus 252,149,760 primitive calls in play. Timings would depend on concurrent CPU jobs.

## Where Transfer Failed

- [Discovery](../../../measurements/samples.md) (`discovery.tsv`) yielded two commands on 417 blind histories, one on 93, and none on two. The matcher abstained on 25 Drift graphs and five Shift graphs. Every accepted correspondence was correct. After a delivery moved from B to E on Shift, only 454 of 917 transferred routes still aimed at a paying terminal. The graph remained the same.
- On Shift at 12 stages, panel A at offset 81, the only learned command aimed at B. Adaptive Full chose that route 26 times in 96 stages and earned −120 in total. Fixed Terminal earned +2. This was the largest mean loss, 1.271 points per stage. In this comparison 237 of 4,096 tapes lost over one point per stage. Four histories in the weaker instructor group had such a loss averaged over all eight tapes. The adjusted upper bound for that group was 6.04%, above the 5% limit.
- On Drift at 12 stages, adaptive Full lost to fixed Full on 467 histories. The mean changes in the three successive parts were +0.009, −0.376, and −0.034. The largest loss followed the first reversal. A future test could compare a predictor that forgets past forecast errors against the same fixed windows.

See the [full grid](../../../measurements/samples.md) (`grid.tsv`), [selected policies and costs](../../../measurements/samples.md) (`summary.tsv`), and [paired changes](../../../measurements/samples.md) (`contrasts.tsv`). A zero window denotes the mixture. The mean criterion passed in 33 of 54 comparisons and the severe loss criterion in 51. All three failures of the latter criterion occurred in the weaker instructor group. Stronger instruction also allowed severe losses, including one against fixed Terminal at 12 stages on Drift. Keep the two error families separate. The advantage of optimistic skill priors over equal priors reversed on Shift at both horizons. The 48-stage difference was −0.014 [−0.027, −0.0004]. Direct with adaptive forecasts beat adaptive Full at 48 stages on Stable and Drift, then lost on Shift. Neither the matching procedure nor these results establish transfer to different graph structures.

A correct match on this panel gives no guarantee on the next one. If the probe majority is wrong on just one action at a gate, both actions lead to the same observed destination and the matcher abstains. If both majorities are wrong, the gate looks valid with its actions reversed. Let `e` be the probability of at least four flips in seven independent probes. The probability of accepting an incorrect map is `((1-e)^2 + e^2)^4 - (1-e)^8`, about 0.0199% at the Drift flip rate. This calculation uses the law only for offline analysis.

The three laws reuse histories and permutations. Each new panel uses the same generator. Shift changes the guard, the flip rate, and the reward map together. Terminal pools counts while Full keeps them separate. The [subsequent design](trust/protocol.md) follows the [proposal](proposal.md) to hold these factors apart. In the [new results](trust/README.md), pooling terminal evidence and revising trust after each outcome still left many players unable to find a new rewarding route. The forecast result here concerns a mixture that retains all past likelihoods. Its bit history and weight arithmetic were tested only through 48 stages.

The source learner retries its first successful plan. Until then, it tests plans by local index. Only repeated positive arrivals can establish a command in Full, and failures can still remove it. Each panel starts on an even seed and contains an even number of histories. This is why alternating rows recover instructor quality in the paired analysis.

## Reproduce

We ran the collector on an `x86-64` [HW4](../../../measurements/hardware.md) using Rust 1.101.0 with edition 2024, `-C opt-level=3`, and `-C codegen-units=1`. The single worker finishes each history before writing the next. The reviewer uses the standard library of Python 3.11 or later. The original run used Python 3.15.3. A separate build using Python 3.12.12 reproduced all four compressed files byte for byte. The [source digests](protocol.sha256) include the [core module list](core.sha256). We froze the [fixed choices](selection.sha256) before opening the [local seed draws](../../../measurements/samples.md) (`seeds.tsv`). The draws have no independent custodian.

Run the small offline tests from the project root.

```sh
d=crates/bench/compare/compute/transfer
python3 -BS "$d/test_review.py"
```

For a full check, set `records` to the extracted directory containing `develop.tsv.xz`, `validate.tsv.xz`, `a.tsv.xz`, and `b.tsv.xz`. The [independent implementation](replay.py) regenerates the histories, skill sets, graph matches, and tapes. It checks every return and all costs, plus the first tape's decisions for all 96 configurations. The [reviewer](review.py) also verifies validation selection, every table, and the [uncompressed stream digests](streams.sha256).

```sh
python3 -BS "$d/review.py" --records "$records"
```

An additional [check](tapes.py) repeats the policy choices on all eight tapes. This extends the original protocol after collection and covers 84,049,920 decisions across all splits.

```sh
python3 -BS "$d/tapes.py" --records "$records"
```

To repeat training without archived data, use a fresh directory under `archives/lab/`. The [collection script](collect.py) verifies the sources, builds the library and worker directly with `rustc`, and runs the Rust tests first.

```sh
mkdir -p archives/lab
work=$(mktemp -d archives/lab/transfer.XXXXXXXX)
python3 -BS "$d/collect.py" --records "$work/records"
python3 -BS "$d/review.py" --records "$work/records"
```
