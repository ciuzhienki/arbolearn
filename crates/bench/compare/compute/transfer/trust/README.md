# Evidence for Keeping a Transferred Route

**After a reward moved, Evidence helped in the 12-stage game and hurt in the 48-stage game.** Against the Target control, Evidence gained 0.079 and 0.145 points per stage at 12 stages under the steady and changing guards. At 48 stages the differences were −0.082 [−0.106, −0.058] and −0.055 [−0.074, −0.035]. For 176 and 97 of 768 histories respectively, the cumulative loss averaged over eight tapes exceeded 12 points. Keep adaptive trust experimental.

## Matched Comparisons

The original paying destinations were A and B. Each horizon uses its own tapes and guard window. Moving the reward from B to E and varying the guard policy independently gave four conditions at a fixed flip rate. We averaged return per stage over eight paired tapes per history. The intervals here and above use approximate simultaneous 95% coverage across 40 mean comparisons.

Target learns delivery rates from play. Fixed mixes in 25% source evidence. Evidence revises that weight by destination. Drop abandons the source after the first miss there. Slots favors up to two learned commands. These five policies share an exploration coefficient of zero. **Practice learns from extra target attempts and tunes exploration separately**, using 1 at 12 stages and 0.25 at 48. Its advantage combines differences in available evidence, estimation, and tuning.

| Rewards | Guard | Stages | Target | Fixed | Drop | Slots | Evidence | Practice | Evidence Minus Fixed |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original | Steady | 12 | 0.033 | 0.514 | 0.499 | 0.553 | 0.502 | 0.656 | −0.012 [−0.024, 0.001] |
| Original | Changing | 12 | −0.035 | 0.432 | 0.427 | 0.448 | 0.429 | 0.522 | −0.003 [−0.012, 0.007] |
| Original | Steady | 48 | 0.588 | 0.731 | 0.716 | 0.773 | 0.748 | 0.822 | +0.018 [0.011, 0.024] |
| Original | Changing | 48 | 0.493 | 0.635 | 0.623 | 0.667 | 0.650 | 0.714 | +0.015 [0.009, 0.020] |
| Moved | Steady | 12 | 0.042 | 0.144 | 0.107 | −0.037 | 0.121 | 0.656 | −0.024 [−0.036, −0.012] |
| Moved | Changing | 12 | −0.037 | 0.118 | 0.100 | −0.063 | 0.108 | 0.520 | −0.010 [−0.021, 0.001] |
| Moved | Steady | 48 | 0.586 | 0.622 | 0.332 | 0.496 | 0.505 | 0.824 | −0.118 [−0.137, −0.099] |
| Moved | Changing | 48 | 0.492 | 0.528 | 0.313 | 0.395 | 0.437 | 0.715 | −0.091 [−0.105, −0.076] |

Neither setting met the [registered criteria](protocol.md#commitments-and-decisions). When reusing source experience, Evidence passed 22 of 32 mean comparisons and 26 of 32 severe loss checks. The [paired tests](../../../../measurements/samples.md) (`contrasts.tsv`) show how the choice of control matters.

- Evidence beat Target on all four original reward comparisons. The long games after the move produced the losses above.
- Evidence passed all eight mean checks and all eight tail checks against Drop. It preserved return on original rewards and improved all four means after the move.
- Slots scored higher in all four original conditions. Evidence missed the preservation limit in three. After the move, Evidence won three mean comparisons. The interval included zero at 48 stages with a steady guard. Both 48-stage tail checks failed.
- Against Fixed, Evidence met all four preservation limits on original rewards. After the move, three adjusted intervals were negative and one included zero. At 48 stages, 170 histories under the steady guard and 94 under the changing guard lost over 12 points. The median changes per stage were −0.073 and −0.063.

From scratch, Evidence missed all eight mean criteria and four tail criteria against Practice. The [complete table](../../../../measurements/samples.md) (`summary.tsv`) separates panels and thirds of play.

## Failure to Explore

The [source counts](../../../../measurements/samples.md) (`support.tsv`) group histories by attempts at E, which paid nothing during training. Consider three failed attempts. The source prior is 0.2, giving Evidence an initial estimate of 0.35. One target miss raises the source weight from one half to `8/13`. The two updated delivery estimates are `1/3` and `2/15`. Their mixture falls to `41/195`, about 0.210. Fixed would predict 0.283. A noisy first failure can therefore further discourage trying E.

In 374 of 768 histories, the source attempted E at least twice. In those histories at 48 stages after the move, Evidence never aimed for E on 54.2% of tapes with a steady guard and 51.9% with a changing guard. Fixed never aimed for E on 1.3% and 0.9%. The [destination counts](../../../../measurements/samples.md) (`destinations.tsv`) distinguish routes leading to E without a slip from deliveries after slips. Evidence never delivered to E on 57.3% and 54.3% of those tapes, compared with 8.9% and 8.6% for Fixed. With a steady guard, Evidence missed E on 7.6% of tapes with zero source attempts and 8.6% with one. The groups may differ in other ways. We record the first delivery as one stage past the horizon if E never receives one.

## Exploration Sensitivity

The protocol specified a separate exploration check. The [supplement](../../../../measurements/samples.md) (`sensitivity.tsv`) adds 16 paired comparisons after the study using the same histories, outside the 40 primary tests. The approximate 95% intervals use a separate Bonferroni correction. Dashes mark exact ties.

- The `chosen` rows compare a bonus selected separately for Evidence on development with its primary bonus of zero. At 12 stages development chose zero again, leaving all four results unchanged.
- At 48 stages the chosen bonus of 0.25 raised original return from 0.748 to 0.772 and from 0.650 to 0.661, with 263 and 329 histories losing return. After the move it raised return from 0.505 to 0.673 and from 0.437 to 0.563, with 83 and 101 losses. Tapes missing E fell from 32.1% to 2.6% and from 30.7% to 3.0%.
- The `matched` rows give Evidence the same bonus and window as Practice. At 12 stages Evidence returned less in all 768 paired histories in each condition. At 48 stages it still trailed by 0.051 and 0.054 on original rewards and by 0.150 and 0.152 after the move.

Fixed used the bonus chosen for Target. Test each rule with the same tuning budget on fresh histories before comparing alternatives. Keep Fixed as a baseline when reusing demonstrations. Include Practice when target access permits it.

## Inputs and Costs

The [protocol](protocol.md) fixes the guard predictor across transfer rules. Each player learns from its own payments. Even an intercepted delivery indicates that a destination can pay. Evidence updates the source weight only for the intended destination. Drop abandons its source prior after the first miss there. Both start with the same observations. Every menu pools target counts by the nominal terminal, including the two-slot control.

The [development choices](../../../../measurements/samples.md) (`development.tsv`) use a configuration index of three times the window index plus the bonus index. The ordered windows are one, four, and all revealed observations. The bonuses are 0, 0.25, and 1. Target chose no bonus at either horizon, with a window of one for 12 stages and four for 48. Practice independently chose the same windows with bonuses of 1 and 0.25. The [validation choices](../../../../measurements/samples.md) (`selection.tsv`) assigned the source weight 0.25 at both horizons. See the [development and validation scores](../../../../measurements/samples.md) (`grid.tsv`).

Transfer needs 98 new target probes when demonstrations and source probes both exist, 196 probes with demonstrations alone, or 268 setup steps from scratch. With ten targets sharing one source fit the average setup cost is 115 steps each. Practice spends 266 steps on 98 probes and 56 attempts without a guard. This assumes access to one target before play. Shared source fits change the comparison. Each live tape uses 36 or 144 more primitive steps. All methods score eight plans per stage. Across 896 histories the [collector](worker.rs) used 390,656 setup calls and 65,249,280 live steps. It shared practice trajectories, probes, and source attempts within each history.

## Reproduce

We used the [previous CPU and toolchain](../README.md#reproduce). The [study manifest](protocol.sha256) identifies the uncommitted sources and earlier dependencies. We froze the [development settings](development.sha256) before validation and the [selected mixtures](selection.sha256) before opening the [seed draws](../../../../measurements/samples.md) (`seeds.tsv`). Only the seeds were hidden. Both panels use one generator. The guard laws, reward assignments, and prior study were available at design time.

Use Python 3.11 or newer from the repository root. The small offline tests need no measurement files.

```sh
t=crates/bench/compare/compute/transfer/trust
python3 -BS "$t/test_review.py"
python3 -BS "$t/test_audit.py"
```

For full review, point `records` at the directory containing this study's four extracted files. The [independent Python replay](reconstruct.py) checks all 21,749,760 choices, payments, and costs. The [complete audit](audit.py) calls the [frozen reviewer](review.py), checks 384 histories per instructor quality before computing loss bounds, and verifies all tables and [uncompressed stream digests](streams.sha256).

```sh
python3 -BS "$t/audit.py" --records "$records"
```

Repeat training from source without any archived records. The [runner](repeat.py) builds the core and collector with Rust, executes the Rust tests, and writes a new directory.

```sh
mkdir -p archives/lab
work=$(mktemp -d archives/lab/trust.XXXXXXXX)
python3 -BS "$t/repeat.py" --records "$work/records"
python3 -BS "$t/audit.py" --records "$work/records"
```
