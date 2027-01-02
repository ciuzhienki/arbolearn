# Guard Assignment Reversed the Ranking with Unequal Bonuses

**With a 0.25 exploration bonus for Evidence and none for Quarter, Evidence beat Quarter when the two paying routes lay in different guard zones. It lost when they shared a zone.** Both new panels showed this reversal on the same game. With both routes together, Evidence had a lower return averaged over eight tapes in all 768 histories on AE. It lost 767 and tied once on BE by the same measure. These results apply to 48 stages, 9% last-action slips, and a guard that protects the highlighted zone with probability 0.78.

The two policies differed in both source weight and exploration. A [later diagnostic](../factorial/README.md) held the bonuses equal on the same histories. At both 0 and 0.25 the sample ranking ran in the opposite direction across all six conditions. The original ranking cannot isolate the effect of adapting a source weight.

## What Changed

The [previous study](../matched/README.md#why-the-pilot-results-matter) found gains on AE under different conditions from the losses on BE. Here each map retains one previously rewarding destination, A or B, and adds E. **All six conditions share the same 768 histories.** Within each history the probes, source training, route order, and eight tapes of cues, guard rolls, and slips stay fixed across both reward maps and all partitions. The public assignment of four gates to two guard zones changed.

| Assignment | Zone One | Zone Two | AE | BE |
|---|---|---|---|---|
| Original | AC and CD | BC and DE | Split | Together |
| Swapped | AC and DE | BC and CD | Together | Split |
| Control | AC and BC | CD and DE | Split | Split |

The two reward maps are closely related. Exchanging labels A and B in the table and reversing the zone names takes the original partition to the swapped one. The control keeps the same groups up to ordering. Local route order and source outcomes can still differ within a history. This symmetry gives a check within one task. It supplies no independent evidence of generalization to another task.

Each gate names its two possible destinations. The guard protects one zone per stage. The policies know each route's zone. They infer guard behavior from their last four deliveries. The [fixed choices](../../../../measurements/samples.md) (`../matched/development.tsv`) give Quarter a source weight of 25% and no exploration bonus. Evidence adjusts the source weight after each outcome and uses an exploration bonus of 0.25.

## Paired Returns

Returns are per stage. Each difference subtracts Quarter from Evidence. The last two columns count histories with lower mean return and individual tapes losing more than 12 points. Each condition has 768 histories and 6,144 tapes.

| Map | Assignment | Routes | Evidence | Quarter | Difference and Interval | Losses | Severe Tapes |
|---|---|---|---:|---:|---:|---:|---:|
| AE | Original | Split | 0.678 | 0.626 | +0.052 [0.044, 0.060] | 152 | 161 |
| AE | Swapped | Together | 0.088 | 0.148 | −0.060 [−0.062, −0.058] | 768 | 17 |
| BE | Original | Together | 0.085 | 0.144 | −0.059 [−0.062, −0.057] | 767 | 25 |
| BE | Swapped | Split | 0.681 | 0.628 | +0.053 [0.045, 0.061] | 162 | 158 |
| AE | Control | Split | 0.705 | 0.650 | +0.055 [0.047, 0.062] | 166 | 125 |
| BE | Control | Split | 0.706 | 0.653 | +0.053 [0.045, 0.061] | 176 | 144 |

In the original and swapped partitions, separating the routes raised the paired difference by 0.1120 [0.1041, 0.1199] on AE and 0.1124 [0.1045, 0.1204] on BE. The [full interaction](../../../../measurements/samples.md) (`contrasts.tsv`) subtracts the original minus swapped difference on BE from that on AE. The interaction of 0.2244 [0.2130, 0.2358] sums the two effects and supplies no independent sample. The average change was 0.1122 [0.1065, 0.1179]. All nine adjusted intervals and both panel means met the [registered directions](../../../../measurements/samples.md) (`decisions.tsv`). The [protocol](protocol.md#decisions) splits a 5% family error budget across nine approximate mean intervals and twelve exact upper bounds.

## What the Control Rules Out

In the two primary split conditions, E shares a zone with the old destination that no longer pays. In the control, E occupies the opposite zone from both old destinations. The two positive control results show that sharing a zone with the obsolete route was unnecessary for a gain here. This control also moves two gates and groups the old destinations together. The experiment identifies the effects of these particular assignments on the tuned policies. It cannot attribute the result to trust, exploration, or one exchanged gate alone.

## Delivery and Losses

A free delivery pays 2, an interception pays −1, and a miss pays −2. Count both [delivery rates](../../../../measurements/samples.md) (`summary.tsv`) as fractions of all stages. Free deliveries avoid interception. Total deliveries include interceptions. The difference in return equals three times the difference in free deliveries plus the difference in total deliveries. Only deliveries reveal guard outcomes, so identical tapes can produce different observations.

Evidence delivered less often in all six conditions. The changes below are percentage points for AE and BE in order.

| Assignment of Paying Routes | Free Deliveries | Total Deliveries |
|---|---:|---:|
| Split in primary partitions | +1.82 / +1.84 | −0.25 / −0.24 |
| Together | −0.86 / −0.85 | −3.43 / −3.40 |
| Split in control | +1.93 / +1.88 | −0.34 / −0.33 |

For example, the loss on AE with both routes together was `3 × (−0.00859) − 0.03428 ≈ −0.0600`. Fewer total deliveries account for about 57% of this loss.

One lower quality instructor history on BE in the swapped partition lost more than 12 cumulative points averaged over eight tapes. The upper bound on that group's severe history rate was below 2.18%. Every other group had zero such histories and a bound below 1.60%. These bounds apply only to history averages.

**The primary split conditions won on average but had more severe individual losses.** On AE there were 161 severe tapes (2.62%) with split routes and 17 (0.28%) with both routes together. BE had 158 (2.57%) and 25 (0.41%). The largest loss was 60 points on BE in the control. These single-game figures are descriptive. Keep both policies experimental. The [comparison with equal bonuses](../factorial/README.md#uncertainty-and-failures) also found severe losses. A new blind test should vary the guard and slip laws and protect against losses on single tapes.

## Costs

Both policies reuse the [earlier choices](../../../../measurements/samples.md) (`../matched/development.tsv`). The ledger excludes the [earlier tuning cost](../matched/README.md#costs). This experiment adds no tuning or target practice. One history uses 72 source steps, 98 source probes, and 98 target probes. All six conditions and both policies share that preparation. Each live decision costs three primitive steps and eight route scores. Evidence also updates likelihoods. These counts do not measure execution time.

The [cost ledger](../../../../measurements/samples.md) (`costs.tsv`) covers 205,824 setup calls, 3,538,944 decisions, 10,616,832 live steps, 28,311,552 scores, and 1,769,472 likelihood updates. For deployment on a single 48-stage tape, add 144 live steps to 98 setup steps with a complete fit, 196 with demonstrations alone, or 268 from scratch.

## Reproduce

One Rust worker and the Python compressor shared one logical core of [HW4](../../../../measurements/hardware.md) on x86-64 Linux. We used Python 3.12.12 and Rust 1.101.0 with edition 2024, `-C opt-level=3`, and `-C codegen-units=1`. Both panels finished before inspection. The [source fingerprints](protocol.sha256) identify the collector, analysis, and earlier dependencies. The [seed draws](../../../../measurements/samples.md) (`seeds.tsv`) match local commitments without an external custodian.

Run the [small tests](test_audit.py) with Python 3.11 or later from the repository root. These tests need no records.

```sh
d=crates/bench/compare/compute/transfer/layout
python3 -BS "$d/test_audit.py"
```

With a local candidate, follow the [offline import instructions](../../../../measurements/README.md#import-and-use-records-offline) for the [compute-layout group](../../../../measurements/index.md#compute-layout). The records have no published URL.

```sh
python3 -EsB scripts/data fetch --group compute-layout
scripts/test/compute layout
```

In an extracted review tree, both panels are under `crates/bench/compare/compute/transfer/layout/records/`. The [auditor](audit.py) shares the seed range reader with the collector. It independently regenerates each source history, local route, public zone, decision, and payoff. It verifies all tables and [stream digests](streams.sha256). We repeated the audit on a separate verified backup with Python 3.15.3.

```sh
python3 -BS "$d/audit.py" --records "$d/records"
```

Repeat training from source with no stored records. The [builder](collect_layout.py) assembles the [worker](worker.rs) in a temporary directory and runs its tests before collection.

```sh
mkdir -p archives/lab
work=$(mktemp -d archives/lab/layout.XXXXXXXX)
python3 -BS scripts/measurements.py sources --output "$work/source"
python3 -BS "$work/source/$d/collect_layout.py" --records "$work/records"
python3 -BS "$work/source/$d/audit.py" --records "$work/records"
```
