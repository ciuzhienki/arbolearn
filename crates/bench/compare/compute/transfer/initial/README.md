# Updating the Source Weight Helped in One Guard Assignment

**Evidence gained 1.35 points per game against a fixed 50% weight when both paying routes shared a zone.** When the routes occupied different zones, the estimate was +0.08 points and the two panels disagreed in sign. The [test for gains in both assignments](../../../../measurements/samples.md) (`decisions.tsv`) failed. The check on severe losses averaged over games passed. In one split game Evidence scored 82 points below Half.

## Isolating the Update

The [exploration diagnostic](../factorial/README.md) compared an adaptive weight starting at 50% with a fixed 25% weight. This test adds Half, which fixes the source weight at 50%. All three policies learn delivery rates and guard behavior. Evidence alone updates the weight. The policies share the same source fits, probes, and exploration coefficient of 0.25. Each estimates guard behavior from its own last four revealed outcomes. Earlier [development](../../../../measurements/samples.md) (`../matched/development.tsv`) selected this coefficient for Evidence and Half. Quarter at 0.25 connects to the exploration diagnostic. Quarter's own choice was zero.

Both new seed panels use [one reward map](protocol.md#intervention-and-budget), AE, with a guard probability of 0.78 and a slip rate of 0.09. Each of 768 histories supplies the same eight games of 48 stages for all three policies under both assignments. Evidence and Half made the same first choice in all 6,144 games per assignment. With split routes they later differed in 2,740 games and 4.68% of stages. Together, those counts rose to 5,447 games and 9.80% of stages. Differences in later observations are part of the effect of enabling the update.

## Return per Stage

These [paired estimates](../../../../measurements/samples.md) (`contrasts.tsv`) subtract the second policy from the first. The last row subtracts the together estimate from the split estimate on the same histories. E denotes Evidence, H denotes Half, and Q denotes Quarter. Both comparisons with Q hold exploration at 0.25. They leave open how the policies would compare with Quarter at its chosen coefficient of zero.

| Assignment | Update, E − H | Fixed Weight, H − Q | Combined, E − Q |
|---|---:|---:|---:|
| Split | +0.0016 [−0.0040, +0.0072] | −0.0157 [−0.0225, −0.0090] | −0.0141 [−0.0197, −0.0085] |
| Together | +0.0282 [+0.0261, +0.0303] | +0.0219 [+0.0193, +0.0245] | +0.0501 [+0.0475, +0.0527] |
| Difference | −0.0266 [−0.0323, −0.0209] | −0.0377 [−0.0445, −0.0308] | −0.0642 [−0.0703, −0.0582] |

When the routes shared a zone, both raising the fixed weight and enabling updates improved [mean return](../../../../measurements/samples.md) (`summary.tsv`). The update alone gained 1.35 [1.25, 1.46] points per game, exceeding the [one-point reference](protocol.md#tests). Evidence won on 706 histories, tied on 30, and lost on 32 against Half.

With split routes, raising the fixed weight cost 0.76 points per game. The estimated gain from updating was only 0.08 [−0.19, +0.35] points per game. Per stage, panel A gave −0.0023 and B gave +0.0055. The instructor groups also differed in sign. The estimate was −0.0015 for higher quality instruction and +0.0047 for lower quality instruction. These group averages are descriptive. Evidence won on 312 histories, tied on 103, and lost on 353 against Half. The average loss against Quarter occurred even with the weight fixed at 50%. The negative difference across assignments shows a smaller estimated benefit from updating on split routes. Whether updating helped or hurt there remains uncertain.

The update comparison starts at 50%. There was no policy updating from a 25% starting weight, so this design cannot measure how the effect of updating depends on the initial weight.

The intervals use a normal approximation stratified by instructor quality. Bonferroni allocates 2.5% error across nine paired means and another 2.5% across twelve risk bounds. In a separate sensitivity analysis, all nine Hoeffding intervals included zero. These bounds allow any return in the full game range. The result depends on how well the normal approximation captures the tails.

## Individual Failures

A history counts as severe if the first policy scores over 12 points less on average across eight games. This can hide a large individual loss. For example, an 82-point deficit and seven ties would average a deficit of 10.25. On split routes Evidence had one such loss against Half among 384 lower quality histories and none among 384 higher quality histories. Together there were none in either group. All four [upper bounds](../../../../measurements/samples.md) (`risks.tsv`) were below 2.18%, within the 5% limit.

**Single games remained risky.** On split routes Evidence lost more than 12 points to Half in 194 of 6,144 games (3.16%), with a worst loss of 82 points. Half lost more than 12 points to Evidence in 157 games, with a worst loss of 55. Together the counts were zero and two, respectively.

Against Quarter at the common exploration setting, Evidence averaged 0.68 points less per game with split routes. It lost more than 12 points in 270 of 6,144 games (4.39%), with a worst deficit of 70. When the routes shared a zone, Evidence averaged 2.41 points more. One game crossed the loss threshold, with a 14-point deficit. Individual games within a history share a source fit. Their rates are descriptive.

Keep the update experimental. The result covers new seeds of one known game with a fixed exploration setting. A policy does not know in advance which routes pay. A useful follow-up would test whether observations can predict where updating helps under new guard and slip laws while limiting single-game losses.

## Cost and Reproduction

Each history shared 72 source steps, 98 source probes, and 98 target probes across all three policies and both assignments. The [ledger](../../../../measurements/samples.md) (`costs.tsv`) applies the protocol to the verified panel sizes. It gives 205,824 preparation steps, 1,769,472 decisions, 5,308,416 live steps, 14,155,776 route scores, and 589,824 likelihood updates. These are operation counts calculated from the design. They exclude compilation, tests, compression, and independent replay. Updating adds arithmetic to a common step and scoring budget. This comparison adds no tuning or target practice. The [public test](protocol.md#checks-before-opening-the-panels) ran once during preparation and once during collection. Each run added 536 setup steps, 4,608 decisions, 13,824 live steps, 36,864 scores, and 1,536 likelihood updates.

A single deployment uses 98 preparation steps with a full source fit, 196 with demonstrations, or 268 from scratch. Each policy adds 144 live steps and 384 scores per game. Evidence also makes 48 likelihood updates.

We used Python 3.12.12 and Rust 1.101.0 with edition 2024, `-C opt-level=3`, and `-C codegen-units=1`. One Rust worker and Python compression shared a logical core on [HW4](../../../../measurements/hardware.md) under x86-64 Linux. We set CPU affinity with `taskset -c 13` for this run. The scripts leave the choice of core and toolchain to the caller. The [source fingerprints](protocol.sha256) preserve the collector, analysis, and earlier dependencies. We opened both panels together. The [seed draws](../../../../measurements/samples.md) (`seeds.tsv`) match the local [commitments](protocol.md#commitments). There was no external custodian or independent timestamp.

Run the [small checks](test_initial.py) with Python 3.11 or later at the repository root. They require no records.

```sh
d=crates/bench/compare/compute/transfer/initial
python3 -BS "$d/test_initial.py"
```

For full review, follow the [offline import instructions](../../../../measurements/README.md#import-and-use-records-offline) for the [compute-initial group](../../../../measurements/index.md#compute-initial). This study requires no other attachment. There is no published URL.

```sh
python3 -EsB scripts/data fetch --group compute-initial
scripts/test/compute initial
```

In an extracted review tree, run the [reviewer](review_initial.py) directly. It shares the seed reader with the collector. Python independently reconstructs each history, assignment, decision, and reward. It checks setup and live step fields, recalculates the cost ledger from the protocol, and verifies [stream hashes](streams.sha256) and all summaries. We repeated the full review with Python 3.15.3 on a separate verified backup.

```sh
python3 -BS "$d/review_initial.py" --records "$d/records"
```

To repeat from source without stored records, run the [collector](gather.py) in a new directory. It uses a temporary copy of the [layout worker](../layout/worker.rs).

```sh
mkdir -p archives/lab
work=$(mktemp -d archives/lab/initial.XXXXXXXX)
python3 -BS scripts/measurements.py sources --output "$work/source"
python3 -BS "$work/source/$d/gather.py" --records "$work/records"
python3 -BS "$work/source/$d/review_initial.py" --records "$work/records"
```
