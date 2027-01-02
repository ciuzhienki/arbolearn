# Transferring Skills without a Unique Map

**One reward observation helped other decisions when the rewards persisted. Moving one of two rewards reversed the benefit.** On the new sensor, updating all candidate assignments improved delivery by 1.69 percentage points with unchanged rewards and reduced it by 2.70 points after a move. Both policies observed the very same route and payment.

The [protocol](protocol.md) extends the [earlier transfer study](../README.md) to three independently numbered sources. An instructor, a reward learner, and a uniform explorer each contributed eight episodes. The target changed action numbers again. Its sensor gave the same label to two different endpoints in Pair and three in Triple. This obscured correspondence between graphs. The player could still distinguish all eight action sequences and execute any one as a probe.

Each player ranked eight routes. We measured the chance of delivering when a uniformly drawn pair was available. The 28 possible pairs share the same history and ranked actions. Perfect knowledge gives 13/28, about 0.4643, because 15 pairs lack a paying route. Uniform choice gives 0.25. The [full results](../../../../measurements/samples.md) (`summary.tsv`) also show success with all eight available.

## How One Observation Changed the Ranking

Hits retained every source route that had succeeded. The [assignment procedure](plans.py) enumerated the ways to map the tree and its two rewards onto the observed target. The initial score for each route was the fraction of proposed assignments in which it paid. Local replaced just the probed score with its observed outcome. Joint removed all incompatible assignments, then computed the scores again. If none remained, it used the public structure and the same observation without requiring agreement with the source demonstrations.

All ten [validation choices](../../../../measurements/samples.md) (`selection.tsv`) favored probing the route with a score closest to one half. Local and Joint selected this fraction independently on Pair with unchanged rewards. In the tables, `fixed` uses Joint at Local's selected fraction and `joint` uses Joint's own selection. They coincide here. The [grid](../../../../measurements/samples.md) (`grid.tsv`) includes all five fractions for each rule.

| Sensor | Rewards | Local | Joint | Joint Minus Local and Interval | Wins / Ties / Losses |
|---|---|---:|---:|---:|---:|
| Pair | Reuse | 0.45436 | 0.46275 | +0.00839 [0.00629, 0.01050] | 160 / 608 / 0 |
| Triple | Reuse | 0.43792 | 0.45485 | +0.01693 [0.01430, 0.01955] | 352 / 415 / 1 |
| Pair | Move | 0.35789 | 0.34019 | −0.01769 [−0.02416, −0.01123] | 198 / 282 / 288 |
| Triple | Move | 0.35305 | 0.32608 | −0.02697 [−0.03413, −0.01981] | 271 / 96 / 401 |

Both [registered checks](../../../../measurements/samples.md) (`decisions.tsv`) passed. The second confirms harm after a move. Neither licenses deployment. Subtracting the Move difference from the Reuse difference on the same histories gave +0.02609 [0.01805, 0.03413] on Pair and +0.04390 [0.03528, 0.05252] on Triple. The separate panels agreed on all six directions. Pair used fresh seeds for a familiar sensor. Triple tested a new merger of labels. All four conditions used the same 768 histories of one tree and the same action permutations. This limits claims about new tasks.

We split 5% nominal error equally across two families. The [34 intervals](../../../../measurements/samples.md) (`contrasts.tsv`) use a normal approximation with separate sample variances for the stronger and weaker instructors. The [64 upper bounds](../../../../measurements/samples.md) (`risks.tsv`) use one-sided exact binomial tails. The separate simultaneous Hoeffding intervals include zero for all six primary differences and interactions. The directions depend on the normal approximation, which can miss sparse losses.

## What Went Wrong

A severe history loses more than two expected deliveries per 28 pairs. Neither Reuse condition had a severe primary loss. The adjusted upper limit was 2.023% in each instructor group of 384. Triple still had four individual pairs where Joint reduced the chance of delivery. On Move the severe counts reached 80 and 81 on Pair and 78 and 74 on Triple for the stronger and weaker instructors. The corresponding upper bounds ranged from 26.761% to 28.774%. Individual pair losses numbered 1,106 and 1,454 out of 21,504 offers per sensor. The history bounds do not limit losses on an individual offer.

On Pair with Move the history at offset 85 of panel A paid on routes 1 and 3. Both methods probed route 1 and succeeded. Local still ranked route 3 second. Joint lowered it to the bottom group because every surviving assignment missed the move. Given all eight routes both players would deliver. Offered two routes instead, Joint lost 5/28 in expected delivery. The same worst deficit occurred at offset 32 on Triple with Move.

The [assignment counts](../../../../measurements/samples.md) (`ambiguity.tsv`) explain why waiting for a contradiction gave little protection. With unchanged rewards Hits necessarily includes the true reward set because demonstrated successes are reliable and the true map remains possible. Moving a reward invalidates the old pair under the true map. Another compatible map can still give the new pair even if both old winners were observed. The [sensor example](../horizon/README.md#what-a-contradiction-can-reveal) shows how. This design favors persistence, and the size of the effect depends on how often the alternatives matter.

The true reward set was outside the Hits candidates on 723 Pair and 683 Triple histories after a move. Only 73 and 16 triggered [fallback](../../../../measurements/samples.md) (`fallback.tsv`). On those histories Joint gained 0.05675 and 0.04911 over Local. On the others it lost 0.02551 and 0.02859. These conditional averages describe which cases triggered a fallback. They cannot isolate its causal effect.

Structure had the public topology and no demonstrations. With one probe it delivered at rates of 0.43966 and 0.41967 on Move, beating Joint by 0.09947 and 0.09359. Joint lost severely against Structure in 606 Pair and 542 Triple histories. Upper bounds by instructor quality ranged from 72.546% to 88.475%. The weaker Target rule used no structure and probed route zero. It delivered at about 0.304 on Move. Beating Target alone would give a misleading impression of transfer.

### Sensitivity to the Frequency of Moves

Suppose a move occurs independently of history with probability q and the two policies retain their selected probes. Let r and m denote the [Joint minus Structure differences](../../../../measurements/samples.md) (`contrasts.tsv`) on Reuse and Move. The estimated difference per offer is `(1 − q) r + q m`. It changes sign at `r / (r − m)`, about **18.03% on Pair and 27.16% on Triple**. Above these frequencies Structure has the higher estimated delivery rate. This comparison assumes the source is already prepared, and both policies use one probe.

These are post hoc estimates from the same histories. Projecting the simultaneous normal intervals for r and m through the formula gives ranges of 15.38% to 20.84% and 23.32% to 31.16%. The Hoeffding intervals include zero for r, so they cannot establish a positive crossover. No policy observed q or used these estimates to choose an action.

## When More Computation Pays

With unchanged rewards, two distinct assignments remained in 393 Pair and 319 Triple histories. The chosen probe separated the two in every such history. Joint reached 13/28 on all of them. **Any fixed probe where the assignments disagree would do as well**, provided one of the assignments is correct. On Pair with Move there were 359 histories with two proposed assignments and neither correct. The probe separated them all. Joint scored 0.31864 on that subset and Local 0.35391.

Value planned the probe by comparing the expected score after each possible answer. This added 16 model branches and 448 pair comparisons per decision. Against the independently tuned Joint rule, the mean difference was below 0.00021 in magnitude in all four conditions. Every adjusted interval included zero. Both rules assumed that rewards persist. The [one-probe calculation](../horizon/README.md#two-maps-and-a-shared-replacement) shows how allowing moves and scoring the probe itself can make the best probe depend on the number of later offers.

### Skipping the Probe

This calculation is **post hoc** and uses the same [assignment table](../../../../measurements/samples.md) (`ambiguity.tsv`). With a single proposed reward set, skipping the probe would save three steps on 314 of 768 histories on Pair and 77 on Triple. In these cases every score is zero or one, so every route ties in distance from one half. Joint always probes route zero. A move affecting only other routes cannot trigger fallback. On Reuse the score stays at 13/28 without the probe. Those savings depend on trusting the source rewards.

On Move the single set retains just one of the two true routes. Without a probe it scores 9/28. For example, let routes 0 and 1 pay while the model predicts 0 and 2. The pair of 0 and 1 always delivers. Route 0 beats five other routes and ties with 2. Route 1 loses to 2 and ties with the other five. This gives `1 + 5.5 + 2.5 = 9` expected deliveries across the 28 offers. Substituting 9/28 for the observed Joint scores on just these histories lowers overall delivery by 0.01214 on Pair and 0.00251 on Triple. These descriptive point estimates have no separate intervals or independent confirmation.

## What Skill Compression Preserved

The [Rust fit](fit.rs) called `Skills::discover` with two slots. Aligning the three sources before fitting retained both routes in 607 histories. Fitting separately and taking the aligned union did so in 561. A single successful episode is sufficient evidence of a paying source route in this game because failures can hide a delivery and misses never earn a false success. Hits retained both routes in 747 histories. Its advantage over the pooled fit on Reuse was 0.00233 on Pair and 0.00316 on Triple. Both signs reversed on Move.

If two routes diverge after their first step, discovery can start a skill at the junction. Requiring a command available from the root left 253 empty libraries. Allowing a witnessed first step to reach the skill left three. The [compression results](../../../../measurements/samples.md) (`compression.tsv`) separate library sizes and force the same probe at route zero as a diagnostic. With the selected probes, keeping suffixes improved delivery over the root requirement by 0.00560 and 0.01102 on Reuse. It hurt by 0.02937 and 0.02820 on Move. Retaining less source evidence can help when that evidence goes stale.

## Costs and Scope

The [ledger](../../../../measurements/samples.md) (`costs.tsv`) counts a complete route as three primitive steps. The simulator computes endpoints directly. These are charges for equivalent interactions. No rule queried a neural network. Offline scoring integrated all 28 offers and added no deployment steps.

| Starting Point | Source Steps | Target Steps without Rewards | Target Steps with Rewards | One Deployment | Total |
|---|---:|---:|---:|---:|---:|
| Transfer from scratch | 144 | 24 | 3 | 3 | 174 |
| Transfer with existing demonstrations | 72 | 24 | 3 | 3 | 102 |
| Prepared source or Structure | 0 | 24 | 3 | 3 | 30 |
| Prepared source, no reward probe | 0 | 24 | 0 | 3 | 27 |
| Target only, route zero | 0 | 0 | 3 | 3 | 6 |
| All rewards observable | 0 | 0 | 24 | 3 | 27 |

With no target reward, Hits already delivered at rates of 0.44001 and 0.41395 on Reuse. Its rates on Move were 0.33524 and 0.32357. Adding one observation under Joint gave no clear gain on Move. If all eight observations can return rewards for the same cost, using them directly achieves 13/28 for fewer steps than Structure. A case for transfer here requires a scarce reward channel.

The table charges one deployment and reports its success separately from the probe. As a post hoc check, suppose an unpaid probe displaces one ordinary offer and leaves n later offers with the same rewards, frozen rankings, and no further feedback. After common setup both options use `3 (n + 1)` steps. With Before delivery B and Joint delivery J, the net gain in expected points is `n (J − B) − B`. On Reuse, the [observed gains](../../../../measurements/samples.md) (`contrasts.tsv`) of 0.02274 and 0.04090 per later offer require **at least 20 later offers on Pair and 11 on Triple** for a positive point estimate. With just one later offer, the losses are 0.41727 and 0.37305 points. If the probe also earns points, add its expected payment. The registered comparison measured delivery on a later offer and did not test these thresholds.

Development, validation, and both panels used 928 histories. Across the 3,232 cases, 52,128 reward requests shared 6,237 distinct probes within cases. Together with 66,816 demonstration steps and 107,520 steps without rewards, they cost 193,047 steps. The 3,712 Rust fits comprised three separate and one pooled fit per history. Value checked 240,192 assignments across branches, of which 120,096 survived. The [protocol](protocol.md#amendments-before-the-freeze) separates public checks from these costs.

Validation used 128 histories and 22,695 shared steps. Tuning one transfer rule on five fractions without sharing probe results across fractions would require `128 × (144 + 24 + 15) = 23,424` steps. Structure would require 4,992. Probe reuse reduces these amounts. Neither comparison equates computation time or the cost of acquiring demonstrations.

Keep these rules experimental. This game assumes a known topology, exactly two paying routes, deterministic target payments, and no false successes in the source. A useful next test would give a player the same reward budget for either checking the source assumptions or separating proposed maps, while allowing the target to produce noisy outcomes.

## Reproduction

Run the [ordinary tests](test_alias.py) without any records from the repository root.

```sh
d=crates/bench/compare/compute/transfer/alias
python3 -BS "$d/test_alias.py"
```

For the [full review](review.py), import the `compute-alias` group using the [offline instructions](../../../../measurements/README.md#import-and-use-records-offline). The [independent reconstruction](independent.py) regenerates the source histories, checks the Rust fits by a count rule specific to this tree, enumerates the possible mergers, and replays every choice. It shares the random number generator and study labels with the collector. Collection and review both use [the same code](compare.py) for validation selection and summary statistics. The review checks those tables for consistency.

```sh
scripts/test/compute alias
```

To repeat collection without the archive, use the [measured sources](source.sha256) and a new record directory.

```sh
mkdir -p archives/lab
work=$(mktemp -d archives/lab/alias.XXXXXXXX)
python3 -BS "$d/collect.py" --records "$work/records"
python3 -BS "$d/review.py" --records "$work/records"
```

The [collector](collect.py) uses Python 3.11 or later and Rust 1.91 or later. It checks the [local seed draws](../../../../measurements/samples.md) (`seeds.tsv`) against the [commitments](protocol.md#local-commitments-and-stop-rule), freezes the [selection](selection.sha256) before the two panels, and verifies the [uncompressed](streams.sha256) and [compressed](records.sha256) hashes. The draws had no external custodian or timestamp. Both panels finished before inspection.

We used Python 3.12.12 and Rust 1.101.0 with edition 2024, `-C opt-level=3`, and `-C codegen-units=1` on x86-64 Linux. One logical CPU of [HW4](../../../../measurements/hardware.md) ran the build, smoke checks, and collection in 62.5 seconds during other CPU work. A separate replay took 9.5 seconds. A second check under Python 3.15.3 verified a backup. An additional local calculation reproduced the 34 normal intervals, 64 severe event bounds, and probe costs. The distributed review does not include that calculation. These timings describe the full jobs and cannot rank individual policies.
