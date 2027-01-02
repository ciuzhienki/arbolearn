# Spend More Visits on Likely Histories

What happens after a second simultaneous decision? With a correct 80/20 prior, both players gained by reserving more visits for histories they expected to encounter. Reversing the prior hurt the reporter in 356 of 512 seed pairs. A wrong belief can divert work away from the common case.

In this [game](../../../../../../examples/generalization/multistage.rs), the guesser wants to match the reporter, who gets paid for telling the truth. Between rounds both players see a 90% reliable cue. Switching actions costs 0.125 in the second round. Each player remembers their own first move. Only the reporter knows the actual bit. The players learn the result at the end.

## Fixed Cost

All allocations spend 672 transitions, counting the public chance event. **Equal** gives 32 simulations to each of the 15 information sets. **Split** changes only the opening reports to 48 visits for the more likely bit and 16 for the other, retaining 32 each for an even belief. **Reach** also distributes the closing visits by how often each player expects to reach each history. A minimum of eight visits preserves coverage.

The table gives mean payoff changes for Reach against Equal. Each [panel](protocol.md) contains 256 paired seeds. Average both orientations of the 80/20 prior within seed. Scores always use the true prior.

| Believed Probability of the Common Bit | Guesser, First | Guesser, Second | Reporter, First | Reporter, Second |
|---|---:|---:|---:|---:|
| 0.8 | +0.00785 | +0.00833 | +0.03396 | +0.03464 |
| 0.5 | +0.00178 | +0.00197 | +0.01603 | +0.01663 |
| 0.2 | +0.00113 | +0.00153 | −0.01103 | −0.00922 |

With the correct prior, the guesser lost on 19 seeds in each panel. The reporter lost on two and six. Holding the opening policies fixed by comparing Reach to Split, the reporter gained 0.02730 and 0.02806, with no losses in either panel. Under the reversed prior both comparisons turned negative for the reporter.

The [full results](../../../../../../crates/bench/measurements/samples.md) (`summary.tsv`) separate changes in each strategy by crossing them against both fixed opponents. With accurate beliefs, changing the guesser alone contributed 0.00388 and 0.00391 to the guesser's improvement over Equal. Changing the reporter contributed 0.00397 and 0.00442. Against a truthful reporter the guesser gained 0.00815 and 0.00841. The game is small, and the second search assumes a fixed opening policy. These comparisons do not establish an equilibrium.

## Reproduce

Each [record](../../../../../../crates/bench/measurements/index.md#general-signal-allocation) stores the seed, majority bit, belief in tenths, and allocation. Then come 15 pairs of visit and True-action counts and the two scores. The first three keys are the public guess, False report type, and True report type. For each of those roles the closing keys run in order of cue and own previous move, False before True. The [review](review.py) verifies every budget using exact fractions and recomputes the payoffs by conditioning on the bit and cue. Both x86-64 and AArch64 produced identical CSV for all 9,216 fits.

Run from the repository root in Bash.

```sh
set -e -o pipefail
d=docs/performance/generalization/replication/allocation/multistage
(cd "$d" && sha256sum -c protocol.sha256 && sha256sum -c records.sha256)
python3 -BS "$d/review.py" | diff -u "$d/summary.tsv" -
python3 -BS "$d/test_review.py"
cargo test --release --locked --example generalization games::multistage::tests::collect -- \
  --exact --ignored --nocapture --test-threads=1 |
  grep '^stages,' | cmp <(xz -dc "$d/stages.csv.xz") -
```
