# A Fixed Budget for the Private-Bit Game

Under the 80/20 prior, shifting 16 of 96 visits from the rare reporting state to the common one improved both players' mean scores on both new panels. The public strategy stayed identical. The entire increase in the guesser's score came from the changed reporter. Against an honest reporter the change was exactly zero.

The [protocol](protocol.md) fixes 256 seeds per panel. Each seed uses both orientations of the prior. The [sampler](../../../../../examples/generalization/allocation.rs) records the True-action counts for the public guess and the two private reports. The [reviewer](review.py) integrates their mixed policies with exact fractions. It verifies both Rust scores and the total budget for all 8,192 fits. The first panel begins at 2677001 and the second at 2787001.

## Paired Results

Rows give visits for the guesser, common reporting state, and rare reporting state. Entries are changes from 32/32/32, averaged over prior orientations within seed, then across seeds. The [full table](../../../../../crates/bench/measurements/samples.md) (`summary.tsv`) includes standard errors and all losses.

| Visits | Public, First | Public, Second | Private, First | Private, Second | Public against Honesty, First / Second |
|---|---:|---:|---:|---:|---:|
| 64/16/16 | +0.00356 | +0.00266 | −0.03464 | −0.03911 | +0.03019 / +0.02970 |
| 16/40/40 | −0.00484 | −0.00418 | +0.01271 | +0.01335 | −0.01447 / −0.01425 |
| 32/48/16 | +0.00409 | +0.00357 | +0.01849 | +0.01830 | 0 / 0 |

The last allocation still lost on 31 and 40 seeds for the guesser, and 42 and 39 for the reporter. For 64/16/16, the guesser's own change contributed +0.00824 and +0.00777 on average, while the changed reporter contributed −0.00467 and −0.00510. The decomposition averages each change over both fixed opponents.

## Information and Search

For a fixed reporter, let `p` be the probability it reports True. The best public response scores `max(p, 1-p)`. A guesser who can see the bit can instead take that maximum separately for each conditional report distribution, then weight by the prior. The difference between these bounds is the value of seeing the bit against this reporter. The public bound minus the actual mixed score is the public strategy's shortfall.

At 32/32/32, the information gaps were 0.06829 and 0.06707. The public shortfalls were 0.09343 and 0.09173. Supplying the actual prior instead of a uniform search belief gained 0.00892 and 0.00818 against the unchanged reporter. The score always uses the actual prior. These quantities describe different interventions and should not be added together as potential gains.

## A Second Decision

The [two-round game](multistage/README.md) gives both players another move after a noisy public cue. It tests whether allocating visits according to the probability of reaching a history helps when the assumed prior is accurate, uniform, or reversed.

## Reproduce

Run from the repository root with Bash. Each data record contains the seed, majority bit, three budgets in public/False/True order, the public belief in tenths, the corresponding three True-action counts, and the two utilities.

```sh
set -o pipefail
d=docs/performance/generalization/replication/allocation
python3 -BS "$d/review.py" | diff -u "$d/summary.tsv" -
cargo test --release --locked --example generalization games::allocation::collect -- \
  --exact --ignored --nocapture --test-threads=1 |
  grep '^signal,' | cmp <(xz -dc "$d/counts.csv.xz") -
```
