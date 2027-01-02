# Sharing Validation Starts Between Skills

**Sharing a fallback allowed more validation rounds, but the return gains depended on the seeds.** Of 65 gains across both budgets, four survived exchanging the two validation streams, 40 became ties, and 21 became losses. The [planned comparison](protocol.md) failed its criterion for a benefit on both a lake and the cliff. Keep the existing [skill selector](../../../../src/rl/options/_skills/_validation.rs) as the reference.

The [earlier study](../option-selection/) held the number of episodes fixed. Here every method has a hard limit on actual primitive steps. The recurrent teacher uses 16 MCTS visits per decision, a known model, and a converged critic. Each of 128 fresh blocks fits one slot on each of eight familiar tasks. Ordinary boundaries produce O. Ignoring entrances from closed walks produces K. Every decision uses the largest positive mean advantage over uniform play U. Ties favor U, then O. Only after selection does the [exact audit](../../../../examples/options/observed/oracle.rs) evaluate discounted return J from reset over 64 primitive steps.

[Testing both priority orders](../option-handoff/README.md) allows a second skill to start after the first one finishes. With the same step budget this improved some tasks but also reduced the number of validation starts.

## What the Budget Bought

Of 1,024 fits, 400 produced two distinct controllers. The rest give the same result under both schedules. D runs O and K on separate seeds, each paired with U. C runs O, K, and U on one seed, reusing the fallback. The [costed root](../../../../src/sampled/_work.rs) reserves up to 256 steps for D or 192 for C and refunds early exits. The tables cover the 400 competing fits. Each round adds one sample per controller.

| Cap | D Rounds | C Rounds | D Steps | C Steps | D Unused | C Unused | C Wins / Ties / Losses |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,536 | 3,999 | 5,370 | 563,528 | 574,969 | 50,872 | 39,431 | 36 / 350 / 14 |
| 6,144 | 17,425 | 22,755 | 2,404,313 | 2,419,057 | 53,287 | 38,543 | 29 / 357 / 14 |

At the smaller cap, C paid at most what D paid in 184 fits and won 17, losing three. When both paid exactly the same amount, C won five of 97 and lost one. At the larger cap, C won 11 of 157 and lost four when it paid no more. Among the 78 exact matches it won three and lost none. Early exits affect these subsets. Counts are descriptive and the two caps share trajectories.

The [summary](../../../../crates/bench/measurements/samples.md) (`summary.csv`) gives means, paired standard errors, exact conditional sign tests, and worst blocks by task and panel. Only the middle hazard passed the one-sided threshold of 0.0025 in one panel. At 1,536 steps the first panel had nine wins and no losses. The second had six wins and two losses. The slippery cliff mean at that cap changed from +3.577 to −0.131 across panels.

A [fixed-sample follow-up](../option-certificates/README.md) removes duplicate rollouts and skips visits that cannot change the decision on the original starts. It keeps each branch's assigned denominator and order.

## Isolating the Mechanism

* **Same sample count.** FD and FC take six rounds at the smaller cap and 24 at the larger. FC saved 103,450 and 414,721 primitive steps. Across both caps FC beat FD 41 times and lost 32 times. The [stream exchange](exchange.md) preserved each candidate's two fixed estimates exactly, while changing which estimates competed. None of the 41 gains survived both assignments. This diagnostic reused the same seeds.
* **Same rollouts, different quote.** L shares the fallback like C but reserves 256 steps. C admitted more rounds in 269 and 277 comparisons. Only four of those 546 changes improved J and none reduced it. A learned controller still needs its full horizon bound. The savings here come from evaluating one fewer trajectory.
* **More validation.** Raising the cap on D improved 79 of the 1,024 fits and reduced one. At middle hazard 626, D chose K after seven rounds. After 34 it estimated O at +0.175007 and K at +0.174334 and switched to O, losing 0.069347 in J. C gained in 71 fits and lost none on these seeds.

On **slippery cliff 617**, both schedules spent exactly 1,536 steps. D observed a positive gain for K and chose it. C saw all zeros in eight rounds and chose U, losing 1.386694. Exchanging the two streams reversed the result at the same cost.

On **slippery cliff 624**, C spent 1,527 steps against D's 1,530 and lost 85.932813. With six observations each, sharing the stream changed O's estimated gain from +101.775 to +44.343. K stayed at +59.131. Two extra rounds still favored K. The exact returns were −239.287 for O and −325.220 for K. Both schedules chose O after the exchange.

## Reproduce

The [checker](../../../../crates/bench/compare/options/selection/work.py) reuses the earlier [independent dynamics](../../../../crates/bench/compare/options/selection/report.py). It checks the [first](../../../../crates/bench/measurements/index.md#general-option-work) and [second](../../../../crates/bench/measurements/index.md#general-option-work) panels, rebuilds their summary, and verifies the [exchange](../../../../crates/bench/measurements/index.md#general-option-work) against the same frozen fits. The exchange table stores only validation fields for competing fits. Maximum absolute error against Rust was below 1.8e-11. Each policy map uses the [earlier labels](../option-selection/README.md). All `x` means no candidate. Each arm records rounds, primitive steps, decisions, mean gains for O and K, and the selected policy. An absent candidate has zero gain.

```sh
archive=docs/performance/generalization/option-work
python3 -BS -m bench.compare.options.selection.work "$archive"
```

The [Rust test](../../../../crates/bench/compare/options/selection/work.rs) fits the menu once per block. It applies the same positive-mean rule to each balanced prefix. To repeat on a disposable copy, run from the repository root. The reference used Rust 1.100.1 on AArch64.

```sh
set -eu
archive=docs/performance/generalization/option-work
out=$(mktemp -d)
mkdir "$out/swap"
for dir in "$out" "$out/swap"; do
  if [ "$dir" = "$out/swap" ]; then git apply "$archive/exchange.md"; fi
  for part in first second; do
    cargo test --locked --release -p arbolearn --example options "observed::selection_study::work::$part" \
      -- --ignored --exact --nocapture --test-threads=1 > "$dir/$part.log"
    grep -E '^(task,block,|slippery-|moderate-|dry-|key-|harvest,)' "$dir/$part.log" > "$dir/$part.csv"
  done
done
python3 -BS -m bench.compare.options.selection.work "$out" --swapped "$out/swap" --write
for part in first second summary swap; do cmp "$out/$part.csv" "$archive/$part.csv"; done
```
