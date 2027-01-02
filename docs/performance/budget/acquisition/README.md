# Where Should the Next Observation Go?

**Keep equal sampling as the reference.** A second model can [locate a large error in an existing policy comparison](../../returns/search-plan/dynamics/README.md). Using those discrepancies to collect training data did not reliably improve the next search. Both adaptive rules also required more computation.

## Compare Decisions After Fitting the New Models

Each fit starts with three sets of 16 observations per query. Fix the critic and priors. Compare 8 and 128 visits in model A, then measure those policies on independent model C. Pool all three sets and spend one more batch on selected queries. Run both searches again from scratch. The [protocol](../../../../crates/bench/compare/budget/acquisition/protocol.md) fixed the panels and screening rule in advance.

- Equal takes 16 new observations per query.
- Exposure favors states the two policies visit often.
- Error favors states where changing from A to C changes the estimated advantage of the longer search.

The adaptive rules use the same [packet allocator](../../../../src/alloc/_waterfill.rs) as MCTS. The extra observation count is identical for all three. Each query draws from its own random stream. Only the number of draws can differ. A grid query selects a state and an action. A contract query measures a reward.

The table shows expected return from reset for the new 128-visit policies under the true dynamics. The differences are paired means and standard errors over 256 fits per row. A positive difference favors the adaptive rule. Neither rule cleared the [screen](../../../../crates/bench/compare/budget/acquisition/protocol.md#measure-control-quality).

| Task and Panel | Equal | Error − Equal | Exposure − Equal |
|---|---:|---:|---:|
| [Lake, first](../../../../crates/bench/measurements/index.md#budget-acquisition) | 0.061173 | −0.000504 ± 0.000376 | −0.000990 ± 0.000391 |
| [Lake, second](../../../../crates/bench/measurements/index.md#budget-acquisition) | 0.060678 | −0.000273 ± 0.000420 | −0.001522 ± 0.000428 |
| [Cliff, first](../../../../crates/bench/measurements/index.md#budget-acquisition) | −9.965331 | +0.000209 ± 0.000282 | +0.000097 ± 0.000311 |
| [Cliff, second](../../../../crates/bench/measurements/index.md#budget-acquisition) | −9.964376 | −0.000557 ± 0.000300 | −0.001200 ± 0.000272 |
| [Contracts, first](../../../../crates/bench/measurements/index.md#budget-acquisition) | 7.938589 | +0.009385 ± 0.006545 | −0.003974 ± 0.008853 |
| [Contracts, second](../../../../crates/bench/measurements/index.md#budget-acquisition) | 7.933131 | −0.000920 ± 0.008157 | +0.011553 ± 0.009996 |

## Why the Loss Count Can Mislead

On the second Cliff panel, increasing visits hurt 134 Equal fits and 129 Error fits. The **mean loss** including zeros grew from 0.003133 to 0.003453. Mean gains fell from 0.003052 to 0.002730. Error won 103 comparisons and lost 129 against Equal at 128 visits. The largest deficit was 0.01544 on seed 31842022.

A large correction can come from a single shared action. A new search can choose a different route or action, including one that received no additional observations. The two adaptive rules only allocate to actions taken by the pilot policies when the weights are positive. They also reuse the pilot data in the final model. This experiment cannot distinguish insufficient coverage from selection bias.

## Count the Extra Work

On the second panel, Error allocated the new batch to a mean of 14.4 of 44 queries on Lake, 21.1 of 148 on Cliff, and 7.0 of 8 on Contracts. Those averages include 55, 1, and 216 fits respectively where zero signal sent the entire batch to Equal. In one Cliff fit, all 2,368 observations went to a single query.

Each adaptive rule needs two initial searches and two dynamics comparisons. The extra searches cost a mean of 1,227 recurrent rows on Lake, 4,976 on Cliff, and 136 on Contracts, in addition to 22, 74, and 2 initial rows respectively. The pilot arm pools the first three streams with no additional data or diagnostic searches. Its mean 128-visit returns trailed Equal by 0.00174 on Lake, 0.00153 on Cliff, and 0.02586 on Contracts on the second panel.

## Reproduce Both Panels

Run from the project root. The first command reads the archive alone. The replay checks the original policies, fit order, work counts, and returns for each arm. Use `--save` in place of `--replay` with a fresh output directory to create a separate archive.

```sh
src=crates/bench/compare/budget/acquisition
out=docs/performance/budget/acquisition
python3 -BS "$src/report.py" "$out"
(
  set -eu
  raw=$(mktemp -d)
  cargo test --locked --release -p arbolearn --example budget pooled::acquisition::
  for panel in description confirmation
  do
    cargo test --locked --release -p arbolearn --example budget "pooled::acquisition::$panel" \
      -- --ignored --exact --nocapture --test-threads=1 > "$raw/$panel.log"
  done
  python3 -BS "$src/report.py" "$out" --replay "$raw"
)
```

Each CSV row is one fit. For each rule, `pilot` and `extra` count observations, `active` and `peak` give the number of queries receiving extra data and the largest allocation, and `fallback` marks the return to Equal. `initial` and `recurrent` count diagnostic search rows. `roots` and `edges` count rows in the final search at each budget. `j` and `pi` give the return and action string. Terminal entries use `x`.
