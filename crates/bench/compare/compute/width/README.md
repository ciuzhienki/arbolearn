# How Many Visits Does a Decision Need?

Keep the current play default. None of the ten adaptive methods significantly reduced regret against the tuned fixed policy in the 80 primary comparisons. Sixty significantly increased it after the [registered correction](protocol.md#evidence). All eight winners selected on development and validation used the mean of two separately fitted forecasts. This advantage merits a [follow-up with the same mean prior for all arms](benefit/protocol.md).

The [protocol](protocol.md), [seed commitments and source fingerprint](../../../measurements/samples.md) (`registration.json`), [fixed finalists](../../../measurements/samples.md) (`selected.tsv`), and [analysis lock](../../../measurements/samples.md) (`frozen.json`) separate tuning from the two blind panels. The [revealed seed salts](../../../measurements/samples.md) (`seeds.json`) are identical to the small seed file in the archive. This study, the [gain study](benefit/README.md), and the [minimum-budget study](floor/README.md) run from source alone. This comparison uses the public Rust model planner. Every root has one initial model row. Redistribution sees only the eight current states and their paid prefixes.

The tuned comparison changes several things at once. Its fixed policies use mean priors, while the adaptive arms here use the first head for priors and can consult the second for disagreement. Three chosen fixed policies also cap depth. Comparing to them tests the complete policy under a common visit limit. It cannot isolate adaptation or imply equal inference cost. On contracts and the small lake, all four finalists tied within each budget. Their names broke exact ties and do not establish that one interior rule won.

## Coverage and Decisions

On 32 contracts with 32 visits, the play control admitted every optimum across 1,536 roots. Narrowing to eight missed fourteen but improved the final choice on average. All four rows below used exactly 49,152 recurrent model calls. Depth is the mean maximum number of recurrent edges.

| Policy | Mean Width | Optimum Admitted | Optimal Choices | Depth | Regret |
| --- | ---: | ---: | ---: | ---: | ---: |
| Play control | 16 | 1,536 | 826 | 4.00 | 0.18819 |
| `Spec::adaptive` with zero noise | 8 | 1,522 | 851 | 11.00 | 0.16402 |
| Forecast disagreement | 11.81 | 1,536 | 841 | 8.76 | 0.17345 |
| Tuned fixed, mean prior | 8 | 1,533 | 931 | 11.00 | 0.12618 |

The adaptive specification cut mean regret by 0.02417 against the play control. The marginal 95% paired interval for that reduction was 0.01267 to 0.03567, with adjusted `p = 0.00601`. It won 58 decisions and lost 28, eight severely. In blind panel A, pool 88, slot 7, replacing offer 25 with 16 cost 1.299. Disagreement reduced regret by 0.01474 with adjusted `p = 0.04793` and one severe loss. These were the only two significant improvements against the play control among 80 comparisons.

## Budget Allocation and Stopping

For stopping, the drift floor uses the range of the first forecast. A zero-variance difference has registered probability one, including for the one-sided test. Identical regret on contracts thus fails to establish acceptable regret statistically.

The `gain` policy shifts visits across eight roots. At 32 visits on both wide tasks it had identical regret to assigning the four longer searches in input order. On contracts, at the halfway read, sixteen candidates had only one visit each. No repeat of a shared action could reveal a change in Q. Against the ordinary 32-visit control it increased mean regret by 0.04757 and lost 169 decisions, 85 severely. At slot 6 of pool 52 in panel A, offer 22 instead of 29 lost 3.237. A higher visit budget for some roots did not compensate for cutting others short.

On slippery `CliffWalking`, the stability stop saved 5.19 and 34.92 model rows per decision against the play control at 32 and 128 visits. It passed both registered tests for savings and acceptable regret at both budgets with zero severe losses to that control. Against the tuned fixed policy with a two-edge horizon, stopping spent **11.09 and 75.67 more rows** and lost severely once and twice respectively. In panel A, pool 10, slot 6, at 128 visits, selecting Right instead of Up at state 27 lost 33.023. Zero observed severe losses in 192 independent pools still permits a 95% upper bound of 1.55% per pool.

Rare losses dominate some comparisons. On the cliff at 32 visits a single loss of 33.012 to the tuned policy accounted for 83% of the mean regret difference from the play control. At 128 visits that control also spent 110.59 more rows per decision. The two controls matched actual rows across every contract pool and on inventory at 128 visits.

On the larger lake the small lake's tuned controller lost 0.000076 in mean return to the play control at 32 visits and gained 0.000058 at 128. The map was held out from tuning. Every fit covered all legal rows. These are root decisions with an optimal continuation, so the results do not establish better episode returns under repeated planning.

## Read the Tables

- The [blind matrix](../../../measurements/samples.md) (`matrix.tsv`) gives exact action counts, mean width, mean return, mean regret, totals for visits and model rows, mean maximum depth, and microseconds per root. `admitted` counts roots with an optimum in the initial menu, `tried` requires a visit, and `hits` requires the played action. `expired` counts unused visits. `cached` counts visits with no new row. The fixed names encode prior, interior rule, candidate cap, and depth limit. An omitted prior means the first forecast and zero depth means unrestricted. `matched` recombines the fixed results under rotated stopping budgets and has no independent timing.
- The [paired comparisons](../../../measurements/samples.md) (`paired.tsv`) show changes in regret and model rows per decision. Positive changes mean more regret or cost. `matched` here counts pools with equal actual calls. The two panel means, pooled intervals, worst examples, and sensitivity to an additional extreme pool are separate. `upper` bounds the probability of any severe loss per pool. `holm`, `margin`, and `savings` are corrected probabilities. Dashes indicate descriptive tests or absent losses.
- [Collection costs](../../../measurements/samples.md) (`costs.tsv`) include the fixed grid, diagnostics, rejected controls, and extra map. Each architecture ran 3,129,344 decisions, 249,075,664 visits, and 171,615,463 model rows. Both consumed the same 13,234,176 fitting observations, shared across methods. Blind outcomes alone account for 2,375,680 decisions per architecture.

## Reproduce

Use Python 3.11 or later and the standard library. Run these commands from the root of the [registered source copy](../../../measurements/README.md). The small tests need no records. The complete audit additionally requires the width directory of the experiment archive, passed below as `records`. It verifies the [digests](records.sha256), rebuilds both selection stages and all tables, and compares every field except clocks across both architectures. The independent [Python reference](oracle.py) regenerates states, solves the tasks, and reconstructs menus. The [reader](audit.py) checks actual visits, stopping, and redistribution. Missing data fails the audit.

```sh
study=crates/bench/compare/compute/width
mkdir -p archives/lab
work=$(mktemp -d archives/lab/width.XXXXXXXX)
python3 -BS "$study/test_review.py"
python3 -BS "$study/build.py" --work "$work" --check
```

For fresh fits use the registered sources and the salts supplied here. These commands need no archive. The runner uses exclusive output creation. The final command checks selection, decisions, and paired comparisons on the new panels without a cross-architecture claim.

```sh
python3 -BS "$study/build.py" --work "$work"
for panel in dev validation blind-a blind-b
do
  python3 -BS "$study/collect.py" --program "$work/width" --workers 3 \
    --seeds "$study/seeds.json" --panel "$panel" --out "$work/$panel.tsv.gz"
done
python3 -BS "$study/replay.py" --panels "$work"
```

With archived measurements available, run the complete offline audit. The optional repeat check compares decisions and measured work while allowing clocks to differ.

```sh
cmp "$study/seeds.json" "$records/seeds.json"
python3 -BS "$study/review.py" --records "$records"
python3 -BS "$study/review.py" --records "$records" --repeat dev "$work/dev.tsv.gz"
```

Collection used Rust 1.101.0, locked release libraries, and `rustc -O`. The x86-64 processor was [HW4](../../../measurements/hardware.md) with three workers. For AArch64, `build.py --arm` used Zig 0.17.1 to link `width-arm` for Linux with glibc 2.31. Four workers ran on [HW1](../../../measurements/hardware.md) cores. Each worker completed one pool at a time. Clocks include allocation and synchronous inference through the final recommendation, excluding graph inspection, compression, and transfer. Workers shared CPU resources with compression and other jobs. Timing is descriptive. All non-timing records matched across processors.
