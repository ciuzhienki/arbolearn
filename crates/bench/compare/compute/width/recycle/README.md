# Reusing Visits Saved by Early Proofs

**Checking proofs before switching traded some mean payoff for protection against declines.** In five by five Hex with nine empty cells and 64 visits per root, we redistributed the full unused allowance by taking turns. On the same searches, taking the latest recommendations turned 523 losses into wins and 135 wins into losses, a mean gain of 0.01895 over stopping early. Requiring a proof improved 224 of 40,960 decisions and worsened none, a mean gain of 0.01094. Either readout used 30.32% more visits than stopping early.

With full reuse on Hex, Priority did significantly worse than taking turns at 32 visits. At 64, too few pools differed to resolve the comparison. A fixed extension at 64 gained 0.01128 with protection but exceeded the pool budget in 950 of 5,120 pools. Taking turns respected every pool budget. Keep the defaults. For workloads that already reserve a shared allowance, a simple rotation with proof checks merits testing against the deployed schedule.

## What Is Protected?

We used **Long**, the [previously selected fixed schedule](../../../../measurements/samples.md) (`../proofs/selected.tsv`), as the deployed policy. It plans H = 3B/2 visits below the root and pauses at B, unless a proof ends the search earlier. We froze each first recommendation a. For the eight independent positions in each pool, the remaining allowance S was 8B minus actual visits. The limited version allowed up to B of those saved visits across the whole pool. The full version allowed all S. We continued only unfinished graphs and stopped at H. No deployed allocation exceeded 8B visits.

At the last paid readout let c be the latest recommendation. With exact optimal payoffs V and sound bounds for the original mover, the [decision rule](policy.py) permits a switch only if

```text
V(c) ≥ lower(c) ≥ upper(a) ≥ V(a).
```

Otherwise keep a. All terms come from the same game, player, and continuation objective. The two middle terms are current bounds on the two moves. Unknown values span the full range from −1 to 1. Equality permits a tie. A stronger rollout estimate alone cannot authorize a change.

The guarantee applies **only relative to Long**. For example, on Hex at 64, full rotation still turned 503 wins of Native, which declares a horizon of B, into losses. Its mean payoff exceeded Native by 0.03843. Those two starting policies can already disagree before any reuse. The argument also assumes valid game rules, graph keys, and bounds. It does not establish realized outcomes against fallible opponents or cover model error.

## How Much Did Reuse Help?

Each primary setting had two new panels of 2,560 pools each. There were 40,960 positions per game, shared across budgets, with different streams across games and panels. We scored each choice by perfect continuation, using 1 for a win, 0 for a draw, and −1 for a loss. Both easy and difficult positions count. The [group totals](../../../../measurements/samples.md) (`groups.tsv`) show no repeated boards. At least two moves had distinct payoffs in 14,219 Othello positions with five empty squares and 19,182 Hex positions.

**Cycle** takes turns, skipping completed roots. **Priority** first defers roots that can already switch safely. Among the others it favors the lowest current estimate for the original move. It updates after each extra visit. Both spend exactly the same number of visits in every pool. They can still evaluate different numbers of positions and simulate different amounts of play.

The [selection](../../../../measurements/samples.md) (`selected.tsv`) used separate development and validation sets of 768 pools each per game. We tried three turn sizes and three priority scores for each budget and allowance. The weak move and disagreement scores tied in protected total payoff on both sets in every setting. The stated tie order selected the weak move score. This provides little evidence for preferring that score. The third score measured the share of exact root actions. It missed the development cut in all eight settings, six by tie order. On validation it outscored the selected rule in five settings.

The intervals below are marginal 95% intervals for mean gains over Long. A **pass** requires both panels to exceed the registered minimum of 0.0025 and a two-sided Holm probability below 0.05 after testing against that margin. A gain of 0.0025 equals one additional loss turned into a win per 800 decisions. The family of 24 also includes the eight comparisons of Priority with Cycle at zero margin. With fewer than 32 nonzero pool differences or a constant difference, the [analysis](review.py) uses probability one.

| Game | B | Allowance | Cycle Turn | Cycle Gain and Interval | Priority Gain and Interval | Payoff Pass |
| --- | ---: | --- | ---: | ---: | ---: | --- |
| Othello 5 | 32 | Limited | 1 | 0 [0, 0] | 0 [0, 0] | Neither |
| Othello 5 | 32 | Full | 1 | 0 [0, 0] | 0 [0, 0] | Neither |
| Othello 5 | 64 | Limited | 32 | 0.00271 [0.00206, 0.00336] | 0.00229 [0.00171, 0.00288] | Neither |
| Othello 5 | 64 | Full | 1 | 0.00259 [0.00196, 0.00321] | 0.00249 [0.00188, 0.00310] | Neither |
| Hex | 32 | Limited | 1 | 0.00449 [0.00358, 0.00540] | 0.00366 [0.00283, 0.00450] | Cycle |
| Hex | 32 | Full | 16 | 0.01055 [0.00916, 0.01194] | 0.00850 [0.00725, 0.00974] | Both |
| Hex | 64 | Limited | 32 | 0.00703 [0.00589, 0.00817] | 0.00581 [0.00475, 0.00687] | Both |
| Hex | 64 | Full | 8 | 0.01094 [0.00948, 0.01240] | 0.01104 [0.00957, 0.01250] | Both |

**All seven passing Hex gains over Long required more work.** That comparison explicitly allows spending unused visits. The registered work check applies between allocators. Priority must match Cycle's visits in every pool and use at most 102% of Cycle's visits, evaluation rows, and rollout steps separately on each panel. Timing is separate. In [paired.tsv](../../../../measurements/samples.md) a gain at comparable work requires `gain_ok`, `work_a`, and `work_b` all equal to one. All eight allocator comparisons met the work tolerance. None showed a gain for Priority. Applying the same 102% screen to Long as a diagnostic also leaves no passing gain.

For Othello at 32, all protected changes tied. The zero sample intervals describe this sample only. At 64 the protected Cycle improved 73 positions under each allowance. The number of changes alone can be misleading. With the full allowance only 73 of 4,791 changes improved payoff, including 33 losses rescued as wins.

With nine empty squares, the separate [negative control](../../../../measurements/samples.md) (`opportunities.tsv`) used 512 blind pools per budget. It had no spare visits at 32 and just six visits in one pool at 64. Neither protected rule changed a move there. Without protection, Priority changed one loss into a win at 64 under each allowance. These results are descriptive.

### Where Can Order Matter?

When S covers all remaining visits up to H or an earlier proof, every allocator finishes at exactly the same endpoints. There is also no allocation choice with zero savings. The table divides all 5,120 pools in each setting by the allowance actually available. The final column counts pools with different protected total payoffs under Cycle and Priority.

| Game | B | Allowance | Enough for All | No Savings and Unmet Demand | Positive and Binding | Different Payoffs |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Othello 5 | 32 | Limited | 0 | 3,232 | 1,888 | 0 |
| Othello 5 | 32 | Full | 0 | 3,232 | 1,888 | 0 |
| Othello 5 | 64 | Limited | 695 | 114 | 4,311 | 56 |
| Othello 5 | 64 | Full | 1,113 | 114 | 3,893 | 34 |
| Hex | 32 | Limited | 263 | 84 | 4,773 | 76 |
| Hex | 32 | Full | 2,894 | 84 | 2,142 | 75 |
| Hex | 64 | Limited | 981 | 14 | 4,125 | 112 |
| Hex | 64 | Full | 4,006 | 14 | 1,100 | 30 |

For Hex at 64 with full reuse, the 4,006 pools where both methods could finish contributed 376 payoff units to each gain. The 1,100 constrained pools contributed 72 to Cycle and 76 to Priority. Only 30 pools differed, below the evidence threshold. At 32 with full reuse, the common contribution was 240. The constrained pools added 192 for Cycle and 108 for Priority. The overall paired difference of −0.00205 for Priority had a marginal interval from −0.00289 to −0.00121 and adjusted probability 0.0000348.

This comparison changes turn size, deferral, and ordering at once. For a descriptive breakdown at 32 with full reuse on Hex, a one visit turn gained 0.01021. Keeping that turn and deferring roots with an acceptable switch reduced the gain to 0.00825. Adding the priority score gave 0.00850. At 64 the corresponding gains were 0.01079, 0.01050, and 0.01104. The [deployment table](../../../../measurements/samples.md) (`deployment.tsv`) labels the first two controls `one` and `defer`.

## What the Guard Accepted

No protected readout lost payoff against Long. The [risk table](../../../../measurements/samples.md) (`risks.tsv`) distinguishes four reasons for a switch. On Hex with 64 visits and full reuse, Cycle accepted 2,728 changes. In 2,511 cases it proved only that the original move loses, in 201 only that the new move wins, and in 16 both. There were 224 improvements, of which only 16 had strict separation of the bounds. Equality accounted for the other 208 improvements and 2,504 ties. In Othello, the bounds can also meet at a draw. That happened 30 times under Cycle at 64 with full reuse.

Both Cycle readouts used identical visits. We count individual wins (W), draws (D), and losses (L) relative to Long. The first three result columns describe protected decisions. The final five show the mean gain and selected transitions for the latest recommendation without protection. The gain includes all changes involving draws.

| Game | B | Allowance | Protected Changes | Improved | Protected L → W | Latest Gain | L → W | W → L | W → D | D → L |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Othello 5 | 32 | Limited | 132 | 0 | 0 | 0.00037 | 6 | 0 | 1 | 1 |
| Othello 5 | 32 | Full | 133 | 0 | 0 | 0.00037 | 6 | 0 | 1 | 1 |
| Othello 5 | 64 | Limited | 4,363 | 73 | 38 | 0.00286 | 42 | 0 | 0 | 12 |
| Othello 5 | 64 | Full | 4,791 | 73 | 33 | 0.00313 | 45 | 1 | 0 | 17 |
| Hex | 32 | Limited | 2,263 | 92 | 92 | 0.01411 | 499 | 210 | 0 | 0 |
| Hex | 32 | Full | 2,717 | 216 | 216 | 0.02266 | 626 | 162 | 0 | 0 |
| Hex | 64 | Limited | 1,721 | 144 | 144 | 0.01187 | 325 | 82 | 0 | 0 |
| Hex | 64 | Full | 2,728 | 224 | 224 | 0.01895 | 523 | 135 | 0 | 0 |

The [case list](../../../../measurements/samples.md) (`cases.tsv`) retains the first worst decline and the first protected improvement when present. In Hex panel A, pool 63, slot 5 at 64 with full reuse, taking the latest move after 96 visits would replace winning square 10 with losing square 21. The lower bound was −1 against the original upper bound of 1. The guard rejected the switch. In pool 6, slot 4 it accepted square 12 over square 9 with both bounds at 1, turning a loss into a win. Indices start at zero.

The empirical check counts pools with at least one **win turning into a loss**. It excludes wins turning into draws and draws turning into losses. For example, at 64 with full reuse, unprotected Cycle on Othello passed both checks despite 17 draws turning into losses and one win turning into a loss. At 32 with limited reuse, unprotected Priority on Hex passed both despite 107 wins turning into losses.

We use all pools and, separately, pools with at least one changed action. Each one-sided exact upper limit uses 0.05/64 under a separate Bonferroni correction. Each limit must be **strictly below 5% before rounding** to pass its check. With zero reversals in 5,120 pools the upper bound is 0.14%. Fewer than 140 changed pools cannot pass the conditional check even with zero reversals. An empty denominator leaves it unresolved. At 32 on Othello, protected decisions changed in just 123 to 127 pools. Their conditional upper limits ranged from 5.48% to 5.65%, leaving this empirical check unresolved despite the mathematical guarantee.

At 64 on Hex with full reuse, protected Cycle had zero reversals in 2,181 changed pools, giving an upper limit of 0.33%. Unprotected Cycle had 133 affected pools. Its upper limits were 3.38% overall and 5.01% among 3,445 changed pools. It missed the conditional cutoff. At 32 with limited reuse, unprotected Cycle had 209 affected pools and missed both cutoffs with limits of 5.03% and 7.25%.

## Work and Time

For each allowance both allocators used the same extra visits. The table gives increases over Long for Cycle across both panels. The last three columns describe a **diagnostic fixed extension**. We mixed two adjacent visit caps to match the selected Priority visit total on validation in expectation. Its mean gains use the same guard. Its actual visit totals on test were within 0.43% of Cycle in these settings.

The last two columns count pools where the fixed extension exceeded the extra allowance and the total budget, respectively. The extra allowance is min(S, B) for limited reuse and S for full reuse. A pool above 8B also exceeded its extra allowance, so those counts overlap. For example, if B is 64 and S is 120, using 100 more visits exceeds the limited allowance but stays within 8B.

| Game | B | Allowance | Extra Visits | Visits | Rows | Rollout Steps | Fixed Gain | Fixed over Allowance | Fixed over 8B |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Othello 5 | 32 | Limited | 14,110 | 1.09% | 0.96% | 0.64% | 0.00005 | 3,359 | 3,359 |
| Othello 5 | 32 | Full | 14,121 | 1.09% | 0.96% | 0.64% | 0.00005 | 3,359 | 3,359 |
| Othello 5 | 64 | Limited | 223,695 | 9.55% | 7.40% | 4.25% | 0.00222 | 2,110 | 2,110 |
| Othello 5 | 64 | Full | 238,901 | 10.20% | 8.03% | 4.65% | 0.00247 | 2,239 | 2,239 |
| Hex | 32 | Limited | 156,662 | 17.43% | 15.74% | 12.66% | 0.00493 | 2,242 | 686 |
| Hex | 32 | Full | 276,623 | 30.77% | 27.32% | 21.54% | 0.01108 | 1,756 | 1,756 |
| Hex | 64 | Limited | 308,600 | 19.28% | 16.74% | 12.65% | 0.00498 | 2,433 | 377 |
| Hex | 64 | Full | 485,343 | 30.32% | 26.32% | 19.90% | 0.01128 | 950 | 950 |

On Hex at 64 with full reuse the nominal allowance was 2,621,440 visits across all pools. Long used 1,600,858. Cycle and Priority each used 2,086,201. Their mean payoffs were 0.35918 and 0.35928, compared with 0.34824 for Long, 0.32075 for Native, and −0.33608 for the first legal action. The [fixed comparisons](../../../../measurements/samples.md) (`controls.tsv`) are descriptive. In this setting fixed extension had a slightly higher mean than either allocator.

We timed one local worker on one [HW4](../../../../measurements/hardware.md) running x86-64 Linux with other jobs present. CPU 0 reported the `powersave` governor. On Hex at 64 with full reuse, cumulative search through each paid recommendation averaged 117.14 microseconds for Long, 184.00 for Cycle, and 184.33 for Priority. Python replay of allocation and reading the chosen actions cost another 5.69 microseconds per root for Cycle and 27.05 for Priority. Priority spent 4.75 times as long on this replay as Cycle. The work check omits these clocks.

Search timing includes setup and reading estimates and bounds after each extra visit. It excludes serialization, graph disposal, and offline labels. Replay excludes parsing, calibration, and score aggregation. We measured allocation once per method and charged its time to each readout separately. The two clocks describe costs on stored trajectories. They give no evidence about speed on a live service.

The [worker](recycle.rs) generated each trajectory once. The [trial ledger](../../../../measurements/samples.md) (`trials.tsv`) shows the full trajectory under `full`, already including the Long prefix. Across four sets, Native and Full together used 442,368 searches, 19,498,943 visits, 18,120,688 evaluations, and 80,266,025 rollout steps. Search clocks summed to 42.456 seconds. Drawing boards took 0.377 seconds and computing labels took 28.260 seconds. The [tuning ledger](../../../../measurements/samples.md) (`tuning.tsv`) charges each candidate for its own prefixes on both selection sets. These separate costs sum to 25,177,206 visits, 23,425,203 evaluations, and 99,876,814 rollout steps. Their search clocks sum to 53.965 seconds, plus 5.204 seconds for policy replay. The physical collection already contains the shared search work.

## Reproduction and Checks

The [protocol](protocol.md) fixes the pilot, comparisons, and stopping rules. The [registration](../../../../measurements/samples.md) (`registration.json`) binds the [sources](source.sha256), worker, and four salt commitments before development. The [selection lock](../../../../measurements/samples.md) (`frozen.json`) binds both tuning sets and choices before testing. We completed the original collection on the first attempt. Stream checks exclude the earlier studies and the pilot's range below 2 to the power 32. These local commitments have no independent custodian.

We used Rust 1.101.0, `rustc --edition=2024 -O`, a locked offline Cargo release build, and Python 3.15.3. A fresh run needs only the source checkout, the Rust toolchain, and Python's standard library. From the repository root run

```sh
d=crates/bench/compare/compute/width/recycle
mkdir -p archives/lab
w=$(mktemp -d "$PWD/archives/lab/recycle.XXXXXXXX")
python3 -BS "$d/test_recycle.py"
python3 -BS "$d/build.py" --work "$w/build" --check
python3 -BS "$d/build.py" --work "$w/build"
python3 -BS "$d/review.py" --collect "$w/build" --records "$w/records" --out "$w/results"
```

For the published positions add `--seeds "$d/seeds.json"` to the last command. Timing fields vary. To check the [saved records](records.sha256), use the matching source snapshot and set `r` to the restored records directory.

```sh
python3 -BS "$d/review.py" --records "$r"
```

The [review](review.py) replayed 110,592 game paths, one per position before crossing with the two budgets. This gives 221,184 position and budget pairs. It independently checked 701,487 legal action labels with the [Othello](../endgame/oracle.rs) and [Hex](../schedule/hex_check.rs) solvers. For Othello the [build script](build.py) changes only which sizes the checker admits. All 20,346,017 recorded action intervals contained their exact values. We verified a separate backup. In an additional check outside the registered analysis, fresh uninterrupted searches matched all 6,531 prefixes tested across 64 independent positions per game and both budgets. A separate reader reconstructed the blind allocations, costs, switch reasons, and payoff differences. Direct binomial sums and Student probabilities from the incomplete beta function at 36 digits with `mpmath` 1.4.1 confirmed the reported limits and tests.
