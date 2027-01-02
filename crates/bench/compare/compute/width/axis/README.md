# Does Another Player's Unit Change My Move?

**Yes. Keep Axis experimental and stop here.** In 512 paired comparisons, multiplying or dividing player one's payoffs by 32 changed the library's move 44 times. The search changed moves 30 times even when another player was deciding at the root. Separate scales for each player prevented every observed switch. So did an existing transform and an ordinary change of input units. Axis missed the [risk and cost limits](../../../../measurements/samples.md) (`gates.tsv`).

## Design

The [effective protocol](protocol.md) supersedes two planning drafts. The [local registration](../../../../measurements/samples.md) (`freeze.json`) covers the constant-mean correction, both binaries, the candidate, the [seed commitments](../../../../measurements/samples.md) (`commitments.json`), and the analysis. No external service attested to the dates. Eight new starts per family selected one fixed rule before the two screening groups ran. Both groups contribute to one screen of 32 Rolit positions and 32 bargaining games. They do not constitute independent confirmation.

T16 uses Sequential Halving with up to 16 candidates, Tracking, Standardized, and zero root noise. Its denominator pools squared errors from different movers. [Axis](candidate.patch) uses the same observations for every player, maintaining a separate sum for each coordinate. A mover reads their own scale at selection, elimination, and final recommendation. Range divides all model outputs and proof bounds by each player's known full payoff width before calling T16. G16 uses Gumbel with zero root noise. [Selection](../../../../measurements/samples.md) (`selection.tsv`) chose PUCT at 0.4 with first play urgency 0.2 in Rolit and UCT at 1.4 in bargaining. The direct baseline takes the first move of maximum prior weight. It uses no search and runs once per instance and prior before counting the reverse timing pass.

We score the chosen action by exact backward induction. Each subsequent mover maximizes their own payoff, breaking ties in action order. We also reverse those ties. This measures one decision against optimal continuation. The local priors use piece counts after a move or shares of the pie. Neither the priors nor the fixed leaf estimates see future solutions.

## Action Stability

The [detail table](../../../../measurements/samples.md) (`detail.tsv`) separates two questions. Rows marked `units` compare each method to itself in the original units. Rows marked `Axis_vs` compare Axis with a control in the same units. Each combination below uses both budgets and both priors. The same 64 starts supply every method and direction. Alternating the root player label balances counts across two different subsets of starts.

| Unit Change for T16 | Decisions | Switches | Severe Losses | Severe Gains |
| --- | ---: | ---: | ---: | ---: |
| Multiply the other player's utility by 32 | 128 | 13 | 4 | 0 |
| Divide the other player's utility by 32 | 128 | 17 | 1 | 0 |
| Multiply the root mover's utility by 32 | 128 | 9 | 4 | 1 |
| Divide the root mover's utility by 32 | 128 | 5 | 2 | 1 |
| Multiply or divide all utilities together | 512 | 0 | 0 | 0 |

Changing one player affected 341 root summaries, 300 work records, and 39 payoffs. Eleven of the 44 switches lost at least one tenth of the payoff range. Axis, Range, and G16 each kept all 1,024 actions, physical root summaries, and work records unchanged under these unit changes. This sample uses exactly representable powers of two. Different rounding, the fixed noise floor, or priors that change with units can break this behavior. Changing all units together did affect the selected index controls, with 61 switches in 256 Rolit decisions and 92 in 256 bargaining decisions.

Two [observed switches](../../../../measurements/samples.md) (`worst.tsv`) show why this matters.

- On `a.B.14`, the pie was 13, the horizon three rounds, and the rejection discount 39/64. With 32 visits and the local prior, changing only the responding player's units from 1 to 32 shifted T16 from offer 9 to 13. The first player's payoff fell from 9 to 4.875 under every continuation tie. Both runs used 20 rows and 68 simulated moves.
- On `b.R.8`, the same change moved T16 from square 35 to 32 at 32 visits with the local prior. Payoff fell from 15 to 7. The sets of possible payoffs across all subsequent ties were {14, 15} and {7, 9, 10, 11, 12}.

## Decision Quality

Mean regret as a percentage of the full payoff range follows. Each game contributes equally within its family. Each perturbation averages both directions. See [all settings](../../../../measurements/samples.md) (`quality.tsv`) for physical returns, hits, coverage, requests, and times by budget and prior.

| Method | Rolit Native | Rolit One Player | Bargaining Native | Bargaining One Player |
| --- | ---: | ---: | ---: | ---: |
| T16 | 3.038 | 3.429 | 19.930 | 20.054 |
| Axis | 3.125 | 3.125 | 19.930 | 19.930 |
| Range | 2.951 | 2.951 | 19.930 | 19.930 |
| G16 | 3.516 | 3.516 | 19.930 | 19.930 |
| Selected fixed | 3.971 | 3.559 | 17.883 | 18.014 |
| Direct | 5.642 | 5.642 | 37.837 | 37.837 |

Every search visited at least one action later scored optimal. In native Rolit units Axis hit an optimum 69 times out of 128 and T16 did so 64 times. Axis still averaged fewer pieces, 11.750 against 11.781. It incurred three severe losses and no severe gains across the eleven switches on eight positions. Three positions suffered a severe loss. On `b.R.7` at 128 visits with the local prior, Axis switched from square 34 to 0 and scored 7 instead of 12. The attainable scores for square 34 include both 6 and 15. The magnitude depends on subsequent tie choices.

The [21 paired estimates](../../../../measurements/samples.md) (`effects.tsv`) express gains relative to H, the native T16 selection regret within each family. H was 5.208% in Rolit and 20.435% in bargaining. We average families after dividing by H. The raw normalized difference is also shown. These two averages can have opposite signs.

- With one player rescaled, Axis gained 0.214 percentage points of the full range against T16, or 3.22% of H. The paired standard error was 2.90% of H. The simultaneous interval ran from −6.38% to 12.82% of H. The gains were 5.61% of H at 32 visits and 0.83% at 128. Reversing ties gave 4.99% overall. Bargaining contributed a single changed action. All five severe losses across 48 switches occurred in Rolit with the root mover rescaled. The two subsets where another player changed units had none. These subsets are small.
- In native units and with all players rescaled, Axis lost 0.83% of H against T16. In native units the three severe losses in 256 decisions exceeded the permitted net excess of 0.5 percentage points. The estimated gain in bargaining had zero variance in both conditions. This gives no evidence of equivalence.
- Against Range, Axis lost 1.67% of H in native units and with one player rescaled. In native Rolit, four of its twelve switches were severe losses, with no severe gains. Range itself differed from native T16 on one Rolit action. At 128 visits with flat weights on `b.R.3`, moving from 31 to 33 gained four pieces under the primary tie convention and lost three on reversal. Even normalizing a common range can change a finite precision search.
- Against selected UCT, native bargaining lost 10.018% of H, just beyond the 10% limit. Thirteen severe losses occurred in 128 decisions, including 73 switches. On `a.B.2`, 32 visits with the local prior earned 3.125 instead of 7. Even the best continuation tie for the new move earned only 3.75.

The screen passed the targeted average gain check. Other limits failed. None of the simultaneous intervals establishes a positive gain. Thirty-two different starts per family give little resolution for rare losses. Even an observation of zero affected starts would have a one-sided 95% binomial upper limit of about 9% under independent sampling. The study samples without replacement.

## Cost and Scope

The [AArch64 ledger](../../../../measurements/samples.md) (`ledger.tsv`) includes 9,440 planned decisions outside warmup, each run twice in opposite orders. Across control selection and screening, all 1,484,800 visits ran. There were 891,216 evaluation requests of one row each, including root and direct evaluations, 4,967,006 game moves, and 991,798 additional moves to compute Rolit weights. The offline oracle took 124 ms across the 80 starts. There is no model training. The separate warmups consumed 3,840 visits and 3,000 rows per processor. Full search times include constructing and releasing the search and returning the root summary. Parsing, solving labels, formatting, and releasing the returned summary are outside those times.

With one player rescaled, the family average of Axis to T16 ratios was 0.995 for rows, 1.034 for total moves, and 1.133 for time. The limits were 1.02, 1.03, and 1.05. In Rolit alone, decision time rose from 161.24 to 197.62 microseconds. In native units the family average time ratio was 1.087. The [x86-64 replay](../../../../measurements/samples.md) (`mirror.tsv`) agreed on every deterministic field. Its corresponding time ratios were 1.105 and 1.071. Those secondary clocks are descriptive. We do not infer a portable speed difference from these short measurements.

The worker used core 2 of [HW1](../../../../measurements/hardware.md). It ran the three stages in 3.344 seconds of process time and 3.342 CPU seconds in total. The pinned local replay used 3.094 CPU seconds. Building each pair of search engines, adapters, and the collector took 27.9 seconds on two local CPUs for AArch64 and 55.9 seconds on one for x86-64, including the native examples. These costs exclude prototypes, network transfers, and independent analysis.

The prototype adds a boxed slice pointer and length to every CPU search. It allocates one extra residual accumulator per additional player on the first eligible observation, except for opposite two-player payoffs guaranteed by the utility type. Updating scales costs linear work in the number of players. Measured times also reflect changed trajectories. This study cannot isolate allocator overhead. It tests the default single request selector. The examples exercise a packet, both player labels, retained statistics, root advance, and reset. They give no throughput or playing strength evidence for those paths, new units on a reused tree, GPU execution, other policies, or larger player counts.

The [protocol](protocol.md) distinguishes experimental results, candidates worth pursuing, supported options, conditional recommendations, and general defaults. These results support only the experimental grade. Known bounds give callers a simple control to test before modifying search. No public option or default changes here.

## Reproduction

Use a compute-axis source export with the [recorded library](source.sha256), Python 3.11 or later, Git, and Rust 1.101.0. The [revealed salts](../../../../measurements/samples.md) (`reveals.json`) allow a new run without any measurements. From the repository root, first run the small offline tests.

```sh
d=crates/bench/compare/compute/width/axis
python3 -BS "$d/test_axis.py"
```

Build and repeat on a Linux CPU. The builder applies the patch only in a temporary directory. Native builds run both versions of [two examples](examples.rs). In Parallel, two equally visited root actions have exact values 0 and 1 but prior weights 3 and 1. The second mover can earn 0 or u. At four visits the old score difference is 4 / √(1 + 2u²) − ln(3). Moving u from 1 to 4 flips the recommendation. In Conflict the first move earns 1 under optimal continuation and −1 on an exploratory reply. The other earns 0.75 either way. At four visits and u equal to 4, Axis drops the correct prior winner and loses 0.25.

```sh
mkdir -p archives/lab
w=$(mktemp -d "$PWD/archives/lab/axis.XXXXXXXX")
python3 -BS "$d/build.py" --output "$w/worker"
cpu=$(python3 -BS -c 'import os; print(min(os.sched_getaffinity(0)))')
taskset -c "$cpu" python3 -BS "$d/review.py" --fresh "$w/new" --worker "$w/worker"
```

For a complete archive check restore the six compressed files under `$d/records` and run the following command. This requires the [original records](../../../../measurements/samples.md) (`observations.json`). The new-run mode instead checks the deterministic fields after removing exactly two nanosecond columns per row.

```sh
python3 -BS "$d/review.py" --records "$d/records"
```

The [Python oracle](oracle.py) rebuilds opening legality, score labels, and all continuation tie sets independently of Rust. In the raw tables `case` records identify starts, first and reversed tie payoffs, preparation time, and solution time. Each `run` record gives the rule, unit change, visit budget, and prior, followed by the action, visits, rows, moves, prior probes, stop reason, root action summaries, and two timings. The summaries give each move, visit count, and physical Q bits if known. N denotes native units, P changes player one, and C changes all players. Plus multiplies by 32 and minus divides by 32. Prior 0 is flat and 1 uses game information. The quality and effects tables count work once per decision. The ledgers include both passes.
