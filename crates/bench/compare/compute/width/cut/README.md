# One Better Reply at a Root Cut

**Keep T16 as the default. Stop this screen.** Dots and Boxes accounted for the net gain. Nearly half came from final choices at 32 visits in that game, where the new rule could not change either elimination. In Connect Four the new cuts turned three wins into losses. The [registered screen](protocol.md) required broader gains and limited severe harm. Its failure ends sampling and leaves open which method is best.

## What Changed

T16 uses sequential halving with up to 16 candidates, Tracking, standardized values, and no noise. C16 keeps its interior estimates. Only at each elimination and the final comparison among visit leaders does C16 allow the next mover one more draw after a below-average reply. It computes the expectation from cached offers. This needs no new model prediction. A changed survivor can still change which predictions the rest of the search requests.

Each of four families has 32 fresh inputs. Each input crosses two priors, two leaf forecasts, and 32 and 128 visits. We score the first action under optimal subsequent play. No policy was deployed over a whole episode. The [matrix](../../../../measurements/samples.md) (`matrix.tsv`) gives raw and normalized regret and optimal hits per setting. Positive gains below are reductions in normalized regret. L, D, and R divide by the legal payoff span, with zero for a flat menu. F divides by two.

| Family | T16 Hits | C16 Hits | T16 Mean Regret | C16 Mean Regret | Gain | Approximate Interval | Severe Gains / Losses |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| Weighted latency (L) | 178 | 183 | 0.02835 | 0.02474 | +0.00361 | −0.00556 to +0.01278 | 0 / 1 |
| Connect Four (F) | 207 | 205 | 0.12305 | 0.13281 | −0.00977 | −0.03856 to +0.01903 | 0 / 3 |
| Dots and Boxes (D) | 93 | 131 | 0.48145 | 0.37272 | +0.10872 | +0.01045 to +0.20700 | 10 / 0 |
| Delivery (R) | 58 | 65 | 0.18722 | 0.18496 | +0.00226 | −0.01074 to +0.01525 | 0 / 0 |

Hits and severe changes count decisions out of 256 per family. [Paired estimates](../../../../measurements/samples.md) (`pairs.tsv`) average eight differences per input. In F, 23 actions changed across 16 inputs. On ten inputs the changes preserved payoffs. On one more a gain and a loss canceled. Only five input means differed. Descriptive intervals use 3.4 paired standard errors for 20 comparisons. Neither these intervals nor the spending checks establish superiority or safety.

The [risk table](../../../../measurements/samples.md) (`risk.tsv`) reports all and changed decisions and inputs separately. Severe losses affected 3 of 32 F inputs and 3 of the 16 with a changed decision. The ten severe D gains came from four inputs. The pooled check counted ten severe gains against four losses, with four inputs affected in each direction. It counts events only. A gain of three boxes cannot compensate for a lost game in another task. As a sensitivity check, gains and losses of at least a quarter of the normalization range numbered 0 and 1 in L, 3 and 5 in F, 41 and 5 in D, and 4 and 2 in R.

D contributed +0.02718 to the four-family [mean gain](../../../../measurements/samples.md) (`aggregate.tsv`) of +0.02621. L and R each [kept a positive mean after removing their best input](../../../../measurements/samples.md) (`breadth.tsv`). Without D, the mean was −0.00130. It had to exceed both 0.001 and its standard error of 0.00323. It was +0.00092 at 32 visits and −0.00352 at 128. The latter missed the budget check. F missed the −1/256 floor and exceeded the two-input limit for severe losses. These [checks](../../../../measurements/samples.md) (`gates.tsv`) share observations.

## Elimination or Final Choice

In the [paired reads](../../../../measurements/samples.md) (`mechanism.tsv`), the first letter names the tree and the second the final choice rule. At 128 visits outside D, changing the tree first (CT − TT) cost 0.00174 and changing the read next (CC − CT) cost 0.00178. The registered tree check required a positive first step. In reverse order the read cost 0.00326 and the tree cost 0.00026. The interaction of +0.00148 is the difference between the two estimates of either effect. All decompositions are point estimates.

- At 32 visits the 16-action L and D roots had too few replies to change either cut. The verifier matched counts, evidence, and work per decision. In D both rules lost the last optimal action at the first cut 29 times and at the second cut 22 times. The D gain of 0.10221 came entirely from the final read. This contributed 0.01278 to the overall mean, or 48.8%. C16 and the recursive redraw W16 each achieved 54 hits in these 128 decisions.
- At 128 visits in D, changing the tree gained 0.04883. Changing the read then added 0.06641. In reverse order the read gained 0.04297 and the tree added 0.07227. The interaction was +0.02344. The [cut counts](../../../../measurements/samples.md) (`cuts.tsv`) distinguish elimination, visit leadership, and final scoring. No proof or pruning override occurred in these T16 or C16 decisions.
- At 128 visits the first F cut moved 392 [prices](../../../../measurements/samples.md) (`quotes.tsv`) closer to the exact payoff and 160 farther away. Better local estimates need not improve the chosen action. These comparisons depend on the observed tree and include repeated inputs.

In the three severe F losses, both reads won on the T tree and lost on the C tree. Inspection of the recorded visits gives two distinct explanations. Indices start at zero.

- On input 20 with a uniform prior, informed leaf, and 128 visits, the first cut kept columns 0 and 4 under C instead of 0 and 3 under T. Only 3 and 5 won. The two survivors tied at 52 visits on each tree. C left neither winning column eligible.
- With 32 visits and plain leaves, input 22 under a uniform prior and input 27 under an informed prior each lost its only winning column at the third cut. The last visit went to column 1 instead of 0 and to column 2 instead of 6, respectively. This settled the decision by 13 visits to 12. Neither read can override a unique visit leader.

To inspect these exploratory examples, find the corresponding `H F` input and `B` prior, leaf, and budget in the archive. Each `S` line gives the method's action and its alternate read. Before the first vertical bar, each slash starts a cut with an end offset and a survivor mask over the preceding action slots. The labels file gives each legal column's score.

## Strong Alternatives and Cost

C16 failed the comparison against recursive maximization M16. It lost 0.00220 overall and 0.01237 in D. C16 beat W16 by 0.01086 and the previously selected fixed controls by 0.01498 overall. The [L and F controls](../../../../measurements/samples.md) (`../promises/selection.tsv`) used 32 earlier inputs per family. The [D and R controls](../../../../measurements/samples.md) (`../backups/selected.tsv`) used 48 each. There was no new tuning. Where the selected method duplicates T16 or W16 the same run supplies both comparisons. The [distinct comparisons](../../../../measurements/samples.md) (`distinct.tsv`) leave no L settings and only the smaller F budget. C16 lost 0.01748 to U4 in R. With informed priors, C16 lost to direct choice Z by 0.07487 in D and 0.01455 in R. This also rules out recommending C16 in those settings. C16 beat the specialized beam in L and alpha-beta in F by 0.01490 and 0.03906, respectively. These use nominal transition limits and different amounts of work.

The [costs](../../../../measurements/samples.md) (`costs.tsv`) cover 6,528 primary decisions and 4,096 additional timing runs. C16 and T16 each used 81,920 visits. They made 66,236 and 66,205 serial model calls, respectively. The largest ratio of rows within a family and budget was 1.00730 after rounding up. D and R do not count model transitions separately. Direct Z pays for a starting policy row without a leaf call. In R it computes the [quota](../backups/ship.rs) directly, so it probes zero alternatives. Search scores all eight quantities per row.

On one pinned AArch64 CPU, `decision_ns` sums per-decision medians of three runs for C16 and T16 (160.35 and 159.63 ms) and single runs for other methods. The largest family and budget time ratio was 1.017 after rounding up. All spending limits for time and rows passed. The decision clocks include recording during search. `all_ns` sums these clocks across all runs. Both exclude `audit_ns`, which covers the alternate read where applicable and inspection of the completed search. On T16 the alternate read computes the correction. This single guest measurement cannot resolve small speed differences or predict production overhead.

The two [collection phases](../../../../measurements/samples.md) (`collection.tsv`) ran in separate processes. Wall times including process overhead were 1.643 s for search and 0.580 s for exact labels. Compilation, transfer, compression, and independent review were separate. The local review under Python 3.12.12 took about 46 s.

## Reproduction

Use the `compute-cut` source export. The [local lock](../../../../measurements/samples.md) (`freeze.json`) binds the [177 source inputs](source.sha256), [protocol](protocol.md), [commitment](../../../../measurements/samples.md) (`commitments.json`), tools, and worker. It has no external timestamp. The [opened salt](../../../../measurements/samples.md) (`reveals.json`) regenerates the panel after excluding 864 earlier inputs. No collision required a redraw. The original run used Rust 1.101.0 targeting AArch64 Linux, glibc 2.43, and a single worker. The build instruments a temporary copy and needs no Cargo cache. Python 3.12.12 and 3.15.3 independently reproduced all tables with the standard library.

Run ordinary checks without the measured data. The Rust check uses Clippy and the local Rust compiler.

```sh
d=crates/bench/compare/compute/width/cut
python3 -BS "$d/test_cut.py"
mkdir -p archives/lab
w=$(mktemp -d "$PWD/archives/lab/cut.XXXXXXXX")
python3 -BS "$d/build.py" --work "$w/check" --check
```

To collect fresh clocks and decisions without an archive, continue on Linux with an available CPU. The [non-clock digests](decisions.sha256) cover every recorded estimate, offer, action, count, and exact label. Use the original target and toolchain for bitwise reproduction. Synthetic runs matched between x86-64 and AArch64. We did not repeat the entire panel on another architecture.

```sh
cpu=$(python3 -BS -c 'import os; print(min(os.sched_getaffinity(0)))')
python3 -BS "$d/build.py" --work "$w/bin"
taskset -c "$cpu" python3 -BS "$d/review.py" --source \
  --worker "$w/bin/worker" --records "$w/records" --fresh "$w/tables"
```

To verify the original archive, set `records` to the directory with exactly the [two compressed files](records.sha256). Run `python3 -BS "$d/review.py" --records "$records" --source`. Missing data or mismatches fail. The Python verifier solves all four tasks and checks the root rankings from the logged evidence. It cannot independently validate every interior visit or proof bound.
