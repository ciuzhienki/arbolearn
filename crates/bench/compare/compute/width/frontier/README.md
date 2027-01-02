# Opening Another Branch Under a Query Budget

**This study does not support adopting dynamic admission as a default.** The direct planner beat the specified library planners on the approximate return, harm, and cost gates in five of eight settings. Its dynamic admission rule cleared those gates in zero of eight comparisons against the stronger controls using identical continuation priorities and final scoring. No joint comparison cleared the distribution-free return bounds. A fast specialized solver looks useful when a menu provides valid upper bounds. The evidence for adjusting the opening schedule online is much weaker. Tuned Native had lower mean regret than the original Play rule in every setting. The design did not test Native against Play directly, so it cannot establish the better default.

Route buys a dispatch and four legs. Queue dispatches to two machines and assigns seven jobs. Each dispatch menu has 128 offers. Transition delays are hidden, deterministic, and nonnegative. A query reveals a successor and its next menu. Dynamic compares the best unopened upper value with the unfinished branches, subtracting a charge for each step to completion. It can certify a complete path or return an estimate when the budget runs out. The [protocol](protocol.md) details the prices, information boundaries, and stopping rules. The two tasks share the bounded delay generator. They test neither chance nodes nor opponents.

## First Decisions

Each row combines two independent blind panels of 1,024 worlds each. Methods and budgets share each world. C is the delay cap and B limits recurrent queries. Regret divides the difference from the optimal first action by C and assumes optimal continuation. Lower is better. The scores do not describe executing the planner through the whole episode. Fixed and Refill received separate tuning. Both selected the same underlying schedule in each of the eight settings. Their first actions agreed in every blind comparison, so one column covers both.

| Task | C | B | Dynamic | Fixed | Prior | Native | Read | Play | Zero |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Route | 2,048 | 32 | .01823 | .01994 | .01897 | .04150 | .03693 | .07243 | .21231 |
| Route | 2,048 | 64 | .00356 | .00402 | .00363 | .02495 | .02023 | .03670 | .21231 |
| Route | 8,192 | 32 | .04900 | .05470 | .05277 | .08186 | .07619 | .11085 | .41760 |
| Route | 8,192 | 64 | .01354 | .01643 | .01655 | .05404 | .04965 | .05916 | .41760 |
| Queue | 2,048 | 32 | .03287 | .03504 | .03771 | .03771 | .04376 | .06486 | .16969 |
| Queue | 2,048 | 64 | .01481 | .02002 | .01450 | .02914 | .03036 | .03883 | .16969 |
| Queue | 8,192 | 32 | .06278 | .06798 | .06925 | .07517 | .08010 | .08545 | .29776 |
| Queue | 8,192 | 64 | .04632 | .04616 | .04784 | .05412 | .06248 | .05758 | .29776 |

Fixed chooses its opening count and spacing on development and validation data. Refill may open another offer after a local proof. A subsequent check of the raw actions and charges found 1,296 extra calls across 439 world and budget pairs with no changed first action. Prior chooses the count from the initial menu. These three share Dynamic's internal ranking and readout. Native and Read tune the library's Sequential Halving with different final scoring rules. Play uses 16 root candidates without the extra proof check. All three use Tracking, standardized values, and zero root noise. Zero chooses the best initial upper bound.

On Route at C = 8,192 and B = 64, going from Native to Fixed already accounts for 93% of the reduction in regret from Native to Dynamic. The remaining reduction concerns opening schedules. Dynamic opened 10.55 offers on average and covered the optimum 1,989 times against 2,033 for Fixed. Its final choice was optimal 1,800 times against 1,771. Its mean regret from missed offers rose from .00112 to .00292 while regret within its opened set fell from .01531 to .01061. On Queue at C = 2,048 and B = 64, Dynamic covered an optimum every time and still missed it in 224 decisions.

[Reading the same graph twice](../../../../measurements/samples.md) (`readout.tsv`) isolates the final rule. On each Native graph the common maximum readout improved average Route payoff by .00439 to .00567 units of C and worsened Queue by .00122 to .00836. It took an extra 2.25 to 4.80 microseconds per decision. The independently tuned Read sometimes used a different graph. These comparisons are descriptive. Bound, Forecast, and Double used no validation tuning. In particular, using the full forecast charge for expansion improved Queue at B = 64 in both cap settings. At C = 8,192 its regret was .03665, against .04632 for Dynamic and .04423 when charging dispatch twice. Charging dispatch twice helped relative to Dynamic only in that last Queue setting. Changing the full charge alters both dispatch and later priorities. The comparison cannot isolate a bias in dispatch pricing. Do not select a transfer price on these results.

## What Passed

Admission compares Dynamic with Fixed, Refill, and Prior. Planning compares it with Native, Read, Play, and Zero. Each [claim](../../../../measurements/samples.md) (`gates.tsv`) needs favorable return, harm, and cost evidence against every relevant control. Zero participates only in return and harm. At a one-sided tail of 0.05/48, the table shows the smallest approximate lower limit for gain over each family and the largest conditional upper limit on severe harm across its references and their union. Severe means losing more than half of C relative to the reference. Conditional limits use worlds with different first actions. A positive gain limit and a risk limit below 5% are necessary but insufficient.

| Task | C | B | Admission Gain | Admission Risk | Planning Gain | Planning Risk | Approximate Planning Result |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Route | 2,048 | 32 | -.00159 | 15.08% | .01213 | 2.79% | Pass |
| Route | 2,048 | 64 | -.00081 | 38.77% | .01259 | 2.25% | Pass |
| Route | 8,192 | 32 | -.00104 | 6.67% | .01811 | 3.17% | Pass |
| Route | 8,192 | 64 | .00036 | 7.59% | .02917 | 1.42% | Extra calls |
| Queue | 2,048 | 32 | -.00283 | 7.43% | -.00254 | 4.88% | Return uncertain |
| Queue | 2,048 | 64 | -.00235 | 18.79% | .00823 | 3.48% | Pass |
| Queue | 8,192 | 32 | -.00188 | 7.28% | .00202 | 4.54% | Pass |
| Queue | 8,192 | 64 | -.00536 | 8.33% | -.00092 | 3.71% | Return uncertain |

Only Route at C = 8,192 and B = 64 cleared the approximate Admission return gate. Its gains over Fixed were .00206 and .00372 in the two panels, pooled .00289 with an ordinary paired 95% interval of [.00138, .00440]. The corrected gate used the lower limit .00052. Dynamic changed 90 decisions relative to Fixed and 87 relative to Prior. The union contained 118 changes with zero severe losses. The pooled all-world union risk upper limit was .33%. The limit among changed worlds was 5.65%. Even with zero severe cases the test needs at least 134 changed worlds. At the measured change frequency against Prior, this would take about 3,155 worlds in expectation. Neither panel was expanded. All observed pooled conditional rates were below 5%. Their upper limits prevented the Admission claim. One panel did exceed 5%. On Queue at C = 8,192 and B = 32, Dynamic lost severely to Fixed and Refill on 8 of 137 changed decisions in blind-b (5.84%) and 0 of 146 in blind-a. Pooling gives 8 of 283 (2.83%) with an upper limit of 7.28%. As a numerical check, for k observed events in n trials the upper limit is below 5% exactly when 960 times the sum of binomial coefficients C(n,j) times 19 raised to n - j for j from zero through k is smaller than 20 raised to n. Integer arithmetic confirmed the pass flags for all 216 rows.

Tail losses matter even in passing settings. Queue at C = 8,192 and B = 32 had 16 severe losses against at least one Planning reference. That is 16 of 2,048 overall and 16 of 1,476 among changed decisions. The worst 103 worlds averaged a .410C loss against the best reference per world. In blind-b world 925, Dynamic opened 11 offers including optimum 67 but reached no terminal. It picked 104 and lost 7,402 units, about .904C, against Zero and every primary reference. At B = 64 it found 67. In the decompressed file `blind-b.tsv.gz`, line 42,700 gives world seed `7048982952424382251` and the action values. The Dynamic rows on lines 42,701 and 42,707 give the two budgets. The fourth field names the decision, the sixth encodes the hexadecimal opening mask, and the ninth counts paid terminals. See [worst cases](../../../../measurements/samples.md) (`cases.tsv`), [panel risks](../../../../measurements/samples.md) (`risk.tsv`), and [paired results](../../../../measurements/samples.md) (`paired.tsv`).

The normal tails and serial clock limits are approximate. A .1% event would go unseen about 13% of the time in 2,048 worlds. This finite-sample check has limited resolution. On Route at C = 8,192 the gain bound uses R = 15. Even a hypothetical constant gain of .05 in all 2,048 worlds would yield a lower limit of about -.00038. The observed lower limit against Fixed at B = 64 was -.04737. None of the 16 family claims established positive finite-sample gains against every reference. Refill and Fixed are strongly dependent, as are the two budgets on each world. The gains also condition on a single development and validation selection. Do not count the settings as independent replications.

## Actual Work

| Task | C | B | Dynamic Rows | Width | Proofs | Dynamic Time | Fixed Time | Native Time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Route | 2,048 | 32 | 31.52 | 3.72 | 163 | 11.12 | 11.61 | 53.08 |
| Route | 2,048 | 64 | 55.73 | 5.27 | 894 | 18.31 | 18.39 | 92.18 |
| Route | 8,192 | 32 | 31.97 | 7.14 | 15 | 11.73 | 12.09 | 53.89 |
| Route | 8,192 | 64 | 62.67 | 10.55 | 191 | 22.01 | 22.58 | 92.75 |
| Queue | 2,048 | 32 | 31.94 | 4.07 | 29 | 10.40 | 10.35 | 49.14 |
| Queue | 2,048 | 64 | 61.38 | 5.30 | 369 | 17.54 | 18.37 | 81.07 |
| Queue | 8,192 | 32 | 32.00 | 8.17 | 2 | 10.67 | 10.63 | 49.43 |
| Queue | 8,192 | 64 | 63.78 | 11.26 | 35 | 19.00 | 18.76 | 81.54 |

Rows, opened roots, and microseconds are means. Proofs count global path certificates for Dynamic. [Metrics](../../../../measurements/samples.md) (`metrics.tsv`) separate missed offers from within-menu loss, include local proofs for controls with limited scope, and show initial setup, visits, terminal hits, branch checks, and generated menu entries. Each decision buys an initial menu with 128 offers, including Zero, which takes 4.26 to 4.66 microseconds here. Timing includes construction, ranking, transitions, checks, readout, and release. Two readouts share one native search and cache state. An extra clock read can affect these small times. The decision cost removes the other extraction's interval.

The [cost gates](../../../../measurements/samples.md) (`costs.tsv`) allow less than one additional recurrent query on average and less than 5% extra total time. Passing establishes a tolerance only. On Queue at C = 8,192 and B = 64, Dynamic passed the timing gate against Fixed while taking .24 microseconds longer on average. On Route at C = 8,192 and B = 64, Dynamic was 70.74 microseconds faster than Native but used 1.746 more calls. Native repeatedly visited cached terminals. On Route at C = 2,048 and B = 64, Dynamic used .862 more calls than Prior and the upper limit was 1.023. Thus one measured excess and one uncertain comparison failed the call gate. None of the primary timing gates changed with the longer correlation window or after subtracting setup. The descriptive comparison against Forecast on Queue at C = 8,192 and B = 64 passed with setup and failed after subtraction. Expect different prices with an expensive model, a different solver implementation, or another processor.

[Development](../../../../measurements/samples.md) (`development.tsv`) and [validation](../../../../measurements/samples.md) (`validation.tsv`) spent 9,478,320 of 9,797,632 possible queries selecting the [controls](../../../../measurements/samples.md) (`selected.tsv`). The two blind panels spent 6,642,473 of 6,815,744. Dynamic alone spent 759,768 of 786,432 blind queries across 16,384 decisions. The balance came from certificates and repeated terminal visits under a visit cap. The [physical totals](../../../../measurements/samples.md) (`collection.tsv`) count each distinct paid plan once, including both native extractions. Together the four panels used 363,776 initial evaluations, 16,201,319 visits, 90,840,962 generated entries including initial offers, and 8.849 seconds of measured decision work. Offline scoring enumerated 390,594,560 edges in another 2.882 seconds. These totals exclude the separate exploratory Route pilot of 256 worlds per delay cap that informed the pricing hypotheses. They also exclude compilation, record formatting, file transfer, control selection in Python, and independent audits.

The main measurements used one pinned process on CPU 2 of a four-core host [HW1](../../../../measurements/hardware.md) with glibc 2.43. No other experiment ran on that host during collection. One-minute load ranged from .16 to .30 at panel boundaries. On x86-64, all 374,016 rows matched outside clocks, including every opening mask and branch count. [Decision hashes](../../../../measurements/samples.md) (`decisions.tsv`) cover the ordered labels and all non-clock fields. The independent audit matched all 1,310,720 first-action values and replayed all 301,056 direct schedules. Only the direct algorithms have an independent planner implementation. The native searches use the same Rust library on both targets.

## Reproduction

The [protocol](protocol.md) defines the tasks, registered tests, development grid, tuning, costs, and stopping rules. The [source inventory](source.sha256) covers the compiled library modules, workspace manifests, Python inputs, compiler details, and the [commitments](../../../../measurements/samples.md) (`commitments.json`). The four [revealed salts](../../../../measurements/samples.md) (`seeds.json`) suffice to repeat the experiment without the measurements. The seeds entered the original run from separate private files. The [control lock](selection.sha256) binds the selected schedules and every development and validation field except clocks. All hashes are local.

From the repository root, use the standard library on Python 3.11 or newer. Build with the locked Rust workspace offline. A rebuild can use a different target or compiler. Use `--source` for every review and job. The [recorded configurations](../../../../measurements/samples.md) (`tools.tsv`) describe the measured binaries. The [builder](build.py) uses the default library features, locked offline release mode, single-job compilation, optimized stripped executables, and remapped paths. Both executable hashes were checked before use.

```sh
f=crates/bench/compare/compute/width/frontier
mkdir -p archives/lab
d=$(mktemp -d archives/lab/frontier-repeat.XXXXXXXX)
python3 -BS "$f/test_frontier.py"
python3 -BS "$f/build.py" --work "$d" --check
python3 -BS "$f/build.py" --work "$d"
```

Use these commands in Bash to collect new timings on the current CPU. The repeat verifies all four non-clock signatures, including action masks and work counts. It uses only the ordinary source package. For an Arm cross-build add `--arm` to the build command and use `frontier-arm` on that host. That option requires the AArch64 Linux target and Zig.

```sh
set -euo pipefail
mkdir "$d/new"
for p in dev validation blind-a blind-b
do
    python3 -BS "$f/review.py" --records "$d/new" --source --jobs "$p" > "$d/$p.in"
    "$d/frontier-run" < "$d/$p.in" | gzip -n > "$d/new/$p.tsv.gz"
done
python3 -BS "$f/review.py" --records "$d/new" --source --repeat
python3 -BS "$f/audit.py" --records "$d/new" --work "$d"
```

For the complete published review, set `r` to the restored directory containing exactly the four files in [records.sha256](records.sha256). The first command checks every byte and recomputes all reported comparisons, costs, and choices. The second enumerates all terminal action strings and independently replays each direct schedule, including tuning. If a fresh run is available, add `--fresh "$d/new"` to the first command to compare the two machines' decisions and paid work.

```sh
python3 -BS "$f/review.py" --records "$r" --source
python3 -BS "$f/audit.py" --records "$r" --work "$d"
```
