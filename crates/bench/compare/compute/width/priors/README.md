# Does a Wider Root Improve the Choice?

**Keep the current play default.** The entropy rule had higher mean regret than fixed width two on both blind panels in all four settings. All four increases survived the [registered correction](protocol.md#evidence). Only inventory at 32 visits benefited from assigning the chosen widths to the intended states instead of shifting those widths by one position. Even there, always using two candidates gave better returns. No setting passed the [three required comparisons](../../../../measurements/samples.md) (`settings.tsv`).

## What Changed

The [earlier study](../README.md) compared adaptive policies using one forecast for their priors with fixed winners using two. Here all policies shared the standardized mean of both forecasts, fitted dynamics, critic, interior rule, and depth limit within each comparison. Every root received its own 32 or 128 visits.

Changing the number of candidates also changes the Sequential Halving schedule. With 32 visits, the sorted visit counts for four candidates were 12, 12, 4, and 4. With six they were 13, 12, 4, 1, 1, and 1. On contracts, mean maximum depth rose from 12 to 13 while mean regret increased from 0.116712 to 0.121541. A wider menu can still concentrate visits. The comparisons measure the combined effect of width and the resulting schedule.

We [committed the sources and seeds](../../../../measurements/samples.md) (`registration.json`), [locked the choices](../../../../measurements/samples.md) (`frozen.json`) before releasing either blind panel, and inspected blind results only after both panels finished. Each panel had 1,024 pools of eight decisions per task. The pools use fresh observations and fresh rates or demand within the same task families. Local withholding relied on the collection procedure. There was no external custodian. The [revealed salts](../../../../measurements/samples.md) (`seeds.json`) allow a repeat.

## Selection

Development and validation each used 64 pools per task. For each setting, development scored seven constants and 168 adaptive rules on 512 roots. The adaptive rules split the roots at a threshold near the first or second third of the observed values. There were 84 rules each for entropy and forecast overlap. Scoring reused the same seven searches per root. The adaptive family had many more opportunities to fit noise.

Validation had to select one of two constant finalists and one of two adaptive finalists, the best rule for each signal. Entropy won within its family in every setting. On validation it already trailed the chosen constant on both contract budgets and on inventory at 32 visits. See the [finalists](../../../../measurements/samples.md) (`selected.tsv`).

- Contracts used six actions at entropy up to 3.058044 and two above it.
- Inventory used two actions at entropy up to 2.872169. Above that threshold it used eight at 32 visits and four at 128.

The rule computes entropy with natural logarithms and rounds to six decimal places. The two tasks selected opposite directions. The data cannot distinguish a durable task difference from variation in tuning. On the blind contracts at 32 visits, the overlap finalist had lower regret than entropy, 0.112009 versus 0.113726. Neither beat width two. We kept the original selections.

## Coverage and Decisions

Each row covers 16,384 paired decisions. Each pair lists **fixed width two first and adaptive width second**. Coverage counts roots whose initial menu included an optimum. Every admitted action received a visit. Hits count optimal final choices. Regret measures the discounted return lost by that choice with optimal continuation.

| Task | Visits | Coverage | Hits | Mean Regret |
| --- | ---: | ---: | ---: | ---: |
| Contracts | 32 | 13,395 / 14,172 | 10,065 / 9,989 | 0.110238 / 0.113726 |
| Contracts | 128 | 13,395 / 14,172 | 10,067 / 9,939 | 0.108777 / 0.114390 |
| Inventory | 32 | 6,398 / 9,214 | 3,589 / 3,592 | 0.010864 / 0.011063 |
| Inventory | 128 | 6,398 / 7,632 | 3,599 / 3,568 | 0.010843 / 0.010995 |

All menus start with the same two actions in prior order. Widening therefore cannot decrease coverage against width two. The **shift** assigns each root the width of the next root in its pool, wrapping around at the end. It keeps exactly the same mix of widths. Relative to that control, targeting reduced coverage in three settings.

The descriptive recount below splits the change from shifted to adaptive coverage into roots gaining and losing an optimum. The last column counts the net change in optimal choices. The [full matrix](../../../../measurements/samples.md) (`matrix.tsv`) includes all seven fixed widths.

| Task | Visits | Shift Coverage | Gained | Lost | Net Coverage | Net Hits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Contracts | 32 | 14,406 | 514 | 748 | −234 | −21 |
| Contracts | 128 | 14,406 | 514 | 748 | −234 | −30 |
| Inventory | 32 | 9,060 | 1,726 | 1,572 | +154 | +45 |
| Inventory | 128 | 7,748 | 750 | 866 | −116 | +19 |

On inventory at 32 visits, the adaptive rule hit the optimum on 216 of the 2,816 roots newly covered relative to width two. It lost a net 213 hits on roots that width two already covered. The three extra hits tell little about the size of errors. Summed over all roots, improvements added 13.188 return units and losses cost 16.448.

## Paired Returns

The [paired tests](../../../../measurements/samples.md) (`paired.tsv`) subtract the control's regret from adaptive regret. Positive changes mean worse decisions. The analysis averages changes within each pool first. The intervals below are marginal 95% Student intervals over 2,048 independent pools. The [original winner](../../../../measurements/samples.md) (`../selected.tsv`) used eight candidates on contracts at 32 visits and two elsewhere. As a result, three of the 12 registered comparisons duplicate the fixed control. The table shows the nine distinct comparisons. Holm correction includes all 12.

| Task | Visits | Control | Change | Interval | Adjusted P |
| --- | ---: | --- | ---: | ---: | ---: |
| Contracts | 32 | Fixed | +0.003488 | [0.001980, 0.004996] | 0.0000544 |
| Contracts | 32 | Original | −0.008446 | [−0.010847, −0.006044] | 8.48e-11 |
| Contracts | 32 | Shift | −0.000034 | [−0.001877, 0.001809] | 0.971 |
| Contracts | 128 | Fixed | +0.005613 | [0.003737, 0.007489] | 5.65e-8 |
| Contracts | 128 | Shift | +0.000873 | [−0.001347, 0.003094] | 0.881 |
| Inventory | 32 | Fixed | +0.000199 | [0.000084, 0.000314] | 0.00547 |
| Inventory | 32 | Shift | −0.000207 | [−0.000337, −0.000078] | 0.00689 |
| Inventory | 128 | Fixed | +0.000152 | [0.000062, 0.000242] | 0.00550 |
| Inventory | 128 | Shift | −0.000109 | [−0.000218, −0.00000013] | 0.149 |

Wins and losses below refer to adaptive return. Ties allow an absolute difference of 1e-9. Large gains and severe losses exceed 0.5 return units on contracts or 0.05 on inventory in the corresponding direction. The large gains come from a descriptive recount using the registered loss thresholds.

| Task | Visits | Control | Wins | Ties | Losses | Large Gains | Severe Losses |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Contracts | 32 | Fixed | 169 | 15,951 | 264 | 52 | 103 |
| Contracts | 32 | Original | 706 | 15,133 | 545 | 270 | 141 |
| Contracts | 32 | Shift | 321 | 15,723 | 340 | 121 | 119 |
| Contracts | 128 | Fixed | 257 | 15,711 | 416 | 85 | 142 |
| Contracts | 128 | Shift | 480 | 15,405 | 499 | 159 | 161 |
| Inventory | 32 | Fixed | 1,123 | 14,098 | 1,163 | 23 | 49 |
| Inventory | 32 | Shift | 1,205 | 14,057 | 1,122 | 72 | 34 |
| Inventory | 128 | Fixed | 860 | 14,576 | 948 | 17 | 28 |
| Inventory | 128 | Shift | 984 | 14,431 | 969 | 55 | 25 |

The 103 severe losses against width two on contracts at 32 visits involved 100 pools. The simultaneous one-sided 95% upper bound on the chance of at least one such loss per pool was 6.28%.

## Two Failures

These are the largest losses against width two at 32 visits for each task. Pool and slot numbers start at zero. The two examples illustrate possible failures. They cannot establish how often each mechanism caused a loss.

In panel A, contract pool 494, slot 3, width two admitted offers 12 and 20 and chose the optimal offer 12. The two forecasts averaged 8.43750 for offer 12 and 7.31250 for offer 5. Width six brought offer 5 into the menu. It received 13 visits against 12 for offer 12. The wider search chose offer 5, worth 6.19429 against 8.65008 for offer 12. At 128 visits both offers received 43 visits and the wider search again lost 2.45579. Unequal visit counts alone cannot explain the choice.

In panel B, inventory pool 895, slot 1, stock was 15. Width two missed the optimal order of five but chose zero, losing only 0.000888. Width eight admitted order five and visited it once. Orders zero and 13 each received 11 visits. It chose 13. The two orders returned 1.71833 and 1.59987 respectively. Both searches used 33 model rows on this root. Removing the depth limit reproduced the 0.11846 deterioration.

## Work and Limits

Each selected search pays one initial row plus its recurrent rows. All unrestricted searches matched actual calls in every pool. Inventory at 32 visits used a four-edge limit. It matched visits, but only 704 of 2,048 pools matched calls against width two and 848 matched against the shift. Adaptive width cost 0.22174 extra rows per root against width two and 0.00043 extra against the shift. A descriptive replay without the limit charged all policies exactly 33 rows per root. Adaptive regret still rose by 0.000202 against width two and fell by 0.000213 against the shift.

[Collection costs](../../../../measurements/samples.md) (`costs.tsv`) include development, validation, all seven widths, and the extra inventory horizon. The 609,280 searches used 42,893,312 visits and 43,442,251 model rows, including 609,280 initial rows. They shared 86,900,736 fitting observations. The worker measured 46.92 seconds fitting models and 84.21 seconds searching. Fitting includes sampled transitions, critics, and priors. Search timing covers configuration through recommendation in groups of eight. It excludes computing the signals, enumerating rules, inspecting graphs, and file operations. The table counts 69,632 signals by design, two per root before reuse across searches. Deployment latency remains unmeasured.

Width two had the lowest blind mean regret among the seven constants in every setting. It was also the smallest width tested. A prior-only choice and a search with one candidate were absent, so the study cannot establish whether search helped at all. The findings concern two fitted signals, two width levels per rule, and this halving schedule. They leave continuous rules and other signals open. One decision with optimal continuation gives no estimate of episode return under repeated planning.

Collection used one local worker on [HW4](../../../../measurements/hardware.md) with Fedora Linux 45 on x86-64, Python 3.15.3, and Rust and Cargo 1.101.0. The worker used `rustc -O` and locked release libraries. No second architecture ran this experiment.

## Refit from a Clean Checkout

Run these commands directly from the current repository root with Python 3.11 or later, Cargo, and Rust. The scripts use the Python standard library and build the local Rust workspace offline. This study uses the current project description. The historical source export for the original width study restores an older description. Start from the checkout matching this [registration](../../../../measurements/samples.md) (`registration.json`). No measured data or previous search executable is required.

```sh
set -eu
study="$PWD/crates/bench/compare/compute/width/priors"
mkdir -p archives/lab
work=$(mktemp -d "$PWD/archives/lab/priors.XXXXXXXX")
run="$work/run"
unset RUSTFLAGS CARGO_ENCODED_RUSTFLAGS
(cd "$study" && python3 -BS -c 'import design; design.read(design.HERE)')
python3 -BS "$study/test_priors.py"
python3 -BS "$study/build.py" --work "$work"
python3 -BS "$study/design.py" register --program "$work/priors" \
  --records "$run" --seeds "$study/seeds.json"
for panel in dev validation blind-a blind-b
do
  if [ "$panel" = blind-a ]
  then
    python3 -BS "$study/review.py" select --records "$run"
  fi
  python3 -BS "$study/design.py" jobs --records "$run" \
    --panel "$panel" > "$work/$panel.jobs"
  python3 -BS "$study/runner.py" --program "$work/priors" \
    --jobs "$work/$panel.jobs" --workers 1 --out "$run/$panel.tsv.gz"
done
python3 -BS "$study/review.py" report --records "$run" --out "$run"
for name in selected.tsv matrix.tsv paired.tsv settings.tsv
do
  cmp "$study/$name" "$run/$name"
done
```

The fresh run creates its own registration and receipts. Timings, binary digests, and hashes of timed records can change. The last comparisons check the choices and all decision tables. To run the Rust tests with Clippy installed, use `python3 -BS "$study/build.py" --work "$work" --check`.

## Verify Archived Records

For the full measurement package, import `compute-priors` using the [measurement instructions](../../../../measurements/README.md). Run `scripts/test/compute priors` from the repository root. That command uses a separate source snapshot for this study.

For a manual audit, run the commands below directly from the current repository root. Point `records` at the directory of 12 restored files. The example assumes the data have been unpacked into their original relative path.

```sh
set -eu
study="$PWD/crates/bench/compare/compute/width/priors"
records="$study/records"
(cd "$records" && sha256sum --check "$study/records.sha256")
for name in frozen.json registration.json seeds.json selected.tsv
do
  cmp "$study/$name" "$records/$name"
done
python3 -BS "$study/test_priors.py"
python3 -BS "$study/review.py" report --records "$records" --out "$study"
```

The audit checks [archive digests](records.sha256), regenerates states and exact labels, and checks signals, candidate masks, halving quotas, and model charges. It requires a recommendation with the highest completed visit count. For example, 32 visits over 32 candidates leave every action tied. Reconstructing the score order within a tie requires the Rust search. A separate replay can compare the recorded decisions. Different file digests alone cannot establish that the processor architectures differed. The reader repeats selection and compares the published tables and [summary](../../../../measurements/samples.md) (`summary.json`) byte for byte, including recorded times.

## Recount Coverage Changes and Large Gains

Use the same `study` and `records` paths as in the manual audit. The recount compares each pair at the same root and prints descriptive totals. It leaves the registered tests untouched.

```sh
set -eu
study="$PWD/crates/bench/compare/compute/width/priors"
records=${records:-"$study/records"}
python3 -BS - "$study" "$records" <<'PY'
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, sys.argv[1])
import design
import review
from plan import SEVERE
from records import Cost, read_panel, winners

path = Path(sys.argv[2])
salts, _ = design.read(path)
design.verify_lock(path)
costs = defaultdict(Cost)
rules, _ = review.train(path, salts, costs)
counts = defaultdict(Counter)
for panel in review.BLIND:
    for batch in read_panel(path, salts, panel, costs):
        key = batch.task, batch.budget
        if batch.depth != winners()[key][2]:
            continue
        plans = review.schedules(batch, rules[key])
        actual = batch.select(plans["adaptive"])
        for control in design.CONTROLS:
            reference = batch.select(plans[control])
            c = counts[*key, control]
            for root, a, b in zip(batch.inputs, actual, reference, strict=True):
                gain = root.truth[a.action] - root.truth[b.action]
                x, y = (bool(d.mask & root.optimal) for d in (a, b))
                hit = int(bool(root.optimal & (1 << a.action)))
                old = int(bool(root.optimal & (1 << b.action)))
                c.update(large=gain > SEVERE[batch.task], covered=x > y,
                         missed=x < y, new_hits=hit * (x > y),
                         shared_hits=(hit - old) * (x and y),
                         gains=max(gain, 0), losses=max(-gain, 0))
for key, result in sorted(counts.items()):
    print(key, dict(result))
PY
```
