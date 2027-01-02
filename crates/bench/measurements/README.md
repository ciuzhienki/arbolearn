# Working with Measurements

Ordinary builds and tests work without downloaded measurements. To review a result, find its group ID in the [dataset index](index.md). The [catalog](../../../data/catalog.json) records the member paths, sizes, and SHA-256 digests. The [data guide](../../../docs/style/data.md) of the template explains its fields and the tools in `scripts/data/`. This guide covers what only Arbolearn adds. The [retained files](retained.tsv) describe the protocols and metadata in Git. The [sharing rules](../../../CONTRIBUTING.md#sharing-measurements) apply even to small runs.

## Test Data

Historical readers use the [test data](samples.md) for seed lists, regression inputs, selected controls, and result tables. Fetch the `tests` package once before using those readers.

```sh
python3 -EsB scripts/data fetch --package tests
python3 -EsB scripts/data verify --package tests
```

A fresh clone can restore the historical sources from the verified `tests` package. It contains checked edits for the moved files from `4c31390628e999f719b298463996f9ac24824548`, independent patch inputs for three revisions, and the five original JAX files from `63ae5fc`. The exporter checks the [migration inventory](pre-move.sha256) and restored bytes in a temporary tree. It uses the original Git objects directly when available. The data package preserves the inputs needed by the readers and patch checks, without the rest of the old repository.

Historical commit IDs in `archive_commit` and `source.commit` identify the original lineage. Public clones need not retain those Git objects. Use the SHA-256 digests and the `tests` package to check the supplied bytes. The [preservation inventory](preserved.sha256) pins the exact text of additional protocols and reader inputs in this release. It records the text at publication and does not establish a registration date.

For a new study, `sources --current` exports the working files under the current `crates/bench/` layout. It needs neither historical data nor the earlier Git revision.

For studies run between the game move and the crate split, extract the former sources into a new directory. The [solver inventory](mdp-screening.sha256) covers the Rust library and a [second inventory](pre-split.sha256) covers the additional inputs. The exporter checks every restored file against those digests. The copy contains the former `python/` reference tree. The current checkout uses `research/jax/`.

```sh
python3 -EsB scripts/data fetch --package tests
scratch=$(mktemp -d)
python3 -BS scripts/measurements.py sources --pre-split --output "$scratch/before"
```

Use `--legacy` for the layout before the games moved. Use `--study` with a specific historical group to select the measured revisions. These exports leave the working tree unchanged. The [partition study](../compare/partition/README.md) uses both the earlier and current layout.

## Release and Privacy

Each research snapshot is a GitHub prerelease with four packages. The filenames stay the same across versions. The `topic` of each group in the catalog names its package.

| Package | Contents | Topics |
|---|---|---|
| `tests.tar.gz` | Historical test inputs and reference tables | `inputs` |
| `search.tar.gz` | Search studies | `budget`, `planning`, `risk`, `transfer`, `width` |
| `learning.tar.gz` | Learning studies | `history`, `representation`, `returns`, `supervised`, `values` |
| `execution.tar.gz` | Execution and performance studies, including Othello | `benchmarks`, `burn`, `cubecl`, `models`, `parallel`, `regression`, `stream`, `system` |

The groups of a topic are adjacent in their package.

Fetch a whole package, one topic, or one group with what its review needs.

```sh
python3 -EsB scripts/data fetch --package tests --package search
python3 -EsB scripts/data fetch --topic search/width
python3 -EsB scripts/data fetch --group compute-choice --requires
```

Identify machines by the IDs in the [hardware table](hardware.md). Check the contents of reports, nested archives, and compressed files before sharing. Remove machine aliases, provider names, account identifiers, access details, and absolute paths.

The five redacted groups `compute-hostgraph`, `compute-sessions`, `compute-tailbatch`, `compute-resident`, and `compute-rivals` each have one changed member. The [translation rules](../../../scripts/measurement/privacy.py) bind both digests. Review reconstructs generic tool paths in scratch storage. For the interruption report it keeps the redaction and checks the original receipt before translating that entry. No timing or score changes.

The public `compute-sweeps` protocol uses HW1 in place of the earlier machine description. The only change to its freeze is the protocol digest. The sweep observations, executable fingerprints, and schedule remain identical.

| Item | SHA-256 at Collection | SHA-256 in This Snapshot |
| --- | --- | --- |
| Protocol | `eadcd1a0114b852d6c0abfc4880693371b88ae274fc2c07e3f7bc07f82c57aaa` | `cb66e07ed424a0f39b0866ae089146fa3f354d7b518ffcfbe711d24c68e66277` |
| Freeze | `df9117b275881d81825aee2d993ed21c00b00a996605d82290caef73390dc431` | `9e24ff29a425eca2582c7e29182d77a07fdea7b3afe2c21cfe861ad229adea63` |

## Choose a Check

Use Python 3.11 or later and its standard library from the repository root. The ordinary checks need no measurement cache. The historical checks in the table assume that you have the [verified test inputs](#test-data). The Inputs column lists additional requirements. Rust builds use their usual toolchain and dependencies. Populate the Cargo cache before going offline.

| Goal | Command | Inputs |
|---|---|---|
| Test the readers and generated cases | `mise run test:archive` and `python3 -BS crates/bench/compare/python/test_report.py` | Source checkout |
| Check synthetic parallel search cases | `scripts/test/parallel` | Source checkout, Rust, and Python |
| Reproduce the pre-move checks and table comparisons | `scripts/test/measurements --full` and `scripts/test/parallel --tables` | No additional measurements |
| Rebuild policy comparisons from the two original search panels | `scripts/test/parallel --archive` | `compute-fronts` and `compute-waves` |
| Check data policy | `mise run lint:measurements` | Working files or the Git index during a commit |
| Check stored bytes | `python3 -EsB scripts/data verify --all` | All cached groups |
| Rebuild the paired Othello comparisons | `mise run review:study` | The `othello` group |
| Review earlier learning and transfer comparisons | `scripts/test/studies` | The 13 groups named in the [reader](../../../scripts/test/studies) |
| Replay the Rust panels behind the regression fixtures | `scripts/test/regressions` | The six groups in the [regression check](../../../scripts/test/regressions) and cached Cargo dependencies |
| Rebuild the [compute comparisons](../../../docs/alpha/compute.md) | `scripts/test/compute` | The compute datasets and the earlier risk panel listed below |
| Review the complete collection and historical patches | `mise run review:archive` | All packages and [review tools](../../../docs/alpha/validation.md) |
| Collect new trials | Follow the study's collection steps in a fresh directory | Source and the study's toolchain |

The last two operations have different purposes. Reviewers recompute results from saved observations. Collectors may train models, generate new positions, or time a particular machine. New studies can generate their inputs locally. Repeating an earlier study may need its archived test inputs. A fresh run can differ from a historical run, especially when the original machine or uncommitted build is unavailable.

Each archive review builds Rust examples in a fresh directory. Libraries are shared within that review. If you set `CARGO_TARGET_DIR`, the reviewer creates and removes a temporary directory inside it. Existing builds stay in place. Some examples look up records relative to the source path saved at compile time. Reusing one of those binaries from another extraction could read a different panel or fail even with a complete archive.

### Review the Current Studies

Use the following commands in a source checkout. They need Python with NumPy, a CPU, and only the five listed groups. The [reviewer](../compare/published.py) checks the selected file names and digests before reading the records. To narrow the review, keep just the desired groups in both commands and pass the same names to `published.py`.

```sh
python3 -EsB scripts/data fetch --group engines --group training-turing \
    --group mdp-screening --group feedback-erase --group feedback-learn
python3 -BS scripts/measurements.py run --group engines --group training-turing \
    --group mdp-screening --group feedback-erase --group feedback-learn -- \
    python3 -BS crates/bench/compare/published.py \
    engines training-turing mdp-screening feedback-erase feedback-learn
```

| Groups | What the Offline Review Checks |
|---|---|
| `engines`, `training-turing` | [Rust and JAX](../../../docs/performance/rust-jax.md) results, accuracy exceptions, timings, and device libraries |
| `mdp-screening` | [Exact value iteration](../compare/compute/width/screening/permanent/README.md), including the decisions, the intervals, and every published row of the matrix |
| `feedback-erase` | [Shared samples](../compare/compute/parallel/feedback/batch/erase/reproduce.md), gradient vectors, and paired clocks |
| `feedback-learn` | [Student policies](../compare/compute/parallel/feedback/batch/coupled/learn/games/reproduce.md), the sealed inputs, tuned rates, fitted parameters, predictions, and paired results |

The [crate comparison](../compare/partition/README.md) has a separate reviewer. It checks the recorded outputs across architectures, the timing schedule, and both panels with the Python standard library.

```sh
python3 -EsB scripts/data fetch --group partition
python3 -BS scripts/measurements.py run --group partition -- \
    python3 -BS crates/bench/compare/partition/report.py bench/measurements/records/partition --check
```

For a fresh trial first fetch the `tests` package and read the environment and variables in `data/catalog.json`. Each line of `reproduce` belongs to one Bash script. For example, after fetching `feedback-learn`, use this command to retrain on the packed panels and check the parameter files on the recorded build. It writes a fresh temporary directory and prints its path.

```sh
python3 -BS - <<'PY'
import json
import subprocess
from pathlib import Path
groups = json.loads(Path("data/catalog.json").read_text())["groups"]
recipe = next(g["reproduce"] for g in groups if g["id"] == "feedback-learn")
subprocess.run(["bash", "-e"], input="\n".join(recipe), text=True, check=True)
PY
```

The first two groups have migration inventories that bind the current review sources and reports. The three remaining groups identify the original collector inputs. The [earlier solver](../compare/compute/width/screening/permanent/prior.py) restores the library for the two student experiments. A repeat can check their outputs without recreating the original teacher sessions or machine timings.

### Disk Use

Before a large run, try `python3 -BS scripts/measurements.py space --min-free-gib 20`. The command reports file categories and fails if the scan is incomplete or free space falls below the requested amount. Choose a threshold for your run. On `Btrfs`, add `--btrfs` to count shared extents once. Other copies and snapshots can keep blocks alive. Neither the logical size nor the extent count predicts how many bytes a deletion would free.

Keep one build directory per compatible toolchain and profile when collecting new observations. Save the source inventory and copy the measured binary before rebuilding in that directory. Use [the review command](../../../docs/alpha/validation.md#check-the-saved-studies-offline) to check a trusted package and remove the temporary extraction. Keep the cache and a verified backup.

A single `scripts/test/compute STUDY` call restores the test data, selected records, and review dependencies in a disposable source tree. A complete checkout review restores all records together. The [study package builder](../../../scripts/package-alpha.py) reads the cached groups one at a time without first expanding those records on disk. The ordinary Rust source package needs no cache.

The builder finishes and syncs both temporary files, then installs the checksum and finally the archive. Treat a candidate as ready only when both files exist and `sha256sum -c` succeeds. An abrupt shutdown can leave a checksum alone. Use a fresh destination after an interruption. The [offline instructions](../../../docs/alpha/validation.md#check-the-saved-studies-offline) include the extraction checks.

## Audit the Checkout

To inventory the working files, Git index, and catalog together, run the following commands from the checkout. No archive is required.

```sh
mkdir -p archives/lab
python3 -BS scripts/measurements.py audit > archives/lab/inventory.json
```

Each entry in `files` has a path and up to three byte counts. A null count means the path is absent from that view. An empty file has size zero. For example, an unstaged removal has `index_bytes` but no `working_bytes`. An untracked summary has only `working_bytes`. A stored observation also has `record_bytes` and a dataset ID, even when no local cache exists. Use `review_datasets` to find all groups needed for each review.

The report uses the current working declarations and includes unclassified files. It excludes ignored local trials. Run `check` to enforce policy and `verify` to check the cached files. Equal sizes alone cannot establish that two files match.

## Find an Old Record

Pass its original path to `locate`, even if the file is no longer in the checkout. It prints JSON with the dataset ID, version, topic, file digest, source evidence, environment, and applicable notes. It checks the linked protocols and source inventories. It never downloads or runs anything. `review_requires` lists direct requirements. `review_datasets` includes the record's own group and every indirect requirement.

```sh
python3 -BS scripts/measurements.py locate docs/performance/budget/settled/sweeps/partial/cases.csv
python3 -BS scripts/measurements.py locate docs/performance/burn/profiling/queue-first.csv
```

Across the 613 migrated files, 596 have a command in its protocol context. Seven require several steps. Ten lack part of the original build, input, or export history. The latter can still be verified byte for byte. A replay can check a saved result without proving how to regenerate the original collection.

| Collection Status | How to Interpret the Result |
|---|---|
| `command` | Read the linked study first to set its variables and prepare the inputs. `command_index` in the catalog counts from zero in `reproduce`. The lookup prints the command itself. |
| `steps` | Follow the recorded section for a sequence of operations. |
| `incomplete` | The section describes the evidence available. Some historical collection details are unknown. |
| `group` | The procedure applies to the complete dataset. Use the steps in the given order. |

## Collect from Source

For runnable recipes, costs, and known failures see [repeating the measurements](reproduction.md). The guide includes [paired Arm and x86-64 collection](paired.md), [offline training checks](learning.md), and a [diagnostic for changed decisions](../compare/compute/width/revisions/README.md).

Most [compute experiments](../../../docs/alpha/compute.md) froze source fingerprints before the project description changed. Run the [local collector](../../../scripts/bench/compute) from the checkout with the [historical source revision and test data](#test-data) to repeat a workload without the original raw observations.

```sh
scripts/bench/compute history
```

The frozen combined history collector calls its reader directly and needs Python 3.12 or newer for exact rounding. On Python 3.11 use the [history commands](../compare/compute/history/README.md#reproduce) and the [follow-up commands](../compare/compute/history/shrink/README.md#reproduce) separately.

Choose `width`, `history`, `stream`, `risk`, or `transfer` to repeat a group on the local CPU. Choose `system` for the first stage of the two-architecture comparison. Each run keeps its source copy, build products, and new panels in a fresh directory under `archives/lab/`. Workloads can take minutes and need a populated Cargo cache. The `system` option prepares the native build and two calibration panels. Pair the two architectures as described in [the CPU procedure](../compare/compute/system/reproduce.md) before collecting the remaining panels. A local repeat cannot verify timings or agreement across processors.

Collect the separate [timing test](../compare/compute/width/clock/protocol.md) with `scripts/bench/clock`. It checks every decision against the published summaries. It does not expect a new machine to repeat the original times.

To review one study, fetch its group with `--requires`. The review uses the same dependency list and fails if anything is missing. For example, the selector needs earlier replay data.

```sh
python3 -EsB scripts/data list --group compute-choice --requires
python3 -EsB scripts/data fetch --group compute-choice --requires
scripts/test/compute choice
```

Python 3.12 changed how `sum` adds floats. Some historical readers need the newer compensated sums. On Python 3.11 the [compatibility runner](../../../scripts/measurement/rounded.py) uses `math.fsum` in those scoring modules. This affects rounded minima and calibration statistics in training history, a count of tiny changes in the streaming diagnostic, and the exact calibration labels in the action coverage studies. The boards metrics and the gradient student's simulation need the older left-to-right sum on newer Python. The runner sets it only in those modules. All table checks remain exact.

Run `scripts/test/compute --list` to list every study. Set `ARBOLEARN_REVIEW_JOBS` to the number of simultaneous reviewers. The default is two. The complete archive check shares that limit between historical checks and the compute studies. Cargo has a separate build limit.

| Review from the Checkout | Required Dataset IDs |
|---|---|
| `scripts/test/compute width` | `compute-width` |
| `scripts/test/compute clock` | `compute-clock` |
| `scripts/test/compute priors` | `compute-priors` |
| `scripts/test/compute generalize` | `compute-generalize` |
| `scripts/test/compute ties` | `compute-ties` |
| `scripts/test/compute switch` | `compute-switch` and `compute-ties` |
| `scripts/test/compute precision` | `compute-precision` |
| `scripts/test/compute endgame` | `compute-endgame` |
| `scripts/test/compute schedule` | `compute-schedule` |
| `scripts/test/compute proofs` | `compute-proofs` |
| `scripts/test/compute recycle` | `compute-recycle` |
| `scripts/test/compute verify` | `compute-verify` |
| `scripts/test/compute slice` | `compute-slice` |
| `scripts/test/compute evidence` | `compute-evidence` |
| `scripts/test/compute quotes` | `compute-quotes` |
| `scripts/test/compute veto` | `compute-veto` and `compute-evidence` |
| `scripts/test/compute alarm` | `compute-alarm` |
| `scripts/test/compute respond` | `compute-respond` |
| `scripts/test/compute frontier` | `compute-frontier` |
| `scripts/test/compute defaults` | `compute-defaults` |
| `scripts/test/compute controls` | `compute-controls` |
| `scripts/test/compute contest` | `compute-contest` |
| `scripts/test/compute thirds` | `compute-thirds` |
| `scripts/test/compute pooling` | `compute-pooling` |
| `scripts/test/compute recommend` | `compute-recommend` |
| `scripts/test/compute opening` | `compute-opening` |
| `scripts/test/compute coupling` | `compute-coupling` |
| `scripts/test/compute agreement` | `compute-agreement` |
| `scripts/test/compute divisor` | `compute-divisor` |
| `scripts/test/compute prediction` | `compute-prediction` |
| `scripts/test/compute barriers` | `compute-barriers` |
| `scripts/test/compute rejects` | `compute-rejects` |
| `scripts/test/compute constant` | `compute-constant` |
| `scripts/test/compute axis` | `compute-axis` |
| `scripts/test/compute redraw` | `compute-redraw` |
| `scripts/test/compute sweeps` | `compute-sweeps` |
| `scripts/test/compute rivals` | `compute-rivals` |
| `scripts/test/compute sums` | `compute-sums` |
| `scripts/test/compute backups` | `compute-backups` |
| `scripts/test/compute siblings` | `compute-siblings` |
| `scripts/test/compute promises` | `compute-promises` |
| `scripts/test/compute cut` | `compute-cut` |
| `scripts/test/compute dependence` | `compute-dependence` |
| `scripts/test/compute occupancy` | `compute-occupancy` |
| `scripts/test/compute latent` | `compute-latent` |
| `scripts/test/compute increment` | `compute-increment` |
| `scripts/test/compute stop` | `compute-stop` |
| `scripts/test/compute history` | `compute-history` |
| `scripts/test/compute readout` | `compute-readout` |
| `scripts/test/compute interpolation` | `compute-interpolation` and `compute-history` |
| `scripts/test/compute regions` | `compute-regions` |
| `scripts/test/compute holdout` | `compute-holdout` |
| `scripts/test/compute phase` | `compute-phase` |
| `scripts/test/compute missing` | `compute-missing` |
| `scripts/test/compute coverage` | `compute-coverage` |
| `scripts/test/compute blend` | `compute-blend` |
| `scripts/test/compute twins` | `compute-twins` |
| `scripts/test/compute sites` | `compute-sites` |
| `scripts/test/compute retarget` | `compute-retarget` |
| `scripts/test/compute memory` | `compute-memory` |
| `scripts/test/compute retention` | `compute-retention` |
| `scripts/test/compute intake` | `compute-intake` |
| `scripts/test/compute lag` | `compute-lag` |
| `scripts/test/compute instant` | `compute-instant` |
| `scripts/test/compute deploy` | `compute-deploy` |
| `scripts/test/compute backward` | `compute-backward` |
| `scripts/test/compute triangle` | `compute-triangle` |
| `scripts/test/compute normalize` | `compute-normalize` |
| `scripts/test/compute clip` | `compute-clip` |
| `scripts/test/compute duel` | `compute-duel` |
| `scripts/test/compute additive` | `compute-additive` |
| `scripts/test/compute lspi` | `compute-lspi` |
| `scripts/test/compute first` | `compute-first` |
| `scripts/test/compute design` | `compute-design` |
| `scripts/test/compute coordinates` | `compute-coordinates` |
| `scripts/test/compute stitch` | `compute-stitch` |
| `scripts/test/compute heads` | `compute-heads` |
| `scripts/test/compute braking` | `compute-braking` |
| `scripts/test/compute fit` | `compute-fit` |
| `scripts/test/compute slope` | `compute-slope` |
| `scripts/test/compute tangent` | `compute-tangent` |
| `scripts/test/compute shock` | `compute-shock` |
| `scripts/test/compute booking` | `compute-booking` |
| `scripts/test/compute eligibility` | `compute-eligibility` |
| `scripts/test/compute distill` | `compute-distill` |
| `scripts/test/compute arena` | `compute-arena` |
| `scripts/test/compute fronts` | `compute-fronts` |
| `scripts/test/compute waves` | `compute-waves` |
| `scripts/test/compute neural` | `compute-neural` |
| `scripts/test/compute tracking` | `compute-tracking` |
| `scripts/test/compute crossover` | `compute-crossover` |
| `scripts/test/compute prefix` | `compute-prefix` |
| `scripts/test/compute warp` | `compute-warp` |
| `scripts/test/compute requests` | `compute-requests` |
| `scripts/test/compute quadratic` | `compute-quadratic` |
| `scripts/test/compute storage` | `compute-storage` |
| `scripts/test/compute coalesce` | `compute-coalesce` |
| `scripts/test/compute rejoin` | `compute-rejoin` |
| `scripts/test/compute endplay` | `compute-endplay` |
| `scripts/test/compute hostgraph` | `compute-hostgraph`, `compute-endplay` |
| `scripts/test/compute sessions` | `compute-sessions`, `compute-endplay` |
| `scripts/test/compute tailbatch` | `compute-tailbatch`, `compute-endplay` |
| `scripts/test/compute resident` | `compute-resident` |
| `scripts/test/compute affinity` | `compute-affinity` |
| `scripts/test/compute transport` | `compute-transport` |
| `scripts/test/compute menus` | `compute-menus` |
| `scripts/test/compute compact` | `compute-compact` |
| `scripts/test/compute scoped` | `compute-scoped` |
| `scripts/test/compute brackets` | `compute-brackets` |
| `scripts/test/compute horizons` | `compute-horizons` |
| `scripts/test/compute blocks` | `compute-blocks` |
| `scripts/test/compute bitwise` | `compute-bitwise` |
| `scripts/test/compute overlap` | `compute-overlap` |
| `scripts/test/compute boards` | `compute-boards` |
| `scripts/test/compute gradients` | `compute-gradients` |
| `scripts/test/compute conditioning` | `compute-conditioning` |
| `scripts/test/compute endpoints` | `compute-endpoints` |
| `scripts/test/compute centering` | `compute-centering` |
| `scripts/test/compute projection` | `compute-projection` |
| `scripts/test/compute propagation` | `compute-propagation` |
| `scripts/test/compute runs` | `compute-runs` |
| `scripts/test/compute labels` | `compute-labels` |
| `scripts/test/compute portable` | `compute-portable` |
| `scripts/test/compute twisting` | `compute-twisting` |
| `scripts/test/compute amortized` | `compute-amortized` |
| `scripts/test/compute incumbent` | `compute-incumbent` |
| `scripts/test/compute reuse` | `compute-reuse` |
| `scripts/test/compute batches` | `compute-batches` |
| `scripts/test/compute pricing` | `compute-pricing` |
| `scripts/test/compute changes` | `compute-changes` |
| `scripts/test/compute routing` | `compute-routing` |
| `scripts/test/compute forecast` | `compute-forecast` |
| `scripts/test/compute gapnet` | `compute-gapnet` |
| `scripts/test/compute minto` | `compute-minto` |
| `scripts/test/compute challenge` | `compute-challenge` |
| `scripts/test/compute scale` | `compute-scale` |
| `scripts/test/compute residual` | `compute-residual` |
| `scripts/test/compute stream` | `compute-stream` |
| `scripts/test/compute choice` | `compute-choice` and `compute-stream` |
| `scripts/test/compute support` | `compute-support` |
| `scripts/test/compute menu` | `compute-menu` |
| `scripts/test/compute risk` | `compute-risk` and `general-transfer-shift` |
| `scripts/test/compute minimum` | `compute-minimum` |
| `scripts/test/compute suffix` | `compute-suffix` |
| `scripts/test/compute commitment` | `compute-commitment` |
| `scripts/test/compute execution` | `compute-execution` |
| `scripts/test/compute budget` | `compute-budget` |
| `scripts/test/compute refit` | `compute-refit` |
| `scripts/test/compute paths` | `compute-paths` |
| `scripts/test/compute wait` | `compute-wait` |
| `scripts/test/compute flip` | `compute-flip` |
| `scripts/test/compute deadline` | `compute-deadline` |
| `scripts/test/compute transfer` | `compute-transfer` |
| `scripts/test/compute matched` | `compute-matched` |
| `scripts/test/compute layout` | `compute-layout` |
| `scripts/test/compute factorial` | `compute-factorial` and `compute-layout` |
| `scripts/test/compute initial` | `compute-initial` |
| `scripts/test/compute drift` | `compute-drift` |
| `scripts/test/compute continuation` | `compute-continuation` |
| `scripts/test/compute alias` | `compute-alias` |
| `scripts/test/compute units` | `compute-units` |
| `scripts/test/compute sweep` | `compute-sweep` |
| `scripts/test/compute forward` | `compute-forward` |
| `scripts/test/compute system` | `compute-system` |
| `scripts/test/compute repetition` | `compute-repetition` |
| `scripts/test/compute churn` | `compute-churn` |
| `scripts/test/compute window` | `compute-window` |
| `scripts/test/compute guarded` | `compute-guarded` |
| `scripts/test/compute single` | `compute-single` |
| `scripts/test/compute public` | `compute-public` |
| `scripts/test/compute margins` | `compute-margins` |
| `scripts/test/compute repair` | `compute-repair` |
| `scripts/test/compute average` | `compute-average` |
| `scripts/test/compute trace` | `compute-trace` |
| `scripts/test/compute deployment` | `compute-deployment` |
| `scripts/test/compute repeated` | `compute-repeated` |

The `window` command confirms a [recorded numerical failure](../compare/compute/system/window/README.md) on a partial run. A successful review verifies the evidence of failure. The timing comparison remains ineligible. The `continuation` command also checks the [opponent response](../compare/compute/transfer/response/README.md) against the same four records. These two analyses share observations. The `menu` command also checks a [development screen](../compare/compute/stream/paired/README.md) on two of its files. Its [analysis inventory](paired.sha256) preserves the original collector reference.

Two further checks reuse earlier data. The `phase` command bounds [one model per fit](../compare/compute/history/ceiling/README.md) with its [analysis inventory](ceiling.sha256). The `flip` command separates [waiting before and after a fall](../compare/compute/risk/returns/README.md) with a [second inventory](returns.sha256). Both explain earlier comparisons. Neither adds independent evidence.

The `wait` command [reverses the tie rule for equivalent actions](../compare/compute/risk/ordercheck/README.md) under the [same sampling history](ordercheck.sha256). It checks whether the ordering of actions explains the apparent benefit to the agent.

The `evidence` command also checks [which observations the scheduler used](../compare/compute/width/disclosure/README.md). The `veto` command uses the same Evidence records to reconstruct the tuning inputs for [a comparison of historical cues and fixed thresholds](../compare/compute/width/preference/README.md). Both commands check the [scheduler](disclosure.sha256) or [threshold](preference.sha256) analysis separately from the original experiment. These comparisons reuse positions from the earlier panels.

Two learning checks share observations with their controls. The `triangle` command checks [fitted Q iteration](../compare/compute/history/fitted/README.md) on the same training histories. The `first` command checks [sampling and coverage](../compare/compute/history/attribution/README.md) on the saved action masks. The [skill sampling comparison](../compare/compute/risk/strata/README.md) uses the test data to check six reconstructed tables. It needs no separate raw observations. The full review also checks its probability distributions by a second calculation.

Several commands cover more than one protocol. The `width` review includes `benefit` and `floor`. The `history` review includes `shrink`. Use `readout` for [direct policy transfer](../compare/compute/history/transfer/README.md). The `stream`, `risk`, and `transfer` reviews include `guard`, `reuse`, and `trust`, respectively.

The [matched tuning study](../compare/compute/transfer/matched/README.md) has its own runner and needs no earlier observations. For manual collection, follow each study's notes and the `reproduce` steps in the catalog. Most use the measured source copy below.

```sh
python3 -BS scripts/measurements.py sources --output archives/lab/repeat
cd archives/lab/repeat
sha256sum --strict --quiet -c bench/measurements/compute.sha256 bench/measurements/clock.sha256
```

This historical export requires the verified `tests` package in the cache. It restores the source files and test inputs without build products or raw trials. Only the copy uses the original description in `Cargo.toml` and `src/lib.rs`. The exporter checks the [shared inputs](compute.sha256) and the [timing inputs](clock.sha256), including the exact digests of those two files. A changed input stops the export. Use a checkout that matches the measurement to repeat an existing study. The same check applies to temporary compute reviews and the full study package. The ordinary source package uses the current description and implementation.

The [exporter](../../../scripts/measurement/checkout.py) also checks library revisions. It verifies the input and patch digests, reverses each change in a disposable copy, and reapplies only the revisions declared by the chosen study. An unrelated edit to a measured file stops historical export. The working sources and Git index stay untouched.

| Revision | Behavior Recovered for Earlier Studies |
| --- | --- |
| [Opening allocation](../compare/compute/width/opening/README.md) | Compute missing values on the first halving visits. |
| [Policy import](inference.patch) | Construct a temporary agent in the [averaging example](../../burn/examples/average.rs). |
| [Search means](../compare/compute/width/constant/README.md) | Reduce repeated coordinates with the original arithmetic. |
| [Weighted targets](expectation.patch) | Use the original device reduction before subtracting policy costs. |
| [Production action lists](legal.patch) | Restore the original mask and remove the separate test module in the study copy. The [first experiment](../compare/compute/parallel/compact/README.md) then applies the [initial change](menus.patch). The [follow-up](../compare/compute/parallel/scoped/README.md) also applies the [block restrictions](scoped.patch). |
| [Experimental bounds](bounded.patch) | Recover the block bounds that the [repeated roots](../compare/compute/parallel/runs/README.md) and the fixed teacher were measured with. The full-width reads stay the default. |
| [Decision proofs](sum.patch) | Recover the original constant-sum pruning and bound arithmetic. The [source inventory](sum-code.sha256) selects the corrected rules for new measurements. |
| [Verified returns](traces.patch) | The [revision](traces-code.sha256) selects local CUDA repair. The [original trial](propagation.patch) changes the same files. The [builder](../compare/compute/parallel/propagation/compact/build_scalar.py) applies each variant separately on the same checked base. |
| [Extreme policy payoffs](magnitude.patch) | Restore the earlier CPU and device reductions. Include the [source inventory](magnitude-code.sha256) for the later guard on extreme sums. This revision and the experimental bounds change the same kernel. Select them separately. |
| [Checkpoint snapshots](owned.patch) | Restore the earlier file reader for past runs. The [source inventory](owned-code.sha256) selects the version that reads the entire checkpoint at load time. |
| [Signed training label](teaching.patch) | Recover the four-draw example before training integration. The [later inventory](teaching-code.sha256) selects the example that can also record behavior probabilities. |
| [Fixed teacher](labels.patch) | Restore per-wave search in the distillation example. The [source inventory](labels-code.sha256) selects the current lookup. Reversing the [noise check](noise.patch) on that version recovers the timed candidate. |

The [prior comparison](../compare/compute/width/priors/README.md) and the studies in [the next series](../../../docs/alpha/adaptation.md) used the shorter description. For each review, the [reader](../../../scripts/measurement/snapshot.py) copies the verified inputs to its own temporary directory. It restores the shorter description there, checks the [two source digests](description.sha256), and reads the records in place. This lets older and newer readers run at the same time. To collect those studies, start in the matching checkout or use the current export below. Check the study's own source list before generating new records.

To start a new study after editing code, use a new directory and record the current inputs.

```sh
python3 -BS scripts/measurements.py sources --current --output archives/lab/new
(cd archives/lab/new && sha256sum --strict --quiet -c SOURCES.sha256)
```

This copies the working files, including uncommitted changes, and creates a separate inventory. It leaves the registered digests intact. Record the new inventory with the protocol before collecting observations. Use the original export mode for historical comparisons.

## Import and Use Records Offline

Keep local experiments in separate directories under `archives/lab/`. The cache holds each group by its SHA-256 under `archives/lab/data/`.

With the packages of a snapshot in `dist/snapshot/`, import the test inputs and the Othello records, then review the comparison offline.

```sh
python3 -EsB scripts/data fetch --from dist/snapshot --group othello --requires
python3 -BS scripts/measurements.py run --group othello -- python3 -BS bench/compare/python/report.py --check
```

The [Othello runner](../../../scripts/bench/compare) writes each new run to a separate directory under `archives/lab/othello/`. The [neural examples](../../../docs/performance/training.md#reproduce-the-experiment) generate their shared positions under `archives/lab/othello/positions/`.

The `run` command always includes the selected groups' review dependencies. Missing or corrupt inputs stop the review. It never downloads them.

In a checkout, `run` creates a disposable source tree, restores the selected records there, and runs the command with Cargo offline. In an extracted study package, it verifies the package and runs in place. Save any extra output outside the package so the next verification can reject unlisted files. The command gets the original relative paths. Use the wrapper for commands in older notes that read archived records. To keep a separate copy of just the data, run

```sh
python3 -EsB scripts/data extract --all archives/lab/inspection
python3 -EsB scripts/data verify --all --files archives/lab/inspection
```

The output directory must be new. See [the packaging guide](../../../docs/alpha/validation.md#check-the-saved-studies-offline) for a self-contained review copy.

## Publish Attachments

Follow the [catalog steps](../../../docs/style/data.md#catalog) to build and publish the four packages. Keep a separate backup, and review the package contents for private information before publication.

## Add a Dataset

Keep protocols, collection and review code, provenance manifests, and checksums in Git. Store all observations, seeds, fixtures, selected controls, and result tables outside Git regardless of size. Record how the study chose its inputs in the protocol. Before collection, use `sha256sum` to inventory the actual sources, manifests, and locked dependencies. Record the hardware ID, toolchain, flags, timing boundaries, and any contention.

Add the group to the [catalog](../../../data/catalog.json), as the [data guide](../../../docs/style/data.md#catalog) describes. Here `source` is an object. `inventory` names the list of sources, `sha256` is its digest, `basis` is `collector`, and `commit` names a commit that alone identifies the collector, if there is one.

`add` freezes each `protocol.md`. The older groups keep these digests in `project.frozen`, under the names that the files had before the move to `crates/`.

Then [rebuild the index and check the change](#check-a-change). Use a new version for changed content, and check the studies that require the group.

For older imports, `basis` is `migration` and [the inventory](migration.sha256) describes the source tree at migration. In `project.records`, `archive_commit` identifies a commit containing the exact bytes of a file, and `collection` the command or section that produced it. Neither field establishes the original producer revision. Historical reproduction commands use the setup and variables in the linked notes. Missing historical details remain unknown.

## Check a Change

Keep declarations in `retained.tsv` for protocols and metadata only. Describe each purpose. Move measurements, summaries, and test inputs to the data archive regardless of size. The checks also catch a numbered series over 1,000,000 bytes. Source files have separate style checks.

```sh
python3 -BS scripts/measurements.py index > crates/bench/measurements/index.md
python3 -BS scripts/measurements.py check
python3 -BS scripts/measurements.py check --staged
```

Run the last command after staging the entire change. It checks Git objects, including the staged catalog, so an unstaged edit cannot hide an oversized staged version.
