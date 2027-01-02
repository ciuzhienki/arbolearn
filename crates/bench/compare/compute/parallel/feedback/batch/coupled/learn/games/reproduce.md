# Reproduce the Paired Student Study

**Review the public results.** From the repository root, run `python3 -EsB scripts/data fetch --group feedback-learn` once. Then run `python3 -BS scripts/measurements.py run --group feedback-learn -- python3 -BS crates/bench/compare/published.py feedback-learn`. This CPU check uses Python and NumPy. It needs no Rust build, GPU, or teacher checkpoint.

The [selection check](selection.py) verifies all 43 inputs listed in `sealed.json`. It reconstructs the job schedules, ranks the saved development and selection evaluations, checks the chosen rates and controls, and verifies the 448 fitted model digests. The [independent calculation](independent.py) recomputes 344,064 predictions and the paired decisions. The [table generator](tables.py) uses saved fit counters and timing summaries to reproduce the [published tables](tables.md).

**Repeat the final fit.** After fetching the same group, run the Python example for `feedback-learn` in the [measurement guide](../../../../../../../../measurements/README.md#review-the-current-studies). It runs the [catalog](../../../../../../../../../../data/catalog.json) recipe in Bash and prints the scratch directory. The recipe builds a new Rust worker and reuses the rates in `select/next.json`. It trains on 23 panels, seven from `games/legacy` and sixteen from `games/fit`. On HW4 with Rust 1.101.0, the jobs, all 448 model digests, and the first ten cost fields matched exactly. The last field measures time and is excluded. Other builds can give different parameter bytes.

Both public procedures use the packed panels in `bench/measurements/records/feedback-learn` directly. The group omits the original engine, raw teacher sessions (`games/raw`), and teacher model. Neither procedure needs `$history`. The manual steps below cover source preparation, optional historical reconstruction, and the full study for maintainers.

## Source Copy

The worker predates the [default solver](../../../../../../width/screening/permanent/README.md). Reconstruct its library in an empty scratch directory. Run the setup block in Bash from the root of a [copy made before the crate split](../../../../../../../../measurements/README.md#test-data). Use the current checkout when extracting data with `scripts/data`. Keep the same shell for the chosen procedure. The packing tools use the original source tree so they can check against the [independent game replay](../../../../../boards/replay.py) and draw-set routines. Compiled experimental modules exist only in the copy. Tested with Python 3.15.3 and rustc 1.101.0.

```sh
p=$(mktemp -d)
cmp=crates/bench/compare
root="$cmp/compute/parallel"
python3 -BS "$cmp/compute/width/screening/permanent/prior.py" "$p/source"
mkdir -p "$p/source/$root"
cp -R "$root/feedback" "$p/source/$root/"
batch="$p/source/$root/feedback/batch"
learn="$batch/coupled/learn"
games="$learn/games"
pack="$PWD/$root/feedback/batch/coupled/learn/games"
erase="$batch/erase"
```

Run ordinary tests offline with `python3 -BS "$pack/test_features.py"`, `python3 -BS "$pack/test_effects.py"` and `python3 -BS "$learn/test_floats.py"`. They need no weights or captured games.

**Optional historical reconstruction.** To rebuild the seven legacy panels from earlier public records, run `python3 -EsB scripts/data fetch --group compute-gradients --requires` and `python3 -EsB scripts/data extract --group compute-gradients --requires "$p/older"`. Set `history="$p/older/bench/compare/compute/parallel/gradients"`. The `compute-gradients` group provides the 21 session files. Its `test-data` dependency supplies `reveal.txt` and `student/reveal.txt` for the seven keys. Run `python3 -BS "$pack/material.py" legacy "$history" "$p/recovered"`. The [packer](material.py) checks the [historical digests](history.sha256). The seven panels match both public studies, and the control file and move digests match `feedback-learn`. This recovers the 336 historical positions only.

### Verify an Existing Archive

**Maintainers with the complete archive only.** Set `base` to the original learner directory. It contains the original engine, the sealed fit and selection outputs, the 39 packed panels, the raw sessions, and the timing packets. Keep this tree read-only for verification. Set `history` as in the optional reconstruction above or point it to a directory with the same [historical inputs](history.sha256). An archive from a different compiler, a new run with different clock readings or a translated absolute build path may have a different executable or seal. Preserve each receipt with its own run.

```sh
worker="$base/engine-4/fit"
python3 -BS "$games/seal.py" "$base" "$worker" --verify
python3 -BS "$games/assess.py" "$base" "$worker" "$base/results" --verify
python3 -BS "$pack/service.py" "$base/games/raw" "$p/sessions.json"
cmp "$p/sessions.json" "$base/games/session-summary.json"
python3 -BS "$pack/material.py" legacy "$history" "$p/legacy"
diff -rq "$p/legacy" "$base/games/legacy"
for stage in fit a b; do
    seed="$stage"
    if [[ "$stage" = fit ]]; then seed=dev; fi
    python3 -BS "$pack/material.py" "$stage" "$base/games/raw" "$p/$stage" --seed "$base/$seed.seed"
    diff -rq "$p/$stage" "$base/games/$stage"
done
python3 -BS "$pack/tables.py" "$base" > "$p/tables.md"
cmp "$p/tables.md" "$pack/tables.md"
OPENBLAS_NUM_THREADS=1 python3 -B "$games/independent.py" "$base" "$base/results"
```

Only the independent numerical check in this block needs NumPy. The results verification reads the original predictions. To regenerate them, replace the output folder of `assess.py` with a fresh one and omit `--verify`. Compare both panel files and the resulting summary. The original SHA-256 receipts include machine-specific timing observations.

```text
fa0d9af91d915b3334100a1ed1a57fd382bb2aa9b016ae645f1275dbf01a49e2  engine-4/sources.sha256
42139abab828f3fdfafedc23aa927dc7be7643143e956439ded8bcd373399e58  select/locks.json
569aad9062662f9aa36e75ad99fd753a7a815f6d059fa34f5ec7c231d7389433  fit/weights.sha256
50b02a6bbc40d2a89948b48768b988e39276d0878827e3da7c7919fc5e2efcd5  sealed.json
3a8d9ee19e8569f88ed663514619d0908c08e306579c57008e7d83de46ac2966  results/a
7cad3f8d5437a150ffe91393967b572f264f5cffbedd41096506ad6d98a5f34a  results/b
93855f3235ace8e1817ff87c723f1416d32c746793dbba5fe898a5902860402b  results/summary.json
822d372b55e1c6caadd129722cc15285545066a250b114f8c7af46472ff1bb9a  games/session-summary.json
91c609374856ab5aa350f2f754bfe7da1a51f9463e651c8d4c5abbc93fecb5c6  bench-host/jobs
5f9443c0e213acd45db274485f7c356ebf0f8c726c3d30075dc5ecdfd5abccfa  bench-host/cost
940ad71a7ee99c05c2357d9742363f2fa9b9860365d2d2b6c7581b4608d2fe90  bench-arm/records/cost
ab00da7c5fd1ea875beb6080c0c54e4b87fa7e8c7ad891872f6981558f917a38  bench-host/both.json
```

### Repeat a Fit

**Full study for maintainers.** For a final fit from published panels, use the catalog recipe above. For a full run including selection, use a new scratch directory and the [source copy](#source-copy). Set `history` as described there. These opened seeds reproduce the original split. A later run using these seeds is a replay. Bind new seeds and protocols before collecting independent test data.

```sh
base="$p/study"
data="$base/games"
mkdir -p "$data"
python3 -BS - "$base" <<'PY'
import sys
from pathlib import Path
seeds = {
    "smoke": "ce7a4c59b184ed6b3af94a68033b2372b4d7477853f9c9839cc89bece3fe6575",
    "dev": "902a12d47cc43b6f604100270c47fc5d72355ae19a6faa251e9bfe6e26f03415",
    "select": "64d8b57be39a22ffe7d806ec770f78e6cec47bc4d3abc358b5d6833a20c196dd",
    "time": "a2a17e0263eade47f0e51044b7f130bd02c017fdf7cbe1d6b16ed2d9dc386380",
    "a": "212554567e08fe93ecb8b5ce1bfb186be980e80d7493a02313fb4bc033051cad",
    "b": "5797a00b13bf9aae1206dad282c88aec9278146912b56d80e90211666c52871c",
    "cost": "5ab094942ac87608c9d0725add8816c3d7231c78de002fc4e50537982a448daa",
}
for name, value in seeds.items():
    with (Path(sys.argv[1]) / (name + ".seed")).open("xb") as f:
        f.write(bytes.fromhex(value))
PY
python3 -BS "$learn/compile.py" fit "$base/engine-4"
worker="$base/engine-4/fit"
python3 -BS "$pack/material.py" legacy "$history" "$data/legacy"
python3 -BS "$learn/jobs.py" smoke "$data" "$worker" "$base/smoke"
```

For CPU replay from the complete archive, set `captured` to a verified copy of `games/raw` containing the 32 sessions and their `control.json`. For new physical service, use the [fixed checkpoint, tuning file and binary](panels.md) on HW4 and set `model` and `tuning` to the absolute paths. The executable `katago` must be on PATH. Use a fresh directory for `captured`. Only the latter procedure needs GPU access. This function is for physical service.

```sh
collect_groups() {
    nice -n 15 taskset -c 2,4,6 python3 -BS "$pack/harvest.py" "$1" "$model" "$tuning" \
        "$data/legacy/control.json" "$base/$2.seed" "$captured"
}
```

For physical service call `collect_groups fit dev` before packing fit. A busy reading before group 02 stopped the original run. It resumed with `--start 2` on the same inputs. Use the opening sequence below for either data source. The short grid is diagnostic.

```sh
python3 -BS "$pack/material.py" fit "$captured" "$data/fit" --seed "$base/dev.seed"
python3 -BS "$learn/jobs.py" dev "$data" "$worker" "$base/short-dev" --short
python3 -BS "$learn/jobs.py" select "$data" "$worker" "$base/short-select" --short --previous "$base/short-dev"
python3 -BS "$learn/jobs.py" dev "$data" "$worker" "$base/dev"
python3 -BS "$learn/jobs.py" select "$data" "$worker" "$base/select" --previous "$base/dev"
python3 -BS "$learn/jobs.py" fit "$data" "$worker" "$base/fit" --previous "$base/select"
python3 -BS "$games/seal.py" "$base" "$worker"
```

For physical service call `collect_groups a a` then `collect_groups b b` only after the seal. Then use

```sh
for stage in a b; do
    python3 -BS "$pack/material.py" "$stage" "$captured" "$data/$stage" --seed "$base/$stage.seed"
done
python3 -BS "$pack/service.py" "$captured" "$data/session-summary.json"
python3 -BS "$games/assess.py" "$base" "$worker" "$base/results"
OPENBLAS_NUM_THREADS=1 python3 -B "$games/independent.py" "$base" "$base/results"
```

### Fit Timings on Two CPUs

These measurements require the full study directory and its matching worker. Use a single pinned CPU per run and a working AArch64 linker at `linker`. Build a second worker with the same sources. The [timing plan](costs.md) specifies the shared jobs and one full run per CPU.

```sh
taskset -c 4 python3 -BS "$games/timing.py" run "$base" "$base/bench-host" --worker "$worker"
arm="$base/bench-arm"
python3 -BS "$games/timing.py" prepare "$base" "$arm" --worker "$worker"
python3 -BS "$learn/compile.py" fit "$p/arm-build" --arm "$linker"
cp "$p/arm-build/fit" "$arm/fit"
for group in legacy fit; do
    prefix=legacy
    if [[ "$group" = fit ]]; then prefix=fresh; fi
    for panel in "$data/$group"/panel-*.bin; do
        cp "$panel" "$arm/$prefix-${panel##*-}"
    done
done
```

On HW1 use the contents of `$arm` without any teacher checkpoint. Inside that directory run

```sh
mkdir -p records/models
cp jobs records/jobs
taskset -c 2 ./fit train records/models legacy-*.bin fresh-*.bin < jobs > records/cost
```

After returning the resulting `records` directory to `$arm`, verify counters, compare weights by scoring them on HW4, and generate the [tables](tables.md).

```sh
python3 -BS "$games/timing.py" check "$base" "$base/bench-host" --worker "$worker" --other "$arm/records"
python3 -BS "$games/portable.py" "$base" "$arm/records" "$worker" "$base/machine"
python3 -BS "$pack/tables.py" "$base" > "$base/tables.md"
```
