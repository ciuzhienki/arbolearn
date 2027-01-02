# Reproduce the Double DQN Interventions

This opt-in comparison uses the existing Rust environments and learners. [Training results](../../../../../docs/performance/learning/replay/training.md) discuss checkpoint selection and late replay. [Execution results](../../../../../docs/performance/learning/replay/README.md) compare the greedy policies on separate fits. Python reads the records offline. No Python package or Python training path is required.

The [bounded validation experiment](screen/README.md) compares the cost of four exact stopping schedules and checks the effect of inference width.

## Rebuild the Tables

Run from the repository root with Python 3.10 or newer. Keep assertions enabled. The default report includes all panels separately, pooled paired estimates, costs, and a per-seed CartPole analysis. The exports include every negative change and every contrast losing at least one success. A start ID is zero-based within the assigned test seed.

```sh
bench=crates/bench/compare/learning/replay
python3 -B -S "$bench/test_replay.py"
python3 -B -S "$bench/report.py"
python3 -B -S "$bench/report.py" --json > replay.json
python3 -B -S "$bench/report.py" --adverse training > training.csv
python3 -B -S "$bench/report.py" --adverse execution > execution.csv
```

## Run the Experiments

Use a disposable checkout with the dependencies in the local Cargo cache. The [connector](connect.patch) adds test-only entry points and exposes two private example items inside the disposable copy. It leaves the normal library, Cargo manifests, and public API untouched. We used Rust 1.100.1 and Burn Flex 0.22.1 on [HW1](../../../measurements/hardware.md) with one worker. Other checks were active on separate cores. Use an available core when reproducing on a different host.

```sh
(
    set -eu
    bench=crates/bench/compare/learning/replay
    data=docs/performance/learning/replay
    out=$(mktemp -d)
    echo "$out"
    git apply --check "$bench/connect.patch"
    git apply "$bench/connect.patch"
    trap 'git apply -R "$bench/connect.patch"' EXIT
    export CARGO_PROFILE_DEV_DEBUG=0 CARGO_PROFILE_TEST_DEBUG=0 CARGO_INCREMENTAL=0
    export RAYON_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    unset QUALITY_PANEL STEP_PANEL TRACE_VALIDATION TRACE_BATCH TRACE_WIDTH
    for group in fit-pilot fit-a fit-b step-pilot step-c step-d
    do
        case "$group" in
            fit-*) variable=QUALITY_PANEL ;;
            step-*) variable=STEP_PANEL ;;
        esac
        env "$variable=${group#*-}" taskset -c 2 cargo test --manifest-path crates/burn/Cargo.toml \
            --locked --offline -j1 --no-default-features --features cpu,search \
            --example braking --example dispatch quality_ -- --test-threads 1 --nocapture \
            >"$out/$group.log" 2>&1
        sed -n -e 's/^QUALITY //p' -e 's/^STEP //p' "$out/$group.log" >"$out/$group.jsonl"
        sed -n 's/^BOUNDARY //p' "$out/$group.log" >>"$out/boundaries.jsonl"
        sed -n 's/^HANDOFF //p' "$out/$group.log" >>"$out/handoffs.jsonl"
        cmp "$data/$group.jsonl" "$out/$group.jsonl"
    done
    cmp "$data/boundaries.jsonl" "$out/boundaries.jsonl"
    cmp "$data/handoffs.jsonl" "$out/handoffs.jsonl"
)
```

The final comparisons detect changed floating-point values as well as decisions. Inspect differences on another architecture before drawing conclusions. The [frozen learner protocol](../../../../../docs/performance/learning/replay/learner.md) and [frozen execution protocol](../../../../../docs/performance/learning/replay/depth.md) predate the corresponding held-out fits. The CartPole boundary counts and policy handoffs are later diagnostic replays. They cannot influence selection.

## Read the Records

The files in [the study directory](../../../../../docs/performance/learning/replay/) contain one JSON object per fit and task. The fit records hold checkpoint scores, test failures by start, validation statistics, residual sums, and braking paths. All source training controls share a 512-update prefix. Each target intervention receives Flat's exact suffix draws, row order, and importance corrections. In the fixed-label control an extra frozen teacher evaluates target labels.

Step records store `valid` as reward and real steps for Direct and Full. The two values in `charge` are model transitions and live leaf rows for Full validation. Add one neural row per Direct step. A pick of one selects Full. The comparison freezes the pick before any test evaluation.

Each test trial contains a first disagreement or null, followed by outcomes for the matched Direct control, Once, Full, and the diagnostic shadow. The disagreement records zero-based time, original and proposed actions, original Q advantage, proposed backup advantage, and terminal flags for each action. Outcome fields are reward, success, environment steps, transitions, live leaf rows, total disagreements, and recommendations replacing a live action with a terminal one. Direct and Once stop inspecting after the first change. The shadow executes Direct while recording every backup.

The terminal audit counts episodes by cap survival, position only, tilt only, both, and ambiguous boundary. A coordinate rounding exactly to the threshold is ambiguous. Handoff records contain all starts of any CartPole fit with a lost survival. Each sequence stores the absolute time, total lifetime under a return to Direct at that time, and survival indicator. For a lost survival the extra tuple records the last successful sequence index, original and proposed actions, their respective predicted advantages, the common tilt one step later, and the two resulting tilts two steps later, in radians.

## Numerical Audit

The first D attempt stopped at Braking fit 9453057, start 120. At decision seven, every arm recorded the same disagreement between actions 2 and 1. The matched pair used 24 model steps and 22 leaf rows each. Across arms the network margin differed by 1.19 × 10⁻⁷ and the backed-up margin by 5.66 × 10⁻⁸. Different lane counts can change floating-point rounding.

The amended driver retains the original batched margins in `scalar_audit`. Any such discrepancy triggers a width-one replay of all four arms over the complete fit. This replay requires exact agreement of the first scores across arms, plus the original episode reports, success flags, first disagreement identities, call counts, and disagreement counts. Only one start triggered the check. It passed. The 12 records completed before the interruption were byte-identical on repeat. Replays and pilots do not increase the independent sample size.
