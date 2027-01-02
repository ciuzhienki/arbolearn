"""Render a control comparison and retain evidence for all exit statuses."""

import json
import re
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

from control_config import JAX_WORKER, jax_options, replay_metadata
from control_failure import InvalidValue, NumericalMismatch, number
from control_options import measurement_settings


@contextmanager
def output_file(args):
    """Keep a previous control report recoverable if this run is interrupted."""
    path = args.json
    if path is None:
        yield
        return
    if path.is_symlink():
        raise ValueError("control output cannot be a symbolic link")
    if not path.exists():
        yield
        return
    inputs = (args.program, args.reference, JAX_WORKER)
    if not path.is_file() or any(
        p and p.is_file() and path.samefile(p) for p in inputs
    ):
        raise ValueError("invalid control output or alias of an input")
    # A failed child may never return a numerical result to checked_trial.
    # Remove the stale report from the export path before any worker starts.
    old = json.loads(path.read_text(encoding="utf-8"))
    if not (
        isinstance(old, dict)
        and old.get("peer") in ("jax", "reference")
        and (
            isinstance(old.get("results"), dict)
            and "pair_unit" in old
            or old.get("status") == "failed"
            and "failure" in old
        )
    ):
        raise ValueError("refusing to replace unrelated output")
    del old
    with NamedTemporaryFile(
        dir=path.parent, prefix=f".{path.name}.previous-", delete=False
    ) as file:
        backup = Path(file.name)
    try:
        path.replace(backup)
    except BaseException:
        backup.unlink()
        raise
    try:
        yield
    except BaseException as error:
        error.add_note(f"Previous control report retained at {backup}")
        raise
    else:
        backup.unlink()


def _publish(path, report):
    """Publish a complete JSON document with a single local rename."""
    staged = None
    try:
        with NamedTemporaryFile(
            dir=path.parent, mode="w", encoding="utf-8", delete=False
        ) as file:
            staged = Path(file.name)
            json.dump(report, file, allow_nan=False)
            file.write("\n")
        staged.replace(path)
    except BaseException:
        if staged is not None:
            staged.unlink(missing_ok=True)
        raise


def _digests(data):
    names = (
        "program_sha256",
        "reference_sha256",
        "jax_worker_sha256",
        "replay_sha256",
        "workload_sha256",
    )
    return {
        key: value
        for key in names
        if isinstance(value := data.get(key), str)
        and re.fullmatch("[a-f0-9]{64}", value)
    }


def _completed(trial):
    """Retain compact numerical summaries, never uncorrected gate decisions."""
    result = _digests(trial)
    for op in ("infer", "train"):
        gap = trial[op]["gap"]
        result[op] = {
            key: number(gap[key]) for key in ("max_abs_q", "max_abs_loss") if key in gap
        }
    if "weight_gap" in trial:
        result["weight_gap"] = {
            key: number(trial["weight_gap"][key]) for key in ("online", "target")
        }
    return result


def _replay(header, detail, spec):
    """Locate a flat Q index in the same ragged legal action order as validate."""
    problem = header["problem"]
    for key in ("gamma", "rate"):
        value = number(problem["spec"].get(key))
        if isinstance(value, float):
            spec[key] = value
    if detail["field"] == "values" and "index" in detail:
        offset = detail["index"]
        for state in problem["live"]:
            legal = problem["legal"][state]
            if offset < len(legal):
                if type(state) is int and type(legal[offset]) is int:
                    detail.update(state=state, action=legal[offset])
                break
            offset -= len(legal)
    try:
        return _digests(replay_metadata(header))
    except (KeyError, TypeError, ValueError):
        # Missing or non-finite model data cannot be hashed as strict JSON.
        return {}


def _failure_report(output, args, requested, error):
    # Only the requested spec and constrained CLI options are trusted. Exclude
    # paths, build metadata, environment, worker messages and exception text.
    spec = requested.copy()
    detail = error.detail.copy()
    digests = _digests(output)
    if header := getattr(args, "gate_replay", None):
        digests.update(_replay(header, detail, spec))
    config = measurement_settings(args)
    if args.reference:
        config.update(
            reference_engine=args.reference_engine or args.engine,
            reference_inference=args.reference_inference or args.inference,
        )
    else:
        config.update(jax_options(args))
    return {
        "status": "failed",
        "complete": False,
        "failure": detail,
        "spec": spec,
        "peer": "reference" if args.reference else "jax",
        "cuda": args.cuda,
        "workers": output["workers"] if type(output.get("workers")) is int else None,
        "configuration": config,
        **digests,
        "completed_cases": {
            key: _completed(trial) for key, trial in output["results"].items()
        },
    }


def checked_trial(run, spec, args, output):
    """Save a distinct failure artifact without changing the gate's exit path."""
    if not (args.gate and args.json):
        return run(spec, args)
    try:
        return run(spec, args)
    except (NumericalMismatch, InvalidValue) as error:
        try:
            report = _failure_report(output, args, spec, error)
            _publish(args.json, report)
        except (OSError, ValueError, TypeError, KeyError, IndexError):
            error.add_note("Could not save numerical gate evidence.")
        raise
    finally:
        vars(args).pop("gate_replay", None)


def print_gate_diagnostics(plan):
    example = plan["first_step_power_example"]
    print(
        f"Holm first step across {plan['tests']} tests needs "
        f"{plan['min_slower_at_first_step']}/{plan['pairs']} slower pairs "
        f"(p <= {plan['first_holm_threshold']:.6g}). "
        f"One exception gives p={plan['one_exception_p']:.6g}. "
        f"With one exception the first step needs at least "
        f"{plan['pairs_for_one_exception_at_first_step']} pairs. "
        "Later steps may allow larger p-values."
    )
    print(
        f"If each independent pair has a {example['probability_slower']:.0%} "
        f"chance of being slower, first-step power is {example['power']:.1%}. "
        "A non-rejection does not establish equivalence.",
        flush=True,
    )


def worker_starts(pairs, names, order):
    """Preserve process order and compare library mappings within each worker."""
    starts = []
    for pair, reverse in zip(pairs, order, strict=True):
        entry = {
            "first": names[1] if reverse else names[0],
            "setup_ns": pair["setup_ns"],
            "first_ns": {
                op: {name: pair[op][name]["first_ns"] for name in names}
                for op in ("infer", "train")
            },
            "memory": pair["memory"],
        }
        if "cuda_libs" in pair:
            entry["cuda_libs"] = pair["cuda_libs"]
        starts.append(entry)
    report = {"starts": starts}
    if not any("cuda_libs" in entry for entry in starts):
        return report

    common = report["cuda_libs"] = {}
    for name in names:
        groups = {}
        missing = []
        for i, entry in enumerate(starts):
            images = (entry.get("cuda_libs") or {}).get(name)
            if images is None:
                missing.append(i)
            else:
                # An empty mapping is an observation. Preserve duplicate filenames.
                groups.setdefault(json.dumps(images, sort_keys=True), []).append(i)
        if not groups or (len(groups) == 1 and not missing):
            common[name] = starts[0]["cuda_libs"][name] if groups else None
        if missing or len(groups) > 1:
            report.setdefault("cuda_libs_diagnostics", {})[name] = {
                "missing_pairs": missing,
                "mapping_groups": list(groups.values()),
            }
    return report


def print_trial(key, trial, peer, args):
    for op in ("infer", "train"):
        case = trial[op]
        print(key, op, "gap", case["gap"])
        if "clocks" in case:
            print("  SM clock endpoints only", case["clocks"])
        for name in ("rust", peer):
            m = case[name]
            sampling = case["sampling"][name]
            block = sampling["timed_block_ns"]
            first = sampling["block_first_ns"]
            print(
                f"  {name} median={m['median_us']:.3f}us p95={m['p95_us']:.3f}us "
                f"{m['per_second']:.0f} {case['unit']}/s quality={m['quality']} "
                f"max_repeat_delta={m['max_repeat_delta']:.3g} "
                f"timed_block_median={block['median'] / 1e6:.3f}ms "
                f"block_first_median={first['median'] / 1e3:.3f}us "
                f"block_first_p95={first['p95'] / 1e3:.3f}us",
                flush=True,
            )
    # Recording, warmup for capture and compilation can fall on
    # different sides of the setup/first-call boundary.
    for name in ("rust", peer):
        print(
            f"  {name} ready({args.first_operation})={trial['ready_ns'][name] / 1e6:.3f}ms "
            f"setup={trial['setup_ns'][name] / 1e6:.3f}ms "
            f"first inference={trial['infer'][name]['first_ns'] / 1e6:.3f}ms "
            f"first fit={trial['train'][name]['first_ns'] / 1e6:.3f}ms",
            flush=True,
        )
    print("  memory", trial["memory"], flush=True)
    for worker, images in trial.get("cuda_libs", {}).items():
        print_cuda_images(worker, images)
    for worker, state in trial.get("cuda_libs_diagnostics", {}).items():
        print(f"  {worker} CUDA library mappings by pair index", state, flush=True)
        for indices in state["mapping_groups"]:
            images = trial["starts"][indices[0]]["cuda_libs"][worker]
            print_cuda_images(f"{worker} pairs {indices}", images)


def print_cuda_images(worker, images):
    if images is None:
        print(f"  {worker} CUDA library mappings unavailable", flush=True)
        return
    for category, files in images.items():
        if len(files) > 1:
            print(
                f"  {worker} mapped multiple copies of {category}: {files}. "
                "Check library search order before comparing RSS or startup.",
                flush=True,
            )


def peer_images(trial, peer):
    """Compare observed filenames only for libraries used on both sides."""
    for index, start in enumerate(trial.get("starts") or [trial]):
        images = start.get("cuda_libs") or {}
        left, right = images.get("rust"), images.get(peer)
        if not left or not right:
            continue
        for category in sorted(left.keys() & right.keys()):
            rust = sorted(left[category])
            other = sorted(right[category])
            if rust != other:
                yield index, category, rust, other


def finish(output, args, failures, mismatched, contended):
    # A stable difference between implementations is useful context even
    # when no individual worker loads different files on successive starts.
    peer = output.get("peer")
    for key, trial in output["results"].items():
        seen = set()
        differences = {}
        for index, category, rust, other in peer_images(trial, peer):
            differences.setdefault(category, []).append(index)
            mapping = (category, tuple(rust), tuple(other))
            if mapping not in seen:
                seen.add(mapping)
                print(
                    f"{key} different CUDA filenames for {category} at pair {index}, "
                    f"rust={rust} {peer}={other}. Check the library search paths.",
                    flush=True,
                )
        if differences:
            trial["cuda_libs_peer_differences"] = differences
    changed = [
        f"{key}/{worker}"
        for key, trial in output["results"].items()
        for worker, state in trial.get("cuda_libs_diagnostics", {}).items()
        if len(state["mapping_groups"]) > 1
    ]
    inconclusive = args.gate and bool(changed)
    if inconclusive:
        output["cuda_libs_mismatches"] = changed
        output["timing_gate_status"] = "inconclusive"
    if args.max_clock_spread is not None:
        output["clock_mismatches"] = mismatched
    if args.max_runnable_share is not None:
        output["scheduler_mismatches"] = contended
    if args.json:
        _publish(args.json, output)
    if failures:
        print("Regressions after Holm correction in", ", ".join(failures))
    if mismatched:
        print("Missing or unmatched clock endpoints in", ", ".join(mismatched))
    if contended:
        print(
            "Missing scheduler counters or excessive runnable wait in",
            ", ".join(contended),
        )
    if inconclusive:
        print(
            "Timing gate inconclusive. CUDA library mappings changed in",
            ", ".join(changed),
        )
    if contended or mismatched or inconclusive:
        return 2
    return int(bool(failures))
