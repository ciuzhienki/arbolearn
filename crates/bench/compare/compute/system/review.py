# usage: python3 -BS review.py --records DIR [--sources] [--retrained] [--export DIR]
"""Check CPU panels, verify cross-host agreement, and recompute timing and cost tables."""

import argparse
import hashlib
import json
import lzma
import math
import sys
from pathlib import Path
from statistics import median

from collect import PANELS, digest
from replay import MENUS, dimensions, payload, replay

HERE = Path(__file__).resolve().parent
ARCHES = ("x86_64", "aarch64")
HORIZONS = (384, 768)
METHODS = ("direct", "batch", "pool", "block")
USAGE = "python3 -BS review.py --records DIR [--sources] [--retrained] [--export DIR]"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def finite_count(x):
    return type(x) is int and x > 0


def sha(value):
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(c in "0123456789abcdef" for c in value)
    )


def check_actions(task, policies, boundary=False):
    check(len(policies) == 7, "readout count")
    for index, policy in enumerate(policies):
        if boundary and index == 4:
            check(policy is None, "late average used before its window")
            continue
        check(isinstance(policy, list), "missing policy")
        for action, n in zip(policy, MENUS[task][1], strict=True):
            check(type(action) is int and 0 <= action < n, "illegal action")
    if boundary:
        check(policies[0] == policies[1], "copy did not synchronize policies")


def check_fit(row, trial, seed, task, steps):
    check(
        row["kind"] == "fit"
        and row["trial"] == trial
        and row["case"] == {"task": task, "steps": steps, "seed": seed},
        "fit identity",
    )
    live, legal = replay(task, seed)[steps]
    check(
        (row["successors"], row["legal"]) == (live, legal), "sampled transition count"
    )
    check(
        len(row["weights_ns"]) == 2
        and all(
            map(
                finite_count,
                [
                    row["data_ns"],
                    row["identity_ns"],
                    row["verify_ns"],
                    *row["weights_ns"],
                ],
            )
        ),
        "shared timing",
    )
    paths = (("cursor", "cache") if trial % 2 == 0 else ("cache", "cursor")) + (
        "repeat",
    )
    order = [(n, p) for n in (1, 2) for p in paths]
    for timing, (models, path) in zip(row["timings"], order, strict=True):
        check((timing["models"], timing["path"]) == (models, path), "fit order")
        check(
            all(
                map(
                    finite_count,
                    [timing["preparation"], timing["elapsed"], timing["save"]],
                )
            )
            and timing["preparation"] + timing["save"] < timing["elapsed"],
            "fit timer",
        )
        cached = path == "cache"
        check(timing["fallback"] is False, "unexpected fallback")
        check(
            timing["catalog"] == (len(MENUS[task][1]) if cached else 0), "catalog size"
        )
        check(
            timing["payload"] == (payload(task, steps, live) if cached else 0),
            "cache payload",
        )
        expected = math.ceil(steps / 28) if cached else 0
        check(timing["refreshes"] == [expected] * models, "projection refresh count")
    check(len(row["fits"]) == 2, "number of fits")
    empty, full = dimensions(task)
    mid = 7 * steps // 12
    positions = (steps // 3 - 1, mid - 1, mid, mid + 1, 3 * steps // 4, steps)
    for fit, recovery in zip(row["fits"], row["recovery"], strict=True):
        check(fit["steps"] == steps and fit["bytes"] == full, "final checkpoint")
        check(
            all(sha(fit[k]) for k in ("identity", "loss", "state")),
            "invalid fit digest",
        )
        check_actions(task, fit["actions"])
        check(recovery["processes"] == (5 if trial == 0 else 0), "process restarts")
        for cut, pos in zip(recovery["cuts"], positions, strict=True):
            check(cut["position"] == pos and sha(cut["hash"]), "checkpoint order")
            check(
                cut["bytes"] == (empty if pos < steps // 3 else full),
                "checkpoint length",
            )
            if pos == mid:
                check_actions(task, cut["boundary"], True)
            else:
                check(cut["boundary"] is None, "unexpected probe")
        check(cut["hash"] == fit["state"], "changed final state after restart")
    check(row["fits"][0]["identity"] != row["fits"][1]["identity"], "model identities")


def check_collection(row, trial, seed, search):
    check(
        row["kind"] == "collect"
        and row["trial"] == trial
        and row["seed"] == seed
        and row["search"] is search,
        "collector identity",
    )
    check(row["horizon"] == (512 if search else 4096), "block length")
    check(
        finite_count(row["calibration_ns"]) if search else row["calibration_ns"] == 0,
        "calibration timer",
    )
    check(
        isinstance(row["fallback"], bool) and (search or not row["fallback"]),
        "invalid fallback",
    )
    check(sha(row["stream"]), "collection digest")
    for timing, offset in zip(row["timings"], (0, 1, 3, 2), strict=True):
        check(timing["path"] == METHODS[(trial + offset) % 4], "collection order")
        check(
            finite_count(timing["elapsed"])
            and finite_count(timing["steady"])
            and timing["elapsed"] + timing["steady"] == timing["total"],
            "collection timer",
        )


def read_json(line):
    def unique(pairs):
        obj = dict(pairs)
        check(len(obj) == len(pairs), "duplicate JSON key")
        return obj

    def invalid(token):
        raise ValueError(f"non-finite value {token}")

    return json.loads(line, object_pairs_hook=unique, parse_constant=invalid)


def read_panel(file, arch, panel, seeds):
    with lzma.open(file, "rb") as stream:
        header = read_json(stream.readline())
        rows = [read_json(line) for line in stream]
    host, build = header["host"], header["build"]
    check(
        set(header)
        == {"host", "build", "version", "panel", "before", "after", "elapsed_ns"}
        and set(host) == {"arch", "cpu", "affinity", "governor", "separate_cores"}
        and set(build)
        == {
            "arch",
            "binary",
            "cargo",
            "collector",
            "compiler_overrides",
            "cross",
            "flags",
            "incremental",
            "profile",
            "rustc",
            "seeds",
            "source",
            "zig",
        }
        and all(
            set(header[phase]) == {"load", "pressure_10s"}
            for phase in ("before", "after")
        ),
        "unexpected metadata",
    )
    check(
        header["version"] == 2
        and header["panel"] == panel
        and finite_count(header["elapsed_ns"]),
        "invalid panel",
    )
    check(
        host["arch"] == build["arch"] == arch
        and host["cpu"]
        and len(set(host["affinity"])) == 2,
        "host identity or affinity",
    )
    check(
        sha(build["binary"]) and build["collector"] == digest(HERE / "collect.py"),
        "binary or collector",
    )
    check(
        build["source"] == (HERE / "build.sha256").read_text().split()[0],
        "unrecognized build",
    )
    check(
        build["seeds"] == (HERE / "seeds.sha256").read_text().split()[0],
        "seed commitment",
    )
    check(
        build["profile"] == "release"
        and build["incremental"] is False
        and build["compiler_overrides"] is False,
        "wrong profile",
    )
    flags = [
        "--release",
        "--offline",
        "--locked",
        "--features",
        "cpu-fast,mlp-plan",
        "--lib",
        "--no-run",
        "--message-format=json",
    ]
    if build["cross"]:
        flags += ["--target", "aarch64-unknown-linux-gnu"]
        check(arch == "aarch64" and build["zig"], "unexpected cross compilation")
    check(
        build["flags"] == flags and build["rustc"] and build["cargo"],
        "compiler settings",
    )
    for point in ("before", "after"):
        pressure = header[point]["pressure_10s"]
        check(pressure is None or 0 <= pressure <= 100, "invalid CPU pressure")
        check(
            len(header[point]["load"]) == 3
            and all(0 <= x < math.inf for x in header[point]["load"]),
            "invalid CPU load",
        )
    low, high = PANELS[panel]
    check(len(rows) == 8 * (high - low), "missing or duplicate rows")
    for trial, seed in enumerate(seeds[low:high]):
        block = rows[trial * 8 : trial * 8 + 8]
        for i, task in enumerate(MENUS):
            for j, steps in enumerate(HORIZONS):
                check_fit(block[2 * i + j], trial, seed, task, steps)
        check_collection(block[6], trial, seed, False)
        check_collection(block[7], trial, seed, True)
    measured = 0
    for row in rows:
        if row["kind"] == "fit":
            measured += (
                row["data_ns"]
                + sum(row["weights_ns"])
                + row["identity_ns"]
                + row["verify_ns"]
            )
            measured += sum(x["elapsed"] for x in row["timings"])
        else:
            measured += row["calibration_ns"] + sum(x["total"] for x in row["timings"])
    check(measured < header["elapsed_ns"], "panel time smaller than measured work")
    return header, rows


def crosscheck(left, right):
    if left["kind"] == "fit":
        for x, y in zip(left["fits"], right["fits"], strict=True):
            check(x["actions"] == y["actions"], "cross-host decision mismatch")
            check(x == y, "cross-host numerical mismatch")
        check(left["recovery"] == right["recovery"], "cross-host checkpoint mismatch")
    else:
        check(
            left["stream"] == right["stream"] and left["fallback"] == right["fallback"],
            "cross-host collection mismatch",
        )


def registrations(folder):
    return folder.with_name(folder.name + "-attempts")


def check_attempt(path, header):
    request = read_json(path.read_bytes())
    check(
        request == {key: header[key] for key in ("build", "host", "panel")},
        "attempt does not match panel",
    )


def load(folder, seed_file, panels=tuple(PANELS)):
    check(
        digest(seed_file) == (HERE / "seeds.sha256").read_text().split()[0],
        "changed seed file",
    )
    seeds = list(map(int, seed_file.read_text().splitlines()))
    check(
        len(set(seeds)) == len(seeds) == 38 and all(10**7 <= s < 10**9 for s in seeds),
        "invalid seed list",
    )
    table = {}
    for arch in ARCHES:
        previous = None
        for panel in panels:
            header, rows = read_panel(
                folder / f"{arch}-{panel}.jsonl.xz", arch, panel, seeds
            )
            check_attempt(registrations(folder) / f"{arch}-{panel}.json", header)
            identity = header["host"], header["build"]
            check(
                previous is None or identity == previous, "mixed hardware or binaries"
            )
            previous = identity
            table[arch, panel] = (header, rows)
            if arch == ARCHES[1]:
                for earlier, later in zip(
                    table[ARCHES[0], panel][1], rows, strict=True
                ):
                    crosscheck(earlier, later)
    return table


def contrasts(row):
    if row["kind"] == "fit":
        task = row["case"]["task"]
        steps = row["case"]["steps"]
        for n in (1, 2):
            methods = {x["path"]: x for x in row["timings"] if x["models"] == n}
            yield (task, steps, n, "cursor", "cache"), methods
    else:
        label = "search" if row["search"] else "uniform"
        methods = {x["path"]: x for x in row["timings"]}
        for baseline in METHODS[:-1]:
            yield (label, row["horizon"], 0, baseline, "block"), methods


def costs(row, identity, methods):
    task, horizon, n, reference, candidate = identity
    if not n:
        return {
            "common_ms": row["calibration_ns"] / 1e6,
            "transitions": 2 * horizon,
            "calibration": 32768 if row["search"] else 0,
            "visit_cap": 64 * horizon if row["search"] and not row["fallback"] else 0,
            "baseline_steady_ms": methods[reference]["steady"] / 1e6,
            "candidate_steady_ms": methods[candidate]["steady"] / 1e6,
            "steady_ratio": methods[reference]["steady"] / methods[candidate]["steady"],
        }
    menus = MENUS[task][1]
    live, outputs = len(menus), max(menus)
    batch = sum(menus)
    control, cache = methods[reference], methods[candidate]
    hidden = (horizon * batch + 2 * row["successors"] + 9 * live) * n
    heads = (horizon * batch + 2 * row["legal"] + 9 * live * outputs) * n
    cached = ((horizon + 9) * n + sum(cache["refreshes"])) * live
    return {
        "common_ms": (row["data_ns"] + sum(row["weights_ns"][:n])) / 1e6,
        "transitions": batch * horizon,
        "baseline_prepare_ms": control["preparation"] / 1e6,
        "candidate_prepare_ms": cache["preparation"] / 1e6,
        "baseline_save_ms": control["save"] / 1e6,
        "candidate_save_ms": cache["save"] / 1e6,
        "control_ratio": control["elapsed"] / methods["repeat"]["elapsed"],
        "baseline_hidden": hidden,
        "candidate_hidden": cached,
        "baseline_heads": heads,
        "candidate_heads": cached * outputs,
        "baseline_projections": (horizon * 3 + 9) * n,
        "candidate_projections": (horizon + 9) * n + sum(cache["refreshes"]),
        "final_score_rows": live * 7 * n,
        "final_score_heads": batch * 7 * n,
        "cache_bytes": cache["payload"],
        "checkpoint_bytes": dimensions(task)[1],
    }


def summarize(ratios, eligible):
    check(len(ratios) == 32 and all(0 < r < math.inf for r in ratios), "paired sample")
    ranked = sorted(ratios)
    lo, hi = ranked[6], ranked[25]
    a, b = median(ratios[:16]), median(ratios[16:])
    return {
        "pairs": len(ratios),
        "ratio": median(ratios),
        "lower": lo,
        "upper": hi,
        "panel_a": a,
        "panel_b": b,
        "wins": sum(x > 1 for x in ratios),
        "ties": ratios.count(1),
        "losses": sum(x < 1 for x in ratios),
        "worst": min(ratios),
        "eligible": int(eligible),
        "faster": int(eligible and min(lo, a, b) > 1.05),
    }


def tsv(rows, fields=()):
    columns = list(dict.fromkeys([*fields, *(key for row in rows for key in row)]))

    def text(value):
        return f"{value:.7f}" if type(value) is float else str(value)

    result = ["\t".join(columns)]
    result.extend("\t".join(text(row.get(key, "")) for key in columns) for row in rows)
    return "\n".join(result) + "\n"


def tables(table):
    checks = []
    samples = {}
    for arch in ARCHES:
        for panel in PANELS:
            header, rows = table[arch, panel]
            checks.append(
                {
                    "arch": arch,
                    "panel": panel,
                    "cpu": header["host"]["cpu"],
                    "separate_cores": header["host"]["separate_cores"],
                    "affinity": ",".join(map(str, header["host"]["affinity"])),
                    "governor": ",".join(header["host"]["governor"]),
                    "pressure10_before": header["before"]["pressure_10s"],
                    "pressure10_after": header["after"]["pressure_10s"],
                    "trials": len(rows) // 8,
                    "seconds": header["elapsed_ns"] / 1e9,
                    "load1_before": header["before"]["load"][0],
                    "load1_after": header["after"]["load"][0],
                    "verify_s": sum(row.get("verify_ns", 0) for row in rows) / 1e9,
                    "identity_s": sum(row.get("identity_ns", 0) for row in rows) / 1e9,
                    "fallback": sum(row.get("fallback", False) for row in rows),
                    "fresh": sum(
                        z["processes"] for row in rows for z in row.get("recovery", [])
                    ),
                }
            )
            if panel not in ("a", "b"):
                continue
            for row in rows:
                for ident, methods in contrasts(row):
                    samples.setdefault((arch, *ident), []).append((row, methods))
    summary = []
    budgets = []
    losses = []
    for key, group in samples.items():
        arch, task, horizon, n, reference, candidate = key
        ident = {
            "arch": arch,
            "task": task,
            "length": horizon,
            "models": n,
            "reference": reference,
            "candidate": candidate,
        }
        eligible = task != "search" or not any(x["fallback"] for x in checks)
        ratios = []
        trials = []
        for i, (row, methods) in enumerate(group):
            before = methods[reference]["elapsed"]
            after = methods[candidate]["elapsed"]
            ratio = before / after
            ratios.append(ratio)
            seed = row["case"]["seed"] if n else row["seed"]
            if ratio < 1:
                losses.append(
                    {
                        **ident,
                        "panel": "ab"[i // 16],
                        "seed": seed,
                        "before_ns": before,
                        "after_ns": after,
                        "ratio": ratio,
                    }
                )
            cost = costs(row, key[1:], methods)
            common = cost["common_ms"]
            trials.append(
                {
                    "baseline_ms": before / 1e6,
                    "candidate_ms": after / 1e6,
                    "with_common_ratio": (before / 1e6 + common)
                    / (after / 1e6 + common),
                    **cost,
                }
            )
        order = {True: [], False: []}
        for ratio, (row, _) in zip(ratios, group, strict=True):
            paths = [x["path"] for x in row["timings"] if x.get("models", 0) == n]
            order[paths.index(reference) < paths.index(candidate)].append(ratio)
        summary.append(
            {
                **ident,
                **summarize(ratios, eligible),
                "reference_first": median(order[True]),
                "candidate_first": median(order[False]),
            }
        )
        budgets.append(
            {**ident, **{k: median(x[k] for x in trials) for k in trials[0]}}
        )
    check(len(summary) == 36, "family size")
    return {
        "summary.tsv": tsv(summary),
        "costs.tsv": tsv(budgets),
        "checks.tsv": tsv(checks),
        "losses.tsv": tsv(
            losses, (*ident, "panel", "seed", "before_ns", "after_ns", "ratio")
        ),
    }


def verify_files(base, manifest):
    for line in (HERE / manifest).read_text().splitlines():
        expected, name = line.split("  ")
        path = base / name
        check(not path.is_symlink() and digest(path) == expected, f"changed {name}")


def directory_hashes(folder, wanted):
    if not folder.is_dir() or folder.is_symlink():
        raise FileNotFoundError(f"missing CPU records directory {folder}")
    actual = {path.name for path in folder.iterdir()}
    check(
        actual == wanted,
        "missing or extra CPU records " + ", ".join(sorted(actual ^ wanted)),
    )
    check(
        all(
            (folder / name).is_file() and not (folder / name).is_symlink()
            for name in wanted
        ),
        "expected regular panels",
    )
    return "".join(f"{digest(folder / name)}  {name}\n" for name in sorted(wanted))


def review(folder, retrained=False, sources=False):
    for manifest in ("protocol.sha256", "sources.sha256", "analysis.sha256"):
        verify_files(HERE, manifest)
    if sources:
        import stage

        fingerprint = hashlib.sha256("".join(stage.inputs()).encode()).hexdigest()
        check(
            fingerprint == (HERE / "build.sha256").read_text().split()[0],
            "different source snapshot",
        )
    wanted = {f"{arch}-{panel}.jsonl.xz" for arch in ARCHES for panel in PANELS}
    hashes = directory_hashes(folder, wanted)
    expected = {f"{arch}-{panel}.json" for arch in ARCHES for panel in PANELS}
    attempts = directory_hashes(registrations(folder), expected)
    if not retrained:
        check(hashes == (HERE / "records.sha256").read_text(), "changed CPU records")
        check(
            attempts == (HERE / "attempts.sha256").read_text(),
            "changed CPU registrations",
        )
    outputs = tables(load(folder, HERE / "seeds.txt"))
    if not retrained:
        for name, text in outputs.items():
            check((HERE / name).read_text() == text, f"changed table {name}")
    return {"records.sha256": hashes, "attempts.sha256": attempts, **outputs}


def main():
    parser = argparse.ArgumentParser(description=__doc__, usage=USAGE)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--retrained", action="store_true")
    parser.add_argument("--sources", action="store_true")
    parser.add_argument("--export", type=Path)
    args = parser.parse_args()
    try:
        outputs = review(args.records, args.retrained, args.sources)
        if args.export:
            args.export.mkdir(parents=True, exist_ok=False)
            for name, text in outputs.items():
                (args.export / name).write_text(text)
        sys.stdout.write(outputs["summary.tsv"])
    except (EOFError, OSError, KeyError, TypeError, ValueError, lzma.LZMAError) as exc:
        parser.exit(1, f"CPU review failed: {exc}\n")


if __name__ == "__main__":
    main()
