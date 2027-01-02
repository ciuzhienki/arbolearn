"""Isolate a completed supervised range in Nsight Systems after six warmups."""

import argparse
import json
import os
import re
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import panel
from _fixture import OBJECTIVES, SHAPES, check
from control_profile_trace import summarize_trace
from control_profiling import nsys_command

MODES = ("eager", "gradient", "sequence", "jax")


def messages(lines):
    """Ignore progress messages but require the four worker responses."""
    reports = []
    for line in lines:
        if '"setup_ns":' in line or '"traces":' in line:
            record, _ = json.JSONDecoder().raw_decode(line[line.index("{") :])
            reports.append(record)
    check(len(reports) == 4, "missing worker response")
    head, *warm, last = reports
    for run, n in zip([*warm, last], [3, 3, 1], strict=True):
        check(
            len(run["traces"]) == n
            and all(len(t) == panel.TIMED for t in run["traces"])
            and len(run["times_ns"]) == n,
            "wrong number of fits or losses",
        )
    return head, last


def activity(path):
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master")}
        for suffix in ("KERNEL", "MEMSET", "MEMCPY"):
            table = "CUPTI_ACTIVITY_KIND_" + suffix
            if table in tables:
                invalid = db.execute(
                    f"SELECT count(*) FROM {table} WHERE start < 0 OR end < start"
                ).fetchone()[0]
                check(not invalid, f"unexpected out-of-range {suffix} activity")
    data = summarize_trace(path)
    graph_count = sum(
        d["calls"]
        for k, d in data["api"].items()
        if re.fullmatch(r"(?:cu|cuda)GraphLaunch(?:_ptsz)?(?:_v\d+)?", k)
    )
    return data | {"graph_launches": graph_count}


def capture(stem, program, spec, env):
    lines = [
        spec,
        [panel.TIMED, 3, False],
        [panel.TIMED, 3, False],
        [panel.TIMED, 1, True, True],
    ]
    args = nsys_command(stem, program)
    log = stem.with_suffix(".log")
    with log.open("x") as handle:
        subprocess.run(
            args,
            env=env,
            input="".join(json.dumps(v, allow_nan=False) + "\n" for v in lines),
            text=True,
            stdout=handle,
            stderr=subprocess.STDOUT,
            check=True,
        )
    header, last = messages(log.read_text(errors="replace").splitlines())
    return header, last, activity(stem.with_suffix(".sqlite"))


def audit(args):
    args.program = args.program.resolve()
    args.workers = 2
    os.environ["JAX_ENABLE_X64"] = "false"
    check("MCTS_BENCH_PROFILE" not in os.environ, "expected CUDA profiling")
    execution = panel.cfg.configure(args, cuda=True)
    execution["supervised_jax_sha256"] = panel.cfg.binary_id(panel.PEER)
    execution["accelerator"] = panel.accelerator(0)
    spec = {
        "shape": SHAPES[args.shape],
        "objective": args.objective,
        "rate": 0.004,
        "seed": args.seed,
        "group": True,
    }
    args.output.mkdir()
    captures = {}
    records = {}
    fixture = source = arrays = None
    for mode in MODES:
        rolling = args.width if mode == "sequence" else None
        columns = rolling is not None and getattr(args, "columns", False)
        gradient = mode == "gradient"
        env = panel.cfg.profile_environment(execution)
        program = [args.program]
        if gradient:
            program.append("--gradient")
        if rolling is not None:
            program.extend(
                ["--rolling-columns" if columns else "--rolling", str(rolling)]
            )
        request = spec
        if mode == "jax":
            check(source is not None, "missing Burn export")
            request = {"data": source, "powi": False, "cpu_async": None}
            program = [sys.executable, "-B", panel.PEER]
            env = os.environ.copy()
        header, result, values = capture(args.output / mode, program, request, env)
        if mode == "jax":
            panel.jax_header(header, "gpu", False, fixture, "group")
            meta = header
        else:
            token, arrays = panel.rust_header(
                header, spec, "gpu", gradient, rolling, columns=columns
            )
            if fixture is None:
                fixture, source = token, header
            check(fixture == token, "backend changed training data")
            launches = panel.TIMED - 1
            if not gradient:
                launches = launches // rolling if rolling else 0
            check(
                launches == values["graph_launches"],
                f"wrong CUDA graph count for {mode}",
            )
            meta = header["build"]
        records[mode] = result
        captures[mode] = {"metadata": meta, "activity": values}
        print(mode, values["kernels"]["calls"], values["graph_launches"], flush=True)

    check(arrays is not None, "missing training arrays")
    checks = {}
    for name in MODES[:-1]:
        checks[name] = panel.verify(
            {"rust": records[name], "jax": records["jax"]},
            arrays[0],
            arrays[-1],
            spec["objective"],
            panel.TIMED,
            1,
            panel.initial_loss(spec, arrays),
        )
    panel.cfg.check_programs(execution, args)
    check(
        panel.cfg.binary_id(panel.PEER) == execution["supervised_jax_sha256"],
        "JAX changed",
    )
    status = all(t["close"] for t in checks.values())
    payload = {
        "execution": execution,
        "fixture": fixture,
        "spec": spec,
        "updates": panel.TIMED - 1,
        "width": args.width,
        "captures": captures,
        "checks": checks,
        "matched": status,
    }
    with (args.output / "profile.json").open("x") as out:
        print(json.dumps(payload, allow_nan=False, separators=(",", ":")), file=out)
    return 0 if status else 1


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("program", type=Path)
    cli.add_argument("objective", choices=[x for x in OBJECTIVES if x != "joint"])
    cli.add_argument("shape", choices=SHAPES)
    cli.add_argument("output", type=Path)
    cli.add_argument("--width", type=int, default=8)
    cli.add_argument(
        "--columns",
        action="store_true",
        help="pack examples by field for multi-group sequence replay only",
    )
    cli.add_argument("--seed", type=int, default=41)
    args = cli.parse_args()
    panel.check_rolling(args.width, False, True, True, columns=args.columns)
    return audit(args)


if __name__ == "__main__":
    sys.exit(main())
