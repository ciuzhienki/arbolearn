# usage: python3 -BS build.py --work DIR --paired-rsp FILE [--reverse | --control-pair | --candidate-pair] [--cpu]
"""Link a paired worker for synthetic tables with gaps in the legal actions."""

import argparse
import json
import os
import runpy
import shutil
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
CROSS = runpy.run_path(str(HERE.parent / "crossover/build.py"))
PAIR = CROSS["PAIR"]


def change(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Changed study source near {old}")
    return text.replace(old, new)


def stage(temp):
    worker = (HERE.parent / "tracking/worker.rs").read_text()
    for old, new in (
        ("#[allow(dead_code)]\nmod kernel;\n#[allow(dead_code)]\nmod layout;\n", ""),
        ("    order: u64,", "    order: u64,\n    layout: String,"),
        ("[&str; 7]", "[&str; 8]"),
        ("mode, order] = fields;", "mode, order, layout] = fields;"),
        (
            "order: order.parse().unwrap(),",
            "order: order.parse().unwrap(),\n            layout: layout.into(),",
        ),
        ("cell.width, 4 | 32", "cell.width, 3 | 8 | 16 | 31 | 32 | 33"),
        (
            "if self.width == 4 { 2 } else { 1 };",
            "world::players(&self.layout);\n        let layout = &self.layout;",
        ),
        ('{} {players}",', '{} {players} {layout}",'),
        ("if a == 4 { 2 } else { 1 }", "world::players(&$cell.layout)"),
        (
            "world::build(cell.width, cell.seed)",
            "world::build(cell.width, cell.seed, &cell.layout)",
        ),
        (
            "assert_eq!(bytes, second.tree_bytes());",
            "assert_eq!(bytes, second.tree_bytes());\n                assert_eq!(bytes, world::tree_bytes(cell.rows, cell.budget, cell.width, &cell.layout, &cell.mode));",
        ),
    ):
        worker = change(worker, old, new)
    (temp / "worker.rs").write_text(worker)
    shutil.copy(HERE / "world.rs", temp)
    plan = (HERE.parent / "waves/adapter.rs").read_text()
    prefix = "pub fn plan("
    _, body = plan.split(prefix)
    (temp / "plan.rs").write_text(prefix + body)
    adapter = (HERE / "adapter.rs").read_text()
    (temp / "control.rs").write_text(adapter)
    (temp / "candidate.rs").write_text(
        change(adapter, "use arbolearn_device::", "use device_variant::")
    )


def build(work, rsp, kind, cpu):
    flags = CROSS["flags"]()
    if cpu:
        lines = rsp.read_text().splitlines()
        expected = PAIR["identity"](lines, False, kind == "AA")
        if (
            kind not in {"AB", "AA"}
            or json.loads(rsp.with_suffix(".json").read_text()) != expected
        ):
            raise ValueError("Invalid CPU pair")
        flags.remove('--cfg=feature="cuda"')
    else:
        lines = CROSS["verified"](rsp, kind)
    work.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=work) as folder:
        temp = Path(folder)
        stage(temp)
        subprocess.run(
            [
                "rustc",
                *flags,
                "-Cstrip=symbols",
                "-Dwarnings",
                f"--remap-path-prefix={temp}=/worker",
                *lines,
                temp / "worker.rs",
                "-o",
                work / "worker",
            ],
            env=os.environ | {"TMPDIR": folder, "RAYON_NUM_THREADS": "1"},
            check=True,
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", type=Path, required=True)
    cli.add_argument("--paired-rsp", type=Path, required=True)
    cli.add_argument("--cpu", action="store_true")
    roles = cli.add_mutually_exclusive_group()
    for name, kind in (
        ("reverse", "BA"),
        ("control-pair", "AA"),
        ("candidate-pair", "BB"),
    ):
        roles.add_argument(f"--{name}", action="store_const", dest="kind", const=kind)
    cli.set_defaults(kind="AB")
    options = cli.parse_args()
    build(options.work.resolve(), options.paired_rsp, options.kind, options.cpu)
