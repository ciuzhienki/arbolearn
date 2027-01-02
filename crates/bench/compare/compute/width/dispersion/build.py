"""Instrument a temporary search copy with the three dispersion probes."""

import os
import runpy
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
PARALLEL = HERE.parents[1] / "parallel"
ROOT = HERE.parents[5]


def instrument(tree, library):
    load = runpy.run_path(str(PARALLEL / "segments/build.py"))["load"]
    redraw = load("redraw")
    redraw.panel = load("prediction")
    redraw.instrument(tree, library)
    src, change = tree / "src", redraw.panel.change
    shutil.copyfile(HERE / "scale.rs", src / "scale.rs")
    with (src / "lib.rs").open("a") as lib:
        lib.write("\npub mod scale;\n")
    search = src / "search"
    change(
        src / "search.rs",
        (
            "    noise: _backup::Residuals,",
            "    noise: _backup::Residuals,\n    probe: crate::scale::Probe,",
        ),
        (
            "noise: _backup::Residuals::default(),",
            "noise: _backup::Residuals::default(),\n            probe: crate::scale::Probe::new(),",
        ),
    )
    change(
        search / "_backup.rs",
        (
            "self.noise\n                .observe(seen.of(above.player), above.eval.of(above.player));",
            "self.probe.observe(steps[k].0, seen.of(above.player), above.eval.of(above.player), &mut self.noise);",
        ),
    )
    native = "Transform::Standardized => self.noise.scale(most),"
    change(
        search / "_route/_values.rs",
        ("self.noise.scale(n)", "self.probe.root(n, self.noise)"),
        (
            native,
            "Transform::Standardized if scope == Scope::Root => self.probe.root(most, self.noise),\n            "
            + native,
        ),
    )
    change(
        search / "_root.rs",
        (
            "self.noise.scale(self.max_root_visits()?)",
            "self.probe.root(self.max_root_visits()?, self.noise)",
        ),
    )
    adjust = (
        "crate::redraw::adjust(self.redraw, n.player, n.eval, n.count - 1, sum, rows)"
    )
    change(
        search / "_backup/_mean.rs",
        ("node != self.root && n.count > 2 &&", "node != self.root && n.count > 1 &&"),
        (
            adjust,
            """if self.probe.guard() && rows.clone().count() < n.len as usize
                && rows.clone().all(|(_, q)| q.of(n.player) <= n.eval.of(n.player))
            {
                n.eval.scaled(n.count as f64)
            } else {
                """
            + adjust
            + "\n            }",
        ),
    )


def build(tree, lint=False, *, library=ROOT):
    instrument(tree, library)
    for source in [
        PARALLEL / "segments/kernel.rs",
        PARALLEL / "segments/layout.rs",
        PARALLEL / "waves/world.rs",
        PARALLEL / "neural/model.rs",
        HERE.parent / "defaults/method.rs",
        HERE.parent / "backups/monitor.rs",
        HERE.parent / "backups/ship.rs",
    ]:
        shutil.copyfile(source, tree / source.name)
    adapter = runpy.run_path(str(PARALLEL / "fronts/build.py"))["adapter"]()
    worker, sep, _ = adapter.partition("fn join<")
    if not sep:
        raise ValueError("missing search adapter")
    (tree / "main.rs").write_text(worker + (HERE / "worker.rs").read_text())
    flags = ["--edition=2024", "-Copt-level=2", "-Cstrip=symbols", "-Dwarnings"]
    library = [
        "--crate-name=arbolearn",
        "--crate-type=rlib",
        "--cfg",
        'feature="search"',
        "src/lib.rs",
    ]
    # The shared adapters also expose test and tracing helpers.
    binary = [
        "--extern",
        "arbolearn=libarbolearn.rlib",
        "-Aunused-imports",
        "-Adead-code",
        "main.rs",
        "-o",
        "screen",
    ]
    for args in (library, binary):
        subprocess.run(
            ["clippy-driver" if lint else "rustc", *flags, *args],
            cwd=tree,
            env={**os.environ, "CARGO_PKG_RUST_VERSION": "1.91"},
            check=True,
        )
    return tree / "screen"
