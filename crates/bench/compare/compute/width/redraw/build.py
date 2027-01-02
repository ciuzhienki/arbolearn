"""Build the bounded study with one intervention at the visited mean."""

import argparse
import importlib.util
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent


def instrument(work, source):
    src = work / "src"
    shutil.copytree(source / "src", src)
    shutil.copyfile(HERE / "redraw.rs", src / "redraw.rs")
    with (src / "lib.rs").open("a") as f:
        f.write("\npub mod redraw;\n")
    panel.change(
        src / "search.rs",
        (
            "    noise: _backup::Residuals,",
            "    noise: _backup::Residuals,\n    redraw: crate::redraw::Method,",
        ),
        (
            "            noise: _backup::Residuals::default(),",
            "            noise: _backup::Residuals::default(),\n            redraw: crate::redraw::active(),",
        ),
    )
    mark = "        let mut value = if finite(sum) {"
    hook = """
        let sum = if node != self.root && n.count > 2 && self.redraw != crate::redraw::Method::Mean {
            let stats = &self.store.stats;
            let rows = self.store.touched(node).filter_map(|i| {
                let visits = *stats.visits.get(i)?;
                (visits > 0).then(|| (visits, stats.q[i]))
            });
            debug_assert_eq!(n.count - 1, rows.clone().map(|(n, _)| n).sum::<u64>());
            crate::redraw::adjust(self.redraw, n.player, n.eval, n.count - 1, sum, rows)
        } else {
            sum
        };
"""
    panel.change(src / "search/_backup/_mean.rs", (mark, hook + mark))


def build(work, *, arm=False, check=False):
    panel.HERE = HERE
    worker = panel.substitute(
        panel.worker(),
        [
            ("vote::{Method, select}", "redraw::{Method, select}"),
            ('Withdraw, "T16"', 'Redraw, "T16"'),
            ('Withdraw, "T4"', 'Redraw, "T4"'),
            ('Multiple, "T16"', 'Greedy, "T16"'),
            ('Multiple, "T4"', 'Greedy, "T4"'),
            ("Method::One", "Method::Mean"),
        ],
    )
    panel.instrument = instrument
    panel.worker = lambda: worker
    panel.build(work, arm=arm, check=check)


if __name__ == "__main__":
    spec = importlib.util.spec_from_file_location(
        "panel", HERE.parent / "prediction/build.py"
    )
    panel = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(panel)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", type=Path, required=True)
    flags = cli.add_mutually_exclusive_group()
    flags.add_argument("--arm", action="store_true")
    flags.add_argument("--check", action="store_true")
    a = cli.parse_args()
    build(a.work, arm=a.arm, check=a.check)
