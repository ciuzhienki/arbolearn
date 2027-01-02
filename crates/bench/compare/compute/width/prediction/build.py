"""Build the registered panel with changes only to the internal backup."""

import argparse
import importlib.util
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]


def substitute(text, changes):
    for old, new in changes:
        if text.count(old) != 1:
            raise ValueError("unexpected source for " + old)
        text = text.replace(old, new)
    return text


def change(path, *items):
    path.write_text(substitute(path.read_text(), items))


def instrument(work, source):
    src = work / "src"
    shutil.copytree(source / "src", src)
    shutil.copyfile(HERE / "vote.rs", src / "vote.rs")
    with (src / "lib.rs").open("a") as output:
        output.write("\npub mod vote;\n")
    change(
        src / "search.rs",
        (
            "    noise: _backup::Residuals,",
            "    noise: _backup::Residuals,\n    vote: crate::vote::Method,",
        ),
        (
            "            noise: _backup::Residuals::default(),",
            "            noise: _backup::Residuals::default(),\n            vote: crate::vote::active(),",
        ),
    )
    # Apply the intended weight first to avoid cancellation.
    change(
        src / "search/_backup.rs",
        (
            ".map_or_else(G::Utility::zero, |n| n.eval);",
            ".map_or_else(G::Utility::zero, |n| self.decision_vote(node).initial(n.eval));",
        ),
        (
            "let mut sum = self.store.node(node)?.eval;",
            "let mut sum = self.decision_vote(node).initial(self.store.node(node)?.eval);",
        ),
    )
    method = """
    pub(super) fn decision_vote(&self, node: u32) -> crate::vote::Method {
        if node == self.root || self.store.node(node).is_none_or(|n| n.count <= 1) {
            crate::vote::Method::One
        } else {
            self.vote
        }
    }
"""
    heading = "impl<G: Environment> Search<G> {"
    marker = "let recovered = (!finite(sum))"
    change(
        src / "search/_backup/_mean.rs",
        (heading, heading + method),
        (
            marker,
            "let rule = self.decision_vote(node);\n        " + marker,
        ),
        (
            "sum.scaled(1. / n.count.max(1) as f64)",
            "sum.scaled(1. / rule.mass(n.count))",
        ),
        (
            "std::iter::once(n.eval).chain(children)",
            "(self.decision_vote(node) != crate::vote::Method::Withdraw).then_some(n.eval).into_iter().chain(children)",
        ),
        (
            "sum.scaled(1. / parent.count.max(1) as f64)",
            "sum.scaled(1. / self.decision_vote(node).mass(parent.count))",
        ),
        (
            "let first = std::iter::once((1., parent.eval.of(p)));",
            "let w = self.decision_vote(node) as u8; let first = (w != 0).then_some((f64::from(w), parent.eval.of(p))).into_iter();",
        ),
    )


def worker():
    # Use the same driver, legal actions, leaf predictions, and clocks.
    common = HERE.parent / "divisor"
    base = (common / "worker.rs").read_text()
    return substitute(
        base,
        [
            ("mod boxes;", f"#[path={rust_path(common / 'boxes.rs')}] mod boxes;"),
            ("mod jobs;", f"#[path={rust_path(common / 'jobs.rs')}] mod jobs;"),
            ("mod checks;", f"#[path={rust_path(HERE / 'checks.rs')}] mod checks;"),
            ('"../defaults/method.rs"', rust_path(HERE.parent / "defaults/method.rs")),
            (
                '"../agreement/panels.rs"',
                rust_path(HERE.parent / "agreement/panels.rs"),
            ),
            ("quotients::{Method, select}", "vote::{Method, select}"),
            ('Webster, "T16"', 'Withdraw, "T16"'),
            ('Webster, "T4"', 'Withdraw, "T4"'),
            ('Mode, "T16"', 'Multiple, "T16"'),
            ('Mode, "T4"', 'Multiple, "T4"'),
            ("Method::Tracking", "Method::One"),
        ],
    )


def rust_path(path):
    return json.dumps(str(path), ensure_ascii=False)


def build(work, *, arm=False, check=False):
    spec = importlib.util.spec_from_file_location(
        "panel_build", HERE.parent / "agreement/build.py"
    )
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    work.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as folder:
        builder.HERE = builder.ROOT = Path(folder).resolve()
        (builder.HERE / "worker.rs").write_text(worker())
        builder.patched = instrument
        return builder.build(work, source=ROOT, arm=arm, check=check)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", type=Path, required=True)
    flags = cli.add_mutually_exclusive_group()
    flags.add_argument("--arm", action="store_true")
    flags.add_argument("--check", action="store_true")
    args = cli.parse_args()
    build(args.work, arm=args.arm, check=args.check)
