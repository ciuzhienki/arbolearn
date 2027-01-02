"""Make three isolated JAX trees from the historical solo replay."""

import argparse
import ast
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LIVE = HERE.parents[1] / "live"
sys.path[:0] = [str(LIVE), str(LIVE.parent)]
from live import stage as baseline

WORKER = Path("bench/compare/training/control_jax.py")
SOLO = "8c1d260b26793b3f61151ec8dfa0287f1c99b7d0fcde2371c60a43d5275356b6"
SOURCES = {
    "control": "c3f459146a4571e42371b49aa535230f878c4a5e7338f3c2daeb24ac391c17e4",
    "vjp": "f171272aef4d56ebed3860600345b60e6dbd6ec900c4e9d1b787cb83ef8953d7",
    "naive": "bf68e1a3484589939f56ebd84df573bfdf879d6cb43959efa6bcd760c5e35844",
}


def functions(node):
    return {f.name: f for f in node.body if isinstance(f, ast.FunctionDef)}


def check_ast(original, candidate, name):
    """Remove the new branch, then compare all existing functions outside the loss."""
    before = functions(ast.parse(original.read_bytes()))
    after = functions(ast.parse(candidate.read_bytes()))
    step = functions(after["updates"])["step"]
    index = next(i for i, item in enumerate(step.body) if isinstance(item, ast.If))
    branch = step.body[index]
    guard = 'method == "double"'
    if name == "naive":
        guard += " and fields[0].shape[0]"
    if ast.dump(branch.test) != ast.dump(ast.parse(guard, mode="eval").body):
        raise ValueError(f"wrong Double DQN guard in {name}")
    step.body[index : index + 1] = branch.orelse
    for key in before.keys() - {"loss", "bootstrap"}:
        if ast.dump(before[key]) != ast.dump(after[key]):
            raise ValueError(f"{name} changed {key}")


def stage(directory):
    directory.mkdir()
    control = directory / "control"
    for name, expected in SOURCES.items():
        work = directory / name
        if name == "control":
            work.mkdir()
            baseline.install_controls(work)
        else:
            shutil.copytree(control, work)
            baseline.apply(work, str(HERE / name), stdout=sys.stderr)
            check_ast(control / WORKER, work / WORKER, name)
        if baseline.digest(work / WORKER) != expected:
            raise ValueError(f"unexpected {name} worker")
        if baseline.digest(work / "solo_jax.py") != SOLO:
            raise ValueError(f"changed {name} driver")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path, help="new disposable directory")
    stage(cli.parse_args().directory.resolve())
