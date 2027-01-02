"""Build the original search and an isolated variant of its two backup rules."""

import argparse
import hashlib
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
FLAGS = [
    "rustc",
    "--edition",
    "2024",
    "-C",
    "opt-level=3",
    "-C",
    "codegen-units=1",
    "-C",
    "panic=abort",
    "-C",
    "strip=symbols",
]

# A second sum is deliberate. Deducting the original vote can lose the low bits of a small child.
DECISION = """
        if let Some(w) = self.config.vote {
            let n = self.store.node(node).unwrap();
            assert_eq!(n.len, 2);
            let mut values = G::Utility::zero();
            let mut count = 0;
            let mut seen = 0;
            for i in self.store.touched(node) {
                let v = self.store.stats.visits[i];
                if v > 0 {
                    values = values.plus_scaled(self.store.stats.q[i], v as f64);
                    count += v;
                    seen += 1;
                }
            }
            assert_eq!(count + 1, n.count);
            let weight = if w < 0. { f64::from(seen < 2) } else { w };
            if count > 0 && weight != 1. {
                let value = values.plus_scaled(n.eval, weight).scaled(1. / (count as f64 + weight));
                self.store.node_mut(node).unwrap().mean = value;
                self.guard_mean(node);
                return;
            }
        }
"""
CHANCE = """
        if let Some(w) = self.config.vote {
            assert!(info.afterstate && info.len == 2);
            let weight = if w < 0. { f64::from(outcomes.len() < 2) } else { w };
            if weight != 1. {
                let count = visits as f64;
                return base.scaled(weight).plus_scaled(mean, count).scaled(1. / (weight + count));
            }
        }
"""
EDITS = {
    "src/search/_settings.rs": ("pub struct Config {", "\n    pub vote: Option<f64>,"),
    "src/search/_backup/_mean.rs": (
        "fn save_decision_mean(&mut self, node: u32, sum: G::Utility) {",
        DECISION,
    ),
    "src/search/_chance.rs": (
        "        else {\n            return base;\n        };\n",
        CHANCE,
    ),
}


def core(root):
    for line in (HERE / "core.sha256").read_text().splitlines():
        digest, name = line.split("  ")
        if not name.startswith("src/") or not name.endswith(".rs") or ".." in name:
            raise ValueError("unsafe source path")
        data = (root / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"source changed: {name}")
        yield name, data


def copy_to(root, tmp):
    for name, data in core(root):
        path = tmp / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as out:
            out.write(data)


def change(tmp):
    for name, (text, extra) in EDITS.items():
        path = tmp / name
        old = path.read_text()
        if old.count(text) != 1:
            raise ValueError(f"ambiguous edit in {name}")
        path.write_text(old.replace(text, text + extra))
        yield f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {name}\n"


def compile_worker(tmp, experimental):
    mode = ["--cfg", "experimental"] if experimental else []
    core_flags = [
        "--crate-name",
        "arbolearn",
        "--crate-type",
        "rlib",
        "--cfg",
        'feature="search"',
        "src/lib.rs",
    ]
    subtree = tmp / "variant" if experimental else tmp / "native"
    subtree.mkdir()
    subprocess.run([*FLAGS, *core_flags, "--out-dir", subtree], check=True, cwd=tmp)
    link = f"arbolearn={subtree / 'libarbolearn.rlib'}"
    flags = [*FLAGS, *mode, "--extern", link, "worker.rs"]
    subprocess.run([*flags, "-o", subtree / "worker"], check=True, cwd=tmp)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    tmp = args.work.resolve()
    tmp.mkdir(parents=True)
    copy_to(args.root, tmp)
    (tmp / "worker.rs").write_bytes((HERE / "worker.rs").read_bytes())
    compile_worker(tmp, False)
    fingerprints = "".join(change(tmp))
    if fingerprints != (HERE / "generated.sha256").read_text():
        raise ValueError("variant does not match the search protocol")
    compile_worker(tmp, True)


if __name__ == "__main__":
    main()
