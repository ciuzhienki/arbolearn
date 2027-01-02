# usage: python3 -BS compile_cpu.py DIRECTORY [--discover]
"""Stage a private copy of the registered CPU replay with a target-free branch."""

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(1, str(HERE.parent / "lag"))
import build
from build import change

ORIGINAL = build.prepare
INVENTORY = build.inventory
INPUTS = build.originals() | {p.name: p for p in HERE.glob("*.rs")}


def prepare(folder):
    ORIGINAL(folder)
    base = folder / build.MODULE
    harness = base / "mod.rs"
    cpu = base.parent.parent / "cpu.rs"
    decisions = base.parent / "decision.rs"
    with cpu.open("a") as f:
        f.write('\n#[cfg(test)]\n#[path = "cpu/lag/immediate.rs"]\nmod immediate;\n')
    change(
        cpu,
        "        let shape = self.shape;\n        if let Some(w) = online {",
        """        if target.is_empty() {
            return self.immediate(links, online.ok_or(Error::Dimensions)?);
        }
        let shape = self.shape;
        if let Some(w) = online {""",
    )
    change(decisions, "    Huber,", "    Huber,\n    Squared,")
    change(
        decisions,
        "DecisionLoss::Huber => (),",
        """DecisionLoss::Huber => (),
            DecisionLoss::Squared => {
                objective = 0.;
                for (i, (&v,&target)) in q.iter().zip(y).enumerate() {
                    let (value,slope) = crate::_loss::squared_residual(v-target);
                    objective += 0.5 * value;
                    slopes[i] = 0.5 * slope;
                }
            },""",
    )
    change(
        decisions,
        "grad: vec![0.; self.target.len()]",
        "grad: vec![0.; self.online.weights.len()]",
    )
    change(
        harness, "plan.start(w, DecisionLoss::Huber)", "plan.start(w, clock::loss(arm))"
    )
    change(
        harness,
        "let mut witness = Vec::new();",
        """let mut witness = Vec::new();
    history.activate(&mut run);
    if r.witness {witness.push(clock::trace(0,&run));}""",
    )
    change(
        harness,
        "assert_eq!(run.completed(), t);",
        """assert_eq!(run.completed(), t);
            history.observe(&run,report.objective);""",
    )
    change(
        harness,
        """let (online, target) = run.models()?;
                witness.push(json!([t, bits(&online), bits(&target)]));""",
        "witness.push(clock::trace(t,&run));",
    )
    change(
        harness,
        "run.models())?.0",
        "run.state.shape.export(&run.state.online.weights))?",
    )
    change(
        harness,
        '"copies":history.copies,',
        """"copies":history.copies,
                "objective":history.objective.to_bits(),"peak_gradient":history.peak_gradient.to_bits(),""",
    )
    change(harness, '"picks":actions,', '"picks":actions,"clipped":history.clipped,')


def inventory(rows, folder):
    original = INVENTORY(rows, folder)
    paths = {build.ROOT / row.split("  ", 1)[1] for row in original.splitlines()}
    return build.manifest(paths | {HERE / "compile_cpu.py"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--discover", action="store_true")
    args = parser.parse_args()
    build.verify()
    build.originals = lambda: INPUTS
    build.prepare = prepare
    build.inventory = inventory
    build.build(args.directory.resolve(), True)
    if (
        not args.discover
        and (args.directory / "inputs.sha256").read_bytes()
        != (HERE / "rust.sha256").read_bytes()
    ):
        raise ValueError("changed CPU source")


if __name__ == "__main__":
    main()
