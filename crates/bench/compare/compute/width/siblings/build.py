"""Reuse the backup worker and change only the first child and optional root phases."""

import argparse
import importlib.util
import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "backups"
spec = importlib.util.spec_from_file_location("backups_build", BASE / "build.py")
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)
original = worker.materialize
library = worker.redraw.instrument
change = worker.base.change


def instrument(tree, root):
    library(tree, root)
    with (tree / "src/redraw.rs").open("a") as target:
        target.write("""
thread_local! { static EVEN:Cell<bool> = const {Cell::new(false)}; }
pub fn balance(even:bool) { EVEN.set(even); }
pub(crate) fn even()->bool { EVEN.get() }
""")
    key = "phases(m, self.spec.budget.unwrap_or(0))"
    change(
        tree / "src/search/_root.rs",
        (key, f"if crate::redraw::even() {{vec![]}} else {{{key}}}"),
    )


def materialize(tree):
    original(tree)
    for name in ("tape.rs", "forced.rs"):
        shutil.copyfile(HERE / name, tree / name)
    change(
        tree / "worker.rs",
        (
            f"#[path={json.dumps(str(BASE / 'monitor.rs'))}] mod monitor;",
            "mod monitor; mod tape;",
        ),
        (
            '"unit", kind, index, origin, key',
            '"unit", kind, index, origin, key, tape_key',
        ),
        (
            "let noise = key.parse().unwrap();",
            "let noise = key.parse().unwrap(); tape::source(tape_key.parse().unwrap());",
        ),
        (
            "let p = match self {",
            """let p = match self {
            Self::Queue(g) if method == "F" => g.dispatch(key),""",
        ),
        (r"\t{}\t{}\t{ns}", r"\t{}\t{}\t{}\t{ns}"),
        ("monitor::first_limit()", "monitor::first_limit(), tape::report()"),
    )
    monitor = tree / "monitor.rs"
    shutil.copyfile(BASE / "monitor.rs", monitor)
    change(
        monitor,
        ("HIT.set(0);", "HIT.set(0); let (name,limited)=crate::tape::begin(name);"),
        (
            'CAP.set(if matches!(name, "TC" | "MC") {',
            'CAP.set(if limited {65} else if matches!(name, "TC" | "MC") {',
        ),
    )
    change(
        tree / "panels.rs",
        (
            "let mut tree = Search::new(board, config);",
            """crate::tape::origin(board.own|board.opp, board.to_move);
        let mut tree = Search::new(board, config);""",
        ),
        (
            "let mut rng = Rng::new(low ^ (key >> 64) as u64);",
            """let mut rng = if board.passes == 0 && let Some(a) = crate::tape::first(board.own|board.opp) {
            crate::tape::stream(a,number)
        } else {Rng::new(low ^ (key >> 64) as u64)};""",
        ),
        (
            "let sum: i32 = (0..self.copies)",
            "let before=self.moves; let sum: i32 = (0..self.copies)",
        ),
        (
            "row.value = ZeroSum(",
            """if batch[0].passes==0 {
            let b=batch[0];
            let signed=if crate::tape::actor()==0 {sum}else{-sum};
            crate::tape::save(crate::tape::first(b.own|b.opp),signed,self.moves-before);
        }
        row.value = ZeroSum(""",
        ),
    )
    change(
        tree / "boxes.rs",
        (
            "let mut tree = Search::new(self.board, config);",
            """crate::tape::origin(self.board.edges.into(), self.board.mover);
        let mut tree = Search::new(self.board, config);""",
        ),
        (
            "let mut total = [0u32; 2];",
            """let before=self.moves;
        let child=crate::tape::first(board.edges.into());
        let mut total=[0u32;2];""",
        ),
        (
            "Rng::new(seed).shuffle(&mut rest);",
            """if let Some(edge)=child {
                crate::tape::ordered(edge,i,board.edges,&mut rest);
            } else {Rng::new(seed).shuffle(&mut rest);}""",
        ),
        (
            "row.value = GeneralSum(",
            """crate::tape::save(child,total[crate::tape::actor()] as i32,self.moves-before);
        row.value = GeneralSum(""",
        ),
        ("assert_eq!(n, added);", "assert_eq!(n, added); crate::tape::counts(edge,n);"),
    )
    change(
        tree / "jobs.rs",
        ("use crate::Play;", "mod forced; use crate::Play;"),
        (
            "let mut rng = Rng::new(self.seed ^ (number << N) ^ u64::from(queue.left));",
            """let child=crate::tape::first((ALL^queue.left).into());
        let mut rng=if let Some(a)=child {crate::tape::stream(a,number)}
          else {Rng::new(self.seed ^ (number << N) ^ u64::from(queue.left))};""",
        ),
        (
            """let a = sample(queue.left, &mut rng);
            let others = queue.left ^ (1 << a);
            let next = if others == 0 {
                a
            } else {
                let b = sample(others, &mut rng);""",
            """let (a, second)=if child.is_some() {
                crate::tape::pair(&mut rng,queue.left)
            } else {
                let a=sample(queue.left,&mut rng);
                let others=queue.left^(1<<a);
                (a,(others!=0).then(||sample(others,&mut rng)))
            };
            let next=if let Some(b)=second {""",
        ),
        (
            "            };\n            value +=",
            "            } else {a};\n            value +=",
        ),
        (
            "let total: i32 = (0..self.copies)",
            "let before=self.moves; let total: i32 = (0..self.copies)",
        ),
        (
            "row.value = GeneralSum(",
            """crate::tape::save(crate::tape::first((ALL^batch[0].left).into()),total,self.moves-before);
        row.value = GeneralSum(""",
        ),
    )
    (tree / "jobs").mkdir()
    (tree / "forced.rs").rename(tree / "jobs/forced.rs")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", type=Path, required=True)
    cli.add_argument("--check", action="store_true")
    a = cli.parse_args()
    worker.materialize = materialize
    worker.redraw.instrument = instrument
    worker.build(a.work, a.check)
