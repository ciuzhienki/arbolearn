"""Reuse the previous Rust trial and write a standalone eight-family driver."""

import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parents[1] / "default" / "blind" / "revision"
SPEC = importlib.util.spec_from_file_location("revision", PREVIOUS / "stage.py")
revision = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(revision)


def driver():
    replace = revision.replace_once
    source = replace(revision.driver(), "the three models", "all eight models")
    helpers, _ = source.split("fn order(seed: u64)")
    _, main = source.split("fn main() {")
    main = replace(main, 'order(seed).into_iter().chain(["edge"])', "order(seed)")
    main = replace(
        main,
        "                _ => unreachable!(),",
        '                "vent" => vent(Draw(seed)),\n'
        '                "lease" => lease(seed),\n'
        "                _ => unreachable!(),",
    )
    main = replace(
        main,
        "    assert_eq!(seeds.len(), 40);",
        "    assert_eq!(seeds.len(), 40);\n    pressure(*seeds.first().unwrap());",
    )
    return helpers + (HERE / "families.rs").read_text() + "\nfn main() {" + main


if __name__ == "__main__":
    print(driver(), end="")
