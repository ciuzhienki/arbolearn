"""Reuse the earlier timing loop for the explicit scan with and without the zero guard."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "default/blind/revision"))
from stage import driver, replace_once


def explicit():
    source = driver()
    for old, new in (
        ("if arm == b'D' {", "if arm == b'C' || arm == b'D' {"),
        (
            "let r = black_box(&self.prior).value_iteration(g, t, n).unwrap();",
            """let model = black_box(&self.prior);
            let r = if arm == b'D' {
                model.screened_value_iteration(g, t, n)
            } else {
                model.value_iteration(g, t, n)
            }.unwrap();""",
        ),
        (
            "b'A' | b'E' => model.dense_value_iteration",
            "b'A' | b'E' => model.value_iteration",
        ),
        ("b'B' => model.value_iteration(g, t, n),\n                b'C'", "b'B'"),
        (
            "        assert_eq!(self.model.dense_value_iteration(g, t, n).unwrap_err(), err);",
            "",
        ),
        (
            "        assert_eq!(self.prior.value_iteration(g, t, n).unwrap_err(), prev);",
            """        assert_eq!(self.prior.value_iteration(g, t, n).unwrap_err(), prev);
        assert_eq!(self.prior.screened_value_iteration(g, t, n).unwrap_err(), prev);""",
        ),
    ):
        source = replace_once(source, old, new)
    return source


if __name__ == "__main__":
    print(explicit(), end="")
