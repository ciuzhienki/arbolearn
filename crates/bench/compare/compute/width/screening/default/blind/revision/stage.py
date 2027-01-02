"""Write the standalone revision driver to stdout without altering the original."""

from pathlib import Path

HERE = Path(__file__).resolve().parent


def replace_once(source, original, change):
    if source.count(original) != 1:
        raise ValueError(f"unexpected source for {original}")
    return source.replace(original, change)


def driver():
    source = (HERE.parent / "blind.rs").read_text()
    helpers, _ = source.split("fn main() {")
    helpers = helpers[: helpers.index("const FAMILIES:")] + helpers[helpers.index("type Rows =") :]
    helpers = replace_once(
        helpers,
        "fn new(rows: Rows) -> Self {",
        "fn new(rows: Rows) -> Self {\n        Self::at(rows, 0)\n    }\n\n"
        "    fn at(rows: Rows, start: usize) -> Self {",
    )
    for table in ("previous", "rows"):
        helpers = replace_once(
            helpers, f"Mdp::new(0, {table})", f"Mdp::new(start, {table})"
        )
    return helpers + (HERE / "families.rs").read_text()


if __name__ == "__main__":
    print(driver(), end="")
