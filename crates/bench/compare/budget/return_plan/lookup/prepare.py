"""Assemble the standalone probe from the library and the archived controls."""

from pathlib import Path

HERE = Path(__file__).resolve().parent
RL = HERE.parents[5] / "src" / "rl"


def section(source, start, end):
    i = source.index(start)
    return source[i : source.index(end, i) + len(end)]


def build():
    plan = (RL / "returns" / "_adaptive.rs").read_text()
    returns = (RL / "returns.rs").read_text()
    types = [
        section(
            returns, "#[derive(Debug, Clone, Copy, PartialEq)]\npub struct Lambda", ";"
        ),
        section(plan, "fn horizons(", "\n}"),
        section(
            plan, "#[derive(Clone, Debug, PartialEq)]\npub struct ReturnPlan", "\n}"
        ),
    ]
    weights = section(plan, "    pub fn weights(", "\n    }")
    query = section(plan, "    pub fn lambda(", "\n    }")

    # Disable the zero-stop shortcut while keeping the same suffix and reduction.
    start = query.index("        if !depth.is_power_of_two()")
    end = query.index("        let later = tail.iter().sum", start)
    suffix = (
        query[:start]
        + "        let stop = if depth.is_power_of_two() { *stop } else { 0. };\n"
        + query[end:]
    )
    suffix = suffix.replace("fn lambda(", "fn suffix(").replace("*stop +", "stop +")
    template = (HERE / "probe.rs").read_text()
    return (
        template.replace("// @types", "\n".join(types))
        .replace("    // @weights", weights)
        .replace("    // @queries", query + "\n\n" + suffix)
    )


if __name__ == "__main__":
    print(build(), end="")
