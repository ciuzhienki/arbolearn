"""Join timing and audit comparisons without changing either input decision."""

from collections import defaultdict
from itertools import product

if __package__:
    from . import cost
else:
    import cost

CELLS = set(product((32, 128), (4, 8)))
SERVICE = ("n", "cores", "left", "right")
PAIR = ("n", "left", "right", "budget", "empty")


def _key(row, fields):
    return tuple(row[field] for field in fields)


def _index(rows, fields):
    result = {_key(r, fields): r for r in rows}
    if len(result) != len(rows):
        raise ValueError(f"duplicate row for {fields}")
    return result


def _cell(pair, variants):
    raw = variants[False]
    adjusted = variants.get(True)
    equal = pair["equal_return"]
    discrete = pair["discrete_identical"]
    if (
        not 0 <= pair["severe"] <= pair["worse"]
        or equal != (pair["worse"] == pair["better"] == 0)
        or (discrete and not equal)
        or (pair["worst_loss"] != (2 if pair["severe"] else int(pair["worse"] > 0)))
    ):
        raise ValueError("inconsistent paired outcomes")
    out = {
        "discrete_identical": discrete,
        "equal_return": equal,
        "better": pair["better"],
        "worse": pair["worse"],
        "severe": pair["severe"],
        "worst_loss": pair["worst_loss"],
        "raw_tail_risk": raw["paired_p95"] > cost.TAIL,
        "adjusted_tail_risk": None
        if adjusted is None
        else adjusted["paired_p95"] > cost.TAIL,
    }
    for level in (5, 10):
        for scope, rows in (("raw", [raw]), ("conservative", variants.values())):
            passed = all(r[f"pass_{level}"] for r in rows)
            out[f"{scope}_pass_{level}"] = passed
            out[f"{scope}_discrete_{level}"] = passed and discrete
            out[f"{scope}_return_{level}"] = passed and equal
    return out


def _service(cells):
    rows = list(cells.values())
    out = {
        "discrete_identical": all(r["discrete_identical"] for r in rows),
        "equal_return": all(r["equal_return"] for r in rows),
        **{k: sum(r[k] for r in rows) for k in ("better", "worse", "severe")},
        "worst_loss": max(r["worst_loss"] for r in rows),
    }
    for k in rows[0]:
        if k.endswith("_tail_risk"):
            seen = None if rows[0][k] is None else sum(r[k] for r in rows)
            out[k] = None if seen is None else seen > 0
            out[k + "_cells"] = seen
        elif k.endswith(("_5", "_10")):
            hits = sum(r[k] for r in rows)
            out[k] = hits == len(CELLS)
            out[k + "_cells"] = hits
    return out


def join(tables):
    """Attach quality, timing and paired tail flags once for each checked cell."""
    agreement = _index(tables["agreement"], PAIR)
    screen = _index(tables["screen"], SERVICE)
    required = {(n, *task) for n, task in product((1, 32), cost.COMPARISONS)}
    if set(screen) != required:
        raise ValueError("missing or unexpected service")
    contrasts = _index(tables["contrasts"], (*SERVICE, "budget", "empty", "adjusted"))
    grouped = defaultdict(dict)
    for row in contrasts.values():
        service = _key(row, SERVICE)
        cell = (row["budget"], row["empty"])
        if service not in required or cell not in CELLS:
            raise ValueError("unexpected timing cell")
        grouped[service, cell][row["adjusted"]] = row

    pending = []
    for service, summary in screen.items():
        _, _, left, right = service
        flags = {False, True} if left in cost.CPU or right in cost.CPU else {False}
        cells = {}
        for cell in sorted(CELLS):
            versions = grouped[service, cell]
            if set(versions) != flags:
                raise ValueError("missing or unexpected timing variant")
            key = _key(versions[False], PAIR)
            if key not in agreement:
                raise ValueError(f"missing agreement for {key}")
            cells[cell] = _cell(agreement[key], versions)
            pending.extend((row, cells[cell]) for row in versions.values())
        pending.append((summary, _service(cells)))
    if any(row.keys() & extra.keys() for row, extra in pending):
        raise ValueError("qualification would overwrite an existing field")
    for row, extra in pending:
        row.update(extra)
