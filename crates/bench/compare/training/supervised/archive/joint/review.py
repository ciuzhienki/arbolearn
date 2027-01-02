"""Verify the archived joint CPU comparison and rebuild its tables offline."""

import json
import sys
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from _audit import SIDES, require
from archive import restore, sha, table

DIGEST = "cb720d5995fb7f87a7e22bffde363b3169e2cf24d1d619a0c1558d53898cb8cb"


def order(reports):
    yield "| Case | Burn First | JAX First | Lower for Burn | First Request |"
    yield "| --- | ---: | ---: | ---: | ---: |"
    for case, (report, _) in reports.items():
        trials = report["trials"]
        ratios = [report["paired"][m]["ratios"] for m in ("median", "p95")]
        cells = [case]
        for side in SIDES:
            ids = [i for i, t in enumerate(trials) if t["order"][0] == side]
            require(len(ids) == 6, "unbalanced order")
            cells.append(" / ".join(f"{median(r[i] for i in ids):.3f}" for r in ratios))
        cells.append(" / ".join(str(sum(v < 1 for v in r)) for r in ratios))
        cells.append(
            " / ".join(
                f"{median(t['first_call_ns'][k] for t in trials) / 1e6:.1f}"
                for k in SIDES
            )
        )
        yield "| " + " | ".join(cells) + " |"


def quality(reports):
    yield "| Shape | Correct | CE | RMSE | MAE | Loss Gap | Parameter Gap | Score Gap |"
    yield "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    for shape in ("tiny", "odd", "wide"):
        trials = [
            t
            for mode in ("group", "step")
            for t in reports[f"joint-{shape}-{mode}"][0]["trials"]
        ]
        finals = [t["checks"]["129"] for t in trials]
        for t, final in zip(trials, finals, strict=True):
            for n, check in t["checks"].items():
                require(
                    check["close"] and check["disagreements"] == 0, "numerical mismatch"
                )
                for k in SIDES:
                    require(
                        check[k]["repeat"]["max_abs"] == 0
                        and check[k]["losses"] == final[k]["losses"][: int(n)],
                        "different loss prefix",
                    )
        cells = [shape]
        for metric in ("accuracy", "ce", "rmse", "mae"):
            values = [c[k]["quality"][metric] for c in finals for k in SIDES]
            shown = {
                str(int(x * 512)) if metric == "accuracy" else f"{x:.5f}"
                for x in values
            }
            require(len(shown) == 1, "quality differs at the displayed precision")
            cells.append(shown.pop())
        for metric in ("losses", "params", "scores"):
            gap = max(c["gap"][metric]["max_abs"] for c in finals)
            cells.append(f"{gap:.5g}")
        yield "| " + " | ".join(cells) + " |"


def main():
    if len(sys.argv) != 1:
        sys.exit("usage: python3 -BS review.py")
    payload = (HERE / "cpu.jsonl").read_bytes()
    require(sha(payload) == DIGEST, "different CPU archive")
    reports = restore(map(json.loads, payload.splitlines()))
    readme = (HERE / "README.md").read_text()
    for render in (table, order, quality):
        result = "\n".join(render(reports))
        require(result in readme, f"stale {render.__name__} table")
        print(result)


if __name__ == "__main__":
    main()
