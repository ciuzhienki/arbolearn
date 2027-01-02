"""Rebuild the CPU plan tables with the standard library."""

import json
import sys
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from _audit import SIDES, require
from archive import restore, sha, table

DIGEST = "abac5eaf9cad975771d1ab1db1a93837eb45ba05e36d5293011409791f5cba96"


def details(reports):
    require(len(reports) == 15, "incomplete panel")
    yield "| Case | Lower Median / P95 | First Request | Correct | CE | RMSE | MAE |"
    yield "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"
    for case, (report, _) in reports.items():
        trials = report["trials"]
        require(
            report["execution"]["cpu_plan"]
            and report["execution"]["affinity"] == [14]
            and report["spec"]["seed"] == 41
            and report["matched"]
            and len(trials) == 12
            and sum(t["order"][0] == "rust" for t in trials) == 6,
            "different trial settings",
        )
        final = trials[0]["checks"]["129"]
        for trial in trials:
            require(trial["checks"]["129"] == final, "inconsistent final check")
            for k in SIDES:
                require(len(trial["times_ns"][k]) == 31, "missing times")
                for n, check in trial["checks"].items():
                    require(
                        check[k]["repeat"]["max_abs"] == 0
                        and check[k]["losses"] == final[k]["losses"][: int(n)],
                        "different loss prefix",
                    )
                    if check["close"]:
                        require(not check.get("disagreements"), "changed labels")
        cells = [case]
        if report["timing"] == "descriptive":
            cells.append(
                " / ".join(
                    str(sum(x < 1 for x in report["paired"][m]["ratios"]))
                    for m in ("median", "p95")
                )
            )
            cells.append(
                " / ".join(
                    f"{median(t['first_call_ns'][s] for t in trials) / 1e6:.2f}"
                    for s in SIDES
                )
            )
        else:
            cells.extend(["-", "-"])
        for metric in ("accuracy", "ce", "rmse", "mae"):
            values = []
            for k in SIDES:
                x = final[k]["quality"].get(metric)
                if x is not None:
                    values.append(
                        str(int(x * 512)) if metric == "accuracy" else f"{x:.5f}"
                    )
            cells.append(" / ".join(dict.fromkeys(values)) or "-")
        yield "| " + " | ".join(cells) + " |"


def main():
    if len(sys.argv) != 1:
        sys.exit("usage: python3 -BS review.py")
    payload = (HERE / "cpu.jsonl").read_bytes()
    require(sha(payload) == DIGEST, "different CPU plan archive")
    reports = restore(map(json.loads, payload.splitlines()))
    readme = (HERE / "README.md").read_text()
    for render in (table, details):
        result = "\n".join(render(reports))
        require(result in readme, f"stale {render.__name__} table")
        print(result)


if __name__ == "__main__":
    main()
