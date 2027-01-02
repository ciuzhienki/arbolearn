"""Per-process accounts and descriptive gates. Calls never become replicates."""

import csv
import io
from fractions import Fraction

import panels as p
from panels import require


def table(entries):
    out = io.StringIO()
    writer = csv.DictWriter(out, list(entries[0]), delimiter="\t", lineterminator="\n")
    writer.writeheader()
    writer.writerows(entries)
    return out.getvalue().encode()


def label(job):
    return dict(
        zip(("key", "roots", "width", "days", "variant", "method"), job, strict=True)
    )


def gates(rows):
    parts = []
    verdicts = []
    for n, w, h in p.PRIMARY:
        signals = []
        absent = []
        for key in p.KEYS:

            def item(method, variant="base", shape=(key, n, w, h)):
                return rows[p.Job(*shape, variant, method)]

            sep, joint = item("sep64"), item("joint64")
            s2, j2 = item("sep64", "split"), item("joint64", "split")

            def time(record, metric="solve_ns"):
                return record["timing"][metric]

            ratio = Fraction(time(joint, "service_ns"), time(sep, "service_ns"))
            pure = Fraction(time(joint), time(sep))
            interaction = Fraction(time(s2) * time(joint), time(sep) * time(j2))
            ds = s2["setup"]["launches"] - sep["setup"]["launches"]
            dj = j2["setup"]["launches"] - joint["setup"]["launches"]
            require(ds == 3 * dj and dj > 0, "wrong split geometry")
            yes = (
                ratio <= Fraction(9, 10)
                and pure <= Fraction(19, 20)
                and interaction >= Fraction(21, 20)
            )
            signals.append(yes)
            absent.append(ratio > Fraction(9, 10))
            parts.append(
                {
                    "key": key,
                    "roots": n,
                    "width": w,
                    "days": h,
                    "service_ratio": float(ratio),
                    "solve_ratio": float(pure),
                    "split_ratio_of_ratios": float(interaction),
                    "separate_delta_per_extra_launch_ns": (time(s2) - time(sep)) / ds,
                    "joint_delta_per_extra_launch_ns": (time(j2) - time(joint)) / dj,
                    "qualifies": int(yes),
                }
            )
        verdict = (
            "candidate"
            if all(signals)
            else "no_signal"
            if all(absent)
            else "unresolved"
        )
        verdicts.append({"roots": n, "width": w, "days": h, "screen": verdict})
    return parts, verdicts


def costs(row):
    t = row["timing"]
    return t["setup_ns"] + t["cold_ns"] + t["warm_ns"], t["service_ns"]


def catches_up(candidate, other):
    c, t = costs(candidate)
    b, s = costs(other)
    if t > s:
        return f"through_{3 + (b - c) // (t - s)}" if c <= b else "never"
    if t == s and c > b:
        return "never"
    if c <= b:
        return "from_3"
    return f"from_{3 + (c - b + s - t - 1) // (s - t)}"


def analyze(rows):
    matrix = []
    quality = []
    decisions = []
    for job, row in rows.items():
        process = row["process"]
        clock = row["timing"]
        setup = row["setup"]
        files = row["files"]
        matrix.append(
            {
                **label(job),
                "start_ns": process["start_ns"],
                "elapsed_ns": process["end_ns"] - process["start_ns"],
                "cpu_ns": process["cpu_ns"],
                "rss_kib": process["rss_kib"],
                **row["work"],
                **clock,
                "roots_per_second": job.n * 10**9 / clock["service_ns"],
                "upload_bytes": setup["input"] + setup["output"] + setup["roots"],
                "root_bytes_downloaded": setup["roots"],
                "verification_bytes_downloaded": 2 * setup["output"],
                "timed_launches_per_call": setup["launches"],
                "reset_launches": 9 * int(job.method in p.GPU),
                "digest_bytes": sum(f["size"] for f in files.values()),
                "hash_ns": sum(f["hash_ns"] for f in files.values()),
            }
        )
        for role, stat in row["stats"].items():
            quality.append(
                {
                    **label(job),
                    "rule": role,
                    "decision_states": row["work"]["states"] - 1,
                    **stat,
                }
            )
        if job.key == p.DEV or job.method not in ("joint64", "max64"):
            continue
        for other in (
            ("pack3", "sep64")
            if job.method == "joint64"
            else ("pack1", "full", "points")
        ):
            alternative = rows[job._replace(method=other)]
            decisions.append(
                {
                    **label(job),
                    "against": other,
                    "first_three_ns": costs(row)[0],
                    "other_first_three_ns": costs(alternative)[0],
                    "steady_ratio": clock["service_ns"] / costs(alternative)[1],
                    "competitive_uses": catches_up(row, alternative),
                }
            )
    primary, verdicts = gates(rows)
    return {
        name + ".tsv": table(items)
        for name, items in [
            ("matrix", matrix),
            ("quality", quality),
            ("cost", decisions),
            ("primary", primary),
            ("gates", verdicts),
        ]
    }
