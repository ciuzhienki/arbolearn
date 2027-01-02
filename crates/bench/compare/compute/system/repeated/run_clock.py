"""Record one short synthetic screen and aggregate process accounting."""

import json
import os
import resource
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path


def host():
    names = {"cargo", "rustc", "cc1", "cc1plus", "nvcc", "rust-lld", "ld"}
    counts = {k: [0, 0] for k in sorted(names)}
    failed = 0
    for p in Path("/proc").glob("[0-9]*/comm"):
        try:
            name = p.read_text().strip()
            if name in names:
                counts[name][0] += 1
                counts[name][1] += 7 in os.sched_getaffinity(int(p.parent.name))
        except (OSError, UnicodeError):
            failed += 1
    return {
        "utc": datetime.now(UTC).isoformat(),
        "load": os.getloadavg(),
        "compilers_and_possible": counts,
        "unread": failed,
    }


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Supply the build directory for this run.")
    D = Path(sys.argv[1]).resolve()
    if not (D / "cost").is_file():
        raise SystemExit("Missing the cost binary.")
    if os.sched_getaffinity(0) != {7} or os.getpriority(os.PRIO_PROCESS, 0) != 15:
        raise SystemExit("This diagnostic expects CPU 7 with niceness 15.")
    if os.environ["RAYON_NUM_THREADS"] != "1":
        raise SystemExit("One Rayon thread is required.")
    with (D / "clock.json").open("x") as meta, (D / "timing.tsv").open("x") as out:
        data = {"before": host()}
        start = time.perf_counter_ns()
        p = subprocess.run([str(D / "cost")], stdout=out, check=False)
        data["ns"] = time.perf_counter_ns() - start
        main = resource.getrusage(resource.RUSAGE_CHILDREN)
        data.update(
            user=main.ru_utime,
            system=main.ru_stime,
            rss_kib=main.ru_maxrss,
            exit=p.returncode,
            after=host(),
        )
        json.dump(data, meta, indent=2, sort_keys=True)
        p.check_returncode()
