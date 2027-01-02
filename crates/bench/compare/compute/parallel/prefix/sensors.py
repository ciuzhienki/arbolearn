"""Collect and summarize auxiliary whole-board samples outside the timing rule."""

import argparse
import csv
import subprocess
import sys
import time
from decimal import Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIELDS = (
    "timestamp,utilization.gpu,memory.used,temperature.gpu,power.draw,clocks.current.sm"
)


def sample(path, command):
    if not command:
        raise ValueError("missing worker")
    with path.open("xb") as stream:
        job = subprocess.Popen(
            [
                "nvidia-smi",
                "--query-gpu=" + FIELDS,
                "--format=csv,noheader,nounits",
                "-lms",
                "200",
            ],
            stdout=stream,
        )
        try:
            time.sleep(0.6)
            if job.poll() is not None:
                raise RuntimeError("device sampling unavailable")
            subprocess.run(command, check=True)
        finally:
            job.terminate()
            try:
                job.wait(timeout=10)
            except subprocess.TimeoutExpired:
                job.kill()
                job.wait()
                raise


def summary(rows):
    count = 0
    total = Decimal()
    top = [Decimal()] * 5
    last = ""
    for timestamp, *record in rows:
        if not timestamp or timestamp < last or len(record) != 5:
            raise ValueError("invalid sample order or shape")
        values = list(map(Decimal, record))
        if not all(x.is_finite() and x >= 0 for x in values) or values[0] > 100:
            raise ValueError("invalid reading")
        count += 1
        last = timestamp
        total += values[0]
        top = list(map(max, top, values))
    if not count:
        raise ValueError("no board samples")
    return (
        "samples\tmean_gpu\tpeak_gpu\tpeak_mib\tpeak_c\tpeak_w\tpeak_mhz\n"
        + f"{count}\t{total / count:.6f}\t"
        + "\t".join(map(str, top))
        + "\n"
    ).encode("ascii")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--records", type=Path, required=True)
    cli.add_argument("--show", action="store_true")
    cli.add_argument("--run", nargs=argparse.REMAINDER)
    args = cli.parse_args()
    path = args.records.parent / "gpu.csv"
    if args.run is not None:
        sample(path, args.run)
    with path.open(newline="") as source:
        data = summary(csv.reader(source, skipinitialspace=True))
    if args.show or args.run is not None:
        sys.stdout.buffer.write(data)
    elif data != (HERE / "sensors.tsv").read_bytes():
        sys.exit("whole-board sampling summary differs")


if __name__ == "__main__":
    main()
