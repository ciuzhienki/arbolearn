"""Keep exact archive identity separate from deterministic observations."""

import gzip

from design import HERE, build, require


def identity(path):
    with gzip.open(path, "rt") as stream:
        rows = []
        for line in stream:
            fields = line.rstrip("\n").split("\t")
            match fields[0]:
                case "host":
                    continue
                case "tape":
                    kept = fields[:12] + fields[16:]
                case "fit":
                    kept = fields[:2] + fields[-1:]
                case "read":
                    kept = fields[:3] + fields[4:]
                case "fail":
                    kept = fields[:2]
                case _:
                    raise ValueError("unexpected record")
            rows.append("\t".join(kept) + "\n")
    return build.digest("".join(rows).encode())


def compare(name, expected, write):
    path = HERE / name
    if write and not path.exists():
        with path.open("x") as output:
            output.write(expected)
    require(path.read_text() == expected, f"{name} mismatch")


def check(options, results):
    folder = options.records
    exact = []
    observations = []
    for f in sorted(folder.iterdir()):
        exact.append(f"{build.digest(f.read_bytes())}  {f.name}\n")
        if f.name.endswith(".tsv.gz"):
            observations.append(f"{identity(f)}  {f.name}\n")
    if not options.retrained:
        worker = (HERE / "worker.sha256").read_text().split()[0]
        for runs, _, _ in results.values():
            require(
                all(r["host"][1] == worker for r in runs), "different original binary"
            )
        compare("records.sha256", "".join(exact), options.write)
    compare("observations.sha256", "".join(observations), options.write)
    for phase in results:
        file = phase + ".seeds"
        compare(file, (folder / file).read_text(), options.write)
