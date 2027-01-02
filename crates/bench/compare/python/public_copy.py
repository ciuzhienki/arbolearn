"""Check the public files or rebuild them from the original December observations."""

import argparse
import json
from pathlib import Path

import report
import trials
from panel_check import require

FILES = (*report.RAW, "build.json", "study.json", "benchmarks.json", "l4.json")


def hashes(directory):
    return {name: trials.sha(directory / name) for name in FILES}


def publish(source, output):
    def read(name):
        return json.loads((source / name).read_bytes())

    def write(name, data):
        options = {"indent": 2} if name == "build.json" else {"separators": (",", ":")}
        (output / name).write_text(json.dumps(data, allow_nan=False, **options) + "\n")

    build = read("build.json")
    require(
        build.pop("raw") == {name: trials.sha(source / name) for name in report.RAW},
        "original manifest mismatch",
    )
    output.mkdir()
    for name in ("arm64.json", "x86-64.json"):
        host = read(name)
        for key in ("started", "finished", "cpus"):
            del host[key]
        blocks = host["blocks"]
        host["schema"] = 2
        host["kernel"] = trials.kernel_version(host["kernel"])
        host["pressure"] = trials.pressure(blocks[0]["before"], blocks[-1]["after"])
        host["blocks"] = [{"seed": b["seed"], "runs": b["runs"]} for b in blocks]
        write(name, host)

    for name in ("strength.json", "policies.json"):
        data = read(name)
        del data["started"], data["finished"]
        write(name, data)
    for name in ("audit.json", "l4.json"):
        (output / name).write_bytes((source / name).read_bytes())

    # This archived comparison used one x86-64 CPU. Preserve every numeric literal.
    name = "benchmarks.json"
    (machine,) = {row["machine"] for row in read(name)["runs"]}
    label = "HW4"
    text = (source / name).read_text()
    (output / name).write_text(text.replace(json.dumps(machine), json.dumps(label)))

    build["schema"] = 2
    build["models"] = ["ARM64 · Ampere", "x86-64 · Intel Core i7-10875H"]
    build["observations_sha256"] = {
        name: trials.sha(output / name) for name in report.RAW
    }
    write("build.json", build)
    write("study.json", report.report(output))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--original", type=Path, help="private directory of original files"
    )
    parser.add_argument(
        "--output", type=Path, help="new directory for the public copies"
    )
    args = parser.parse_args()
    if bool(args.original) != bool(args.output):
        parser.error("provide --original and --output together")
    proof = json.loads((report.DATA / "provenance.json").read_bytes())
    if args.original:
        require(
            hashes(args.original) == proof["original_sha256"], "different originals"
        )
        publish(args.original, args.output)
    require(
        hashes(args.output or report.DATA) == proof["public_sha256"],
        "different public files",
    )


if __name__ == "__main__":
    main()
