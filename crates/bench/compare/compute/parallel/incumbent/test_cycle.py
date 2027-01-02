"""Exercise staged checks without drawing any panel input."""

import argparse
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import run
from audit import require
from tables import render
from test_start import toy


def check_cycle(binary):
    opened = []

    def launch(payload):
        raw = subprocess.check_output([binary], input=payload)
        return raw, {"raw": run.digest(raw), "input": run.digest(payload)}

    def reveal(_, phase):
        opened.append(phase)
        return b"synthetic"

    def inputs(_, phase):
        return [toy([(4, 4), (6, 2), (9, 4)], 4)] * 48

    with (
        TemporaryDirectory() as temp,
        patch.multiple(run, reveal=reveal, inputs=inputs, validate=lambda: "public"),
    ):
        folder = Path(temp)
        journal, panel = run.cycle(folder, launch)
        require(opened == ["develop"] and len(journal) == 1, "incorrect advancement")
        require(len(list(render(panel))) == 5, "summaries")

        def reuse(_):
            raise ValueError("duplicate collection")

        reopened, _ = run.cycle(folder, reuse)
        require(journal == reopened, "inconsistent receipt")
        opened.clear()
        receipt = folder / "develop.json"
        receipt.write_bytes(
            receipt.read_bytes().replace(b'"pass":false', b'"pass":true')
        )
        try:
            run.cycle(folder, reuse)
        except ValueError as err:
            require(
                str(err) == "stage receipt" and opened == ["develop"],
                "incorrect rejection",
            )
        else:
            raise ValueError("changed gate accepted")
    with (
        TemporaryDirectory() as temp,
        patch.multiple(run, reveal=reveal, inputs=inputs, validate=lambda: "public"),
    ):
        opened.clear()
        with patch.object(
            run, "assess", return_value={"early": True, "complete": False, "pass": True}
        ):
            run.cycle(Path(temp), launch)
        require(opened == ["develop", "transfer"], "valid advancement blocked")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--worker", type=Path, required=True)
    check_cycle(cli.parse_args().worker.resolve(strict=True))
