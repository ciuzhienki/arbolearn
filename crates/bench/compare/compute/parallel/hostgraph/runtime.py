"""Worker environment and library identities. No device activity on import."""

import os
import subprocess
from pathlib import Path

import design as d

ENV = {
    "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
    "CUDA_VISIBLE_DEVICES": "0",
    "RAYON_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "PATH": "/usr/bin:/bin",
    "LC_ALL": "C",
}
LIBS = {
    # Entry libraries from cuBLAS 13.8.0.4 and cuDNN 9.24.0.43.
    "libcublas.so": "c0c5a5f16b29c42f1b55b4d081f2ae685e602e3fcf37b7407049d7247036d023",
    "libcudnn.so.9": "0f43113ec6b171f93236560541f3b95104fed2516b19000a0e7047a5cc12f8ee",
}
TIMEOUT = 120


def environment():
    for name in ("CUDA_LAUNCH_BLOCKING", "LD_PRELOAD", "LD_AUDIT"):
        d.check(not os.getenv(name), f"unset {name}")
    d.check(os.getenv("CUDA_VISIBLE_DEVICES", "0") == "0", "device mask")
    return {
        **ENV,
        "HOME": os.environ["HOME"],
        "LD_LIBRARY_PATH": os.environ["LD_LIBRARY_PATH"],
    }


def libraries():
    paths = environment()["LD_LIBRARY_PATH"].split(":")
    d.check(
        all(Path(p).is_absolute() for p in paths), "use absolute library directories"
    )
    found = {}
    for lib in LIBS:
        for base in paths:
            path = Path(base) / lib
            if path.is_file():
                found[lib] = d.sha(path.resolve())
                break
    d.check(
        found.keys() == LIBS.keys(),
        "include cuBLAS and cuDNN directories in LD_LIBRARY_PATH",
    )
    return found


def idle():
    def count(query):
        result = subprocess.check_output(
            ["nvidia-smi", query, "--format=csv,noheader,nounits"],
            text=True,
            timeout=10,
        )
        return len(result.strip().splitlines())

    return {
        "devices": count("--query-gpu=index"),
        "compute": count("--query-compute-apps=pid"),
    }


def exclusive(check):
    d.check(check == {"devices": 1, "compute": 0}, "single idle GPU required")


def receipt(record, claim):
    d.check(
        record["binary"] == claim["binary"]
        and record["source"] == claim["source"]
        and record["rustc"] == claim["compiler"]
        and record["checked"] is True
        and record["rustflags"] == {}
        and claim["build"] == d.digest(d.canonical(record)),
        "fresh build receipt",
    )


def verify(claim, worker, fresh, folder):
    d.check(claim["fresh"] is fresh, "wrong review mode")
    d.check(
        claim["environment"] == ENV and claim["timeout_s"] == TIMEOUT,
        "worker environment",
    )
    libs = claim["libraries"]
    d.check(
        libs.keys() == LIBS.keys()
        and all(
            isinstance(sig, str)
            and len(sig) == 64
            and not set(sig).difference("0123456789abcdef")
            for sig in libs.values()
        ),
        "library signatures",
    )
    exclusive(claim["before"])
    if fresh:
        receipt(d.load(folder / "build.json"), claim)
    else:
        d.check(
            claim["binary"] == worker["binary"]
            and claim["compiler"] == worker["rustc"]
            and claim["board"] == worker["board"]
            and claim["libraries"] == LIBS
            and claim["build"] is None,
            "worker changed",
        )
