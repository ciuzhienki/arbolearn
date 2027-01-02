"""Verify a local studies package and optionally execute its trusted reviewer."""

import gzip
import hashlib
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

from .catalog import (
    MANIFEST,
    check_references,
    datasets,
    digest,
    regular,
    relative,
    require,
    select,
    studies,
)
from .checkout import ROOT_FILES, verify_package
from .storage import BLOCK, verify_tree

PREFIX = "arbolearn-studies"

# Match the trees shipped by `package-alpha.py`. Both permitted hidden files are in `ROOT_FILES`.
STUDY = re.compile(
    r"bench/(compare|measurements)/.+|docs/(alpha|design|performance)/.+|"
    r"docs/paired-benchmarks\.md|examples/budget/regressions/[^/]+\.txt|"
    r"crates/(device/bench|validation/examples)/.+|crates/envs/python/gym_worker\.py|"
    r"data/catalog\.json|scripts/(data/.+|measurement/.+|measurements\.py|package-alpha\.py)"
)
CODE = re.compile(
    r"((bench|crates/(envs|validation|device|burn))/)?"
    r"(Cargo\.toml|(examples|src|tests)/.+\.(rs|cu|h))|"
    r"crates/(device|burn)/Cargo\.lock|crates/burn/bench/.+\.(rs|cu|h)"
)
SCRIPT = re.compile(
    r"scripts/(log|bench/(compute|clock)|test/(review|parallel|compute|regressions|studies|forward|values))"
)


def member(entry):
    prefix, _, name = entry.name.partition("/")
    require(prefix == PREFIX, f"unexpected package prefix {prefix!r}")
    path = Path(name) if name in ROOT_FILES else relative(name)
    script = SCRIPT.fullmatch(name)
    require(
        (
            name in ROOT_FILES
            or name == "FILES.sha256"
            or script
            or STUDY.fullmatch(name)
            or CODE.fullmatch(name)
        )
        and not {"target", "__pycache__"}.intersection(path.parts)
        and entry.type == tarfile.REGTYPE
        and not entry.issparse()
        and entry.pax_headers.keys() <= {"path", "size"}
        and not entry.linkname
        and entry.size >= 0
        and entry.mode == (0o755 if script or path.suffix == ".sh" else 0o644),
        f"unexpected studies package member {entry.name!r}",
    )
    return path


def unpack(source, tree):
    with (
        gzip.GzipFile(fileobj=source, mode="rb") as data,
        tarfile.open(fileobj=data, mode="r:") as archive,
    ):
        for entry in archive:
            target = tree / member(entry)
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(entry) as content, target.open("xb") as output:
                shutil.copyfileobj(content, output, BLOCK)
            target.chmod(entry.mode)
        # Read past the first empty tar block to check the padding and gzip trailer.
        tail = data.read(tarfile.RECORDSIZE + 1)
        require(
            0 < len(tail) <= tarfile.RECORDSIZE
            and len(tail) % tarfile.BLOCKSIZE == 0
            and not any(tail),
            "invalid studies package trailer",
        )


def verify(tree):
    verify_package(tree)
    groups = select(datasets(regular(tree / MANIFEST).read_bytes()), [], review=True)
    groups = studies(groups)
    check_references(
        groups, lambda path: regular(tree / path).read_bytes(), moved=False
    )
    verify_tree(tree, groups)
    return digest(tree / "FILES.sha256")


def review_package(root, path, *, verify_only):
    """Use the embedded inventory only. An adjacent checksum does not establish trust."""
    require(path.name == f"{PREFIX}.tar.gz", f"expected {PREFIX}.tar.gz")
    with regular(path).open("rb") as source:
        checksum = hashlib.file_digest(source, "sha256").hexdigest()
        sidecar = regular(path.with_name(f"{path.name}.sha256"))
        require(
            sidecar.read_bytes() == f"{checksum}  {path.name}\n".encode(),
            f"invalid checksum in {sidecar}",
        )
        source.seek(0)
        lab = root / "archives/lab"
        require(lab.resolve() == lab.absolute(), f"unsafe scratch directory {lab}")
        lab.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="review-package-", dir=lab) as work:
            tree = Path(work) / PREFIX
            unpack(source, tree)
            original = verify(tree)
            if verify_only:
                print("Verified package and records without running the reviewer")
                return
            env = dict(
                os.environ,
                ARBOLEARN_REVIEW_TREE=str(tree),
                CARGO_NET_OFFLINE="true",
                CARGO_TARGET_DIR=str(Path(work) / "target"),
                GIT_CEILING_DIRECTORIES=work,
                PYTHONDONTWRITEBYTECODE="1",
                TMPDIR=work,
            )
            env.setdefault("ARBOLEARN_REVIEW_JOBS", "2")
            env.setdefault("CARGO_BUILD_JOBS", "2")
            env.setdefault("RUST_TEST_THREADS", "1")
            subprocess.run(
                ["scripts/test/review", "--full"], cwd=tree, env=env, check=True
            )
            require(verify(tree) == original, "review changed FILES.sha256")
            print("Completed the full review and reverified the package and records")
