"""Stream verified records from the cache of the shared data tools."""

import hashlib

from .catalog import check_file, relative, require
from .shared import archive

BLOCK = archive.BLOCK


class HashReader:
    """Count and hash the exact bytes read by a file or archive writer."""

    def __init__(self, source):
        self.source = source
        self.size = 0
        self.checksum = hashlib.sha256()

    def read(self, size):
        chunk = self.source.read(size)
        self.size += len(chunk)
        self.checksum.update(chunk)
        return chunk


def transfer(source, output, info, *, consume=None):
    stream = HashReader(source)
    size = info["bytes"]
    if consume is not None:
        consume(info, stream)
    else:
        while stream.size < size:
            chunk = stream.read(min(BLOCK, size - stream.size))
            require(chunk, "truncated data")
            if output is not None:
                output.write(chunk)
    require(stream.size == size, "incomplete or oversized transfer")
    require(not source.read(1), "unexpected trailing data")
    require(stream.checksum.hexdigest() == info["sha256"], "SHA-256 mismatch")


def inspect(group, destination=None, *, consume=None):
    """Check every cached record, and write or stream each one."""
    require(destination is None or consume is None, "choose one record destination")
    for info, source in archive.members(group):
        if destination is None:
            transfer(source, None, info, consume=consume)
            continue
        target = destination / relative(info["path"])
        require(target.resolve() == target.absolute(), f"unsafe destination {target}")
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as output:
            transfer(source, output, info)


def missing(groups):
    absent = [g["id"] for g in groups if not archive.cached(g).is_file()]
    if absent:
        flags = "".join(f" --group {key}" for key in absent)
        raise FileNotFoundError(
            "missing offline datasets, run python3 -EsB scripts/data fetch" + flags
        )


def verify_tree(root, groups):
    for group in groups:
        for info in group["files"]:
            check_file(root / relative(info["path"]), info)
