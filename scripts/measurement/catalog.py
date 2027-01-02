"""Read data/catalog.json with the names and the provenance that the studies recorded."""

import hashlib
import json
import os
import re
from pathlib import Path, PurePosixPath

from . import shared

CATALOG = Path("bench/measurements")
# Protocols, historical commands and archive members keep their measured paths.
MOVED = (Path(__file__).resolve().parents[2] / "crates/bench").is_dir()

# Only the Go player moved into the standalone workspace. The recurrent benchmark and other integration tests still belong to the offline workspace.
BENCH_SOURCES = frozenset(
    Path("bench") / name
    for name in (
        "Cargo.toml",
        "src/bin/recurrent.rs",
        "tests/learning.rs",
        "tests/packets.rs",
        "tests/sampled.rs",
    )
)
GO_SOURCES = frozenset(
    Path("bench") / name
    for name in (
        "src/bin/abtest.rs",
        "src/bin/gtp.rs",
        "src/bin/profile.rs",
        "src/bin/profile/_root_checks.rs",
        "src/engine.rs",
        "src/go.rs",
        "src/go/_board.rs",
        "src/go/_rollout.rs",
        "src/go/_vertex.rs",
        "src/lib.rs",
        "src/options.rs",
        "tests/cli.rs",
    )
)


def current(path):
    path = Path(path)
    if MOVED and path in BENCH_SOURCES:
        return Path("crates/bench/runner") / path.relative_to("bench")
    if MOVED and path in GO_SOURCES:
        return Path("crates/bench/go") / path.relative_to("bench")
    if MOVED and path.is_relative_to("bench"):
        return Path("crates") / path
    return path


MANIFEST = Path("data/catalog.json")
RETAINED = current(CATALOG) / "retained.tsv"
INDEX = current(CATALOG) / "index.md"
# The historical inputs, which studies from before the move to crates/ need.
INPUTS = "test-data"
# This analysis was written after the collection, and reuses the records of another study.
UNFROZEN = {"bench/compare/compute/transfer/response/protocol.md"}
DIGEST = shared.catalog.DIGEST
require = shared.catalog.require


def parse(data):
    return json.loads(data, object_pairs_hook=shared.catalog.unique)


def relative(name):
    path = PurePosixPath(name)
    require(
        name == path.as_posix()
        and path.parts
        and not path.is_absolute()
        and all(re.fullmatch(r"[a-zA-Z0-9_+-][a-zA-Z0-9_.+-]*", p) for p in path.parts)
        and path.parts[0] not in {"archives", "dist", "target"},
        f"invalid repository path {name!r}",
    )
    return Path(name)


def regular(path):
    require(
        path.resolve() == path.absolute() and path.is_file(),
        f"expected regular file {path}",
    )
    return path


def digest(path):
    with regular(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def check_file(path, info):
    regular(path)
    require(path.stat().st_size == info["bytes"], f"size mismatch for {path}")
    require(digest(path) == info["sha256"], f"SHA-256 mismatch for {path}")


def collection(group, item):
    """Resolve the relevant command or earlier study notes for one record."""
    ref = item.get("collection")
    commands = group["reproduce"]
    if ref is None:
        return {
            "status": "group",
            "protocols": group["protocols"],
            "commands": commands,
        }
    message = f"invalid collection reference for {item['path']}"
    require(
        isinstance(ref, dict) and ref.get("protocol") in group["protocols"], message
    )
    require(set(ref) <= {"protocol", "section", "command_index", "status"}, message)
    section = ref.get("section")
    if section is not None:
        require(isinstance(section, str) and section.strip(), message)
    if "command_index" in ref:
        index = ref["command_index"]
        require(
            type(index) is int and 0 <= index < len(commands) and "status" not in ref,
            message,
        )
        return {
            "protocol": ref["protocol"],
            "section": section,
            "status": "command",
            "commands": [commands[index]],
        }
    require(section and ref.get("status") in ("steps", "incomplete"), message)
    return {**ref, "commands": []}


def locate(groups, name):
    """Look up provenance by original path without consulting the cache."""
    mapping = {g["id"]: g for g in groups}
    for group in mapping.values():
        for item in group["files"]:
            if item["path"] == name:
                needed = select(mapping, [group["id"]], review=True)
                return {
                    "dataset": group["id"],
                    "version": group["version"],
                    "topic": group["topic"],
                    "path": name,
                    "bytes": item["bytes"],
                    "sha256": item["sha256"],
                    "archive_commit": item.get("archive_commit"),
                    "source": group["source"],
                    "environment": group["environment"],
                    "collection": collection(group, item),
                    "review": group.get("review"),
                    "review_requires": group.get("requires", []),
                    "review_datasets": [g["id"] for g in needed],
                }
    raise ValueError(f"unknown measurement path {name!r}")


def original(path):
    """Undo the move to crates/ in the name of a protocol."""
    return path.removeprefix("crates/") if path.startswith("crates/bench/") else path


def adapt(group):
    """Check the fields that only Arbolearn has, and join them to the files."""
    key = group["id"]
    source, project = group["source"], group.get("project", {})
    require(
        isinstance(source, dict)
        and {"inventory", "sha256"} <= source.keys()
        and DIGEST.fullmatch(source["sha256"]),
        f"missing source fingerprint for {key}",
    )
    commit = source.get("commit")
    require(
        commit is None or re.fullmatch("[0-9a-f]{40}|[0-9a-f]{64}", commit),
        f"invalid source commit in {key}",
    )
    relative(source["inventory"])
    require(project.keys() <= {"frozen", "records"}, f"unknown project field in {key}")
    protocols = group["protocols"]
    if source["inventory"].startswith("bench/"):
        protocols = [original(name) for name in protocols]
    frozen, records = project.get("frozen", {}), project.get("records", {})
    for name, checksum in frozen.items():
        require(
            name in protocols and DIGEST.fullmatch(checksum),
            f"bad protocol fingerprint for {key}",
        )
    # The data tools check their own field against the current files.
    known = {*frozen, *map(original, group.get("frozen", {})), *UNFROZEN}
    for name in map(original, protocols):
        require(
            Path(name).name != "protocol.md" or name in known,
            f"{key} does not freeze {name}",
        )
    files = [{**item, **records.get(item["path"], {})} for item in group["files"]]
    require(
        records.keys() <= {item["path"] for item in files}, f"unknown record in {key}"
    )
    result = {**group, "protocols": protocols, "frozen": frozen, "files": files}
    for item in files:
        relative(item["path"])
        collection(result, item)
    return result


def datasets(data):
    """Give every group by its ID, the historical inputs included."""
    groups = {g["id"]: adapt(g) for g in shared.catalog.parse(data)["groups"]}
    require(groups, "empty measurement catalog")
    return groups


def studies(groups):
    """Leave out the historical inputs, which the source export restores by itself."""
    return [group for group in groups if group["id"] != INPUTS]


def select(groups, wanted, *, review=False):
    """Keep catalog order. Import only the named assets unless the caller requests a review."""
    needed = set(wanted or groups)
    pending = list(needed)
    while pending:
        key = pending.pop()
        require(key in groups, f"unknown dataset {key}")
        if review:
            for other in groups[key].get("requires", []):
                if other not in needed:
                    needed.add(other)
                    pending.append(other)
    return [item for key, item in groups.items() if key in needed]


def section_titles(content):
    """Read the study headings without treating shell comments as titles."""
    titles = set()
    fence = None
    for line in content.decode().splitlines():
        if fence is not None:
            marker = line.strip()
            if marker.startswith(fence) and not marker.strip(fence[0]):
                fence = None
        elif match := re.match(r" {0,3}(`{3,}|~{3,})", line):
            fence = match[1]
        elif match := re.fullmatch(r" {0,3}#{1,6}[ \t]+(.+)", line):
            titles.add(match[1].strip())
    return titles


def check_inventory(inventory, text, fingerprint, *, root_files=()):
    """Check each unique path against the bytes of the selected source tree."""
    checked = set()
    for line in text.splitlines():
        checksum, name = line.split("  ", 1)
        path = Path(name) if name in root_files else relative(name)
        require(
            path not in checked and DIGEST.fullmatch(checksum),
            f"invalid entry {name} in {inventory}",
        )
        require(fingerprint(path) == checksum, f"{inventory} digest changed for {name}")
        checked.add(path)
    require(checked, f"empty inventory {inventory}")
    return checked


def check_references(groups, read, *, moved=MOVED):
    from .relocation import measured, revisions

    checked = {}
    headings = {}
    changes = None
    for group in groups:
        source = group["source"]
        historical = moved and source["inventory"].startswith("bench/measurements/")
        if historical and changes is None:
            changes = revisions(read)

        def lookup(name, historical=historical):
            # Restored copies put the current test-data inventory and its guide under bench/ too. Only translate the lookup, keeping catalog keys.
            path = relative(name if moved else original(name))
            return read(current(path) if historical else path)

        for name in (*group["protocols"], source["inventory"]):
            if name not in checked:
                checked[name] = measured(relative(name), lookup(name), changes or {})
        for item in group["files"]:
            ref = item.get("collection", {})
            if "section" not in ref:
                continue
            name = ref["protocol"]
            if name not in headings:
                headings[name] = section_titles(lookup(name))
            require(ref["section"] in headings[name], f"missing section in {name}")
        for name, checksum in group.get("frozen", {}).items():
            require(checked[name] == checksum, f"protocol changed for {name}")
        require(
            checked[source["inventory"]] == source["sha256"],
            f"source inventory changed for {group['id']}",
        )
        # Current migration inventories identify the public reviewers. The restored tree has older sources. Test data has a separate list of archive members.
        if (
            moved
            and source["inventory"].startswith("crates/bench/measurements/")
            and group["id"] != INPUTS
            and source.get("basis") == "migration"
        ):
            inventory = source["inventory"]
            check_inventory(
                inventory,
                lookup(inventory).decode(),
                lambda path: hashlib.sha256(read(path)).hexdigest(),
            )


def render(groups):
    """Keep the Markdown links to archived measurements stable across releases."""
    lines = [
        "# Experimental Datasets",
        "",
        (
            "Use a dataset ID with the [measurement tools](README.md). "
            "The [catalog](../../../data/catalog.json) lists the original paths, sizes, digests, and commands. "
            "The sizes below count the records before packing. "
            "Datasets are listed by package and topic, in the order that the packages hold them."
        ),
    ]
    heading = None
    for group in sorted(groups, key=lambda g: (g["topic"], g["id"])):
        if (name := group["topic"]) != heading:
            heading = name
            lines.extend(("", f"## `{name}`"))
        files = group["files"]
        size = sum(entry["bytes"] for entry in files)
        target = os.path.relpath(current(group["protocols"][0]), current(CATALOG))
        unit = "record" if len(files) == 1 else "records"
        lines.extend(
            (
                "",
                f"### `{group['id']}`",
                "",
                f"{len(files):,} {unit}, {size:,} bytes. Read the [study notes]({target}).",
            )
        )
    return "\n".join(lines) + "\n"
