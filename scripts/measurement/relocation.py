"""Reconstruct frozen source files in a disposable pre-move checkout."""

import hashlib
from pathlib import Path

from .catalog import (
    BENCH_SOURCES,
    CATALOG,
    DIGEST,
    GO_SOURCES,
    current,
    digest,
    regular,
    relative,
    require,
)
from .history import REFERENCE as BASE
from .history import originals

LAYOUT = current(CATALOG) / "pre-move.sha256"


def revisions(read):
    result = {}
    for line in read(LAYOUT).decode().splitlines():
        pair, name = line.split("  ", 1)
        old, new = pair.split()
        path = relative(name)
        # Historical collectors fingerprint entire trees. The new game manifests and adapter must be absent from a reconstructed snapshot.
        added = old == "-" and (
            (
                path.suffix == ".rs"
                and (
                    path.parts[0] == "src"
                    or (path.parts[0] == "crates" and path.parts[2:3] == ("src",))
                )
            )
            or path.as_posix() in {
                "bench/go/Cargo.toml",
                "bench/go/Cargo.lock",
                "bench/compare/src/othello/adapter.rs",
            }
        )
        require(
            path not in result
            and (added or DIGEST.fullmatch(old))
            and DIGEST.fullmatch(new),
            f"invalid moved file {path}",
        )
        result[path] = (old, new)
    return result


def measured(path, data, edits):
    value = hashlib.sha256(data).hexdigest()
    if path in edits and edits[path][0] != "-" and value == edits[path][1]:
        return edits[path][0]
    return value


def restore_games(root, target, names):
    """Restore the game inputs for the post-move point and training workers."""
    require(root.resolve() != target.resolve(), "need a disposable study copy")
    edits = revisions(lambda p: regular(root / p).read_bytes())
    # These workers measured a single benchmark package immediately under crates/bench. The caller checks the digest of the entire restored tree.
    workspace = regular(target / "Cargo.toml")
    require(not workspace.samefile(root / "Cargo.toml"), "shared workspace")
    workspace.write_bytes(
        workspace.read_bytes().replace(b'"crates/bench/runner"', b'"crates/bench"')
    )
    for name in sorted(BENCH_SOURCES):
        if name.parts[1] == "tests":
            continue
        data = regular(root / current(name)).read_bytes()
        if name.name == "Cargo.toml":
            data = data.replace(b'"../../.."', b'"../.."')
        entry = Path("crates") / name
        require(entry not in names, f"duplicate benchmark input {name}")
        (target / entry).parent.mkdir(parents=True, exist_ok=True)
        with (target / entry).open("xb") as stream:
            stream.write(data)
        names.add(entry)
    go = {p for p in GO_SOURCES if p.parts[1] == "src"}
    example = Path("crates/burn/examples/othello.rs")
    linked = names.intersection(
        {example}
        | {
            Path("crates") / package / file
            for package in ("burn", "device")
            for file in ("Cargo.toml", "Cargo.lock")
        }
    )
    # These studies still included the Go CLI and the original Othello example. Only read names in the migration inventory from Git or data.
    prior = originals(root, BASE, (go | linked).intersection(edits))
    for name in sorted(go | linked):
        source = regular(root / current(name))
        if name in edits:
            old, new = edits[name]
            require(digest(source) == new, f"changed game input {name}")
            data = prior[name]
            require(hashlib.sha256(data).hexdigest() == old, f"wrong game input {name}")
        else:
            data = source.read_bytes()
        if name == example:
            data = data.replace(b"../../../bench/", b"../../bench/")
        if name in go:
            name = Path("crates") / name
            require(name not in names, f"duplicate game input {name}")
            (target / name).parent.mkdir(parents=True, exist_ok=True)
            with (target / name).open("xb") as stream:
                stream.write(data)
            names.add(name)
        else:
            path = regular(target / name)
            require(not path.samefile(source), f"shared game input {name}")
            path.write_bytes(data)
    return names


def restore_sources(root, target, *, prior=None):
    """Read only named source blobs. Data always comes from the verified cache."""
    require(root.resolve() != target.resolve(), "need a disposable study copy")
    changes = revisions(lambda p: regular(target / p).read_bytes())
    for path, (_, new) in changes.items():
        require(
            digest(target / current(path)) == new,
            f"modified migration input {current(path)}",
        )
    files = originals(root, BASE, changes, prior=prior)
    for path, (old, _) in changes.items():
        if old == "-":
            require(path not in files, f"unexpected original source {path}")
        else:
            require(
                path in files and hashlib.sha256(files[path]).hexdigest() == old,
                f"incorrect original source {path}",
            )
    for name in sorted(GO_SOURCES | BENCH_SOURCES):
        source = target / current(name)
        if source.is_file():
            destination = target / "crates" / name
            require(not destination.exists(), f"ambiguous benchmark source {name}")
            destination.parent.mkdir(parents=True, exist_ok=True)
            regular(source).rename(destination)
    (target / "crates/bench").rename(target / "bench")
    for path in changes:
        if path in files:
            (target / path).write_bytes(files[path])
        else:
            (target / path).unlink()
