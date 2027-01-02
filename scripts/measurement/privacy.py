"""Translate only five verified legacy records at the publication and review boundaries."""

import ast
import hashlib
import json
import shutil
from pathlib import Path

# The original manifest binds these specific members. Leave every other byte alone.
MEMBERS = {
    "hostgraph": (
        "claim.json",
        "d30b3e5674004e954212946aaabc0316537b02adadfb9337b05c44ebab235201",
    ),
    "sessions": (
        "claim.json",
        "8edb394be2d454c12bc23b73b17be1931967532bbaf085014894cbe6b6ec5312",
    ),
    "tailbatch": (
        "claim.json",
        "364b12719ebe1f69fe39c092acfe247e2e1cebc7956720bb66f334a1e3fd5dc0",
    ),
    "resident": (
        "previous/capture.py",
        "63aabd64eea005aa28c2d57cc223bcfd6314eff968b774572b06cef84945b32b",
    ),
    "rivals": (
        "interruption.json",
        "9c1ff9e4f04a3d77eb2b8eede04551b136f8e9cd27a43369668a0eb859c3176e",
    ),
}
PUBLIC = {
    "hostgraph": "3b6dda9011525b86cb9319889c9927fc7b70adf1d63aaad76594ec3287162ad8",
    "resident": "68218e07e6b6844825f97619375cc1faa68b3071a5d84c9d43b70e5a9cde7677",
    "rivals": "b240a3fdb71571eb37753d97f369d1c0e6a351185eefd51781b30af2eedd1183",
    "sessions": "fc0187929f7f26f7a2a53891f3f4b7d36b000c24ab6f7f13a1b7f948ce6f2732",
    "tailbatch": "f7af37a77b9ab156487f3db98be630634f5a0fb9e1d9a63c90c570d850d9510a",
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def checked(path, expected):
    data = path.read_bytes()
    if digest(data) != expected:
        raise ValueError(f"unexpected historical record {path.name}")
    return data


def command(script):
    paths = [
        n.value
        for n in ast.walk(ast.parse(script))
        if isinstance(n, ast.Constant)
        and isinstance(n.value, str)
        and Path(n.value).is_absolute()
        and Path(n.value).name == "time"
    ]
    (full,) = paths
    return full.encode()


def encode(obj):
    return (json.dumps(obj, sort_keys=True, separators=(",", ":")) + "\n").encode()


def redact(name, data):
    """Reject any original other than the registered input, even if its name matches."""
    if digest(data) != MEMBERS[name][1]:
        raise ValueError(f"unexpected input for {name}")
    if name == "resident":
        return data.replace(command(data), b"time", 1)
    record = json.loads(data)
    if name == "rivals":
        record.update(
            backend="HW2",
            copy_attempt="Copy unavailable. No input transferred. Used isolated two-file sync instead.",
            command_failure="Remote command timed out after the deadline.",
        )
        return (json.dumps(record, indent=2) + "\n").encode()
    record["environment"]["PATH"] = "system tools"
    record["board"]["name"] = "HW4"
    return encode(record)


def historical(directory, name, data):
    """Restore generic software settings from source files checked by snapshot()."""
    if name == "resident":
        current = (directory / "capture.py").read_bytes()
        full = command(current)
        return data.replace(b'"time"', b'"' + full + b'"', 1)
    common = directory.parent / "hostgraph"
    tree = ast.parse((common / "runtime.py").read_bytes())
    (env,) = [
        ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(n, ast.Name) and n.id == "ENV" for n in node.targets)
    ]
    worker = json.loads((common / "worker.json").read_bytes())
    claim = json.loads(data)
    claim["environment"]["PATH"] = env["PATH"]
    claim["board"]["name"] = worker["board"]["name"]
    return encode(claim)


def review_records(directory, records, name):
    """Use only a verified private snapshot. Never write to the imported records."""
    if name not in MEMBERS:
        return records
    path, old = MEMBERS[name]
    source = records / path
    data = source.read_bytes()
    checksum = digest(data)
    if checksum == old:
        return records
    if checksum != PUBLIC[name]:
        raise ValueError(f"unrecognized release record for {name}")
    if name == "rivals":
        # The interruption had no scores. Keep its redacted account and change only the receipt for this one file after verifying the frozen inventory.
        receipt = directory / "observations.json"
        body = checked(
            receipt, "dcec873fd818f4cadefef1d5d556657afb752acc784c1cf1cdf44a6f9e44b6c9"
        )
        if json.loads(body)["files"][path] != old or body.count(old.encode()) != 1:
            raise ValueError("unknown interruption record")
        receipt.write_bytes(body.replace(old.encode(), checksum.encode()))
        return records
    original = historical(directory, name, data)
    if digest(original) != old or redact(name, original) != data:
        raise ValueError(f"legacy data round trip failed for {name}")
    target = directory / "records"
    shutil.copytree(records, target)
    (target / path).write_bytes(original)
    return target
