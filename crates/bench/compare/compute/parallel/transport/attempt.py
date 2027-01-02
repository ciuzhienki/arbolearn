"""Retain failed attempts without disclosing input values or command arguments."""

import shutil
import subprocess
import traceback
from pathlib import Path

from routes import HERE, require, s

RETRY = {"worker", "interruption", "clock", "sample", "integrity"}


def fault(stage, error):
    frames = [
        [Path(f.filename).name, f.name, f.lineno]
        for f in traceback.extract_tb(error.__traceback__)
    ]
    result = {"stage": stage, "error": type(error).__name__, "frames": frames}
    if isinstance(error, subprocess.CalledProcessError):
        result["returncode"] = error.returncode
    if isinstance(error, OSError):
        result["errno"] = error.errno
    return result


def check(previous, keys, reason):
    require(reason in RETRY, "no permitted cause")
    first = s.read(HERE / "claim.json")
    failed = s.read(previous / "failed.json")
    require(
        s.read(previous / "session.json") == {**first, "keys": keys}
        and "recovery" not in first
        and failed["frames"]
        and failed["stage"] != "inputs",
        "not the failed original attempt",
    )
    return s.inventory(previous)


def recover(previous, folder, keys, reason):
    require(
        not folder.resolve().is_relative_to(previous.resolve()),
        "choose an independent directory",
    )
    data = check(previous, keys, reason)
    stored = folder / "previous"
    shutil.copytree(previous, stored)
    require(check(stored, keys, reason) == data, "incomplete recovery backup")
    return {"reason": reason, "inventory": s.order.digest(data)}


def registration(folder, meta, keys):
    if "recovery" not in meta:
        return s.read(HERE / "claim.json")
    recovery = meta["recovery"]
    data = check(folder / "previous", keys, recovery["reason"])
    require(s.order.digest(data) == recovery["inventory"], "lost original evidence")
    return s.read(HERE / "recovery.json")
