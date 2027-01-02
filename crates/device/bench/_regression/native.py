"""Select and verify the native package for an isolated regression worker."""

import sys
from contextlib import contextmanager
from contextvars import ContextVar
from importlib import import_module
from pathlib import Path

CURRENT = "arbolearn_native"
LEGACY = "mcts_native"
_control = ContextVar("regression_control", default=None)


def installed_package(folder):
    names = [
        name for name in (CURRENT, LEGACY) if (folder / name / "__init__.py").is_file()
    ]
    if len(names) != 1:
        raise ValueError(
            f"install exactly one of {CURRENT} and {LEGACY} in the directory"
        )
    return names[0]


def active_package():
    control = _control.get()
    return import_module(CURRENT) if control is None else control


def verified_control(folder):
    name = installed_package(folder)
    package = import_module(name)
    directory = (folder / name).resolve(strict=True)
    if Path(package.__file__).resolve(strict=True) != directory / "__init__.py":
        raise RuntimeError("previous worker imported the wrong package")
    origin = Path(package._native.__file__)
    # Allow an extension symlink inside the selected package. Its target is
    # the file compared against the current worker's native image.
    if origin.parent.resolve(strict=True) != directory:
        raise RuntimeError("previous worker imported the wrong extension")
    other = LEGACY if name == CURRENT else CURRENT
    if any(module == other or module.startswith(other + ".") for module in sys.modules):
        raise RuntimeError("previous worker imported both native packages")
    return package, origin.resolve(strict=True)


@contextmanager
def use_control(folder):
    if folder is None:
        yield
        return
    package, _ = verified_control(folder)
    token = _control.set(package)
    try:
        yield
    finally:
        _control.reset(token)
