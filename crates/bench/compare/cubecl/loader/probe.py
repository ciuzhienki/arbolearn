"""Compare PTX and native module loading on CUDA device zero, without launching work."""

import argparse
import csv
import ctypes as ct
import os
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path

INT, SIZE, PTR, STR = ct.c_int, ct.c_size_t, ct.c_void_p, ct.c_char_p
OUT, NUMBER, STRINGS = ct.POINTER(PTR), ct.POINTER(INT), ct.POINTER(STR)
KERNEL = b'extern "C" __global__ void empty(){}'
FIELDS = "driver_api nvrtc sm compile_target image ptx_version ptx_target load_status load_name"


def bind(lib, name, *args):
    fn = getattr(lib, name)
    fn.argtypes, fn.restype = args, INT
    return fn


def checked(fn, *args):
    status = fn(*args)
    if status:
        raise RuntimeError(f"{fn.__name__} returned {status}")


def read_image(nvrtc, program, kind):
    size = SIZE()
    get = f"nvrtcGet{kind}"
    checked(bind(nvrtc, get + "Size", PTR, ct.POINTER(SIZE)), program, ct.byref(size))
    if not size.value:
        raise RuntimeError(f"{kind} has zero bytes")
    image = ct.create_string_buffer(size.value)
    checked(bind(nvrtc, get, PTR, PTR), program, image)
    return image


def load(driver, image):
    module, name = PTR(), STR()
    unload = bind(driver, "cuModuleUnload", PTR)
    status = bind(driver, "cuModuleLoadData", OUT, PTR)(ct.byref(module), image)
    with ExitStack() as stack:
        if status == 0:
            stack.callback(checked, unload, module)
        checked(bind(driver, "cuGetErrorName", INT, STRINGS), status, ct.byref(name))
        return status, name.value.decode("ascii")


def inspect(driver, nvrtc, info, target, writer):
    with ExitStack() as stack:
        program = PTR()
        create = bind(nvrtc, "nvrtcCreateProgram", OUT, STR, STR, INT, STRINGS, STRINGS)
        destroy = bind(nvrtc, "nvrtcDestroyProgram", OUT)
        checked(create, ct.byref(program), KERNEL, b"probe.cu", 0, None, None)
        stack.callback(checked, destroy, ct.byref(program))
        flags = (STR * 1)(f"--gpu-architecture={target}".encode()) if target else None
        compile_program = bind(nvrtc, "nvrtcCompileProgram", PTR, INT, STRINGS)
        status = compile_program(program, int(bool(target)), flags)
        if status:
            log = read_image(nvrtc, program, "ProgramLog").value.decode(
                errors="replace"
            )
            raise RuntimeError(
                f"NVRTC {info[1]}, {target or 'default'}: {status}, {log}"
            )
        for kind in ("PTX", "CUBIN") if target else ("PTX",):
            image = read_image(nvrtc, program, kind)
            version = arch = ""
            if kind == "PTX":
                headers = dict(
                    line.split(maxsplit=1)
                    for line in image.value.decode().splitlines()
                    if line.startswith((".version ", ".target "))
                )
                version, arch = headers[".version"], headers[".target"]
            writer.writerow(
                (*info, target or "default", kind, version, arch, *load(driver, image))
            )


def probe(path):
    driver, nvrtc = ct.CDLL("libcuda.so.1"), ct.CDLL(path)
    checked(bind(driver, "cuInit", ct.c_uint), 0)
    device, api, major, minor = INT(), INT(), INT(), INT()
    checked(bind(driver, "cuDeviceGet", NUMBER, INT), ct.byref(device), 0)
    checked(bind(driver, "cuDriverGetVersion", NUMBER), ct.byref(api))
    checked(
        bind(nvrtc, "nvrtcVersion", NUMBER, NUMBER), ct.byref(major), ct.byref(minor)
    )
    version = f"{major.value}.{minor.value}"
    attr = bind(driver, "cuDeviceGetAttribute", NUMBER, INT, INT)
    # CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR and _MINOR
    checked(attr, ct.byref(major), 75, device)
    checked(attr, ct.byref(minor), 76, device)
    sm = f"sm_{major.value}{minor.value}"
    info = (api.value, version, sm)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    with ExitStack() as stack:
        context, popped = PTR(), PTR()
        release = bind(driver, "cuDevicePrimaryCtxRelease_v2", INT)
        pop = bind(driver, "cuCtxPopCurrent_v2", OUT)
        checked(
            bind(driver, "cuDevicePrimaryCtxRetain", OUT, INT),
            ct.byref(context),
            device,
        )
        stack.callback(checked, release, device)
        checked(bind(driver, "cuCtxPushCurrent_v2", PTR), context)
        stack.callback(checked, pop, ct.byref(popped))
        for target in (None, sm):
            inspect(driver, nvrtc, info, target, writer)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "libraries", nargs="*", help="NVRTC library paths, in output order"
    )
    parser.add_argument("--one", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.one:
        probe(args.one)
        return
    print(FIELDS.replace(" ", ","), flush=True)
    if not args.libraries:
        probe("libnvrtc.so")
    # A fresh linker namespace per compiler also isolates its builtins library.
    for entry in args.libraries:
        library = Path(entry).resolve(strict=True)
        env = os.environ.copy()
        paths = [str(library.parent), env.get("LD_LIBRARY_PATH", "")]
        env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, paths))
        subprocess.run(
            [sys.executable, "-BS", __file__, "--one", str(library)],
            env=env,
            check=True,
        )


if __name__ == "__main__":
    main()
